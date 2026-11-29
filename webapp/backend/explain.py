"""
webapp/backend/explain.py
Explainable AI (XAI) + uncertainty quantification for recognised machining features.

This module does NOT change the trained GNN. It explains what the model already
produced, using two independent signals:

  1. The model's own per-face class distribution (softmax over the 25 MFCAD++
     classes), aggregated over the faces that were clustered into the feature.
  2. Geometric evidence read from the B-Rep: which surface types make up the
     feature, how consistent the cylinder radii are, the internal edge convexity
     mix, the depth along the tool-approach direction, whether a floor face
     exists, and how many faces were grouped.

Uncertainty is reported as normalised Shannon entropy plus the top-1/top-2
probability margin. These are genuine uncertainty measures of the softmax
distribution; they are NOT calibrated probabilities, and the report says so
explicitly (the model checkpoint ships without a calibration set).

Decision policy (explicit, documented, not a fake score):
  confident : top1 >= 0.90 and margin >= 0.25 and entropy <= 0.35
  ambiguous : top1 >= 0.60
  abstain   : anything lower -> the feature is flagged for human review and the
              predicted class is not allowed to drive G-code silently.
"""
import math
from typing import Any, Dict, List, Optional

import numpy as np

from m1_cad_reader import SURFACE_NAMES, face_info

# Decision thresholds. Frozen here so every consumer (API, CLI, report) agrees.
ACCEPT_TOP1 = 0.90
ACCEPT_MARGIN = 0.25
ACCEPT_ENTROPY = 0.35
AMBIGUOUS_TOP1 = 0.60

_EPS = 1e-12


def _norm_entropy(p: np.ndarray) -> float:
    """Shannon entropy of a distribution divided by log(K) -> [0, 1]."""
    p = np.asarray(p, dtype=float)
    p = p[p > _EPS]
    if p.size <= 1:
        return 0.0
    h = -float(np.sum(p * np.log(p)))
    return float(min(1.0, h / math.log(p.size)))


def _top_alternatives(mean_probs: np.ndarray, names: List[str], k: int = 3):
    order = np.argsort(mean_probs)[::-1][:k]
    return [
        {
            "class": int(c),
            "name": names[int(c)] if int(c) < len(names) else str(int(c)),
            "probability": round(float(mean_probs[int(c)]), 4),
        }
        for c in order
    ]


def build_edge_cache(g) -> Optional[Dict[int, list]]:
    """Face -> [(neighbour, convexity), ...] for the whole graph, built once.

    Scanning every edge for every feature made this stage O(features x edges): on a
    815-feature assembly that alone took 7 s. The per-face adjacency list produces
    exactly the same counts while visiting each directed edge a constant number of
    times.
    """
    ei, ea = g.get("edge_index"), g.get("edge_attr")
    if ei is None or ea is None or len(ea) == 0:
        return None
    conv = ea[:, :3].argmax(1)
    adj: Dict[int, list] = {}
    for e in range(ei.shape[1]):
        a, b = int(ei[0, e]), int(ei[1, e])
        adj.setdefault(a, []).append((b, int(conv[e])))
    return adj


def _edge_convexity_mix(group_faces_set, g, edge_cache=None) -> Dict[str, int]:
    """Counts internal edges of the feature by convexity (0 convex, 1 concave, 2 smooth)."""
    mix = {"convex": 0, "concave": 0, "smooth": 0}
    names = {0: "convex", 1: "concave", 2: "smooth"}
    adj = edge_cache if edge_cache is not None else build_edge_cache(g)
    if adj is None:
        return mix
    for a in group_faces_set:
        for b, c in adj.get(a, ()):
            if b in group_faces_set:
                mix[names[c]] += 1
    return mix


def explain_feature(feature, faces, probs, g, names, extra_infos=None,
                    edge_cache=None):
    """Builds the explanation dictionary for one feature.

    feature : dict produced by m4_feature_grouper.make_feature
    faces   : list of OCC faces (same order as the graph nodes)
    probs   : (n_faces, n_classes) softmax matrix from the GNN
    g       : graph dict from m2_graph_builder / m2c_canonical
    names   : class names list (tables/classes.txt)
    """
    face_ids = list(feature.get("faces", []))
    label = int(feature.get("class", -1))

    infos = (extra_infos or [None] * len(faces))
    if extra_infos is None:
        infos = [face_info(faces[i]) for i in face_ids]
    else:
        infos = [extra_infos[i] for i in face_ids]

    # --- Model-side evidence -------------------------------------------------
    if face_ids:
        mean_probs = np.asarray(probs[face_ids, :], dtype=float).mean(axis=0)
    else:
        mean_probs = np.zeros(probs.shape[1])
    order = np.argsort(mean_probs)[::-1]
    top1 = float(mean_probs[order[0]]) if order.size else 0.0
    top2 = float(mean_probs[order[1]]) if order.size > 1 else 0.0
    margin = top1 - top2
    entropy = _norm_entropy(mean_probs)

    if top1 >= ACCEPT_TOP1 and margin >= ACCEPT_MARGIN and entropy <= ACCEPT_ENTROPY:
        decision = "confident"
    elif top1 >= AMBIGUOUS_TOP1:
        decision = "ambiguous"
    else:
        decision = "abstain"

    # --- Geometric evidence --------------------------------------------------
    evidence: List[str] = []
    surface_hist: Dict[str, int] = {}
    for inf in infos:
        key = SURFACE_NAMES[inf["type"]] if inf["type"] < len(SURFACE_NAMES) else "other"
        surface_hist[key] = surface_hist.get(key, 0) + 1

    n_planes = surface_hist.get("plane", 0)
    n_cyls = surface_hist.get("cylinder", 0)
    n_other = len(infos) - n_planes - n_cyls

    if infos:
        evidence.append(
            f"{len(infos)} adjacent face(s) grouped: "
            f"{n_planes} planar, {n_cyls} cylindrical, {n_other} other"
        )
    else:
        evidence.append("No faces associated with this feature (grouping anomaly)")

    radii = [inf["radius"] for inf in infos if inf["type"] == 1 and inf["radius"] > 0]
    if radii:
        d_mean = 2.0 * float(np.mean(radii))
        spread = 2.0 * (max(radii) - min(radii))
        evidence.append(
            f"Cylindrical faces imply diameter {d_mean:.2f} mm "
            f"(diameter spread across faces {spread:.3f} mm)"
        )
        if spread > 0.5:
            evidence.append(
                "Cylinder radii are inconsistent, so this may be two coaxial "
                "features or a counterbore rather than one simple hole"
            )
    else:
        d_mean = None

    if "diameter" in feature and d_mean is not None:
        delta = abs(float(feature["diameter"]) - d_mean)
        evidence.append(
            f"Reported diameter {float(feature['diameter']):.2f} mm agrees with the "
            f"cylinder geometry within {delta:.3f} mm"
            if delta <= 0.05 else
            f"Reported diameter {float(feature['diameter']):.2f} mm differs from the "
            f"cylinder geometry by {delta:.3f} mm"
        )

    if "depth" in feature:
        evidence.append(
            f"Depth {float(feature['depth']):.2f} mm measured as the bounding-box "
            f"extent along the {feature.get('approach')} approach direction"
        )

    if infos:
        floor = [inf for inf in infos
                 if inf["type"] == 0 and feature.get("approach") not in (None, "None")]
        if floor:
            evidence.append("A planar floor face is present, which supports a blind "
                            "feature rather than a through feature")
        elif feature.get("class") == 12:
            evidence.append("No planar floor face was grouped, yet the class is a "
                            "blind hole - review recommended")

    if n_cyls and n_cyls < len(infos) and label in (1, 12):
        evidence.append("Mixed planar/cylindrical topology is consistent with a hole "
                        "plus its floor or chamfer")

    mix = _edge_convexity_mix(set(face_ids), g, edge_cache)
    if sum(mix.values()):
        evidence.append(
            f"Internal edges: {mix['convex']} convex, {mix['concave']} concave, "
            f"{mix['smooth']} smooth"
        )
        if mix["concave"] == 0 and mix["smooth"] == 0 and label not in (24,):
            evidence.append("No concave or smooth internal edge supports the "
                            "grouping, faces may belong to separate features")

    if feature.get("relabelled_by_rule"):
        evidence.append(
            "Class was relabelled from O-ring to blind hole by the multi-axis "
            "cylindrical rule (m4_feature_grouper.overlapping_blind_holes)"
        )
    if feature.get("split_from_shared_floor"):
        evidence.append(
            "Sub-feature split from a shared floor face by the overlapping-holes "
            "rule (split_shared_floor)"
        )
    if feature.get("approach") in (None, "None"):
        evidence.append("No tool-approach direction could be derived from the face "
                        "normals, so the feature cannot be machined in this setup")

    return {
        "decision": decision,
        "model": {
            "top1_probability": round(top1, 4),
            "probability_margin": round(margin, 4),
            "normalised_entropy": round(entropy, 4),
            "calibration": "uncalibrated softmax (no calibration split in the shipped checkpoint)",
            "alternatives": _top_alternatives(mean_probs, names),
        },
        "geometry": {
            "face_count": len(infos),
            "surface_types": surface_hist,
            "cylinder_diameter_mm": None if d_mean is None else round(d_mean, 3),
            "edge_convexity": mix,
        },
        "evidence": evidence,
        "thresholds": {
            "accept_top1": ACCEPT_TOP1,
            "accept_margin": ACCEPT_MARGIN,
            "accept_entropy": ACCEPT_ENTROPY,
            "ambiguous_top1": AMBIGUOUS_TOP1,
        },
    }


def review_flags_from_explanation(feature, explanation) -> List[str]:
    """Extra human-review reasons that the explanation itself justifies."""
    flags = []
    if explanation["decision"] == "abstain":
        flags.append(
            "model abstained: top-1 probability "
            f"{explanation['model']['top1_probability']:.2f} below the "
            f"{AMBIGUOUS_TOP1:.2f} acceptance floor"
        )
    elif explanation["decision"] == "ambiguous":
        # Report the quantity that actually failed the policy. The old message quoted
        # the top-1/top-2 margin even when that margin was large (0.49), which read as
        # "the classes are close" when the real reason was top-1 < 0.90.
        flags.append(
            f"model top-1 probability {explanation['model']['top1_probability']:.2f} is "
            f"below the {ACCEPT_TOP1:.2f} acceptance threshold (top-2 gap "
            f"{explanation['model']['probability_margin']:.2f}); plausible but not "
            "acceptance-grade"
        )
    if explanation["geometry"]["face_count"] == 0:
        flags.append("feature has no associated faces")
    return flags
