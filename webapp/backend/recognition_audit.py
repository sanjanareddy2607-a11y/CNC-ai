"""
webapp/backend/recognition_audit.py
Reproducible feature-recognition audit (duplicate / fragmentation / stock-face
measurement for the "959 detected features" problem).

The audit measures; it never deletes or merges predictions to make the number
look better. Each recognised feature is classified by the evidence that produced
it, and the totals are reported per solid so a 60-body assembly cannot hide a
fragmentation problem inside one aggregate count.

Reported per analysis
---------------------
  raw_candidates        connected face groups before the geometric split rules
  split_subfeatures     extra features created by split_shared_floor()
  unique_features       features handed to the process planner
  duplicate_candidates  same class + near-identical bounding box (fragmentation
                        signature: one physical cavity split into several groups)
  shared_faces          faces assigned to more than one feature at once
  stock_like_groups     groups whose bbox spans (almost) the whole stock box, i.e.
                        outer/carrier surfaces rather than a cavity
  cross_solid_groups    groups whose faces come from more than one solid (an
                        assembly artefact, not a machining feature)
  uncertain_predictions features where the XAI decision is abstain/ambiguous
  invalid_geometry      groups with no measurable cavity (0 mm depth, no face)
  machinable            groups that produced an operation
  unsupported           groups excluded for setup/tool/type reasons
"""
from typing import Any, Dict, List, Optional

from m4_feature_grouper import group_faces


def _spans_stock(bbox, stock, tol_ratio=0.02) -> bool:
    """True when the group's box covers (almost) the whole stock in all axes."""
    if not bbox or not stock:
        return False
    sx = max(stock["xmax"] - stock["xmin"], 1e-9)
    sy = max(stock["ymax"] - stock["ymin"], 1e-9)
    sz = max(stock["zmax"] - stock["zmin"], 1e-9)
    gx = bbox[3] - bbox[0]
    gy = bbox[4] - bbox[1]
    gz = bbox[5] - bbox[2]
    return (gx >= sx * (1 - tol_ratio) and gy >= sy * (1 - tol_ratio)
            and gz >= sz * (1 - tol_ratio))


def audit(feats: List[Dict[str, Any]],
          probs,
          g: Dict[str, Any],
          face_infos: List[Dict[str, Any]],
          exclusions: Dict[int, Dict[str, Any]],
          explanations: List[Optional[Dict[str, Any]]],
          stock: Dict[str, float],
          feature_solids: Optional[Dict[str, Any]] = None,
          stock_class: int = 24) -> Dict[str, Any]:
    pred = probs.argmax(1) if probs is not None else None
    raw_groups = group_faces(pred, g) if pred is not None else []

    stock_faces = int((pred == stock_class).sum()) if pred is not None else 0
    assigned: Dict[int, List[int]] = {}
    for idx, f in enumerate(feats):
        for fi in f.get("faces", []):
            assigned.setdefault(int(fi), []).append(idx)
    shared = {str(k): v for k, v in assigned.items() if len(v) > 1}
    covered = len(assigned)

    # Duplicate/fragmentation signature: identical class and a centre closer than
    # 0.5 mm (bbox centres, which is what make_feature() derives from the box).
    dupes: List[Dict[str, Any]] = []
    for i, a in enumerate(feats):
        ca = a.get("centre") or []
        for j in range(i + 1, len(feats)):
            b = feats[j]
            cb = b.get("centre") or []
            if a.get("class") != b.get("class") or len(ca) < 3 or len(cb) < 3:
                continue
            d = sum((ca[k] - cb[k]) ** 2 for k in range(3)) ** 0.5
            if d < 0.5:
                dupes.append({"a": i, "b": j, "class": int(a.get("class", -1)),
                              "centre_distance_mm": round(d, 3),
                              "faces_a": len(a.get("faces", [])),
                              "faces_b": len(b.get("faces", []))})

    stock_like = [i for i, f in enumerate(feats) if _spans_stock(f.get("bbox"), stock)]
    cross = (feature_solids or {}).get("cross_solid_features", [])
    fsmap = (feature_solids or {}).get("features", {})

    uncertain = [i for i, e in enumerate(explanations)
                 if e and e.get("decision") in ("abstain", "ambiguous")]
    invalid = [i for i, ex in exclusions.items()
               if ex["category"] in ("unmeasurable", "no_approach")]
    unsupported = [i for i, ex in exclusions.items()
                   if ex["category"] in ("unsupported_setup", "unsupported_feature_type",
                                         "tool_incompatible", "too_deep")]
    machinable = [i for i in range(len(feats)) if i not in exclusions]

    # Per-solid breakdown of the same numbers, so an assembly cannot average away
    # a single bad solid.
    by_solid: Dict[str, Dict[str, Any]] = {}
    for idx in range(len(feats)):
        s = (fsmap.get(idx) or {}).get("solid")
        key = "unmapped" if s is None else str(s)
        rec = by_solid.setdefault(key, {"features": 0, "machinable": 0,
                                        "uncertain": 0, "duplicates": 0,
                                        "stock_like": 0, "faces": 0})
        rec["features"] += 1
        rec["faces"] += len(feats[idx].get("faces", []))
        if idx in machinable:
            rec["machinable"] += 1
        if idx in uncertain:
            rec["uncertain"] += 1
        if idx in stock_like:
            rec["stock_like"] += 1
    for d in dupes:
        for fid in (d["a"], d["b"]):
            s = (fsmap.get(fid) or {}).get("solid")
            key = "unmapped" if s is None else str(s)
            if key in by_solid:
                by_solid[key]["duplicates"] += 1

    findings: List[str] = []
    # A plan with no operations must always say why. "Zero features" is not a
    # silent result: the reason is derived from the predictions themselves.
    if not feats:
        if pred is None:
            findings.append("No face probabilities were available, so no feature could "
                            "be recognised.")
        else:
            n_faces = len(pred)
            n_stock = int((pred == stock_class).sum())
            if n_stock == n_faces:
                findings.append(
                    f"All {n_faces} faces were classified as stock, so the file holds "
                    "no machining feature the model recognises. A part with no pockets, "
                    "holes, slots or steps looks exactly like this."
                )
            else:
                findings.append(
                    f"No machining feature could be assembled: {n_faces - n_stock} face(s) "
                    f"were classified as features (not stock) but formed no connected group "
                    "the grouping rules could measure. Nothing is machined rather than "
                    "guessing a feature from an incomplete group."
                )
    if raw_groups and len(feats) > max(10, 3 * len(raw_groups)):
        findings.append(
            f"{len(feats)} features were produced from {len(raw_groups)} connected face "
            "groups, so the split rules expanded the count."
        )
    if dupes:
        findings.append(
            f"{len(dupes)} feature pair(s) share a class and a centre within 0.5 mm: "
            "the same physical cavity may be represented more than once."
        )
    if shared:
        findings.append(
            f"{len(shared)} face(s) belong to more than one feature; these come from "
            "split_shared_floor(), which reuses the shared floor face in every "
            "sub-feature. Sizes and centres of those features can be duplicated."
        )
    if stock_like:
        findings.append(
            f"{len(stock_like)} group(s) span (almost) the whole stock box. Such a "
            "group is a carrier/outer surface, not a cavity; it will be excluded as "
            "unmeasurable rather than machined."
        )
    if cross:
        findings.append(
            f"{len(cross)} group(s) contain faces from more than one solid, which is an "
            "assembly artefact of the merged B-Rep graph, not one physical feature."
        )
    face_total = len(face_infos)
    if face_total:
        findings.append(
            f"Face accounting: {covered} of {face_total} faces are inside a feature, "
            f"{stock_faces} were classified stock, "
            f"{max(0, face_total - covered - stock_faces)} are neither."
        )

    return {
        "raw_candidates": len(raw_groups),
        "split_subfeatures": sum(1 for f in feats if f.get("split_from_shared_floor")),
        "unique_features": len(feats),
        "duplicate_candidates": dupes,
        "duplicate_count": len(dupes),
        "shared_faces": shared,
        "shared_face_count": len(shared),
        "stock_like_groups": stock_like,
        "cross_solid_groups": cross,
        "uncertain_predictions": uncertain,
        "invalid_geometry": invalid,
        "unsupported": unsupported,
        "machinable": machinable,
        "counts": {
            "raw_candidates": len(raw_groups),
            "unique_features": len(feats),
            "duplicate_candidates": len(dupes),
            "shared_faces": len(shared),
            "stock_like_groups": len(stock_like),
            "cross_solid_groups": len(cross),
            "uncertain": len(uncertain),
            "invalid_geometry": len(invalid),
            "unsupported": len(unsupported),
            "machinable": len(machinable),
        },
        "faces": {"total": face_total, "in_features": covered,
                  "stock": stock_faces,
                  "unassigned": max(0, face_total - covered - stock_faces)},
        "per_solid": by_solid,
        "findings": findings,
        "method": ("Measured on the analysed model: connected face groups come from "
                   "m4_feature_grouper.group_faces, duplicates from class + bbox-centre "
                   "distance, shared faces from the union of feature face lists. No "
                   "prediction is merged or deleted to adjust the count."),
    }
