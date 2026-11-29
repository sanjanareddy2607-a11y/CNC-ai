"""
webapp/backend/uncertainty.py
What the system actually knows about each detected feature.

The application previously reported one number ("confidence") and a set of free-text
review reasons. That conflated five different situations. This module keeps them
apart, using only evidence that exists:

  probability evidence   the model's own softmax over its 25 classes. It is
                         UNCALIBRATED: no labelled validation split ships with this
                         workspace (data/processed is empty), so this module never
                         calls it accuracy. `probability_kind` says so in the payload.
  margin / entropy       how close the second class is, and how spread the
                         distribution is - both read from the same softmax.
  signature evidence     whether the feature's face signature (surface types, areas,
                         radii, convexity, approach) appears in the signature table
                         mined from the TRAINING graphs (results/signatures.json,
                         built by src/m4b_mine_signatures.py). A signature absent from
                         that table means the geometry does not resemble anything the
                         model was trained on for that class. This is the
                         out-of-distribution test, and it is discrete - no threshold
                         is invented for it.
  geometric completeness whether the cavity could be measured at all (a diameter for
                         a hole, a non-zero depth along the approach axis).
  class coverage         whether the recognised class has a machining strategy at all.

States (in precedence order, strongest evidence first):
  unrecognised_geometry  no measurable cavity -> nothing can be planned
  unsupported_class      recognised, but this prototype has no strategy for it
  unseen_geometry        face signature absent from the training signature table
  low_confidence         top-1 below the documented ambiguity floor
  ambiguous              top-1/margin/entropy outside the acceptance policy
  recognised             passes every check above

`abstained` is True for every state except "recognised". Abstention does not delete
the feature: it stays in the payload with the evidence, and the approval gate keeps
it out of the executable program until an expert approves it.
"""
from typing import Any, Dict, List, Optional

from .explain import ACCEPT_MARGIN, ACCEPT_ENTROPY, ACCEPT_TOP1, AMBIGUOUS_TOP1

PROBABILITY_KIND = "uncalibrated softmax probability (no calibration split in this workspace)"

GEOMETRY_REQUIREMENTS = {
    1: ("diameter", "depth"), 12: ("diameter", "depth"),
    14: ("size", "depth"),
    3: ("size", "depth"), 6: ("size", "depth"), 17: ("size", "depth"),
    8: ("size", "depth"), 9: ("size", "depth"), 22: ("size", "depth"),
}


def signature_evidence(feature: Dict[str, Any], infos: List[Dict[str, Any]],
                       allowed: Optional[Dict[int, set]]) -> Dict[str, Any]:
    """Is this feature's mined face signature present in the training table?"""
    from m4_feature_grouper import find_approach
    from m4b_mine_signatures import signature

    faces = feature.get("faces") or []
    cls = int(feature.get("class", -1))
    if allowed is None:
        return {"checked": False, "seen": None,
                "note": "signature table results/signatures.json is not available"}
    if not faces:
        return {"checked": False, "seen": None, "note": "feature has no faces"}
    gi = [infos[i] for i in faces]
    sig = signature(gi, find_approach(gi))
    class_known = cls in allowed
    # The composition is reported so a reviewer can see WHY a pattern is unusual
    # (e.g. "4 faces: 1 plane, 2 cylinders" for a hole whose wall a neighbouring
    # hole has split into two arcs) instead of only "absent from the table".
    composition = {"faces": int(sig[0]), "planes": int(sig[1]),
                   "cylinders": int(sig[2]), "other": int(sig[3]),
                   "approach": str(sig[4])}
    return {
        "checked": True,
        "seen": bool(class_known and sig in allowed[cls]),
        "class_in_training_table": bool(class_known),
        "composition": composition,
        "table_size": (len(allowed[cls]) if class_known else 0),
        "note": ("Signature of this face group compared with the signatures mined "
                 "from the training graphs for this class (results/signatures.json)."),
    }


def assess(feature: Dict[str, Any], explanation: Dict[str, Any],
           allowed: Optional[Dict[int, set]], infos: List[Dict[str, Any]],
           machinable_classes: set) -> Dict[str, Any]:
    """One feature -> recognition state + the evidence behind it."""
    cls = int(feature.get("class", -1))
    ex = explanation or {}
    model = ex.get("model") or {}
    top1 = model.get("top1_probability")
    decision = ex.get("decision")

    sig = signature_evidence(feature, infos, allowed)
    needs = GEOMETRY_REQUIREMENTS.get(cls, ("depth",))
    missing = [k for k in needs if k not in feature]
    depth = feature.get("depth")
    if depth is not None and float(depth) <= 1e-6:
        missing.append("depth>0")

    evidence: List[str] = []
    if top1 is not None:
        evidence.append(
            f"uncalibrated top-1 softmax {float(top1):.3f}, margin "
            f"{float(model.get('probability_margin', 0.0)):.3f}, normalised entropy "
            f"{float(model.get('normalised_entropy', 0.0)):.3f}")
    evidence.append(f"assigned-class softmax probability "
                    f"{float(feature.get('assigned_class_probability', 0.0)):.3f} "
                    f"(class {cls} {feature.get('name', '')})")
    if sig.get("checked"):
        comp = sig.get("composition") or {}
        evidence.append(
            "face signature "
            + ("is present in the mined training signatures for this class"
               if sig["seen"] else
               "is NOT present in the mined training signatures for this class")
            + (f" ({comp.get('faces')} faces: {comp.get('planes')} plane(s), "
               f"{comp.get('cylinders')} cylinder(s), {comp.get('other')} other, "
               f"approach {comp.get('approach')}; {sig.get('table_size')} distinct "
               f"signatures mined for this class)" if comp else ""))
    else:
        evidence.append(str(sig.get("note")))

    state = "recognised"
    if missing:
        state = "unrecognised_geometry"
        evidence.append("cannot be measured: missing " + ", ".join(missing))
    elif cls not in machinable_classes:
        state = "unsupported_class"
        evidence.append(
            f"class {cls} ({feature.get('name', '')}) has no machining strategy in this "
            "prototype, so no operation is proposed for it")
    elif sig.get("checked") and not sig["seen"]:
        state = "unseen_geometry"
    elif decision == "abstain" or (top1 is not None and float(top1) < AMBIGUOUS_TOP1):
        state = "low_confidence"
    elif decision == "ambiguous":
        state = "ambiguous"

    return {
        "state": state,
        "abstained": state != "recognised",
        "probability_kind": PROBABILITY_KIND,
        "top1_probability": None if top1 is None else round(float(top1), 4),
        "probability_margin": (None if model.get("probability_margin") is None
                              else round(float(model["probability_margin"]), 4)),
        "normalised_entropy": (None if model.get("normalised_entropy") is None
                              else round(float(model["normalised_entropy"]), 4)),
        "assigned_class_probability": round(
            float(feature.get("assigned_class_probability", 0.0)), 4),
        "signature": sig,
        "geometry_measurable": not missing,
        "missing_measurements": missing,
        "thresholds": {"accept_top1": ACCEPT_TOP1, "accept_margin": ACCEPT_MARGIN,
                       "accept_entropy": ACCEPT_ENTROPY,
                       "ambiguous_top1": AMBIGUOUS_TOP1},
        "evidence": evidence,
        "note": ("Confidence is the model's own uncalibrated softmax; it is not a "
                 "measured accuracy. Abstention is driven by geometry evidence and the "
                 "documented probability policy, and only an expert approval decides "
                 "what reaches the program."),
    }


def summarise(assessments: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for a in assessments:
        counts[a["state"]] = counts.get(a["state"], 0) + 1
    return {
        "by_state": counts,
        "abstained": sum(1 for a in assessments if a["abstained"]),
        "total": len(assessments),
        "probability_kind": PROBABILITY_KIND,
        "calibration_available": False,
        "calibration_note": (
            "No labelled validation split is present in this workspace "
            "(data/processed contains no val_*.pt/test_*.pt), so no ECE, Brier score "
            "or accuracy figure is reported and the softmax is not rescaled. "
            "src/calibration_report.py produces those numbers once a split exists."),
        "states": {
            "recognised": "passes every probability and geometry check",
            "ambiguous": "top-1 inside the plausible band but outside the acceptance policy",
            "low_confidence": "top-1 below the ambiguity floor: the model is not sure",
            "unseen_geometry": "face signature absent from the training signature table",
            "unsupported_class": "recognised, but this prototype has no strategy for it",
            "unrecognised_geometry": "the cavity could not be measured from its faces",
        },
    }
