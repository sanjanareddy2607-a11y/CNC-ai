"""
webapp/backend/approval_gate.py
Explicit machining-approval state for every proposed operation (safety defect fix).

The defect this module removes
-----------------------------
Before this gate existed, `m5_process_planner` decided only whether a feature was
*geometrically* machinable, and `m6_gcode_writer` wrote a
`(REVIEW BEFORE CUTTING: low AI confidence 0.27 ...)` comment and then cut the
feature anyway. A program could therefore contain real G1 cutting moves for a
feature the model had abstained on. A comment is not a control.

State model (kept strictly separate, as the audit requires)
-----------------------------------------------------------
  detected feature  -> produced by the GNN + grouping stage
  machinable        -> geometry + tool library allow an operation (m5 planner)
  proposed operation-> a machinable feature with a concrete toolpath proposal
  approved operation-> may be written into the executable program

Four states per feature, decided here and nowhere else:

  excluded        an operation cannot be produced at all (planner exclusion).
                  Approving it is refused: geometry is the gate, not the expert.
  pending_review  an operation exists, but the feature carries review flags
                  (low confidence / abstain / unusual face signature). Proposed
                  only. Never written into the approved program by default.
  auto_approved   an operation exists and the feature carries no review flag.
  approved        a human explicitly approved a pending feature.
  rejected        a human explicitly rejected a feature (even an unflagged one).

Every decision is persisted with the part fingerprint, feature id, feature class,
face list, model checksum, reviewer, timestamp and note, in an append-only log,
so an approval can be attributed and replayed. The newest record for a feature
wins; a record made against a different model checksum, or against a different
face set for the same feature id, is reported as stale and does not apply.

Approval is never inferred from AI confidence: confidence can only *withhold*
approval (by adding a review flag), never grant it.
"""
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

ROOT = Path(__file__).resolve().parent.parent.parent
APPROVAL_DIR = ROOT / "results" / "approvals"
APPROVAL_FILE = APPROVAL_DIR / "approvals.jsonl"

AUTO_APPROVED = "auto_approved"
PENDING = "pending_review"
APPROVED = "approved"
REJECTED = "rejected"
EXCLUDED = "excluded"

# Only these states may appear in an executable program.
CUTTABLE = (AUTO_APPROVED, APPROVED)

DISCLAIMER = (
    "Approval is a human sign-off on a proposed operation. It certifies neither "
    "the model's prediction nor the physical safety of the program: the digital "
    "twin and a qualified machinist must still review the toolpath."
)


@lru_cache(maxsize=4)
def _hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def model_version() -> str:
    """Checksum of the live checkpoint, recorded with every decision."""
    ckpt = ROOT / "results" / "best_gnn.pt"
    if not ckpt.exists():
        return "missing"
    return f"best_gnn.pt@sha256:{_hash_file(str(ckpt))}"


def part_key(path) -> str:
    """Stable identity for a part: content hash, so re-uploading the same file
    keeps its approvals while a different file never inherits them."""
    p = Path(path)
    try:
        return "step@sha256:" + _hash_file(str(p))
    except OSError:
        return "path@" + str(p)


def load_records(part: Optional[str] = None) -> List[Dict[str, Any]]:
    if not APPROVAL_FILE.exists():
        return []
    out: List[Dict[str, Any]] = []
    with open(APPROVAL_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if part is None or rec.get("part_key") == part:
                out.append(rec)
    return out


def latest_decisions(part: str) -> Dict[int, Dict[str, Any]]:
    """Newest record per feature id for one part (append order = time order)."""
    out: Dict[int, Dict[str, Any]] = {}
    for rec in load_records(part):
        try:
            fid = int(rec.get("feature_id"))
        except (TypeError, ValueError):
            continue
        out[fid] = rec
    return out


def record_decision(part: str, feature_id: int, decision: str, feature: Dict[str, Any],
                    model: str, reviewer: str = "expert", note: Optional[str] = None,
                    context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Appends one approval/rejection. Returns the stored record."""
    if decision not in ("approve", "reject"):
        raise ValueError("decision must be 'approve' or 'reject'")
    APPROVAL_DIR.mkdir(parents=True, exist_ok=True)
    rec = {
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "part_key": part,
        "feature_id": int(feature_id),
        "decision": decision,
        "reviewer": reviewer or "expert",
        "note": note or "",
        "model_version": model,
        "predicted_class": int(feature.get("class", -1)),
        "predicted_name": feature.get("name"),
        "faces": list(feature.get("faces", [])),
        "confidence": round(float(feature.get("confidence", 0.0)), 4),
        "review_flags": list(feature.get("review", [])),
        "context": context or {},
    }
    with open(APPROVAL_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def evaluate(feats: List[Dict[str, Any]],
             exclusions: Dict[int, Dict[str, Any]],
             explanations: List[Optional[Dict[str, Any]]],
             model: str,
             decisions: Dict[int, Dict[str, Any]],
             part: Optional[str] = None) -> Dict[str, Any]:
    """Decides the approval state of every detected feature.

    Returns
      features : {feature index: approval record}
      cuttable : set of feature indices allowed into the executable program
      counts   : per-state totals
      stale    : decisions that were not applied, with the reason
    """
    per: Dict[int, Dict[str, Any]] = {}
    cuttable: Set[int] = set()
    stale: List[Dict[str, Any]] = []

    for idx, f in enumerate(feats):
        faces = list(f.get("faces", []))
        ex = exclusions.get(idx)
        rec = decisions.get(idx)
        base = {
            "feature": idx,
            "confidence": round(float(f.get("confidence", 0.0)), 2),
            "review_flags": list(f.get("review", [])),
            "model_version": model,
            "approval_is_not_accuracy": True,
        }

        dec_applied = None
        if rec is not None:
            reason = None
            if rec.get("model_version") != model:
                reason = (f"recorded against {rec.get('model_version')}, current model is "
                          f"{model}")
            elif list(rec.get("faces") or []) != faces:
                reason = ("the feature id now covers a different face set, so the earlier "
                          "decision does not refer to this geometry")
            if reason:
                stale.append({"feature": idx, "recorded_at": rec.get("recorded_at"),
                              "decision": rec.get("decision"), "reason": reason})
            else:
                dec_applied = rec

        if ex is not None:
            # Geometry decides first. An expert cannot approve a feature that has no
            # valid operation; that keeps zero-depth / unsupported features out of
            # every program regardless of human intent.
            state = EXCLUDED
            reason = f"{ex['label']}: {ex['detail']}"
            if dec_applied and dec_applied.get("decision") == "approve":
                reason += (" | This feature cannot be approved: no geometrically valid "
                           "operation exists for it.")
        elif dec_applied and dec_applied.get("decision") == "reject":
            state = REJECTED
            reason = f"Rejected by {dec_applied.get('reviewer')} at {dec_applied.get('recorded_at')}"
            if dec_applied.get("note"):
                reason += f": {dec_applied['note']}"
        elif dec_applied and dec_applied.get("decision") == "approve":
            state = APPROVED
            reason = (f"Approved by {dec_applied.get('reviewer')} at "
                      f"{dec_applied.get('recorded_at')}")
            if dec_applied.get("note"):
                reason += f": {dec_applied['note']}"
        elif base["review_flags"]:
            state = PENDING
            reason = ("Requires expert approval before cutting: " +
                      "; ".join(base["review_flags"]))
        else:
            state = AUTO_APPROVED
            reason = ("No review flag was raised (model confident and face signature "
                      "known for this class), so the geometrically valid operation is "
                      "included by default")

        if state in CUTTABLE:
            cuttable.add(idx)
        per[idx] = {
            **base,
            "state": state,
            "reason": reason,
            "reviewer": dec_applied.get("reviewer") if dec_applied else None,
            "decided_at": dec_applied.get("recorded_at") if dec_applied else None,
            "note": dec_applied.get("note") if dec_applied else None,
            "decision_recorded": bool(dec_applied),
            "model_version_of_decision": dec_applied.get("model_version") if dec_applied else None,
            "explanation_decision": (explanations[idx] or {}).get("decision")
            if idx < len(explanations) else None,
        }

    counts: Dict[str, int] = {AUTO_APPROVED: 0, PENDING: 0, APPROVED: 0,
                              REJECTED: 0, EXCLUDED: 0}
    for rec in per.values():
        counts[rec["state"]] = counts.get(rec["state"], 0) + 1

    return {
        "features": per,
        "cuttable": cuttable,
        "counts": counts,
        "stale_decisions": stale,
        "part_key": part,
        "model_version": model,
        "disclaimer": DISCLAIMER,
    }


def can_approve(feature_idx: int, exclusions: Dict[int, Dict[str, Any]]) -> Optional[str]:
    """None when approval is allowed, otherwise the refusal reason."""
    ex = exclusions.get(feature_idx)
    if ex is not None:
        return (f"Feature {feature_idx} cannot be approved: {ex['label']} - {ex['detail']}. "
                "No executable operation exists for it.")
    return None
