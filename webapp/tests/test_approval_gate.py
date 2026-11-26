"""
webapp/tests/test_approval_gate.py

Proves the Priority 1 safety contract. These are the five required cases:

  1. an abstained feature cannot generate an approved cutting operation;
  2. a low-confidence feature stays out of the program until it is approved;
  3. a zero-depth feature cannot generate a cutting command (and cannot be approved);
  4. an unsupported setup cannot generate a cutting command;
  5. an explicitly approved, geometrically valid operation does generate G-code.

Plus persistence (feature id, decision, timestamp, model checksum), refusal of
approval for invalid geometry, and staleness of a decision taken against another
model or a different face set.

Run:  python webapp/tests/test_approval_gate.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "src"))

from backend import approval_gate as ag                        # noqa: E402
from m5_process_planner import TOOL_LIST, plan_operations_detailed  # noqa: E402
from m6_gcode_writer import write_gcode, UnapprovedOperationError   # noqa: E402
from backend.gcode_verify import verify_gcode                 # noqa: E402

failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


STOCK = {"xmin": 0.0, "ymin": 0.0, "zmin": 0.0, "xmax": 100.0, "ymax": 100.0, "zmax": 20.0}
DRILL = max((t for t in TOOL_LIST if t["type"] == "drill"),
            key=lambda t: t["cut_length_mm"])
D = float(DRILL["diameter_mm"])
LIMIT = float(DRILL["cut_length_mm"])


def feature(cls, name, bbox, faces, approach="+Z", conf=1.0, review=None, **kw):
    f = {"class": cls, "name": name, "bbox": bbox, "faces": faces,
         "approach": approach, "confidence": conf, "review": review or [],
         "centre": [(bbox[0] + bbox[3]) / 2, (bbox[1] + bbox[4]) / 2,
                    (bbox[2] + bbox[5]) / 2]}
    f.update(kw)
    return f


feats = [
    # valid through hole, no review flag -> auto approved
    feature(1, "Through hole", (10, 10, 0, 10 + D, 10 + D, 8), [0, 1],
            diameter=D, depth=8.0),
    # blind hole the model abstained on
    feature(12, "Blind hole", (40, 10, 4, 40 + D, 10 + D, 12), [2, 3],
            conf=0.27, review=["model abstained: top-1 probability 0.27 below the "
                               "0.60 acceptance floor"], diameter=D, depth=8.0),
    # pocket with low confidence
    feature(14, "Rectangular pocket", (60, 60, 15, 80, 80, 20), [4, 5, 6],
            conf=0.41, review=["low AI confidence 0.41"], size=(20.0, 20.0),
            depth=5.0),
    # zero measured depth: the group never bounded the hole along its axis
    feature(12, "Blind hole", (70, 10, 10, 70 + D, 10 + D, 10), [7],
            diameter=D, depth=0.0),
    # hole whose tool approach is +X: needs a second setup
    feature(1, "Through hole", (90, 90, 0, 90 + D, 90 + D, 8), [8], approach="+X",
            diameter=D, depth=8.0),
    # a feature type the writer has no strategy for
    feature(2, "Triangular passage", (20, 70, 0, 30, 80, 6), [9], conf=0.95, depth=6.0),
]

ops, skipped, exclusions = plan_operations_detailed(feats, STOCK)
print(f"\n== planner: {len(ops)} operations, {len(exclusions)} exclusions")
for i, ex in sorted(exclusions.items()):
    print(f"   feature {i}: {ex['category']} - {ex['label']}")

check(0 in {o["feature"] for o in ops}, "valid hole produced an operation")
check(1 in {o["feature"] for o in ops}, "abstained hole is geometrically machinable "
                                         "(so the gate, not geometry, must stop it)")
check(3 not in {o["feature"] for o in ops}, "zero-depth feature produced NO operation")
check(exclusions.get(3, {}).get("category") == "unmeasurable",
      "zero-depth feature is excluded as unmeasurable")
check(4 not in {o["feature"] for o in ops},
      "unsupported-setup feature produced NO operation")
check(exclusions.get(4, {}).get("category") == "unsupported_setup",
      "unsupported setup is categorised as such")
check(exclusions.get(5, {}).get("category") == "unsupported_feature_type",
      "unsupported feature type is categorised as such")

print("\n== gate with no expert decisions")
gate = ag.evaluate(feats, exclusions, [{"decision": "confident"}] * len(feats),
                   model="test-model@1", decisions={}, part="part-test")
for i, rec in gate["features"].items():
    print(f"   feature {i}: {rec['state']}")
check(gate["features"][0]["state"] == ag.AUTO_APPROVED, "unflagged valid feature auto-approved")
check(gate["features"][1]["state"] == ag.PENDING, "abstained feature is pending_review")
check(gate["features"][2]["state"] == ag.PENDING, "low-confidence feature is pending_review")
check(gate["features"][3]["state"] == ag.EXCLUDED, "zero-depth feature is excluded")
check(gate["features"][4]["state"] == ag.EXCLUDED, "unsupported setup is excluded")
check(gate["cuttable"] == {0}, f"only the unflagged valid feature is cuttable ({gate['cuttable']})")

# ---- write an executable program from the cuttable set -------------------
tmp = Path(tempfile.mkdtemp(prefix="appr_"))
for o in ops:
    o["approval"] = gate["features"][o["feature"]]["state"]

approved_ops = [o for o in ops if o["approval"] in ag.CUTTABLE]
nc = tmp / "approved.nc"
write_gcode(approved_ops, STOCK, str(nc), "approved test", require_approval=True)
text = nc.read_text()
check("G1" in text, "approved program contains cutting moves")
check("PROPOSED ONLY" not in text, "approved program is not marked proposed")
check("approval=pending_review" not in text,
      "no pending operation marker appears in the approved program")

# ---- the writer refuses unapproved operations ---------------------------
print("\n== writer refusal")
for label, subset in (
        ("abstained feature", [o for o in ops if o["feature"] == 1]),
        ("low-confidence feature", [o for o in ops if o["feature"] == 2]),
):
    refused = False
    try:
        write_gcode(subset, STOCK, str(tmp / "refused.nc"), label, require_approval=True)
    except UnapprovedOperationError as e:
        refused = True
        print(f"   refused: {e}")
    check(refused, f"{label} cannot be written into an approved program")
    check(not (tmp / "refused.nc").exists(), f"{label}: no partial file was written")

zero_op = {"feature": 3, "kind": "drill", "tool": "T1", "tool_type": "drill",
           "diameter": D, "x": 70.0, "y": 10.0, "depth": 0.0,
           "label": "zero depth", "review": "", "approval": "approved",
           "bbox2d": (60, 10, 80, 30)}
refused = False
try:
    write_gcode([zero_op], STOCK, str(tmp / "zero.nc"), "zero", require_approval=True)
except UnapprovedOperationError as e:
    refused = True
    print(f"   refused: {e}")
check(refused, "a zero-depth operation cannot be written even when marked approved")

# ---- expert approval of the abstained feature ---------------------------
print("\n== expert approval")
ag.APPROVAL_DIR = tmp / "approvals"
ag.APPROVAL_FILE = ag.APPROVAL_DIR / "approvals.jsonl"
rec = ag.record_decision(part="part-test", feature_id=1, decision="approve",
                         feature=feats[1], model="test-model@1", reviewer="machinist-a",
                         note="verified against drawing")
check(rec["feature_id"] == 1 and rec["model_version"] == "test-model@1"
      and rec["reviewer"] == "machinist-a" and bool(rec["recorded_at"]),
      "decision stores feature id, reviewer, timestamp and model version")
rows = [json.loads(line) for line in ag.APPROVAL_FILE.read_text().splitlines() if line]
check(len(rows) == 1, f"one record appended to the log ({len(rows)})")

decisions = ag.latest_decisions("part-test")
gate2 = ag.evaluate(feats, exclusions, [], model="test-model@1", decisions=decisions,
                    part="part-test")
check(gate2["features"][1]["state"] == ag.APPROVED,
      "approved feature moves to state 'approved'")
check(1 in gate2["cuttable"], "approved feature is now cuttable")

for o in ops:
    o["approval"] = gate2["features"][o["feature"]]["state"]
nc2 = tmp / "after_approval.nc"
write_gcode([o for o in ops if o["approval"] in ag.CUTTABLE], STOCK, str(nc2),
            "after approval", require_approval=True)
t2 = nc2.read_text()
check("approval=approved" in t2, "the approved feature carries an approval marker")
check(t2.count("G1") > text.count("G1"),
      "the approved program gained cutting moves for that feature")

twin = verify_gcode(t2, STOCK,
                    {t["tool_id"]: {"diameter": float(t["diameter_mm"]),
                                    "type": t["type"]} for t in TOOL_LIST})
check(twin["approval"]["established"], "digital twin establishes approval from the markers")
check(not twin["approval"]["unapproved_cutting_operations"],
      "no unapproved cutting operation is reported")

# ---- refusal: geometry decides, not the expert --------------------------
print("\n== approval refusals")
check(ag.can_approve(3, exclusions) is not None,
      "zero-depth feature cannot be approved")
check(ag.can_approve(4, exclusions) is not None,
      "unsupported-setup feature cannot be approved")
check(ag.can_approve(0, exclusions) is None, "a valid feature can be approved")

# ---- staleness ----------------------------------------------------------
print("\n== stale decisions")
old = ag.record_decision(part="part-test", feature_id=2, decision="approve",
                         feature=feats[2], model="other-model@9")
gate3 = ag.evaluate(feats, exclusions, [], model="test-model@1",
                    decisions=ag.latest_decisions("part-test"), part="part-test")
check(gate3["features"][2]["state"] == ag.PENDING,
      "a decision taken against another model does not apply")
check(any(s["feature"] == 2 for s in gate3["stale_decisions"]),
      "the stale decision is reported, not silently ignored")

changed = dict(feats[2], faces=[99])
ag.record_decision(part="part-test", feature_id=2, decision="approve",
                   feature=changed, model="test-model@1")
gate4 = ag.evaluate(feats, exclusions, [], model="test-model@1",
                    decisions=ag.latest_decisions("part-test"), part="part-test")
check(gate4["features"][2]["state"] == ag.PENDING,
      "an approval for a different face set does not apply")

shutil.rmtree(tmp, ignore_errors=True)

print("\n" + "=" * 64)
if failures:
    print(f"APPROVAL GATE TEST FAILED ({len(failures)})")
    for f in failures:
        print("  -", f)
    raise SystemExit(1)
print("APPROVAL GATE TEST PASSED")
