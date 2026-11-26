"""
webapp/tests/test_digital_twin_analytical.py

Cross-checks the 2.5D digital twin against closed-form geometry instead of only
against the pipeline's own generated program.

Cases
  1. one plunge with a known cutter: removed volume must equal pi*r^2*depth
  2. one linear sweep: removed volume must equal the swept (stadium) area * depth
  3. a rectangular pocket written by the real G-code writer: removed volume must
     match L*W*depth, so writer and twin agree on the same geometry
  4. toolpath outside the stock envelope          -> violation
  5. over-depth cut                               -> violation
  6. sideways rapid below the retract plane       -> collision risk
  7. rapid plunge into uncut material             -> collision risk
  8. cutting block marked as not approved         -> FAIL
  9. empty program                                -> no cuts, no crash
 10. two tool changes                            -> both tracked

Run:  python webapp/tests/test_digital_twin_analytical.py
"""
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "src"))

from backend.gcode_verify import verify_gcode                     # noqa: E402
from m5_process_planner import TOOL_LIST                          # noqa: E402
from m6_gcode_writer import write_gcode                           # noqa: E402

failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


TOOLS = {t["tool_id"]: {"diameter": float(t["diameter_mm"]), "type": t["type"]}
         for t in TOOL_LIST}
STOCK = {"xmin": 0.0, "ymin": 0.0, "zmin": 0.0, "xmax": 100.0, "ymax": 100.0, "zmax": 20.0}

HEAD = ("G21 G90 G17 G54 G40 G49 G80 G94\n"
        "G0 Z20.000\n"
        "T1 M6\n"
        "S3000 M3\n")
TAIL = "M5\nG0 Z20.000\nM30\n"


def program(body: str, marker: str = "(OP feature=0 approval=approved kind=drill tool=T1)") -> str:
    return HEAD + marker + "\n" + body + TAIL


def volume_of(text, tools=TOOLS, stock=STOCK):
    rep = verify_gcode(text, stock, tools)
    return rep["simulation"]["removed_volume_mm3"], rep


# The library's T1 is a centre drill, so the analytic cases declare the cutter
# they are actually reasoning about instead of borrowing a library diameter.
CUT6 = {"T1": {"diameter": 6.0, "type": "end_mill"}}

print("\n== 1. single plunge, 6 mm cutter, 5 mm deep")
D = 6.0
depth = 5.0
body = "G0 X10.000 Y10.000\nG0 Z2.000\nG1 Z-5.000 F100\nG0 Z2.000\n"
vol, rep = volume_of(program(body), tools=CUT6)
analytic = math.pi * (D / 2) ** 2 * depth
err = abs(vol - analytic) / analytic
print(f"   simulated {vol:.1f} mm3 vs analytic {analytic:.1f} mm3 (cell {rep['simulation']['cell_mm']} mm)")
check(err < 0.03, f"plunge volume within 3% of pi*r^2*d ({err * 100:.1f}%)")

print("\n== 2. linear sweep, 6 mm cutter, 20 mm long, 5 mm deep")
body = "G0 X10.000 Y10.000\nG0 Z2.000\nG1 Z-5.000 F100\nG1 X30.000 F300\nG0 Z2.000\n"
vol, rep = volume_of(program(body), tools=CUT6)
analytic = (20.0 * D + math.pi * (D / 2) ** 2) * depth
err = abs(vol - analytic) / analytic
print(f"   simulated {vol:.1f} mm3 vs analytic {analytic:.1f} mm3")
check(err < 0.05, f"sweep volume within 5% of the stadium area ({err * 100:.1f}%)")

print("\n== 3. rectangular pocket written by the real writer: 20 x 20 x 5")
EM = max((t for t in TOOL_LIST if t["type"] == "end_mill" and t["diameter_mm"] <= 10),
         key=lambda t: t["diameter_mm"])
op = {"feature": 0, "kind": "pocket", "tool": EM["tool_id"], "tool_type": "end_mill",
      "diameter": float(EM["diameter_mm"]), "x": 40.0, "y": 40.0, "depth": 5.0,
      "label": "pocket test", "review": "", "approval": "approved",
      "bbox2d": (30.0, 30.0, 50.0, 50.0)}
tmp = Path(tempfile.mkdtemp(prefix="twin_"))
nc = tmp / "pocket.nc"
write_gcode([op], STOCK, str(nc), "pocket", require_approval=True)
text = nc.read_text()
vol, rep = volume_of(text)
analytic = 20.0 * 20.0 * 5.0
err = abs(vol - analytic) / analytic
print(f"   simulated {vol:.1f} mm3 vs analytic L*W*d {analytic:.1f} mm3, "
      f"{rep['cutting_moves']} cutting moves")
check(err < 0.10, f"pocket volume within 10% of L*W*d ({err * 100:.1f}%)")

# Operation identity: a program written by the writer must number its operation
# blocks, because one feature can own several operations (spot drill + drill).
ap = rep["approval"]
check(ap["operation_ids"] == list(range(1, ap["operation_markers"] + 1)),
      f"writer numbers its operation blocks 1..N ({ap['operation_ids']})")
check(not ap["duplicate_operation_ids"], "no duplicate operation id")
check(ap["markers_without_operation_id"] == 0,
      "every marker from the writer carries an operation id")
check(ap["operation_features"] == [0],
      "one feature owning one operation is still reported as one feature")

print("\n== 4. move outside the stock")
rep = verify_gcode(program("G0 X150.000 Y10.000\nG0 Z2.000\n"), STOCK, TOOLS)
types = {v["type"] for v in rep["violations"]}
check("outside_stock_xy" in types, f"out-of-stock move flagged ({sorted(types)})")
check(rep["status"] == "fail", "verdict is FAIL")

print("\n== 5. cut deeper than the stock")
rep = verify_gcode(program("G0 X10.000 Y10.000\nG0 Z2.000\nG1 Z-30.000 F100\n"), STOCK, TOOLS)
types = {v["type"] for v in rep["violations"]}
check("below_stock_bottom" in types, f"over-depth cut flagged ({sorted(types)})")

print("\n== 6/7. rapid below the retract plane and rapid into material")
rep = verify_gcode(program("G0 X10.000 Y10.000 Z-3.000\n"), STOCK, TOOLS)
kinds = {c["type"] for c in rep["potential_collisions"]}
check("sideways_rapid_low" in kinds, f"low sideways rapid flagged ({sorted(kinds)})")
rep = verify_gcode(program("G0 X50.000 Y50.000\nG0 Z-4.000\n"), STOCK, TOOLS)
kinds = {c["type"] for c in rep["potential_collisions"]}
check("rapid_into_material" in kinds, f"rapid into uncut material flagged ({sorted(kinds)})")

print("\n== 8. cutting block that is not approved")
unapproved = program(
    "G0 X10.000 Y10.000\nG0 Z2.000\nG1 Z-5.000 F100\nG0 Z2.000\n",
    marker="(OP feature=7 approval=pending_review kind=drill tool=T1)")
rep = verify_gcode(unapproved, STOCK, TOOLS)
gate = rep["approval"]
print(f"   markers={gate['operation_markers']} unapproved={len(gate['unapproved_cutting_operations'])}"
      f" status={rep['status']}")
check(len(gate["unapproved_cutting_operations"]) > 0,
      "twin reports the unapproved cutting operation")
check(rep["status"] == "fail", "an unapproved cutting move makes the verdict FAIL")
check(not program("G1 Z-1.000 F100\n").startswith("("), "control program unchanged")

print("\n== 9. empty program")
rep = verify_gcode("G21 G90\nG0 Z20.000\nM30\n", STOCK, TOOLS)
check(rep["cutting_moves"] == 0, "empty program has no cutting moves")
check(rep["simulation"]["removed_volume_mm3"] == 0.0, "nothing reported as removed")
check(rep["status"] in ("review", "pass"), f"empty program verdict {rep['status']} (no crash)")

print("\n== 10. two tool changes")
two = ("G21 G90 G17 G54 G40 G49 G80 G94\nG0 Z20.000\n"
       "T1 M6\nS3000 M3\n(OP feature=0 approval=approved kind=drill tool=T1)\n"
       "G0 X10.000 Y10.000\nG0 Z2.000\nG1 Z-3.000 F100\nG0 Z2.000\n"
       "T2 M6\nS3000 M3\n(OP feature=1 approval=approved kind=drill tool=T2)\n"
       "G0 X30.000 Y10.000\nG0 Z2.000\nG1 Z-3.000 F100\nG0 Z2.000\n" + TAIL)
rep = verify_gcode(two, STOCK, {"T1": {"diameter": 5.0, "type": "drill"},
                                 "T2": {"diameter": 8.0, "type": "drill"}})
check(rep["tool_changes"] == 2, f"both tool changes tracked ({rep['tool_changes']})")
check(rep["tools_used"] == ["T1", "T2"], f"tools used {rep['tools_used']}")
check(rep["approval"]["operation_markers"] == 2, "two approval markers found")
# This program is hand-written, so its markers carry no op id: the twin must still
# parse it (old files keep working) and say so instead of inventing an id.
check(rep["approval"]["markers_without_operation_id"] == 2,
      "legacy markers without an operation id are parsed and reported as such")
check(not rep["approval"]["unapproved_cutting_operations"],
      "no unapproved operation in this program")

print("\n" + "=" * 64)
if failures:
    print(f"DIGITAL TWIN ANALYTICAL TEST FAILED ({len(failures)})")
    for f in failures:
        print("  -", f)
    raise SystemExit(1)
print("DIGITAL TWIN ANALYTICAL TEST PASSED")
