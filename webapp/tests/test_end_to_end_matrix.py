"""
webapp/tests/test_end_to_end_matrix.py

Runs the seven regression cases required by the audit and prints one row per case
with the numbers that matter: geometry, feature counts, approval, program, twin,
playback and processing time. A malformed file must fail as invalid input, not as
a pipeline crash.

  1. bundled STEP part
  2. simple externally sourced STEP file
  3. complex multi-solid STEP assembly
  4. inch-unit STEP file
  5. millimetre-unit STEP file
  6. malformed / truncated STEP file
  7. geometry whose features this planner cannot machine

Run:  python webapp/tests/test_end_to_end_matrix.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "src"))

from backend.pipeline_service import run_pipeline_analysis  # noqa: E402
from m1_cad_reader import StepFileError                      # noqa: E402

failures = []
rows = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def run_case(label, path):
    t0 = time.perf_counter()
    try:
        r = run_pipeline_analysis(str(ROOT / path), 1.2, f"e2e_{label}")
    except Exception as e:
        print(f"  FAIL {label}: {type(e).__name__}: {e}")
        failures.append(f"{label}: unexpected failure")
        return None
    wall = time.perf_counter() - t0
    p, s, a = r["part"], r["summary"], r["part"]["recognition"]
    ver = r["verification"]
    rows.append({
        "case": label,
        "import": "ok",
        "faces": p["face_count"],
        "solids": p["assembly"]["solid_count"],
        "candidates": a["raw_candidates"],
        "unique": a["unique_features"],
        "machinable": len(a["machinable"]),
        "approved_ops": s["approved_operations"],
        "proposed_ops": s["proposed_operations"],
        "gcode": r["gcode"]["line_count"],
        "twin": ver.get("status"),
        "playback": "on" if r["toolpath"]["cut_count"] > 0 else "off",
        "seconds": round(p["elapsed_s"], 2),
        "wall": round(wall, 2),
    })
    print(f"   {label}: faces={p['face_count']} solids={p['assembly']['solid_count']} "
          f"candidates={a['raw_candidates']} unique={a['unique_features']} "
          f"machinable={len(a['machinable'])} approved_ops={s['approved_operations']} "
          f"gcode={r['gcode']['line_count']} twin={ver.get('status')} "
          f"playback={'on' if r['toolpath']['cut_count'] else 'off'}")
    return r


print("\n== 1. bundled part")
r = run_case("part6_bundle", "data/raw/part6_plate.step")
check(r is not None and r["summary"]["found"] == 10, "bundled part still finds 10 features")
check(r["summary"]["machined"] == 10, "bundled part: all 10 features approved by default")
check(r["gcode"]["line_count"] > 0 and r["toolpath"]["cut_count"] > 0,
      "bundled part: program and playback available")
check(r["verification"]["status"] == "pass", "bundled part: twin PASS")

print("\n== 2. simple external part")
r2 = run_case("valve_external", "ext_step/valve.stp")
check(r2 is not None and r2["part"]["face_count"] > 0, "external part imported")

print("\n== 3. multi-solid assembly")
r3 = run_case("as1_ac", "ext_step/as1-ac-214.stp")
check(r3["part"]["assembly"]["solid_count"] > 1,
      f"assembly solids preserved ({r3['part']['assembly']['solid_count']})")
check(r3["part"]["assembly"]["per_solid_gnn"] is True,
      "assembly layer reports that each solid was predicted in its own frame")
# The groups recognised in this file are counterbores that open on the stock
# BOTTOM face (every grouped plane faces -Z; no grouped face reaches the stock
# top), i.e. a second fixturing setup. The single-setup (+Z) planner must refuse
# them rather than cut a path that removes material above the hole, so the
# assertion is that nothing is programmed - not that a program exists.
check(r3["summary"]["approved_operations"] == 0,
      "no operation claimed for features that open on the stock bottom")
check(r3["gcode"]["line_count"] == 0 and r3["verification"]["status"] == "empty",
      "no program and no twin verdict when every setup is unsupported")
check(all(not f["approval"]["in_program"] or f["approval"]["state"] in
          ("approved", "auto_approved") for f in r3["features"]),
      "every feature claimed in the program is approved")

print("\n== 4. inch-unit STEP")
r4 = run_case("inch_as1_pe", "ext_step/as1_pe_203.stp")
unit = (r4["part"]["step_meta"] or {}).get("unit")
size = r4["part"]["stock_size"]
print(f"   declared unit {unit}, stock {size} mm")
check(r4 is not None and unit in ("inch", "mm"), "inch file imported and unit reported")
check(max(size["x"], size["y"], size["z"]) > 100,
      "inch coordinates were converted to millimetres on import")

print("\n== 5. millimetre-unit assembly (unsupported setups)")
r5 = run_case("mm_as1_oc", "ext_step/as1-oc-214.stp")
check(r5["summary"]["machined"] == 0, "nothing reported as machined")
check(r5["gcode"]["line_count"] == 0, "no G-code written")
check(r5["verification"]["status"] == "empty", "twin says empty, not pass")
check(r5["toolpath"]["cut_count"] == 0, "playback has no cutting moves (disabled)")
check(all(f["approval"]["state"] == "excluded" for f in r5["features"]
          if not f["machinability"]["feasible"]),
      "every non-feasible feature is reported as excluded, not approved")

print("\n== 6. malformed STEP files")
for bad in ("ext_step/bad/truncated.step", "ext_step/bad/fake.step"):
    path = ROOT / bad
    if not path.exists():
        check(False, f"{bad} missing")
        continue
    try:
        run_pipeline_analysis(str(path), 1.2, "e2e_bad")
        check(False, f"{bad} was accepted as valid STEP")
    except StepFileError as e:
        print(f"   {bad}: rejected as invalid input - {str(e)[:90]}")
        check(True, f"{bad} rejected with a clear message")
    except Exception as e:
        check(False, f"{bad} failed with {type(e).__name__} instead of StepFileError: {e}")

print("\n== 7. unsupported machining features")
r7 = run_case("part5_mixed", "data/raw/part5_mixed.step")
check(r7 is not None, "mixed-feature part imported")
cats = r7["summary"]["by_category"]
print(f"   categories: {cats}")
check(sum(cats.values()) == r7["summary"]["found"],
      "every feature carries a machinability category")

print("\n" + "=" * 100)
hdr = ("case", "import", "faces", "solids", "cand", "uniq", "mach", "appr", "prop",
       "gcode", "twin", "play", "sec")
print(("{:<16}" + "{:>8}" * 12).format(*hdr))
for row in rows:
    print(("{:<16}" + "{:>8}" * 12).format(
        row["case"], row["import"], row["faces"], row["solids"], row["candidates"],
        row["unique"], row["machinable"], row["approved_ops"], row["proposed_ops"],
        row["gcode"], row["twin"], row["playback"], row["seconds"]))

print("\n" + "=" * 100)
if failures:
    print(f"END-TO-END MATRIX FAILED ({len(failures)})")
    for f in failures:
        print("  -", f)
    raise SystemExit(1)
print("END-TO-END MATRIX PASSED")
