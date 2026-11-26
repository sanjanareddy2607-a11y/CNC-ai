"""
webapp/tests/test_strategy_validation.py

Validates the four strategies and the Pareto front against independent
recomputation, instead of trusting the reported numbers.

Checks
  * every strategy receives the SAME approved operation set
  * travel is recomputed from the operation coordinates and must match the report
  * tool changes are recomputed from the tool sequence and must match the report
  * the tool-change count in the report equals the number of T..M6 changes in the
    actual .nc file
  * changing the tool-to-tool time changes cycle time by exactly
    changes * delta / 60 and does NOT change travel or tool changes
  * optimiser baseline travel and tool changes agree with the strategies
  * the Pareto front is built from feasible solutions using the same estimator

Run:  python webapp/tests/test_strategy_validation.py
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "src"))

from backend.pipeline_service import run_pipeline_analysis  # noqa: E402

failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


def independent_metrics(seq, home=(0.0, 0.0)):
    travel, pos, changes, last = 0.0, home, 0, None
    for op in seq:
        travel += math.hypot(op["x"] - pos[0], op["y"] - pos[1])
        pos = (op["x"], op["y"])
        if op["tool"] != last:
            changes += 1
            last = op["tool"]
    return travel, changes


PART = "data/raw/part6_plate.step"
a = run_pipeline_analysis(PART, 1.2, "strat_val_12")
b = run_pipeline_analysis(PART, 15.0, "strat_val_15")

print("\n== same approved operation set for A-D")
sets = {}
for k in "ABCD":
    s = a["strategies"][k]
    sets[k] = sorted((o["feature"], o["kind"], o["tool"], round(o["x"], 2),
                      round(o["y"], 2)) for o in s["sequence"])
    print(f"   {k}: {len(s['sequence'])} operations, {s['tool_changes']} changes, "
          f"{s['travel_mm']} mm, {s['est_minutes']} min")
check(all(sets[k] == sets["A"] for k in "ABCD"),
      "all four strategies sequence exactly the same operations")
check(a["summary"]["approved_operations"] == len(sets["A"]),
      "approved operation count equals the sequence length")

print("\n== travel recomputed from coordinates")
for k in "ABCD":
    s = a["strategies"][k]
    travel, changes = independent_metrics(s["sequence"])
    print(f"   {k}: reported {s['travel_mm']} mm / recomputed {travel:.2f} mm")
    check(abs(travel - s["travel_mm"]) < 0.15,
          f"strategy {k} travel matches an independent sum over the operation coordinates")

print("\n== tool changes vs the tool sequence and the .nc file")
for k in "ABCD":
    s = a["strategies"][k]
    _, changes = independent_metrics(s["sequence"])
    nc = ROOT / "webapp" / "runtime" / f"strat_val_12_{k}.nc"
    text = nc.read_text(encoding="utf-8") if nc.exists() else ""
    m6 = text.count("M6")
    print(f"   {k}: reported {s['tool_changes']}, sequence {changes}, M6 in file {m6}")
    check(changes == s["tool_changes"], f"strategy {k} tool-change count matches its sequence")
    check(m6 == s["tool_changes"], f"strategy {k} tool-change count matches the program text")

print("\n== tool-change time changes time only")
for k in "ABCD":
    s1, s2 = a["strategies"][k], b["strategies"][k]
    d_time = s2["est_minutes"] - s1["est_minutes"]
    analytic = s1["tool_changes"] * (15.0 - 1.2) / 60.0
    print(f"   {k}: delta {d_time:+.3f} min vs analytic {analytic:+.3f} min")
    check(abs(d_time - analytic) < 0.02,
          f"strategy {k} cycle time responds exactly to the tool-change time")
    check(abs(s2["travel_mm"] - s1["travel_mm"]) < 1e-9,
          f"strategy {k} travel is unchanged by the tool-change time")
    check(s2["tool_changes"] == s1["tool_changes"],
          f"strategy {k} tool changes are unchanged by the tool-change time")

print("\n== preset table consistency")
for k in "ABCD":
    s = a["strategies"][k]
    check(abs(s["times_at"]["1.2s"] - s["est_minutes"]) < 0.011,
          f"strategy {k} reported time equals the 1.2 s preset entry")

print("\n== Pareto front / baselines")
opt = a["optimizer"]
check(opt.get("available"), "optimizer ran")
for k in "ABCD":
    base = opt["baselines"][k]["objectives"]
    s = a["strategies"][k]
    check(abs(base["travel_mm"] - s["travel_mm"]) < 0.15,
          f"baseline {k} travel agrees with the strategy report")
    check(base["tool_changes"] == s["tool_changes"],
          f"baseline {k} tool changes agree with the strategy report")
feasible = [p for p in opt["pareto_front"] if p["constraint_violations"] == 0]
check(len(feasible) > 0, f"{len(feasible)} feasible Pareto point(s)")
check(opt.get("estimator_cross_check", {}).get("travel_agrees") is True,
      "the two independent estimators agree on strategy D travel")
print(f"   cross-check: {opt.get('estimator_cross_check')}")

print("\n== claim limits")
print("   These numbers validate arithmetic and consistency on one part (part6).")
print("   They do not show that strategy D is better in general: on this part D uses")
print("   fewer tool changes but more travel than A, which is the documented trade-off.")

print("\n" + "=" * 64)
if failures:
    print(f"STRATEGY VALIDATION FAILED ({len(failures)})")
    for f in failures:
        print("  -", f)
    raise SystemExit(1)
print("STRATEGY VALIDATION PASSED")
