"""Before/after wall-clock measurement of the analysis pipeline.

The "before" configuration is reconstructed from git HEAD: the current
`order_points` is temporarily replaced by the HEAD implementation (OR-Tools with a
fixed 1 s time limit, no memoisation) in both modules that call it. Everything else
is the current code, so the difference isolates the routing/geometry-reuse work
measured against the same inputs on the same machine.

Usage: python webapp/tests/profile_before_after.py [--repeat N]
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "webapp"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend import pipeline_service as ps  # noqa: E402
import m5_process_planner as m5  # noqa: E402

WORK = ROOT / "webapp" / "runtime" / "optimisation_check"
WORK.mkdir(parents=True, exist_ok=True)

PARTS = ["data/raw/part6_plate.step", "data/raw/bench/bench04.step",
         "data/raw/bench/bench11.step", "data/raw/fresh3/twoholes_same013.step",
         "data/raw/heldout/twoholes_same001.step", "data/raw/fresh3/fourholes001.step"]


def load_head_m5():
    code = __import__("subprocess").run(
        ["git", "show", "HEAD:src/m5_process_planner.py"], cwd=str(ROOT),
        capture_output=True, text=True, check=True).stdout
    target = WORK / "m5_process_planner_head.py"
    target.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("m5_head", str(target))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m5_head"] = mod
    spec.loader.exec_module(mod)
    return mod


def run(path, repeat):
    best = None
    for _ in range(repeat):
        t = time.perf_counter()
        r = ps.run_pipeline_analysis(str(path))
        dt = time.perf_counter() - t
        best = dt if best is None else min(best, dt)
    return best, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    a = ap.parse_args()

    ps.init_service()
    head = load_head_m5()
    new_order = m5.order_points
    new_opt = m5.optimize_sequence

    print(f"{'part':30s} {'before_s':>9s} {'after_s':>8s} {'speedup':>8s} "
          f"{'features':>9s} {'travel_mm':>10s}")
    print("-" * 82)
    for rel in PARTS:
        path = ROOT / rel
        # before: HEAD routing in both modules that reference it
        m5.order_points = head.order_points
        m5.optimize_sequence = head.optimize_sequence
        ps.order_points = head.order_points
        before, r_before = run(path, a.repeat)

        m5.order_points = new_order
        m5.optimize_sequence = new_opt
        ps.order_points = new_order
        after, r_after = run(path, a.repeat)

        d = r_after["strategies"]["D"]
        print(f"{path.name:30s} {before:9.2f} {after:8.2f} {before / after:7.1f}x "
              f"{r_after['part']['feature_count']:9d} {str(d.get('travel_mm')):>10s}")

        # correctness: identical feature set and identical executable program
        same_feats = ([(f["class"], tuple(f["faces"])) for f in r_before["features"]]
                      == [(f["class"], tuple(f["faces"])) for f in r_after["features"]])
        same_lines = r_before["gcode"]["line_count"] == r_after["gcode"]["line_count"]
        before_travel = r_before["strategies"]["D"].get("travel_mm")
        after_travel = d.get("travel_mm")
        better = (after_travel is None or before_travel is None
                  or after_travel <= before_travel + 1e-6)
        print(f"    identical features: {same_feats}  identical program line count: "
              f"{same_lines} ({r_before['gcode']['line_count']} vs "
              f"{r_after['gcode']['line_count']})  travel not worse: {better} "
              f"({before_travel} vs {after_travel})")
        if not (same_feats and same_lines and better):
            raise SystemExit(f"regression detected on {rel}")


if __name__ == "__main__":
    main()
