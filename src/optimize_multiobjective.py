# src/optimize_multiobjective.py
"""Multi-objective machining optimizer (research feature 3, CLI).

Runs the recognition + planning stages for one or more STEP files and prints the
NSGA-II Pareto front next to the existing A-D strategies, all scored with the same
analytic estimator.

Example (from the project root):

    python src/optimize_multiobjective.py data/raw/part6_plate.step
    python src/optimize_multiobjective.py data/raw/bench/*.step --out results/optimizer
"""
import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "src"))
os.chdir(str(ROOT))

from m1_cad_reader import load_step, get_faces  # noqa: E402
from m2_graph_builder import build_graph  # noqa: E402
from m2c_canonical import canonical_axes  # noqa: E402
from m3_predict import load_model  # noqa: E402
from m4_feature_grouper import predict_probs, extract_features, bbox_of  # noqa: E402
from m5_process_planner import plan_operations  # noqa: E402
from backend.optimizer import optimize  # noqa: E402


def analyse(model, path):
    shape = load_step(path)
    _, faces = get_faces(shape)
    g = canonical_axes(build_graph(shape))
    probs = predict_probs(model, g)
    feats = extract_features(faces, probs, g)
    x0, y0, z0, x1, y1, z1 = bbox_of(faces)
    stock = {"xmin": x0, "ymin": y0, "zmin": z0, "xmax": x1, "ymax": y1, "zmax": z1}
    ops, _ = plan_operations(feats, stock)
    return feats, ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="STEP files (globs allowed)")
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    ap.add_argument("--tool-change-s", type=float, default=1.2)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--gens", type=int, default=24)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default="results/optimizer")
    a = ap.parse_args()

    paths = []
    for f in a.files:
        paths.extend(sorted(glob.glob(f)))
    paths = [p for p in paths if os.path.isfile(p)]
    if not paths:
        print("No files matched.")
        return

    model = load_model(a.ckpt)
    os.makedirs(a.out, exist_ok=True)
    rows = []

    for path in paths:
        name = Path(path).stem
        feats, ops = analyse(model, path)
        res = optimize(ops, a.tool_change_s, a.pop, a.gens, a.seed)
        print(f"\n=== {name}: {len(feats)} features, {len(ops)} operations")
        if not res["available"]:
            print("  optimizer:", res["reason"])
            rows.append({"part": name, "plan": "n/a", "note": res["reason"]})
            continue

        print(f"  NSGA-II {a.pop}x{a.gens}, {res['algorithm']['evaluations']} "
              f"evaluations, {res['runtime_s']}s, front={len(res['pareto_front'])}")
        for k, b in res["baselines"].items():
            o, d = b["objectives"], b["derived"]
            print(f"  baseline {k}: {o['cycle_time_min']:7.3f} min  "
                  f"{o['travel_mm']:8.1f} mm  {o['tool_changes']:2d} changes  "
                  f"{d['energy_kwh']:.3f} kWh  {d['cost_units']:.2f} cost")
            rows.append({"part": name, "plan": f"A-D:{k}", **o, **d,
                         "violations": b["constraint_violations"]})
        best = res["best_cycle_time"]["objectives"]
        best_c = res["best_cycle_time"]["derived"]
        print(f"  Pareto best time: {best['cycle_time_min']:.3f} min  "
              f"{best['travel_mm']:.1f} mm  {best['tool_changes']} changes  "
              f"{best_c['energy_kwh']:.3f} kWh  {best_c['cost_units']:.2f} cost")
        for i, p in enumerate(res["pareto_front"]):
            rows.append({"part": name, "plan": f"pareto:{i}", **p["objectives"],
                         **p["derived"], "violations": p["constraint_violations"]})

        with open(os.path.join(a.out, f"{name}_optimizer.json"), "w",
                  encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    if rows:
        keys = sorted({k for r in rows for k in r})
        with open(os.path.join(a.out, "optimizer_summary.csv"), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in keys})
        print(f"\nSaved {a.out}/optimizer_summary.csv and per-part JSON.")


if __name__ == "__main__":
    main()
