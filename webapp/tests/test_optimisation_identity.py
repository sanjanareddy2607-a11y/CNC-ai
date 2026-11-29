"""Proves the performance changes are value-preserving.

Three checks, each comparing against something independent of the code that was
optimised:

1. Graph identity - the graph built by the current src/m2_graph_builder.py is
   compared field by field (x, edge_index, edge_attr) against the version of that
   file in git HEAD, which uses no caches and recomputes face properties.
2. Feature identity - grouping run with the caller's face properties (the reuse
   path the web pipeline now uses) is compared against grouping run without them:
   same classes, same face sets, same measured diameter/depth/confidence. Feature
   counts are also pinned to the values the previous task verified, so this test
   also guards against a regression in that work.
3. Route optimality - the new exact router is compared against brute-force
   enumeration of every permutation on random point sets, and the full
   optimize_sequence() travel is compared against the git HEAD implementation
   (OR-Tools with a fixed 1 s limit) on real operations.

Nothing is written outside webapp/runtime/optimisation_check/.
"""
import importlib.util
import itertools
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "webapp"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

WORK = ROOT / "webapp" / "runtime" / "optimisation_check"
WORK.mkdir(parents=True, exist_ok=True)

from m1_cad_reader import load_step, get_faces, face_info  # noqa: E402
from m2_graph_builder import build_graph  # noqa: E402
from m2c_canonical import canonical_axes  # noqa: E402
from m3_predict import load_model  # noqa: E402
import m4_feature_grouper as m4_new  # noqa: E402
import m5_process_planner as m5_new  # noqa: E402


def load_head_module(src_path: str, name: str):
    """Writes `git show HEAD:<src_path>` into webapp/runtime and imports it."""
    code = subprocess.run(["git", "show", f"HEAD:{src_path}"], cwd=str(ROOT),
                          capture_output=True, text=True, check=True).stdout
    target = WORK / f"{name}.py"
    target.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, str(target))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check(label, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + label + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)


PARTS = ["data/raw/part6_plate.step", "data/raw/bench/bench04.step",
         "data/raw/fresh3/twoholes_same013.step", "ext_step/as1-oc-214.stp"]

# Verified by the previous task (before this optimisation work).
EXPECTED_FEATURES = {"part6_plate.step": 10, "bench04.step": 9,
                     "twoholes_same013.step": 5, "as1-oc-214.stp": 49}


def main():
    m2_old = load_head_module("src/m2_graph_builder.py", "m2_graph_builder_head")
    m5_old = load_head_module("src/m5_process_planner.py", "m5_process_planner_head")

    # ---- 3. exact router ---------------------------------------------------
    rng = random.Random(20261127)
    brute_ok = 0
    for trial in range(40):
        n = rng.randint(2, 6)
        pts = [(round(rng.uniform(0, 100), 3), round(rng.uniform(0, 100), 3))
               for _ in range(n)]
        start = (round(rng.uniform(-10, 110), 3), round(rng.uniform(-10, 110), 3))
        order = m5_new.order_points(pts, start)

        def length(o):
            total, cur = 0.0, start
            for i in o:
                total += math.dist(cur, pts[i])
                cur = pts[i]
            return total

        best = min(length(p) for p in itertools.permutations(range(n)))
        check(f"exact route trial {trial} matches brute force",
              len(order) == n and sorted(order) == list(range(n))
              and abs(length(order) - best) < 1e-9,
              f"got {length(order):.3f} best {best:.3f}")
        brute_ok += 1
    print(f"PASS  {brute_ok}/40 random point sets routed optimally")

    # ---- 1/2. graph + feature identity -------------------------------------
    model = load_model(str(ROOT / "results" / "best_gnn.pt"))
    for rel in PARTS:
        path = ROOT / rel
        shape = load_step(str(path))
        _, faces = get_faces(shape)
        infos = [face_info(f) for f in faces]

        g_new = canonical_axes(build_graph(shape, face_infos=infos))
        g_old = canonical_axes(m2_old.build_graph(shape))
        check(f"{path.name}: x identical", np.array_equal(g_new["x"], g_old["x"]))
        check(f"{path.name}: edge_index identical",
              np.array_equal(g_new["edge_index"], g_old["edge_index"]))
        check(f"{path.name}: edge_attr identical",
              np.array_equal(g_new["edge_attr"], g_old["edge_attr"]))

        probs = m4_new.predict_probs(model, g_new)
        f_new = m4_new.extract_features(faces, probs, g_new, infos=infos)
        f_old = m4_new.extract_features(faces, probs, g_new)   # no reuse path

        def ident(feats):
            return [(f["class"], tuple(f["faces"]), round(float(f["confidence"]), 9),
                     f.get("approach"), round(float(f["diameter"]), 6) if "diameter" in f else None,
                     round(float(f["depth"]), 6) if "depth" in f else None,
                     bool(f.get("completed_from_floor", False)),
                     bool(f.get("relabelled_by_rule", False))) for f in feats]

        a, b = ident(f_new), ident(f_old)
        check(f"{path.name}: {len(f_new)} features identical without reuse",
              len(a) == len(b) and all(x == y for x, y in zip(a, b)),
              f"reuse {len(a)} recomputed {len(b)}")
        expected = EXPECTED_FEATURES.get(path.name)
        if expected is not None:
            # Merged-graph feature counts recorded before this task. They must not move:
            # this test exercises the graph + grouping code, not the per-solid inference
            # path (which is why a multi-solid file yields fewer features in the API).
            check(f"{path.name}: merged-graph feature count unchanged",
                  len(f_new) == expected, f"{len(f_new)} vs {expected}")

        # ---- route quality on the real operation set -----------------------
        x0, y0, z0, x1, y1, z1 = m4_new.bbox_of(faces)
        stock = {"xmin": x0, "ymin": y0, "zmin": z0, "xmax": x1, "ymax": y1, "zmax": z1}
        ops, _, _ = m5_new.plan_operations_detailed(f_new, stock)
        if ops:
            new_seq = m5_new.optimize_sequence(ops)
            old_seq = m5_old.optimize_sequence(ops)
            mt_new = m5_new.sequence_metrics(new_seq)
            mt_old = m5_new.sequence_metrics(old_seq)
            check(f"{path.name}: route travel not worse than HEAD",
                  mt_new["travel_mm"] <= mt_old["travel_mm"] + 1e-6,
                  f"new {mt_new['travel_mm']} old {mt_old['travel_mm']}")
            check(f"{path.name}: same feature order cost / same op multiset",
                  sorted(o["feature"] for o in new_seq) == sorted(o["feature"] for o in old_seq))

    print("\nall optimisation-identity checks passed")


if __name__ == "__main__":
    main()
