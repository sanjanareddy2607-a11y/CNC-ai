"""Profiles the real STEP analysis pipeline stage by stage.

Runs the exact production entry point (`run_pipeline_analysis`) on real parts and
reports (a) the per-stage timings the service already records with perf_counter and
(b) how many times the expensive per-face / per-edge OCC queries are executed, so a
duplicate computation is measured rather than guessed.

Usage (from the project root):
    python webapp/tests/profile_pipeline.py [--repeat N] [part paths...]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "webapp"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend import pipeline_service as ps  # noqa: E402
import m1_cad_reader  # noqa: E402
import m2_graph_builder  # noqa: E402
import m4_feature_grouper  # noqa: E402
import m5_process_planner  # noqa: E402
import backend.explain as _explain_unused  # noqa: E402,F401  (patched below)

COUNTERS = {"face_info": 0, "edge_attr": 0, "edge_attr_s": 0.0, "face_info_s": 0.0,
            "surface_props": 0}


def install_counters():
    """Wraps the expensive per-face / per-edge helpers with counters.

    The wrappers call the original functions, so the numbers are the real work the
    pipeline performs - nothing is simulated.
    """
    orig_face_info = m1_cad_reader.face_info
    orig_edge_attr = m2_graph_builder._edge_attr

    def counted_face_info(face):
        t = time.perf_counter()
        r = orig_face_info(face)
        COUNTERS["face_info"] += 1
        COUNTERS["face_info_s"] += time.perf_counter() - t
        return r

    def counted_edge_attr(edge, f1, f2, *args, **kwargs):
        t = time.perf_counter()
        r = orig_edge_attr(edge, f1, f2, *args, **kwargs)
        COUNTERS["edge_attr"] += 1
        COUNTERS["edge_attr_s"] += time.perf_counter() - t
        return r

    # Every module that imported the name by value needs its own binding patched.
    for mod in (m1_cad_reader, m2_graph_builder, m4_feature_grouper,
                ps, sys.modules.get("backend.solids"), sys.modules.get("backend.step_lab"),
                sys.modules.get("backend.explain")):
        if mod is not None and hasattr(mod, "face_info"):
            mod.face_info = counted_face_info
    m2_graph_builder._edge_attr = counted_edge_attr


def stage_rows(timings):
    order = ["step_load", "face_properties", "solid_inventory", "step_diagnostics",
             "graph_build", "gnn_inference", "feature_grouping", "review_and_xai",
             "process_planning", "feature_solid_mapping", "recognition_audit",
             "mesh_tessellation", "sequence_optimization", "strategies_and_gcode",
             "toolpath_parse", "digital_twin", "optimizer", "assemble_total"]
    return [(k, timings.get(k)) for k in order if k in timings]


def run_one(path, repeat):
    ps.init_service()
    best = None
    for i in range(repeat):
        COUNTERS.update({k: (0 if isinstance(v, int) else 0.0) for k, v in COUNTERS.items()})
        t0 = time.perf_counter()
        r = ps.run_pipeline_analysis(str(path))
        wall = time.perf_counter() - t0
        row = {"wall_s": round(wall, 2), "result": r,
               "counters": dict(COUNTERS)}
        if best is None or wall < best["wall_s"]:
            best = row
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("parts", nargs="*")
    args = ap.parse_args()

    parts = args.parts or [
        "data/raw/part6_plate.step",
        "data/raw/bench/bench04.step",
        "data/raw/bench/bench11.step",
        "data/raw/fresh3/twoholes_same013.step",
        "data/raw/heldout/twoholes_same001.step",
        "data/raw/fresh3/fourholes001.step",
    ]
    install_counters()

    print(f"{'part':34s} {'faces':>6s} {'feats':>6s} {'wall_s':>7s} "
          f"{'face_info':>9s} {'edge_attr':>9s}")
    print("-" * 84)
    rows = {}
    for p in parts:
        path = ROOT / p
        if not path.exists():
            print(f"{p:34s}  MISSING")
            continue
        row = run_one(path, args.repeat)
        r = row["result"]
        nf = r["part"]["face_count"]
        nfeat = r["part"]["feature_count"]
        c = row["counters"]
        rows[p] = row
        print(f"{path.name:34s} {nf:6d} {nfeat:6d} {row['wall_s']:7.2f} "
              f"{c['face_info']:9d} {c['edge_attr']:9d}")

    for p, row in rows.items():
        print(f"\n=== {p}  wall {row['wall_s']}s  "
              f"(face_info {row['counters']['face_info_s']:.2f}s, "
              f"edge_attr {row['counters']['edge_attr_s']:.2f}s) ===")
        for k, v in stage_rows(row["result"]["part"]["stage_timings"]):
            print(f"  {k:24s} {v:8.3f} s")

    # Geometry identity fingerprint: used to prove an optimisation changed nothing.
    print("\nfingerprints (feature classes/faces, ops, program lines):")
    for p, row in rows.items():
        r = row["result"]
        sig = " | ".join(f"{f['class']}:{','.join(map(str, f['faces']))}"
                         for f in r["features"])
        print(f"  {Path(p).name:34s} feats={len(r['features'])} "
              f"gcode_lines={r['gcode']['line_count']} "
              f"twin={r['verification'].get('status')}")
        print(f"      {sig}")


if __name__ == "__main__":
    main()
