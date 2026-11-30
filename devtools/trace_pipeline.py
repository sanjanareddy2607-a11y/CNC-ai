#!/usr/bin/env python3
"""Stage-by-stage trace of one STEP file through the REAL backend pipeline.

Every number printed here is measured during the run; nothing is estimated.
Use it to find the stage where a recognised feature stops being machinable.

    python devtools/trace_pipeline.py data/raw/fresh3/clean001.step

Requires the same environment as the server:
    CNC_AI_OCC_COMPAT=1 PYTHONPATH=.:src:webapp LD_LIBRARY_PATH=.venv/lib
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import devtools.occ_compat  # noqa: F401,E402  (installs the OCC compatibility shim)

import numpy as np  # noqa: E402

from webapp.backend import pipeline_service as ps  # noqa: E402
from m3_predict import NAMES  # noqa: E402


def _pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "n/a"


def trace(path: str) -> dict:
    ps.init_service()
    model = ps._MODEL
    print("=" * 78)
    print(f"FILE  {path}")
    print("=" * 78)
    print("STAGE 0  model")
    meta = getattr(model, "checkpoint_meta", {}) or {}
    print(f"  checkpoint class      : {type(model).__name__}")
    print(f"  checkpoint keys       : {'bundle' if 'state_dict' in str(meta) or meta else 'legacy plain state_dict'}")
    print(f"  encoding              : {getattr(model, 'encoding', 'world')}")
    print(f"  temperature           : {getattr(model, 'temperature', 1.0)}")
    print(f"  output classes        : {model.out[-1].out_features}")
    print(f"  parameters            : {sum(p.numel() for p in model.parameters())}")

    # --- stage 1-2: import + measurements --------------------------------
    from m0_preprocess import load_and_measure, build_model_graph
    me = load_and_measure(path)
    shape, faces, infos = me["shape"], me["faces"], me["infos"]
    meta_step = me["step_meta"]
    print("\nSTAGE 1  STEP import")
    print(f"  schema                : {meta_step.get('schema')}")
    print(f"  declared unit         : {meta_step.get('unit')}  -> model_units_to_mm={meta_step.get('model_units_to_mm')}")
    print(f"  unit source           : {meta_step.get('reader_unit_source')}")
    print(f"  solids                : {meta_step.get('solids')}   shells={meta_step.get('shells')}   faces={meta_step.get('faces')}")

    print("\nSTAGE 2  B-Rep face measurement")
    types = {}
    for inf in infos:
        types[inf["type"]] = types.get(inf["type"], 0) + 1
    from m1_cad_reader import SURFACE_NAMES
    print(f"  {len(faces)} faces by surface type: " +
          ", ".join(f"{SURFACE_NAMES[k]}={v}" for k, v in sorted(types.items())))
    areas = [i["area"] for i in infos]
    radii = [i["radius"] for i in infos if i["radius"]]
    print(f"  area  min/median/max  : {min(areas):.3f} / {float(np.median(areas)):.3f} / {max(areas):.3f} mm^2")
    if radii:
        print(f"  radius min/median/max : {min(radii):.3f} / {float(np.median(radii)):.3f} / {max(radii):.3f} mm")

    # --- stage 3: graph --------------------------------------------------
    built = build_model_graph(shape, faces, infos)
    g = built["graph"]
    print("\nSTAGE 3  graph construction")
    print(f"  nodes                 : {g['n_faces']}")
    print(f"  directed edges        : {g['edge_index'].shape[1]}")
    print(f"  node feature shape    : {g['x'].shape}   dtype={g['x'].dtype}")
    print(f"  edge feature shape    : {g['edge_attr'].shape}  dtype={g['edge_attr'].dtype}")
    print(f"  bbox diagonal (mm)    : {built['provenance']['bbox_diagonal_mm']}")
    print(f"  area normalisation    : {g.get('area_normalisation')}")
    conv = g["edge_attr"][:, :3].argmax(1)
    print(f"  edge convexity        : convex={int((conv==0).sum())} concave={int((conv==1).sum())} smooth={int((conv==2).sum())}")
    if np.isnan(g["x"]).any() or np.isnan(g["edge_attr"]).any():
        print("  !! NaN in node or edge features")

    # --- stage 4: inference ---------------------------------------------
    from m0_preprocess import graph_inputs
    inputs = graph_inputs(model, g)
    print("\nSTAGE 4  model input (what the trained GNN actually receives)")
    print(f"  x                     : {inputs['x'].shape}")
    print(f"  edge_index            : {inputs['edge_index'].shape}")
    print(f"  edge_attr             : {inputs['edge_attr'].shape}")

    probs = ps.predict_probs(model, g)
    pred = probs.argmax(1)
    conf = probs.max(1)
    print("\nSTAGE 5  GNN inference")
    print(f"  output shape          : {probs.shape}")
    print(f"  class histogram       :")
    for c in sorted(set(pred.tolist())):
        n = int((pred == c).sum())
        print(f"      {c:2d} {NAMES[c]:26s} {n:3d} faces   mean p={conf[pred==c].mean():.3f}")
    print(f"  confidence min/median/max: {conf.min():.3f} / {float(np.median(conf)):.3f} / {conf.max():.3f}")
    print(f"  faces below 0.60      : {int((conf < 0.60).sum())}")
    print(f"  stock class (24) faces: {int((pred==24).sum())}")

    # --- stage 6: grouping ----------------------------------------------
    from m4_feature_grouper import extract_features
    feats = extract_features(faces, probs, g, infos=infos)
    print("\nSTAGE 6  feature grouping")
    print(f"  groups (features)     : {len(feats)}")
    covered = sum(len(f["faces"]) for f in feats)
    print(f"  faces covered by groups: {covered} / {len(faces)}  ({_pct(covered, len(faces))})")
    for f in feats:
        print(f"      id={f.get('id')!s:>3s} class={f.get('class'):2d} {f.get('name','')[:24]:24s} "
              f"faces={f.get('faces')} conf={f.get('confidence', 0):.3f} "
              f"D={f.get('diameter')} depth={f.get('depth')} family={f.get('machining_family')}")

    # --- stage 7: planning ----------------------------------------------
    from m4_feature_grouper import bbox_of
    x0, y0, z0, x1, y1, z1 = bbox_of(faces)
    stock = {"xmin": float(x0), "ymin": float(y0), "zmin": float(z0),
             "xmax": float(x1), "ymax": float(y1), "zmax": float(z1)}
    from m5_process_planner import plan_operations_detailed
    ops, skipped, exclusions = plan_operations_detailed(feats, stock)
    print("\nSTAGE 7  process planning")
    print(f"  operations            : {len(ops)}")
    print(f"  skipped features      : {len(skipped)}")
    print(f"  exclusions            : {len(exclusions)}")
    for msg in skipped:
        print(f"      SKIP  {msg}")
    for k, e in (exclusions.items() if isinstance(exclusions, dict) else []):
        print(f"      EXCL  feature {e.get('feature')} category={e.get('category')} "
              f"({e.get('label')}): {e.get('detail')}")
    for o in ops:
        print(f"      OP   feature {o.get('feature')} {o.get('tool_type'):12s} "
              f"tool={o.get('tool')} D={o.get('diameter')}")

    # --- stage 8: approval + gcode --------------------------------------
    reviewed = ps.review_reasons if hasattr(ps, "review_reasons") else None
    print("\nSTAGE 8  approval gate / G-code")
    if not ops:
        print("  no operations -> no program can be produced")
    else:
        import tempfile
        from m6_gcode_writer import write_gcode
        with tempfile.TemporaryDirectory() as td:
            # (a) unapproved operations must be refused an executable program
            try:
                write_gcode([dict(o) for o in ops], stock, Path(td) / "unapproved.nc",
                            "Tracer - unapproved", require_approval=True)
                print("  SAFETY FAIL           : unapproved operations were written")
            except Exception as e:
                print(f"  unapproved refused    : {type(e).__name__}"
                      f" ({str(e).split(':')[0]})")

            # (b) explicitly approved operations produce a program
            approved = [dict(o, approval="auto_approved") for o in ops]
            path = Path(td) / "strategy_A.nc"
            summary = write_gcode(approved, stock, path,
                                  "Tracer - approved operations", require_approval=True)
            print(f"  approved ops written  : {summary.get('operation_count')}")
            print(f"  program lines         : {summary.get('lines')}")
            print(f"  tools used            : {summary.get('tools')}")
            print(f"  cutting time min      : {summary.get('cut_min'):.3f}")
            print(f"  header                : {path.read_text().splitlines()[0][:64]}")

            # (c) the proposed-only path is labelled in the file itself
            proposed = Path(td) / "proposed.nc"
            write_gcode([dict(o) for o in ops], stock, proposed,
                        "Tracer - proposed", require_approval=False)
            hdr = [l for l in proposed.read_text().splitlines() if "PROPOSED" in l]
            print(f"  proposed labelled     : {'yes' if hdr else 'NO — SAFETY FAIL'}")

    return {"faces": len(faces), "edges": g["edge_index"].shape[1],
            "features": len(feats), "ops": len(ops),
            "skipped": len(skipped), "exclusions": len(exclusions)}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    out = {}
    for p in sys.argv[1:]:
        out[p] = trace(p)
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"{'file':44s} {'faces':>5} {'edges':>6} {'feats':>6} {'ops':>4} {'skip':>5} {'excl':>5}")
    for p, r in out.items():
        print(f"{Path(p).name:44s} {r['faces']:5d} {r['edges']:6d} {r['features']:6d} "
              f"{r['ops']:4d} {r['skipped']:5d} {r['exclusions']:5d}")
