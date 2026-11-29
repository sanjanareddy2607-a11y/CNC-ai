"""Validates per-solid inference on a real multi-solid STEP file.

The file used here is built from data/raw/part6_plate.step: the same plate twice,
the second copy translated 200 mm in X and written as one STEP compound. It is
therefore a genuine two-solid exchange file, and the expected result is known
exactly - each copy must be recognised as the same 10 features the single part
produces.

Checks
 1. The batched per-solid forward pass equals running each solid on its own
    (the optimisation that makes per-solid inference cheap must not change it).
 2. No merged edge joins two different solids.
 3. The assembly produces 2 x 10 features, mapped 10 to each solid, with the same
    class multiset as the single part.
 4. Reports how many face labels the previous merged-graph path changed on the
    same file (this is the measured effect of the change, not a claim of accuracy).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "webapp"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from OCC.Core.BRep import BRep_Builder          # noqa: E402
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform  # noqa: E402
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs  # noqa: E402
from OCC.Core.TopoDS import TopoDS_Compound     # noqa: E402
from OCC.Core.gp import gp_Trsf, gp_Vec         # noqa: E402

from m1_cad_reader import load_step, get_faces, face_info  # noqa: E402
from m2_graph_builder import build_graph  # noqa: E402
from m2c_canonical import canonical_axes  # noqa: E402
from m3_predict import load_model, predict_probs  # noqa: E402
from m4_feature_grouper import extract_features  # noqa: E402
from backend.assembly_inference import per_solid_inference, _solid_faces  # noqa: E402
from backend import pipeline_service as ps  # noqa: E402

WORK = ROOT / "webapp" / "runtime" / "optimisation_check"
WORK.mkdir(parents=True, exist_ok=True)


def check(label, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + label + (f"  [{detail}]" if detail else ""))
    if not cond:
        raise SystemExit(1)


def make_two_solid_step(path: Path) -> Path:
    """part6_plate + the same plate translated 200 mm in X, as one STEP compound."""
    base = load_step(str(ROOT / "data/raw/part6_plate.step"))
    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(200.0, 0.0, 0.0))
    moved = BRepBuilderAPI_Transform(base, trsf, True).Shape()

    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    builder.Add(comp, base)
    builder.Add(comp, moved)

    writer = STEPControl_Writer()
    writer.Transfer(comp, STEPControl_AsIs)
    status = writer.Write(str(path))
    if status != 1:
        raise RuntimeError(f"STEP write failed with status {status}")
    return path


def main():
    out_step = make_two_solid_step(WORK / "assembly_part6_x2.step")
    check("two-solid STEP written", out_step.exists() and out_step.stat().st_size > 0,
          f"{out_step.stat().st_size} bytes")

    model = load_model(str(ROOT / "results" / "best_gnn.pt"))

    # ---- single part reference -------------------------------------------
    single_shape = load_step(str(ROOT / "data/raw/part6_plate.step"))
    _, single_faces = get_faces(single_shape)
    single_infos = [face_info(f) for f in single_faces]
    g_single = canonical_axes(build_graph(single_shape, face_infos=single_infos))
    p_single = predict_probs(model, g_single)
    single_feats = extract_features(single_faces, p_single, g_single, infos=single_infos)
    single_classes = sorted(f["class"] for f in single_feats)
    print(f"single part: {len(single_feats)} features, classes {single_classes}")

    # ---- per-solid inference on the assembly -----------------------------
    shape = load_step(str(out_step))
    _, faces = get_faces(shape)
    infos = [face_info(f) for f in faces]
    solids = _solid_faces(shape)
    check("assembly has 2 solids", len(solids) == 2, str(len(solids)))

    res = per_solid_inference(shape, faces, infos, model, len(solids))
    rep = res["report"]
    check("per-solid inference applied", rep["applied"])
    check("no edge crosses a solid boundary", rep["cross_solid_edges"] == 0,
          str(rep["cross_solid_edges"]))
    check("every face covered", rep["orphan_faces_not_predicted"] == 0,
          str(rep["orphan_faces_not_predicted"]))

    # 1. batched == separate per-solid forward passes
    for si, (solid, ids) in enumerate(solids):
        sub_infos = [infos[g] for g in ids]
        gs = canonical_axes(build_graph(solid, face_infos=sub_infos))
        p_sep = predict_probs(model, gs)
        p_batched = res["probs"][ids]
        delta = float(np.abs(p_sep - p_batched).max())
        check(f"solid {si}: batched probabilities equal separate run", delta < 1e-6,
              f"max |delta| = {delta:.2e}")

    # 3. features per solid
    feats = extract_features(faces, res["probs"], res["graph"], infos=infos)
    per_solid = {0: [], 1: []}
    for fi, f in enumerate(feats):
        owners = [si for si, (_s, ids) in enumerate(solids)
                  if set(f["faces"]) & set(ids)]
        check(f"feature {fi} stays inside one solid", len(set(owners)) == 1,
              str(owners))
        per_solid[owners[0]].append(f)
    check("assembly yields 2 x the single part's feature count",
          len(feats) == 2 * len(single_feats), f"{len(feats)} vs {2 * len(single_feats)}")
    for si in (0, 1):
        got = sorted(f["class"] for f in per_solid[si])
        check(f"solid {si}: classes match the standalone part", got == single_classes,
              f"{got} vs {single_classes}")

    # 4. measured effect vs the previous merged-graph path
    g_merged = canonical_axes(build_graph(shape, face_infos=infos))
    p_merged = predict_probs(model, g_merged)
    diff = int((p_merged.argmax(1) != res["probs"].argmax(1)).sum())
    max_dp = float(np.abs(p_merged - res["probs"]).max())
    merged_feats = extract_features(faces, p_merged, g_merged, infos=infos)
    print(f"\nmerged-graph path on the same file: {len(merged_feats)} features, "
          f"{diff}/{len(faces)} face labels differ, max probability delta {max_dp:.3f}")
    print(f"per-solid path:                    {len(feats)} features")
    check("per-solid p probabilities are valid distributions",
          np.allclose(res["probs"].sum(1), 1.0, atol=1e-5))

    # ---- end to end through the production pipeline -----------------------
    out = ps.run_pipeline_analysis(str(out_step))
    asm = out["part"]["assembly"]
    check("pipeline reports per-solid inference", asm.get("per_solid_gnn") is True)
    check("pipeline feature count", out["part"]["feature_count"] == 2 * len(single_feats),
          str(out["part"]["feature_count"]))
    mapped = asm.get("features") or {}
    counts = {0: 0, 1: 0}
    for fid, rec in mapped.items():
        counts[rec["solid"]] += 1
    check("10 features mapped to each solid", counts == {0: 10, 1: 10}, str(counts))
    check("no cross-solid features", asm.get("cross_solid_features") == [],
          str(asm.get("cross_solid_features")))

    print("\nall assembly-inference checks passed")


if __name__ == "__main__":
    main()
