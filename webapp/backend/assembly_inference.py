"""
webapp/backend/assembly_inference.py
Per-solid GNN inference for multi-solid STEP files.

The problem
-----------
`STEPControl_Reader.OneShape()` merges an assembly into one compound and the
pipeline built ONE graph over it. Two things then leaked across body boundaries:

  * the face vector's radius/diagonal term used the diagonal of the WHOLE
    assembly, and
  * the canonical frame (m2d_frame) was derived from every planar face of the
    assembly.

The model was trained on single-solid MFCAD++ parts, so a 20 mm boss inside a
1 m assembly was encoded at a completely different scale from the same boss on
its own. Solid identity and topology were preserved (solids.py), but the model
input was not.

The fix implemented here
------------------------
For a file with more than one solid, every solid is turned into its own graph
(own bounding-box diagonal, own area normalisation, own canonical frame) and each
is predicted separately. The graphs are batched into a single PyG `Batch`, which
is a disjoint union: no edge connects two solids, so message passing cannot cross
a body boundary.

Equivalence, not approximation
------------------------------
`FaceGNN` has no global read-out or pooling, and `load_model()` puts the model in
`eval()` mode, so BatchNorm uses running statistics. A face's output therefore
depends only on its own component. Batching the per-solid graphs is numerically
identical to running each solid on its own; `test_assembly_inference.py` checks
that equality explicitly against separate per-solid forward passes.

Single-solid files never take this path: they keep the original code, so their
results are unchanged by construction.
"""
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from m1_cad_reader import get_faces
from m2_graph_builder import build_graph
from m2c_canonical import canonical_axes
from m3_predict import model_inputs


def _solid_faces(shape) -> List[Tuple[Any, List[int]]]:
    """[(solid shape, [global face index per local face])] in explorer order."""
    gmap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, gmap)
    out: List[Tuple[Any, List[int]]] = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        solid = exp.Current()
        exp.Next()
        lmap = TopTools_IndexedMapOfShape()
        topexp.MapShapes(solid, TopAbs_FACE, lmap)
        ids: List[int] = []
        for k in range(1, lmap.Extent() + 1):
            g = gmap.FindIndex(lmap.FindKey(k))
            if g > 0:
                ids.append(g - 1)
        out.append((solid, ids))
    return out


def per_solid_inference(shape, faces, face_infos, model,
                        solid_count: int) -> Dict[str, Any]:
    """Builds per-solid graphs and predicts every solid in its own frame.

    Returns {"graph", "probs", "report"}. `graph` uses the same global face
    ordering and edge layout the single-graph code produced, so grouping,
    explanations, the audit and the mesh stage need no changes.
    """
    t_build = time.perf_counter()
    solids = _solid_faces(shape)
    covered: List[int] = []
    datas = []
    graphs = []
    rows = []               # (global ids, local graph) for the merge
    skipped: List[Dict[str, Any]] = []

    for si, (solid, ids) in enumerate(solids):
        if not ids:
            continue
        sub_infos = [face_infos[g] for g in ids]
        gs = canonical_axes(build_graph(solid, face_infos=sub_infos))
        if gs["x"].shape[0] != len(ids):
            # The solid's face map and its graph disagree; do not guess.
            skipped.append({"solid": si, "reason": "face count mismatch",
                            "features": 0})
            continue
        datas.append(model_inputs(model, gs))
        graphs.append(gs)
        rows.append(ids)
        covered.extend(ids)

    if not datas:
        raise ValueError("Per-solid inference found no usable solid.")
    build_s = round(time.perf_counter() - t_build, 3)

    # One forward pass over the disjoint union of the per-solid graphs.
    t_infer = time.perf_counter()
    from torch_geometric.data import Batch
    batch = Batch.from_data_list(datas)
    with torch.no_grad():
        logits = model(batch)
    temperature = float(getattr(model, "temperature", 1.0) or 1.0)
    probs_all = torch.softmax(logits / max(temperature, 1e-6), 1).numpy()
    infer_s = round(time.perf_counter() - t_infer, 3)

    n = len(faces)
    probs = np.zeros((n, probs_all.shape[1]), dtype=np.float32)
    x = np.zeros((n, graphs[0]["x"].shape[1]), dtype=np.float32)
    src: List[np.ndarray] = []
    dst: List[np.ndarray] = []
    eattr: List[np.ndarray] = []
    cursor = 0

    for (ids, gs) in zip(rows, graphs):
        m = len(ids)
        probs[ids] = probs_all[cursor:cursor + m]
        x[ids] = gs["x"]
        cursor += m
        idx = np.asarray(ids, dtype=np.int64)
        ei = np.asarray(gs["edge_index"])
        if ei.size:
            mapped = idx[ei]
            src.append(mapped[0])
            dst.append(mapped[1])
            eattr.append(np.asarray(gs["edge_attr"], dtype=np.float32))

    # Solid index per face: the explorer order over solids is the solid index used
    # by solids.solid_inventory(), so the two reports agree.
    solid_of_face = np.full(n, -1, dtype=np.int64)
    for si, (_solid, ids) in enumerate(solids):
        for gi in ids:
            solid_of_face[gi] = si
    orphan = int((solid_of_face < 0).sum())

    if src:
        edge_index = np.stack([np.concatenate(src), np.concatenate(dst)]).astype(np.int64)
        edge_attr = np.concatenate(eattr, axis=0)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, 5), dtype=np.float32)

    # Measured, not assumed: every merged edge must stay inside one solid.
    cross_edges = (int((solid_of_face[edge_index[0]] !=
                        solid_of_face[edge_index[1]]).sum())
                   if edge_index.shape[1] else 0)

    graph = {
        "x": x,
        "edge_index": edge_index.astype(np.int64),
        "edge_attr": edge_attr,
        "n_faces": n,
        "solid_of_face": solid_of_face.tolist(),
        "area_normalisation": "per_solid",
    }

    per_solid = []
    for si, (solid, ids) in enumerate(solids):
        if not ids:
            per_solid.append({"solid": si, "face_count": 0, "predicted": False})
            continue
        per_solid.append({
            "solid": si,
            "face_count": len(ids),
            "predicted": any(set(ids) <= set(r) for r in rows),
        })

    return {
        "graph": graph,
        "probs": probs,
        "report": {
            "applied": True,
            "solids_in_file": len(solids),
            "solids_predicted": len(rows),
            "faces_covered": len(covered),
            "orphan_faces_not_predicted": orphan,
            "cross_solid_edges": cross_edges,
            "per_solid": per_solid,
            "skipped": skipped,
            "timings": {"graph_build": build_s, "gnn_inference": infer_s},
            "note": ("Every solid was encoded and predicted in its own frame and its "
                     "own bounding-box scale, because the model was trained on "
                     "single-solid parts. The graphs were batched into one disjoint "
                     "union, so no message passes between solids."),
        },
    }


def graph_and_probs(shape, faces, face_infos, model, solid_count: int
                    ) -> Tuple[Dict[str, Any], np.ndarray, Dict[str, Any]]:
    """Chooses the single-graph or per-solid path.

    A single solid keeps the original code exactly. A file with orphan faces (faces
    that belong to no solid) also keeps it: those faces have no body to be measured
    in, and silently dropping them would hide geometry.
    """
    if solid_count <= 1:
        from m3_predict import predict_probs
        t = time.perf_counter()
        g = canonical_axes(build_graph(shape, face_infos=face_infos))
        build_s = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        probs = predict_probs(model, g)
        return g, probs, {
            "applied": False,
            "reason": "single_solid_file",
            "solids_in_file": solid_count,
            "timings": {"graph_build": build_s,
                        "gnn_inference": round(time.perf_counter() - t, 3)},
        }

    solids = _solid_faces(shape)
    owned = sum(len(ids) for _s, ids in solids)
    if owned != len(faces):
        from m3_predict import predict_probs
        t = time.perf_counter()
        g = canonical_axes(build_graph(shape, face_infos=face_infos))
        build_s = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        probs = predict_probs(model, g)
        return g, probs, {
            "applied": False,
            "reason": (f"{len(faces) - owned} face(s) belong to no solid, so a body "
                       "could not be established for them; the merged-graph path was "
                       "kept rather than dropping them"),
            "solids_in_file": solid_count,
            "orphan_faces": len(faces) - owned,
            "timings": {"graph_build": build_s,
                        "gnn_inference": round(time.perf_counter() - t, 3)},
        }

    out = per_solid_inference(shape, faces, face_infos, model, solid_count)
    return out["graph"], out["probs"], out["report"]
