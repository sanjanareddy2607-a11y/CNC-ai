"""One STEP -> graph/features path, used by both the web app and the research CLI.

Why this module exists
----------------------
The same STEP file used to reach the GNN through two different code paths:

  * ``src/run_pipeline.py`` and ``m4_feature_grouper.__main__`` applied
    ``m2c_canonical.canonical_axes`` (the experimental cylinder-axis flip) to the
    graph before inference;
  * ``webapp/backend/pipeline_service._execute_pipeline`` did not.

The flip is documented as untested, so the two callers could feed the model
different node features for the same geometry - exactly the class of defect that
makes "bundled sample works, uploaded file does not" impossible to diagnose.

Everything that changes what the model sees now lives here, in one function:

  1. STEP import, with unit normalisation to millimetres (``load_step``),
  2. per-face measurement (``face_info``) - area, direction, radius,
  3. B-Rep adjacency graph construction (``build_graph``),
  4. face-area normalisation per solid, and the graph's own bbox diagonal,
  5. optional cylinder-axis canonicalisation, off by default because it is not
     validated, and reported in the returned provenance so an experiment can
     never be mistaken for the production path.

The returned dictionary records the *provenance* of the graph (unit scale,
encoding, axis-flip state, face count, bbox diagonal).  ``tests`` can therefore
assert that two exports of the same part (AP214 mm and AP242 inch) produce the
same normalised geometry and the same model input, instead of assuming it.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from m0a_orient import orient_shape
from m1_cad_reader import LAST_STEP_META, face_info, get_faces, load_step
from m2_graph_builder import _bbox_diag, build_graph
from m2c_canonical import canonical_axes


def load_and_measure(path: str) -> Dict[str, Any]:
    """Imports a STEP file and measures every face once.

    Returns ``shape``, ``faces`` (in TopTools_IndexedMapOfShape order = graph node
    order), ``infos`` (one dict per face) and ``step_meta`` (schema, units and the
    exact scale that was applied).
    """
    shape = load_step(str(path), normalize_units=True)
    step_meta = dict(LAST_STEP_META)
    _fmap, faces = get_faces(shape)
    infos = [face_info(f) for f in faces]

    # The GNN and the single-setup planner both assume the stock block is
    # axis-aligned with the tool axis on +Z (the frame MFCAD++ parts are
    # authored in).  A part authored at an arbitrary angle is turned into its
    # own stock frame here, before anything measures it.  An axis-aligned part
    # is returned unchanged, so existing results are bit-identical; a turn is
    # reported in `orientation` so it can never happen silently.
    shape, orientation = orient_shape(shape, faces, infos)
    if orientation.get("applied"):
        _fmap, faces = get_faces(shape)
        infos = [face_info(f) for f in faces]

    return {"shape": shape, "faces": faces, "infos": infos,
            "step_meta": step_meta, "orientation": orientation}


def build_model_graph(shape, faces, infos,
                      canonicalise_axes: bool = False) -> Dict[str, Any]:
    """Builds the graph the model consumes, with its provenance attached.

    ``canonicalise_axes`` is deliberately OFF: ``m2c_canonical.canonical_axes`` is
    an unvalidated experiment and the shipped checkpoint was trained without it.
    Callers that want to study it must ask for it explicitly.
    """
    t0 = time.perf_counter()
    g = build_graph(shape, face_infos=infos)
    axis_flip = False
    if canonicalise_axes:
        g = canonical_axes(g)
        axis_flip = True
    diag = _bbox_diag(shape)
    return {
        "graph": g,
        "provenance": {
            "face_count": int(g["n_faces"]),
            "directed_edges": int(g["edge_index"].shape[1]),
            "bbox_diagonal_mm": round(float(diag), 6),
            "axis_canonicalised": axis_flip,
            "area_normalisation": g.get("area_normalisation", "global"),
            "build_seconds": round(time.perf_counter() - t0, 4),
        },
    }


def graph_inputs(model, g: Dict[str, Any]) -> Dict[str, Any]:
    """The normalized tensors actually handed to ``model``.

    Exposed so a test can compare two files' *inputs* (not only their outputs).
    Uses the same encoder ``m3_predict.model_inputs`` uses, so it cannot drift.
    """
    from m3_predict import model_inputs

    data = model_inputs(model, g)
    return {
        "x": np.asarray(data.x.detach().cpu().numpy(), dtype=np.float64),
        "edge_index": np.asarray(data.edge_index.detach().cpu().numpy()),
        "edge_attr": np.asarray(data.edge_attr.detach().cpu().numpy(), dtype=np.float64),
    }


def describe_inputs_parity(a: Dict[str, Any], b: Dict[str, Any],
                           atol: float = 1e-3) -> Dict[str, Any]:
    """Numerical comparison of two ``graph_inputs`` results.

    Node order is compared element-wise because both files describe the same part
    exported twice; a mismatch is reported with the worst face so the report names
    the geometry instead of saying "inputs differ".
    """
    out: Dict[str, Any] = {"same_face_count": a["x"].shape == b["x"].shape,
                           "same_edge_count": a["edge_attr"].shape == b["edge_attr"].shape}
    if not out["same_face_count"]:
        return out
    dx = np.abs(a["x"] - b["x"])
    out["max_node_feature_delta"] = float(dx.max())
    if dx.size:
        out["worst_face"] = int(np.unravel_index(np.argmax(dx), dx.shape)[0])
    if out["same_edge_count"]:
        out["max_edge_feature_delta"] = float(np.abs(a["edge_attr"] - b["edge_attr"]).max())
    out["within_tolerance"] = bool(
        out["max_node_feature_delta"] <= atol
        and out.get("max_edge_feature_delta", 0.0) <= max(atol, 0.05))
    return out
