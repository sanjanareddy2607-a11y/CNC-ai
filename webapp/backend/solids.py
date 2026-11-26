"""
webapp/backend/solids.py
Per-solid geometry inventory and face -> solid mapping (assembly-awareness layer).

Why this exists
---------------
`STEPControl_Reader.OneShape()` merges every solid of an assembly into one
compound, and the existing pipeline then builds ONE B-Rep adjacency graph over
the merged compound. On a 60-solid assembly that means:

  * faces of different parts can share a vertex within tolerance and end up as
    neighbours in the graph, so the GNN sees relationships that do not exist;
  * feature grouping can merge faces that belong to different parts;
  * the stock box spans the whole assembly, so the single +Z setup is meaningless
    for most solids.

This module is the reliable separation + diagnostic layer: it preserves solid
identity, geometry, volume, area and the exact face index range each solid owns,
and it maps every recognised feature to the solid that owns the majority of its
faces. It does NOT retrain or re-run the GNN per solid (see
docs/ASSEMBLY_PLAN.md); the merged-graph limitation is reported, not hidden.

Nothing here changes the shape or the existing single-solid code path.
"""
from typing import Any, Dict, List, Optional

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from m1_cad_reader import face_info


def _bbox(shape) -> Optional[List[float]]:
    box = Bnd_Box()
    try:
        brepbndlib.AddOptimal(shape, box, False, False)
    except Exception:
        brepbndlib.Add(shape, box)
    if box.IsVoid():
        return None
    return [round(float(v), 3) for v in box.Get()]


def _volume(shape) -> float:
    props = GProp_GProps()
    try:
        brepgprop.VolumeProperties(shape, props)
        return round(float(props.Mass()), 3)
    except Exception:
        return 0.0


def _area(shape) -> float:
    props = GProp_GProps()
    try:
        brepgprop.SurfaceProperties(shape, props)
        return round(float(props.Mass()), 3)
    except Exception:
        return 0.0


def solid_inventory(shape, max_solids: int = 500,
                    face_infos: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Per-solid identity, geometry and face-index ownership.

    Face indices are the SAME global indices used by get_faces() and therefore by
    the GNN graph, so a feature's face list can be mapped back to solids exactly.
    """
    faces_all = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, faces_all)
    n_faces = faces_all.Extent()

    solid_of_face: Dict[int, int] = {}
    solids: List[Dict[str, Any]] = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    i = 0
    while exp.More() and i < max_solids:
        solid = exp.Current()
        exp.Next()
        inside = []
        fmap = TopTools_IndexedMapOfShape()
        topexp.MapShapes(solid, TopAbs_FACE, fmap)
        for k in range(1, fmap.Extent() + 1):
            g = faces_all.FindIndex(fmap.FindKey(k))
            if g > 0:
                inside.append(g - 1)          # 0-based, same as graph nodes
                solid_of_face[g - 1] = i
        types = {"plane": 0, "cylinder": 0, "other": 0}
        # Reuse the caller's face_info() results when available: recomputing them
        # here cost 1.9 s on a 1999-face assembly for identical numbers.
        for fi in inside[:400]:               # sampling cap: type mix only
            try:
                t = (face_infos[fi]["type"] if face_infos is not None
                     else face_info(_face_at(faces_all, fi))["type"])
            except Exception:
                t = 5
            if t == 0:
                types["plane"] += 1
            elif t == 1:
                types["cylinder"] += 1
            else:
                types["other"] += 1
        solids.append({
            "index": i,
            "face_indices": inside,
            "face_count": len(inside),
            "bbox": _bbox(solid),
            "volume_mm3": _volume(solid),
            "surface_area_mm2": _area(solid),
            "surface_types_sampled": types,
        })
        i += 1

    shells = 0
    exp2 = TopExp_Explorer(shape, 3)          # TopAbs_SHELL == 3
    while exp2.More():
        shells += 1
        exp2.Next()

    orphan = n_faces - len(solid_of_face)
    # Truncation is reported, never silent: a capped inventory would otherwise read
    # as "this file has 500 solids" when it has more.
    truncated = bool(exp.More()) or len(solids) >= max_solids
    return {
        "solid_count": len(solids),
        "shell_count": shells,
        "face_count": n_faces,
        "solids": solids,
        "solid_of_face": solid_of_face,
        "orphan_faces": orphan,
        "inventory_truncated": truncated,
        "inventory_cap": max_solids,
    }


def _face_at(faces_map, index: int):
    from OCC.Core.TopoDS import topods
    return topods.Face(faces_map.FindKey(index + 1))


def feature_solids(feats: List[Dict[str, Any]], solid_of_face: Dict[int, int],
                   solid_count: int) -> Dict[str, Any]:
    """Maps every feature to a solid and reports cross-solid groupings."""
    out: Dict[int, Dict[str, Any]] = {}
    cross_solid = []
    unmapped = []
    per_solid_count: Dict[int, int] = {i: 0 for i in range(solid_count)}

    for idx, f in enumerate(feats):
        owners = [solid_of_face[x] for x in f.get("faces", []) if x in solid_of_face]
        if not owners:
            unmapped.append(idx)
            out[idx] = {"solid": None, "solid_face_counts": {}, "spans_multiple_solids": False}
            continue
        counts: Dict[str, int] = {}
        for o in owners:
            counts[str(o)] = counts.get(str(o), 0) + 1
        primary = max(owners, key=owners.count)
        spans = len(set(owners)) > 1
        if spans:
            cross_solid.append(idx)
        per_solid_count[primary] = per_solid_count.get(primary, 0) + 1
        out[idx] = {
            "solid": int(primary),
            "solid_face_counts": counts,
            "spans_multiple_solids": spans,
            "faces_outside_primary_solid": sum(v for k, v in counts.items()
                                               if int(k) != primary),
        }

    return {"features": out, "cross_solid_features": cross_solid,
            "unmapped_features": unmapped, "features_per_solid": per_solid_count}


def interpretation(solids: List[Dict[str, Any]], feature_map: Dict[str, Any]) -> Dict[str, Any]:
    """Workpiece / fixture / unresolved, only with evidence that supports it.

    The pipeline still runs one merged-graph prediction and one stock box, so when
    the file contains several solids the honest answer is "uncertain": which solid
    is the workpiece cannot be established from geometry alone (a fixture or a
    second component looks the same). We only name a workpiece when there is a
    single solid, or when exactly one solid carries every recognised feature and
    no other solid could host one.
    """
    n = len(solids)
    if n == 0:
        return {"uncertain": True, "workpiece": None, "roles": {},
                "evidence": ["No solid was found in the file."]}
    if n == 1:
        return {"uncertain": False, "workpiece": 0, "roles": {"0": "workpiece"},
                "evidence": ["The file contains exactly one solid, so it is the only "
                             "possible workpiece (it may still be a fixture model)."]}

    per_solid = feature_map.get("features_per_solid", {})
    carriers = [i for i, c in per_solid.items() if c > 0]
    evidence = [
        f"{n} solids were imported. The stock box spans all of them, so a single "
        "+Z setup is only meaningful for one of them at a time.",
        "Solid identity, volume and face ownership are reported; the GNN prediction "
        "still runs on one merged B-Rep graph (see docs/ASSEMBLY_PLAN.md).",
    ]
    if len(carriers) == 1:
        s = carriers[0]
        return {
            "uncertain": True,
            "workpiece": s,
            "roles": {str(i): ("workpiece_candidate" if i == s else "not_machined")
                      for i in range(n)},
            "evidence": evidence + [
                f"Every recognised feature maps to solid {s}; the other {n - 1} "
                "solid(s) carry no recognised feature. That is evidence, not proof, "
                "that they are fixtures or reference geometry.",
            ],
        }
    roles = {}
    for s in solids:
        i = s["index"]
        roles[str(i)] = "unresolved" if i in carriers else "no_recognised_feature"
    return {
        "uncertain": True,
        "workpiece": None,
        "roles": roles,
        "evidence": evidence + [
            f"{len(carriers)} solids carry recognised features, so no single workpiece "
            "can be inferred. Each solid must be analysed separately before any "
            "program is treated as complete for the assembly.",
        ],
    }


def bbox_distance(a: Optional[List[float]], b: Optional[List[float]]) -> float:
    if not a or not b:
        return float("nan")
    return float(np.linalg.norm(
        np.array([(a[0] + a[3]) / 2, (a[1] + a[4]) / 2, (a[2] + a[5]) / 2])
        - np.array([(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2])))
