# src/m2_graph_builder.py
import os, sys, glob, json, math
import numpy as np
import torch
from torch_geometric.data import Data
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_REVERSED, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.TopoDS import topods
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from m1_cad_reader import load_step, get_faces, face_info

FLIP_CONVEXITY = False  # set True if a plain box shows concave edges (see test below)


def _onehot(i, n):
    v = [0.0] * n
    v[i] = 1.0
    return v


def _bbox_diag(shape):
    box = Bnd_Box()
    brepbndlib.Add(shape, box)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)


def _normal_at(face, edge, surf=None):
    """Outward surface normal of `face` at the middle of `edge`."""
    pcurve, first, last = BRep_Tool.CurveOnSurface(edge, face)
    mid = 0.5 * (first + last)
    uv = pcurve.Value(mid)
    surf = surf if surf is not None else BRepAdaptor_Surface(face)
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    surf.D1(uv.X(), uv.Y(), p, du, dv)
    n = du.Crossed(dv)
    if n.Magnitude() < 1e-9:
        return None
    n.Normalize()
    if face.Orientation() == TopAbs_REVERSED:
        n.Reverse()
    return n, mid


def _edge_attr(edge, f1, f2, f1_idx=None, f2_idx=None, edge_idx=None, cache=None):
    """Attribute of the directed edge f1 -> f2.

    `cache` (optional, shared by one build_graph call) removes the duplicated OCC
    queries: every face pair is visited once as (i, j) and once as (j, i), which
    re-evaluated the same surface normals, the same edge length and the same curve
    derivative. Cached values are the same objects the uncached code recomputed, so
    the resulting attributes are bit-identical.
    """
    def _norm_key(fi):
        return (edge_idx, fi)

    def _normal(face, fi):
        if cache is None:
            return _normal_at(face, edge)
        ck = _norm_key(fi)
        hit = cache["normals"].get(ck, "miss")
        if hit != "miss":
            return hit
        s = cache["surfaces"].get(fi)
        if s is None:
            s = BRepAdaptor_Surface(face)
            cache["surfaces"][fi] = s
        r = _normal_at(face, edge, s)
        cache["normals"][ck] = r
        return r

    r1 = _normal(f1, f1_idx)
    r2 = _normal(f2, f2_idx)
    if r1 is None or r2 is None:
        return None
    n1, mid = r1
    n2, _ = r2
    curve = BRepAdaptor_Curve(edge)
    p, t = gp_Pnt(), gp_Vec()
    curve.D1(mid, p, t)
    if t.Magnitude() < 1e-9:
        return None
    t.Normalize()
    if edge.Orientation() == TopAbs_REVERSED:
        t.Reverse()
    dot = max(-1.0, min(1.0, n1.Dot(n2)))
    angle = math.acos(dot)
    d1 = n1.Crossed(t)              # direction pointing into face 1
    val = n2.Dot(d1)
    if angle < math.radians(5):
        conv = 2                    # smooth
    else:
        conv = 0 if val < 0 else 1  # 0 = convex, 1 = concave
        if FLIP_CONVEXITY:
            conv = 1 - conv
    if cache is None:
        props = GProp_GProps()
        brepgprop.LinearProperties(edge, props)
        return conv, angle, props.Mass()
    length = cache["lengths"].get(edge_idx)
    if length is None:
        props = GProp_GProps()
        brepgprop.LinearProperties(edge, props)
        length = props.Mass()
        cache["lengths"][edge_idx] = length
    return conv, angle, length


def _face_solid_ids(shape, faces=None, fmap=None):
    """face index -> solid index, or None when the shape holds one solid.

    A compound with N solids used to normalise every face area by the area of
    the WHOLE compound, so each face's area fraction shrank by roughly 1/N and
    the face vectors left the distribution the model was trained on (single
    solids only). Normalising per solid makes each body look like the part it
    is. For a single solid the result is bit-identical to the old behaviour.
    """
    smap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_SOLID, smap)
    if smap.Extent() <= 1:
        return None
    if faces is None or fmap is None:
        fmap, faces = get_faces(shape)
    ids = [0] * len(faces)
    for si in range(1, smap.Extent() + 1):
        solid = topods.Solid(smap.FindKey(si))
        exp = TopExp_Explorer(solid, TopAbs_FACE)
        while exp.More():
            k = fmap.FindIndex(exp.Current())
            if 1 <= k <= len(faces):
                ids[k - 1] = si
            exp.Next()
    return ids


def build_graph(shape, face_infos=None):
    """Builds the B-Rep face adjacency graph.

    `face_infos` lets a caller that already measured the faces pass those dicts in:
    face_info() runs a surface-property integration per face, and the web pipeline
    used to pay for it twice (once for its own stage, once here) on every analysis.
    Passing the same dicts produces an identical graph.
    """
    fmap, faces = get_faces(shape)
    diag = _bbox_diag(shape)
    infos = face_infos if face_infos is not None else [face_info(f) for f in faces]
    total_area = sum(i["area"] for i in infos) or 1.0

    solid_ids = _face_solid_ids(shape, faces, fmap)
    if solid_ids is None:
        area_of = {0: total_area}
        face_solid = [0] * len(faces)
        normalisation = "global"
    else:
        face_solid = solid_ids
        area_of = {}
        for sid, inf in zip(solid_ids, infos):
            area_of[sid] = area_of.get(sid, 0.0) + inf["area"]
        normalisation = "per_solid"

    x = []
    for n, i in enumerate(infos):
        denom = area_of.get(face_solid[n]) or total_area
        x.append(_onehot(i["type"], 6) + [i["area"] / denom]
                 + list(i["dir"]) + [i["radius"] / diag])

    # Pass 1: for every edge, remember which faces use it (plain Python, no OCC lists)
    emap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_EDGE, emap)
    edge_faces = {}
    for i, face in enumerate(faces):
        seen = set()
        exp = TopExp_Explorer(face, TopAbs_EDGE)
        while exp.More():
            k = emap.FindIndex(exp.Current())
            exp.Next()
            if k not in seen:
                seen.add(k)
                edge_faces.setdefault(k, []).append(i)

    # Pass 2: make one graph line for every pair of faces that share an edge
    src, dst, eattr = [], [], []
    cache = {"normals": {}, "lengths": {}, "surfaces": {}}
    for i, face in enumerate(faces):
        exp = TopExp_Explorer(face, TopAbs_EDGE)
        while exp.More():
            edge = topods.Edge(exp.Current())
            exp.Next()
            if BRep_Tool.Degenerated(edge):
                continue
            k = emap.FindIndex(edge)
            others = [j for j in edge_faces.get(k, []) if j != i]
            if len(others) != 1:
                continue  # seam edges and unusual edges
            j = others[0]
            res = _edge_attr(edge, face, faces[j], f1_idx=i, f2_idx=j,
                             edge_idx=k, cache=cache)
            if res is None:
                continue
            conv, angle, length = res
            src.append(i)
            dst.append(j)
            eattr.append(_onehot(conv, 3) + [angle / math.pi, length / diag])

    return {
        "x": np.array(x, dtype=np.float32),
        "edge_index": np.array([src, dst], dtype=np.int64),
        "edge_attr": np.array(eattr, dtype=np.float32).reshape(-1, 5),
        "n_faces": len(faces),
        "solid_of_face": face_solid,
        "area_normalisation": normalisation,
    }


def to_pyg(g, labels=None):
    data = Data(x=torch.tensor(g["x"]),
                edge_index=torch.tensor(g["edge_index"]),
                edge_attr=torch.tensor(g["edge_attr"]))
    if labels is not None:
        data.y = torch.tensor(labels, dtype=torch.long)
    return data


def load_labels(path):
    """ASSUMPTION: one label per face, in the same order as the faces.
    Accepts .json (a list) or .txt (one integer per line). Adapt after
    looking at your downloaded dataset."""
    if path.endswith(".json"):
        with open(path) as f:
            obj = json.load(f)
        return list(obj) if isinstance(obj, list) else list(obj.values())
    with open(path) as f:
        return [int(l.strip()) for l in f if l.strip()]


if __name__ == "__main__":
    # Test mode: python src/m2_graph_builder.py data/raw/part1_block.step
    # Dataset mode: python src/m2_graph_builder.py STEP_DIR LABEL_DIR OUT_DIR
    if len(sys.argv) == 2:
        g = build_graph(load_step(sys.argv[1]))
        conv = g["edge_attr"][:, :3].argmax(1)
        print("faces:", g["n_faces"], "directed edges:", g["edge_index"].shape[1])
        print("convex:", (conv == 0).sum(), "concave:", (conv == 1).sum(),
              "smooth:", (conv == 2).sum())
    else:
        step_dir, label_dir, out_dir = sys.argv[1:4]
        os.makedirs(out_dir, exist_ok=True)
        files = sorted(glob.glob(os.path.join(step_dir, "*.st*p")))
        ok = bad = 0
        for fp in files:
            stem = os.path.splitext(os.path.basename(fp))[0]
            lab = None
            for ext in (".json", ".txt"):
                cand = os.path.join(label_dir, stem + ext)
                if os.path.exists(cand):
                    lab = load_labels(cand)
            try:
                g = build_graph(load_step(fp))
                if lab is not None and len(lab) != g["n_faces"]:
                    raise ValueError("label count mismatch")
                torch.save(to_pyg(g, lab), os.path.join(out_dir, stem + ".pt"))
                ok += 1
            except Exception as e:
                bad += 1
                print("skip", stem, e)
        print("done. ok =", ok, "skipped =", bad)