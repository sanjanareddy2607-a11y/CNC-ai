# src/m4_feature_grouper.py
import sys
import numpy as np
import torch
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from m1_cad_reader import load_step, get_faces, face_info
from m2_graph_builder import build_graph, to_pyg
from m3_predict import load_model, NAMES

STOCK = 24
HOLE_CLASSES = {1, 12}          # through hole, blind hole

# the six tool approach directions; +Z (from the top) is tried first
AXES = [("+Z", (0, 0, 1)), ("-Z", (0, 0, -1)), ("+X", (1, 0, 0)),
        ("-X", (-1, 0, 0)), ("+Y", (0, 1, 0)), ("-Y", (0, -1, 0))]
AXIS_INDEX = {"+X": 0, "-X": 0, "+Y": 1, "-Y": 1, "+Z": 2, "-Z": 2}


def predict_probs(model, g):
    data = to_pyg(g)
    with torch.no_grad():
        return torch.softmax(model(data), 1).numpy()


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def group_faces(pred, g):
    """Join neighbouring faces of the same class (not stock) if they meet at a
    concave or smooth edge. Returns a list of (class, [face numbers])."""
    n = len(pred)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ei, ea = g["edge_index"], g["edge_attr"]
    conv = ea[:, :3].argmax(1) if len(ea) else []      # 0 convex, 1 concave, 2 smooth
    for e in range(ei.shape[1]):
        a, b = int(ei[0, e]), int(ei[1, e])
        if pred[a] == pred[b] and pred[a] != STOCK and conv[e] != 0:
            parent[find(a)] = find(b)

    groups = {}
    for i in range(n):
        if pred[i] != STOCK:
            groups.setdefault(find(i), []).append(i)
    out = [(int(pred[c[0]]), sorted(c)) for c in groups.values()]
    out.sort(key=lambda t: t[1][0])
    return out


def bbox_of(face_list):
    box = Bnd_Box()
    for f in face_list:
        try:
            brepbndlib.AddOptimal(f, box, False, False)   # exact, no safety margin
        except Exception:
            brepbndlib.Add(f, box)
    return box.Get()                                       # x0,y0,z0,x1,y1,z1


def find_approach(infos):
    """Which direction does the tool come from? The 'floor' faces point along it and
    every other flat wall must be perpendicular to it."""
    planes = [i for i in infos if i["type"] == 0]
    cyls = [i for i in infos if i["type"] == 1]
    if cyls and not planes:                      # e.g. a through hole: just a cylinder
        d = cyls[0]["dir"]
        for key, v in AXES:
            if abs(_dot(d, v)) > 0.99:
                return "+Z" if key[1] == "Z" else key
        return None
    if cyls:                                     # cylinder plus floor (blind hole etc.)
        d = cyls[0]["dir"]
        for key, v in AXES:
            floor = [p for p in planes if _dot(p["dir"], v) > 0.99]
            if floor and abs(_dot(d, v)) > 0.99:
                return key
        return None
    for key, v in AXES:                          # only flat faces
        floor = [p for p in planes if _dot(p["dir"], v) > 0.99]
        others = [p for p in planes if _dot(p["dir"], v) <= 0.99]
        if floor and all(abs(_dot(p["dir"], v)) < 0.05 for p in others):
            return key
    return None


def extract_features(faces, probs, g):
    pred = probs.argmax(1)
    feats = []
    for label, comp in group_faces(pred, g):
        infos = [face_info(faces[i]) for i in comp]
        x0, y0, z0, x1, y1, z1 = bbox_of([faces[i] for i in comp])
        ext = [x1 - x0, y1 - y0, z1 - z0]
        centre = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]
        approach = find_approach(infos)
        f = {"class": label, "name": NAMES[label], "faces": comp,
             "approach": approach, "top_reachable": approach == "+Z",
             "confidence": float(np.mean(probs[comp, label])),
             "bbox": (x0, y0, z0, x1, y1, z1), "centre": centre}
        if approach is not None:
            k = AXIS_INDEX[approach]
            f["depth"] = ext[k]
            f["size"] = tuple(ext[i] for i in range(3) if i != k)
        cyl_r = [i["radius"] for i in infos if i["type"] == 1]
        if label in HOLE_CLASSES and cyl_r:
            f["diameter"] = 2 * cyl_r[0]
        feats.append(f)
    return feats


def print_features(feats):
    for n, f in enumerate(feats):
        line = (f"  feature {n}: {f['name']:24s} faces={f['faces']}  "
                f"approach={f['approach']}  conf={f['confidence']:.2f}")
        print(line)
        info = []
        if "diameter" in f:
            info.append(f"diameter={f['diameter']:.2f}")
        if "depth" in f:
            info.append(f"depth={f['depth']:.2f}")
        if "size" in f:
            info.append("size=%.2f x %.2f" % f["size"])
        info.append("centre=(%.2f, %.2f, %.2f)" % tuple(f["centre"]))
        print("             " + "  ".join(info))


if __name__ == "__main__":
    ckpt, paths = sys.argv[1], sys.argv[2:]
    model = load_model(ckpt)
    for path in paths:
        shape = load_step(path)
        _, faces = get_faces(shape)
        g = build_graph(shape)
        probs = predict_probs(model, g)
        feats = extract_features(faces, probs, g)
        print("\nFILE:", path, " faces:", len(faces), " features found:", len(feats))
        print_features(feats)