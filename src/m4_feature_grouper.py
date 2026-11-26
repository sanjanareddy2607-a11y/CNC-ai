# src/m4_feature_grouper.py   (v3: adds the O-ring overlapping-holes rule. UNTESTED.)
import sys
import numpy as np
import torch
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import GeomAbs_Cylinder
from m1_cad_reader import load_step, get_faces, face_info
from m2_graph_builder import build_graph, to_pyg
from m2c_canonical import canonical_axes
from m3_predict import load_model, NAMES, predict_probs as _predict_probs

STOCK = 24
OR_CLASS = 11                   # O-ring
BLIND_CLASS = 12                # blind hole
HOLE_CLASSES = {1, 12}          # through hole, blind hole

# the six tool approach directions; +Z (from the top) is tried first
AXES = [("+Z", (0, 0, 1)), ("-Z", (0, 0, -1)), ("+X", (1, 0, 0)),
        ("-X", (-1, 0, 0)), ("+Y", (0, 1, 0)), ("-Y", (0, -1, 0))]
AXIS_INDEX = {"+X": 0, "-X": 0, "+Y": 1, "-Y": 1, "+Z": 2, "-Z": 2}


def predict_probs(model, g, temperature=None):
    """Probabilities for one graph.

    Delegates to m3_predict.predict_probs so the checkpoint's face encoding and
    calibration temperature are always applied; a model trained on the
    frame-invariant vector cannot be fed world-coordinate features here.
    """
    return _predict_probs(model, g, temperature=temperature)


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
        # A vertical through hole is entered from +Z whatever sign its stored axis
        # carries: the sign only says how the face was built, not which side of the
        # part the tool can reach.
        if abs(_dot(d, (0.0, 0.0, 1.0))) > 0.99:
            return "+Z"
        for key, v in AXES:
            if key in ("+X", "-X", "+Y", "-Y") and abs(_dot(d, v)) > 0.99:
                return key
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


def cylinder_axis(face):
    """(point on the axis, axis direction, radius) of a cylindrical face, or None."""
    try:
        s = BRepAdaptor_Surface(face, True)
        if s.GetType() != GeomAbs_Cylinder:
            return None
        cyl = s.Cylinder()
        ax = cyl.Axis()
        p, d = ax.Location(), ax.Direction()
        return (p.X(), p.Y(), p.Z()), (d.X(), d.Y(), d.Z()), cyl.Radius()
    except Exception:
        return None


def _axis_clusters(cyls):
    """cyls: list of (face number, (point, direction, radius)).
    Groups cylinders that lie on the same axis line. Each cluster: [point, direction, [face numbers]]."""
    clusters = []
    for idx, (p, d, r) in cyls:
        for c in clusters:
            v = (p[0] - c[0][0], p[1] - c[0][1], p[2] - c[0][2])
            t = _dot(v, c[1])
            perp = (v[0] - t * c[1][0], v[1] - t * c[1][1], v[2] - t * c[1][2])
            if abs(_dot(d, c[1])) > 0.99 and (perp[0] ** 2 + perp[1] ** 2 + perp[2] ** 2) ** 0.5 < 0.05:
                c[2].append(idx)
                break
        else:
            clusters.append([p, d, [idx]])
    return clusters


def overlapping_blind_holes(comp, faces):
    """The O-ring rule: True if the group has 2 or more cylinders on DIFFERENT axes, all pointing the same
    way, plus a flat floor perpendicular to them. Only used for groups the model called O-ring (real
    O-rings in MFCAD++ never have 2+ axes: checked on 719 true groups)."""
    cyls = []
    for idx in comp:
        ax = cylinder_axis(faces[idx])
        if ax is not None:
            cyls.append((idx, ax))
    if len(cyls) < 2:
        return False
    d0 = cyls[0][1][1]
    if any(_dot(ax[1], d0) < 0.99 for _, ax in cyls):
        return False
    if len(_axis_clusters(cyls)) < 2:
        return False
    for idx in comp:
        inf = face_info(faces[idx])
        if inf["type"] == 0 and abs(_dot(inf["dir"], d0)) > 0.99:
            return True
    return False


def split_shared_floor(label, comp, faces):
    """Two overlapping blind holes of equal depth share ONE floor face, so group_faces glues them
    into one feature. Split such a hole group into one sub-group per distinct hole axis.
    Returns a list of (face list, cylinders_only_for_bbox)."""
    if label not in HOLE_CLASSES:
        return [(comp, False)]
    cyls = []
    for idx in comp:
        ax = cylinder_axis(faces[idx])
        if ax is not None:
            cyls.append((idx, ax))
    clusters = _axis_clusters(cyls)
    if len(clusters) < 2:
        return [(comp, False)]
    cyl_ids = {idx for idx, _ in cyls}
    others = [i for i in comp if i not in cyl_ids]
    return [(sorted(c[2] + others), True) for c in clusters]


def make_feature(label, sub, cyl_only, faces, probs, by_rule=False):
    infos = [face_info(faces[i]) for i in sub]
    box_ids = [i for i, inf in zip(sub, infos) if inf["type"] == 1] if cyl_only else sub
    x0, y0, z0, x1, y1, z1 = bbox_of([faces[i] for i in box_ids])
    ext = [x1 - x0, y1 - y0, z1 - z0]
    centre = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]
    approach = find_approach(infos)
    f = {"class": label, "name": NAMES[label], "faces": sub,
         "approach": approach, "top_reachable": approach == "+Z",
         "confidence": float(np.mean(probs[sub, label])),
         "bbox": (x0, y0, z0, x1, y1, z1), "centre": centre,
         "split_from_shared_floor": bool(cyl_only),
         "relabelled_by_rule": bool(by_rule)}
    if approach is not None:
        k = AXIS_INDEX[approach]
        f["depth"] = ext[k]
        f["size"] = tuple(ext[i] for i in range(3) if i != k)
    cyl_r = [i["radius"] for i in infos if i["type"] == 1]
    if label in HOLE_CLASSES and cyl_r:
        f["diameter"] = 2 * cyl_r[0]
    return f


def extract_features(faces, probs, g, use_or_rule=True):
    pred = probs.argmax(1)
    feats = []
    for label, comp in group_faces(pred, g):
        eff, by_rule = label, False
        if use_or_rule and label == OR_CLASS and overlapping_blind_holes(comp, faces):
            eff, by_rule = BLIND_CLASS, True          # overlapping blind holes, not an O-ring
        for sub, cyl_only in split_shared_floor(eff, comp, faces):
            feats.append(make_feature(eff, sub, cyl_only, faces, probs, by_rule))
    return feats


def print_features(feats):
    for n, f in enumerate(feats):
        line = (f"  feature {n}: {f['name']:24s} faces={f['faces']}  "
                f"approach={f['approach']}  conf={f['confidence']:.2f}"
                + ("  [relabelled by O-ring rule]" if f.get("relabelled_by_rule") else ""))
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
        g = canonical_axes(build_graph(shape))
        probs = predict_probs(model, g)
        feats = extract_features(faces, probs, g)
        print("\nFILE:", path, " faces:", len(faces), " features found:", len(feats))
        print_features(feats)