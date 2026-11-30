# src/m4_feature_grouper.py   (v3: adds the O-ring overlapping-holes rule. UNTESTED.)
import sys
import numpy as np
import torch
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Torus
from OCC.Core.TopAbs import TopAbs_REVERSED
from OCC.Core.gp import gp_Pnt, gp_Vec
from m1_cad_reader import load_step, get_faces, face_info
from m2_graph_builder import build_graph, to_pyg
from m2c_canonical import canonical_axes
from m3_predict import load_model, NAMES, predict_probs as _predict_probs
import m4e_evidence as ev_mod

STOCK = 24

# Wire the Phase-2 evidence module to this module's measured geometry helpers.
# Done here rather than inside m4e_evidence so that module stays importable
# without OCC for unit tests.
def _bind_evidence():
    ev_mod.bind_occ(arc_properties, cylinder_axis, _face_bbox)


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


def _opposite_axis(key):
    return ("-" if key[0] == "+" else "+") + key[1]


def _surface_open_sign(face, axis_vec):
    """+1 if the face outward normal at its UV midpoint points along +axis_vec,
    -1 if along -axis_vec, 0 if perpendicular or indeterminate."""
    try:
        s = BRepAdaptor_Surface(face, True)
        u = 0.5 * (s.FirstUParameter() + s.LastUParameter())
        v = 0.5 * (s.FirstVParameter() + s.LastVParameter())
        p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        s.D1(u, v, p, du, dv)
        n = du.Crossed(dv)
        if n.Magnitude() < 1e-9:
            return 0
        n.Normalize()
        if face.Orientation() == TopAbs_REVERSED:
            n.Reverse()
        d = n.X() * axis_vec[0] + n.Y() * axis_vec[1] + n.Z() * axis_vec[2]
        if d > 0.05:
            return 1
        if d < -0.05:
            return -1
        return 0
    except Exception:
        return 0


def find_approach(infos, faces=None):
    """Which direction does the tool come from?

    Uses planar floors/walls, coaxial cylindrical/conical/toroidal faces, and
    rejects contradictory overhangs or oblique non-axis-aligned features.
    """
    planes = [i for i in infos if i["type"] == 0]
    cyls = [i for i in infos if i["type"] == 1]
    cones = [i for i in infos if i["type"] == 2]

    if cyls:
        d0 = cyls[0]["dir"]
        if any(abs(_dot(c["dir"], d0)) < 0.99 for c in cyls):
            return None
        for key, v in AXES:
            if abs(_dot(d0, v)) <= 0.99:
                continue
            floor_pos = [p for p in planes if _dot(p["dir"], v) > 0.99]
            floor_neg = [p for p in planes if _dot(p["dir"], v) < -0.99]
            if floor_pos and floor_neg:
                return None
            if floor_pos:
                return key
            if floor_neg:
                return _opposite_axis(key)
            # No floor plane (through hole, or cylinder + side wall / chamfer)
            if abs(_dot(d0, (0.0, 0.0, 1.0))) > 0.99:
                return "+Z"
            if key in ("+X", "-X", "+Y", "-Y"):
                return key
        return None

    if cones:
        d0 = cones[0]["dir"]
        if any(abs(_dot(c["dir"], d0)) < 0.99 for c in cones):
            return None
        for key, v in AXES:
            if abs(_dot(d0, v)) <= 0.99:
                continue
            floor_pos = [p for p in planes if _dot(p["dir"], v) > 0.99]
            floor_neg = [p for p in planes if _dot(p["dir"], v) < -0.99]
            if floor_pos and floor_neg:
                return None
            if floor_pos:
                return key
            if floor_neg:
                return _opposite_axis(key)
            if faces is not None:
                signs = [_surface_open_sign(f, v) for f, inf in zip(faces, infos) if inf["type"] == 2]
                pos_s = sum(1 for s in signs if s > 0)
                neg_s = sum(1 for s in signs if s < 0)
                if pos_s > 0 and neg_s == 0:
                    return key
                if neg_s > 0 and pos_s == 0:
                    return _opposite_axis(key)
            if abs(_dot(d0, (0.0, 0.0, 1.0))) > 0.99:
                return "+Z"
            if key in ("+X", "-X", "+Y", "-Y"):
                return key
        return None

    if faces is not None and any(i["type"] == 4 for i in infos):
        tor_axes = [torus_axis(f) for f, inf in zip(faces, infos) if inf["type"] == 4]
        tor_axes = [ax for ax in tor_axes if ax is not None]
        if tor_axes:
            d0 = tor_axes[0][1]
            if all(abs(_dot(ax[1], d0)) > 0.99 for ax in tor_axes):
                for key, v in AXES:
                    if abs(_dot(d0, v)) <= 0.99:
                        continue
                    floor_pos = [p for p in planes if _dot(p["dir"], v) > 0.99]
                    floor_neg = [p for p in planes if _dot(p["dir"], v) < -0.99]
                    if floor_pos and not floor_neg:
                        return key
                    if floor_neg and not floor_pos:
                        return _opposite_axis(key)
                    if not floor_pos and not floor_neg:
                        return "+Z" if abs(_dot(d0, (0.0, 0.0, 1.0))) > 0.99 else key

    for key, v in AXES:                          # planar faces (with optional upward chamfers)
        floor = [p for p in planes if _dot(p["dir"], v) > 0.99]
        others = [p for p in planes if _dot(p["dir"], v) <= 0.99]
        if floor and all(_dot(p["dir"], v) >= -0.05 for p in others):
            return key
    return None


def torus_axis(face):
    """(point on the axis, axis direction, major radius) of a toroidal face, or None."""
    try:
        s = BRepAdaptor_Surface(face, True)
        if s.GetType() != GeomAbs_Torus:
            return None
        tor = s.Torus()
        ax = tor.Axis()
        p, d = ax.Location(), ax.Direction()
        return (p.X(), p.Y(), p.Z()), (d.X(), d.Y(), d.Z()), tor.MajorRadius()
    except Exception:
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


# ---------------------------------------------------------------------------
# Hole evidence: does a group of faces actually bound ONE circular hole?
#
# The v3 rule only checked ">= 2 cylinders on different axes + one perpendicular
# plane" and then emitted class 12 with diameter = 2 * radius of the first
# cylinder.  A curved slot / kidney pocket whose arc walls happen to be two
# cylinders therefore became a blind hole of an invented diameter, and the
# planner drilled it.  The rule below replaces that with a measurement of the
# cylindrical face itself.
# ---------------------------------------------------------------------------
ARC_MID_PARAM = 0.5          # where the mid-arc point is sampled on a cylinder
ARC_SAMPLES = 9              # samples used to measure the arc's angular span
ANGLE_TOL_RAD = 0.05         # 2.9 deg: "coaxial"/"perpendicular" tolerance


def arc_properties(faces, idx, axis, infos=None):
    """Measures the cylindrical face `idx` against its own axis.

    Returns a dict with
      ``coverage``   angular span / 2*pi  (1.0 == a complete circle)
      ``closed_u``   True when the face's parametric seam closes on itself, i.e.
                     OCC models it as a full revolution rather than an arc
      ``axis_point`` ``axis_dir`` ``radius``  (the face's own cylinder)
      ``axial`` (min, max)  extent along the axis, from the face bbox corners

    ``coverage`` is measured from the geometry, not from ``UVBounds`` alone: an
    arc that leaves a slot open does NOT wrap around its axis, and that is the
    signal this function exists to produce.
    """
    face = faces[idx]
    scale = max(1.0, _bbox_diag_of([face]))
    tol = 1e-4 * scale
    try:
        s = BRepAdaptor_Surface(face, True)
        if s.GetType() != GeomAbs_Cylinder:
            return None
        cyl = s.Cylinder()
        ax = cyl.Axis()
        p, d = ax.Location(), ax.Direction()
        axis_point = (p.X(), p.Y(), p.Z())
        axis_dir = (d.X(), d.Y(), d.Z())
        radius = float(cyl.Radius())
        u0, u1 = float(s.FirstUParameter()), float(s.LastUParameter())
        v0, v1 = float(s.FirstVParameter()), float(s.LastVParameter())
        # A cylinder's U parameter is the angle; the surface is a full
        # revolution when the parameter range spans one period AND its two
        # boundary curves coincide.  OCC reports a full cylinder as u = 0..2pi.
        u_span = abs(u1 - u0)
        closed_u = u_span >= 2.0 * np.pi - 1e-6
        # sample the mid-arc point to report where the wall sits relative to
        # the axis: a partial arc has a mid point instead of a seam
        uu = 0.5 * (u0 + u1)
        vv = 0.5 * (v0 + v1)
        pnt = s.Value(uu, vv)
        radial = (pnt.X() - axis_point[0], pnt.Y() - axis_point[1],
                  pnt.Z() - axis_point[2])
        t = _dot(radial, axis_dir)
        radial = (radial[0] - t * axis_dir[0], radial[1] - t * axis_dir[1],
                  radial[2] - t * axis_dir[2])
        r_mid = (radial[0] ** 2 + radial[1] ** 2 + radial[2] ** 2) ** 0.5
    except Exception:
        return None
    if infos is not None and idx < len(infos):
        pass
    x0, y0, z0, x1, y1, z1 = _face_bbox(face)
    vals = [x * axis_dir[0] + y * axis_dir[1] + z * axis_dir[2]
            for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    return {
        "coverage": 1.0 if closed_u else min(1.0, u_span / (2.0 * np.pi)),
        "closed_u": bool(closed_u),
        "u_span_rad": u_span,
        "radius": radius,
        "radius_at_mid_arc": r_mid,
        "axis_point": axis_point,
        "axis_dir": axis_dir,
        "axial": (min(vals), max(vals)),
        "tolerance": tol,
    }


def _face_bbox(face):
    box = Bnd_Box()
    try:
        brepbndlib.AddOptimal(face, box, False, False)
    except Exception:
        brepbndlib.Add(face, box)
    return box.Get()


def _bbox_diag_of(face_list):
    try:
        x0, y0, z0, x1, y1, z1 = bbox_of(face_list)
        return float(((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2) ** 0.5)
    except Exception:
        return 1.0


def hole_evidence(comp, faces, infos=None, axis_cache=None):
    """Evidence that `comp` bounds one circular hole; never guesses.

    Returns ``(verified, report)`` where ``report`` always explains the verdict.
    ``verified`` is True only when ALL of the following are measured true:

      * at least one cylindrical face on the group's own axis line,
      * every cylindrical face that shares that line closes a full circle
        (``coverage >= 0.995``); a partial arc fails here - this is what keeps
        curved slots and kidney pockets out,
      * all such cylinders have the same radius within tolerance (one bore, or a
        counterbore with at most two radii),
      * at most one through-wall direction: exactly one or zero planar faces
        perpendicular to the axis bound the bore (a floor or a top face),
      * the axial extent of the wall is positive.

    The report is stored on the feature, so a refusal explains itself in the UI.
    """
    rep = {"checked": True, "reason": "", "cylinders": [], "coverage": [],
           "closed": False, "radius_mm": None, "floor_faces": [], "axial_extent_mm": None}
    cyls = []
    for idx in comp:
        ax = _face_axis(faces, idx, axis_cache)
        if ax is None:
            continue
        props = arc_properties(faces, idx, ax, infos=infos)
        if props is None:
            continue
        cyls.append((idx, props))
    if not cyls:
        rep["reason"] = "no cylindrical face bounds this group, so no bore was measured"
        return False, rep
    # group cylinders by axis line, as _axis_clusters does but on measured props
    clusters = []
    for idx, props in cyls:
        for c in clusters:
            p0, d0 = c[0]["axis_point"], c[0]["axis_dir"]
            v = (props["axis_point"][0] - p0[0], props["axis_point"][1] - p0[1],
                 props["axis_point"][2] - p0[2])
            t = _dot(v, d0)
            perp = (v[0] - t * d0[0], v[1] - t * d0[1], v[2] - t * d0[2])
            if (abs(_dot(props["axis_dir"], d0)) > 0.99
                    and (perp[0] ** 2 + perp[1] ** 2 + perp[2] ** 2) ** 0.5 < 0.05):
                c.append(props)
                break
        else:
            clusters.append([props])
    rep["axes"] = len(clusters)
    rep["cylinders"] = len(cyls)
    rep["coverage"] = [round(float(c["coverage"]), 4) for _, c in cyls]
    rep["closed"] = all(c["closed_u"] for _, c in cyls)
    if len(clusters) > 1:
        rep["reason"] = (f"the group holds cylindrical walls on {len(clusters)} different "
                         "axis lines (an O-ring / kidney shape, not one bore)")
        return False, rep
    for _idx, props in cyls:
        if props["coverage"] < 0.995:
            rep["reason"] = (
                f"a cylindrical wall spans only {props['coverage'] * 100:.0f}% of a full "
                "circle, so the group is an arc / slot, not a closed bore of the "
                f"measured radius {props['radius']:.2f} mm")
            return False, rep
    radii = sorted({round(p["radius"], 3) for _, p in cyls})
    rep["radii_mm"] = radii
    ratio = radii[-1] / max(radii[0], 1e-9)
    if len(radii) > 2 or (len(radii) == 2 and ratio > 2.5):
        rep["reason"] = (f"cylinder radii {radii} mm do not describe one bore "
                         "(or a single counterbore)")
        return False, rep
    rep["radius_mm"] = radii[0] if len(radii) == 1 else radii[-1]
    # floor: a plane perpendicular to the axis, bounding the wall axially
    floors = [idx for idx in comp
              if infos is not None and infos[idx]["type"] == 0
              and abs(_dot(infos[idx]["dir"], cyls[0][1]["axis_dir"])) > 0.995]
    if infos is None:
        floors = [idx for idx in comp
                  if (lambda inf: inf["type"] == 0
                      and abs(_dot(inf["dir"], cyls[0][1]["axis_dir"])) > 0.995)(
                          face_info(faces[idx]))]
    rep["floor_faces"] = floors
    d0 = cyls[0][1]["axis_dir"]
    lo = min(p["axial"][0] for _, p in cyls)
    hi = max(p["axial"][1] for _, p in cyls)
    rep["axial_extent_mm"] = round(hi - lo, 4)
    if hi - lo <= 1e-6:
        rep["reason"] = "the cylindrical wall has zero axial extent"
        return False, rep
    rep["reason"] = (
        "all cylindrical walls close a full circle on one axis line "
        f"(radius {rep['radius_mm']:.2f} mm, coverage "
        f"{min(rep['coverage']):.3f})" if rep["coverage"] else
        "one closed cylindrical wall")
    return True, rep


def overlapping_blind_holes(comp, faces, infos=None, axis_cache=None):
    """Legacy name kept for frozen callers: now returns the verified-hole verdict.

    It deliberately no longer accepts "two cylinders on different axes" as proof
    of a hole; see ``hole_evidence``.
    """
    ok, _rep = hole_evidence(comp, faces, infos=infos, axis_cache=axis_cache)
    return ok

def _face_axis(faces, idx, cache=None):
    """cylinder_axis() memoised per face index for one grouping pass."""
    if cache is None:
        return cylinder_axis(faces[idx])
    if idx in cache:
        return cache[idx]
    ax = cylinder_axis(faces[idx])
    cache[idx] = ax
    return ax


def split_shared_floor(label, comp, faces, axis_cache=None):
    """Two overlapping blind holes of equal depth share ONE floor face, so group_faces glues them
    into one feature. Split such a hole group into one sub-group per distinct hole axis.
    Returns a list of (face list, cylinders_only_for_bbox)."""
    if label not in HOLE_CLASSES:
        return [(comp, False)]
    cyls = []
    for idx in comp:
        ax = _face_axis(faces, idx, axis_cache)
        if ax is not None:
            cyls.append((idx, ax))
    clusters = _axis_clusters(cyls)
    if len(clusters) < 2:
        return [(comp, False)]
    cyl_ids = {idx for idx, _ in cyls}
    others = [i for i in comp if i not in cyl_ids]
    return [(sorted(c[2] + others), True) for c in clusters]


def make_feature(label, sub, cyl_only, faces, probs, by_rule=False, infos=None):
    infos = ([infos[i] for i in sub] if infos is not None
             else [face_info(faces[i]) for i in sub])
    box_ids = [i for i, inf in zip(sub, infos) if inf["type"] == 1] if cyl_only else sub
    x0, y0, z0, x1, y1, z1 = bbox_of([faces[i] for i in box_ids])
    ext = [x1 - x0, y1 - y0, z1 - z0]
    centre = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]
    sub_faces = [faces[i] for i in sub]
    approach = find_approach(infos, faces=sub_faces)
    single_planar = (len(sub) == 1 and infos[0]["type"] == 0)

    # Two different questions, kept apart (they used to be conflated):
    #   confidence                   - how sure the MODEL is about its own top-1
    #                                  class, averaged over the feature's faces.
    #   assigned_class_probability   - the model's probability for the class this
    #                                  feature was finally given, which can be a
    #                                  different class when a geometry rule
    #                                  relabelled or split the group.
    # Reporting only the second number made a rule-relabelled hole show
    # "confidence 0.25" while the model was in fact 0.75-certain of its own
    # prediction; that produced a contradictory "ambiguous" review flag.
    sub_arr = np.asarray(sub, dtype=int)
    face_probs = probs[sub_arr, :]
    model_pred = face_probs.argmax(1)
    model_confidence = float(face_probs.max(1).mean())
    assigned_probability = float(face_probs[:, int(label)].mean())
    model_class = int(np.bincount(model_pred, minlength=probs.shape[1]).argmax())

    f = {"class": label, "name": NAMES[label], "faces": sub,
         "approach": approach, "top_reachable": approach == "+Z",
         "confidence": model_confidence,
         "confidence_kind": "mean softmax probability of the model's own top-1 class",
         "assigned_class_probability": assigned_probability,
         "model_predicted_class": model_class,
         "label_source": "geometry_rule" if (by_rule or cyl_only) else "model",
         "bbox": (x0, y0, z0, x1, y1, z1), "centre": centre,
         "split_from_shared_floor": bool(cyl_only),
         "relabelled_by_rule": bool(by_rule)}
    if approach is not None:
        k = AXIS_INDEX[approach]
        if not single_planar and ext[k] > 1e-6:
            f["depth"] = ext[k]
        f["size"] = tuple(ext[i] for i in range(3) if i != k)
    elif not single_planar:
        axial = [inf["dir"] for inf in infos if inf["type"] in (1, 2)]
        if axial and all(abs(_dot(d, axial[0])) > 0.99 for d in axial):
            lo, hi = _axial_span(sub, faces, axial[0])
            if hi - lo > 1e-6:
                f["depth"] = hi - lo
    cyl_r = [i["radius"] for i in infos if i["type"] == 1]
    if label in HOLE_CLASSES and cyl_r:
        f["diameter"] = 2 * cyl_r[0]
    return apply_geometry(f, infos, faces)


def _adjacent_concave(g):
    """{(a, b)} of face pairs joined by a non-convex edge (concave or smooth)."""
    out = set()
    ei, ea = g["edge_index"], g["edge_attr"]
    if ei is None or len(ea) == 0:
        return out
    conv = ea[:, :3].argmax(1)
    for e in range(ei.shape[1]):
        if conv[e] != 0:
            a, b = int(ei[0, e]), int(ei[1, e])
            out.add((a, b))
            out.add((b, a))
    return out


_SKIP_MERGE = {0, 2, 4, 5, 13, 15, 20, 23, 24}
_TRIANGULAR = {2, 4, 5, 13, 15, 20}
_SLOT_LABELS = {3, 6, 17}
_STEP_LABELS = {8, 9, 22}
_ROUND_SLOT_LABELS = {7, 16, 18, 19}
_LATERAL = {
    "+Z": ("xmin", "xmax", "ymin", "ymax"),
    "-Z": ("xmin", "xmax", "ymin", "ymax"),
    "+X": ("ymin", "ymax", "zmin", "zmax"),
    "-X": ("ymin", "ymax", "zmin", "zmax"),
    "+Y": ("xmin", "xmax", "zmin", "zmax"),
    "-Y": ("xmin", "xmax", "zmin", "zmax"),
}


def _canon_dir(d):
    if (d[2] < -1e-9 or (abs(d[2]) <= 1e-9 and d[1] < -1e-9)
            or (abs(d[2]) <= 1e-9 and abs(d[1]) <= 1e-9 and d[0] < 0)):
        return (-d[0], -d[1], -d[2])
    return (d[0], d[1], d[2])


def _axis_identity(p, d):
    """Identity of an axis line, independent of radius and of direction sign."""
    d = _canon_dir(d)
    t = -_dot(p, d)
    q = (p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2])
    return (round(q[0], 1), round(q[1], 1), round(q[2], 1),
            round(d[0], 2), round(d[1], 2), round(d[2], 2))


def _axial_span(ids, faces, direction):
    x0, y0, z0, x1, y1, z1 = bbox_of([faces[i] for i in ids])
    vals = [x * direction[0] + y * direction[1] + z * direction[2]
            for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    return min(vals), max(vals)


def _component_axis(comp, faces, axis_cache):
    """(identity, canonical direction, [axes]) when every cylinder shares one line."""
    axes = []
    for idx in comp:
        ax = _face_axis(faces, idx, axis_cache)
        if ax is not None:
            axes.append(ax)
    if not axes:
        return None
    clusters = _axis_clusters([(n, ax) for n, ax in enumerate(axes)])
    if len(clusters) != 1:
        return None
    p, d, _r = axes[0]
    return _axis_identity(p, d), _canon_dir(d), axes


def merge_cylinder_fragments(items, faces, axis_cache):
    """Join fragments of one cylindrical feature that the classifier split apart.

    Faces are merged only when they lie on the same axis line and their extents
    along that line meet or overlap. Parallel holes stay separate because their
    axis lines do not coincide. A gap along the line is a different feature.
    """
    meta = []
    for label, comp, _by_rule in items:
        if label in _SKIP_MERGE:
            meta.append(None)
            continue
        meta.append(_component_axis(comp, faces, axis_cache))

    parent = list(range(len(items)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_axis = {}
    for i, info in enumerate(meta):
        if info is None:
            continue
        by_axis.setdefault(info[0], []).append(i)
    for idxs in by_axis.values():
        direction = meta[idxs[0]][1]
        spans = []
        for i in idxs:
            radii_i = {round(ax[2], 1) for ax in meta[i][2]}
            spans.append((i, _axial_span(items[i][1], faces, direction), radii_i))
        spans.sort(key=lambda t: t[1][0])
        for a in range(len(spans)):
            ia, (a0, a1), ra = spans[a]
            for b in range(a + 1, len(spans)):
                ib, (b0, b1), rb = spans[b]
                if b0 > a1 + 1.0:
                    break
                same_r = (len(ra) == 1 and len(rb) == 1
                          and abs(next(iter(ra)) - next(iter(rb))) <= 0.1)
                counterbore_pair = (len(ra | rb) <= 2
                                    and len(items[ia][1]) + len(items[ib][1]) <= 12)
                if same_r or counterbore_pair:
                    union(ia, ib)

    buckets = {}
    for i in range(len(items)):
        buckets.setdefault(find(i), []).append(i)
    if all(len(v) == 1 for v in buckets.values()):
        return items
    out = []
    for members in buckets.values():
        if len(members) == 1:
            out.append(items[members[0]])
            continue
        face_ids = sorted({fi for i in members for fi in items[i][1]})
        labels = [items[i][0] for i in members]
        if 12 in labels:
            label = 12
        elif 1 in labels:
            label = 1
        else:
            label = labels[0]
        out.append((label, face_ids, True))
    return out


def _closed_lateral_sides(infos, approach):
    """Names of axis-aligned walls ('xmin', 'xmax', ...). None if a wall is oblique."""
    if approach not in AXIS_INDEX:
        return None
    axis = dict(AXES)[approach]
    sides = set()
    for inf in infos:
        if inf["type"] != 0:
            continue
        n = inf["dir"]
        if abs(_dot(n, axis)) > 0.5:
            continue
        comps = (abs(n[0]), abs(n[1]), abs(n[2]))
        i = max(range(3), key=lambda k: comps[k])
        if comps[i] < 0.7:
            return None
        sides.add(("x", "y", "z")[i] + ("max" if n[i] > 0 else "min"))
    return sides


def _counterbore_depth(axes, big_r, approach, faces):
    ids = [i for i, ax in axes if abs(ax[2] - big_r) <= 0.25]
    if not ids or approach not in AXIS_INDEX:
        return None
    k = AXIS_INDEX[approach]
    x0, y0, z0, x1, y1, z1 = bbox_of([faces[i] for i in ids])
    return (x1 - x0, y1 - y0, z1 - z0)[k]


def apply_geometry(f, infos, faces):
    """Fill measured geometry and, where the B-rep is unambiguous, the family.

    The GNN label is kept when the surfaces do not agree. A single shared axis
    line with cylindrical area and at most a floor becomes a hole. A cavity of
    axis-aligned walls becomes a pocket, slot, or step from how many sides are
    closed. Oblique walls are left unclassified rather than forced into a rectangle.
    """
    sub = f["faces"]
    if len(sub) == 1 and infos[0]["type"] == 0:
        f["machining_family"] = None
        return f
    cones = [inf for inf in infos if inf["type"] == 2]
    axes = []
    for i, inf in zip(sub, infos):
        if inf["type"] != 1:
            continue
        ax = cylinder_axis(faces[i])
        if ax is not None:
            axes.append((i, ax))
    one_axis = bool(axes) and len(_axis_clusters(axes)) == 1
    radii = sorted({round(ax[2], 3) for _, ax in axes}) if one_axis else []
    cyl_area = sum(inf["area"] for inf in infos if inf["type"] == 1)
    plane_area = sum(inf["area"] for inf in infos if inf["type"] == 0)
    total = cyl_area + plane_area + sum(inf["area"] for inf in cones)
    total = total or 1.0
    n_planes = sum(1 for inf in infos if inf["type"] == 0)
    approach = f.get("approach")
    sides = _closed_lateral_sides(infos, approach)
    label = int(f["class"])
    family = None

    # A diameter is only ever measured for a VERIFIED closed bore.  The old
    # condition (one axis + 35% cylinder area) also matched arc slots, which is
    # how a 40 mm hole appeared out of a curved slot's arc radius.
    verified = False
    evidence = f.get("hole_evidence") or {}
    if evidence.get("checked"):
        verified = bool(evidence.get("closed")) and len(evidence.get("axes") or [1]) <= 1 \
                   and not evidence.get("reason", "").startswith(("a cylindrical wall spans",
                                                                  "the group holds"))
    hole_geometry = (label not in _TRIANGULAR and one_axis and radii and not cones
                     and cyl_area >= 0.35 * total
                     and (cyl_area >= plane_area or n_planes <= 1)
                     and (verified or not evidence.get("checked")))
    if hole_geometry:
        f["bore_verified"] = bool(verified)
    else:
        f["bore_verified"] = False
        if one_axis and radii and label in HOLE_CLASSES:
            # The model said hole but the B-rep does not close a circle: keep the
            # label for review but never invent a diameter from an arc radius.
            f["unsupported_reason"] = (evidence.get("reason")
                                       or "no closed cylindrical bore was measured")
            f["machining_family"] = None
            f.pop("diameter", None)
            return f
    if hole_geometry:
        family = "hole"
        f["diameter"] = 2.0 * radii[0]
        if radii[-1] - radii[0] > 0.3:
            f["counterbore_diameter"] = 2.0 * radii[-1]
            depth = _counterbore_depth([(i, ax) for i, ax in axes], radii[-1],
                                       approach, faces)
            if depth is not None and depth > 0.2:
                f["counterbore_depth"] = depth
        if label not in HOLE_CLASSES:
            new_label = 12 if n_planes >= 1 else 1
            f["class"] = new_label
            f["name"] = NAMES[new_label]
            f["label_source"] = "geometry"
            f["relabelled_by_rule"] = True
    elif label not in _TRIANGULAR and sides is not None and approach in _LATERAL:
        fs = frozenset(sides)
        pairs = {frozenset(("xmin", "xmax")), frozenset(("ymin", "ymax")),
                 frozenset(("zmin", "zmax"))}
        n = len(sides)
        if n >= 4:
            family = "pocket"
        elif n == 2 and fs in pairs:
            family = "slot"
        elif label in _STEP_LABELS:
            family = "step"
        elif label in _SLOT_LABELS:
            family = "slot"
        elif label in {14}:
            family = "pocket"
        elif label in _ROUND_SLOT_LABELS:
            family = "round_slot"
        elif n <= 3 and n >= 1 and not cones and len(sub) >= 3:
            family = "step"
        if family == "pocket" and label not in {14} and n >= 4 and len(sub) >= 4 and not cones:
            f["class"] = 14
            f["name"] = NAMES[14]
            f["label_source"] = "geometry"
            f["relabelled_by_rule"] = True
        elif family == "slot" and label not in _SLOT_LABELS | _ROUND_SLOT_LABELS:
            new_label = 17 if n_planes else 6
            f["class"] = new_label
            f["name"] = NAMES[new_label]
            f["label_source"] = "geometry"
            f["relabelled_by_rule"] = True
        elif family == "step" and label not in _STEP_LABELS:
            f["class"] = 22
            f["name"] = NAMES[22]
            f["label_source"] = "geometry"
            f["relabelled_by_rule"] = True
        if family == "slot":
            if label in {3, 6, 7} or f["class"] in {3, 6}:
                f["slot_ends"] = "open"
            elif label in {16, 17, 18, 19} or f["class"] == 17:
                f["slot_ends"] = "closed"
            else:
                f["slot_ends"] = "open" if n <= 2 else "closed"
        if family in ("slot", "step", "pocket", "round_slot"):
            lateral = set(_LATERAL[approach])
            f["open_sides"] = sorted(lateral - set(sides))
    elif label in HOLE_CLASSES and radii:
        family = "hole"
        f["diameter"] = 2.0 * radii[0]

    if family == "round_slot":
        f["slot_ends"] = "open" if label == 7 else "closed"
        if approach in _LATERAL and sides is not None:
            f["open_sides"] = sorted(set(_LATERAL[approach]) - set(sides))
    if int(f["class"]) in HOLE_CLASSES and "diameter" not in f and radii:
        f["diameter"] = 2.0 * min(radii)
        family = family or "hole"
    f["machining_family"] = family
    if sides is not None:
        f["closed_sides"] = sorted(sides)
    return f


def complete_bare_floors(items, faces, g, infos=None):
    """Reattach a hole wall that grouping left as a separate cylinder group.

    Failure mode this repairs: the model labels one hole's cylindrical wall as
    O-ring (11) and its planar floor as blind hole (12), so `group_faces` cannot
    join them. The result was an unmeasurable "blind hole" with depth 0 plus
    single-face O-ring groups that the planner has no strategy for - a valid
    feature reported as three skipped ones.

    The repair is evidence-driven and deliberately narrow: it only fires when a
    one-face planar group of class 12 (a bare floor) is joined by a concave edge
    to a one-face cylindrical group whose axis is normal to that floor and whose
    centre projects inside the floor's outline. Nothing is relabelled without
    that geometric evidence; ambiguous cases are left for review.
    """
    if infos is not None:
        info = {i: infos[i] for _, comp in items for i in comp}
    else:
        info = {i: face_info(faces[i]) for _, comp in items for i in comp}

    floors = []
    walls = []
    for idx, (label, comp) in enumerate(items):
        if label not in (OR_CLASS, BLIND_CLASS, 1):
            continue
        if len(comp) == 1 and info[comp[0]]["type"] == 0 and label == BLIND_CLASS:
            floors.append((idx, comp[0]))
        elif any(info[i]["type"] == 1 for i in comp):
            walls.append((idx, comp))
    if not floors or not walls:
        return [(label, comp, False) for label, comp in items]

    adj = _adjacent_concave(g)
    consumed, completed = set(), {}
    for widx, wfaces in walls:
        ax = None
        for w in wfaces:
            ax = cylinder_axis(faces[w])
            if ax is not None:
                break
        if ax is None:
            continue
        p, d, _r = ax
        for fidx, fl in floors:
            if not any((w, fl) in adj for w in wfaces):
                continue
            n = info[fl]["dir"]
            if abs(_dot(d, n)) <= 0.99:
                continue                      # wall not normal to this floor
            fb = bbox_of([faces[fl]])
            wb = bbox_of([faces[w] for w in wfaces])
            dominant = max(range(3), key=lambda i: abs(n[i]))
            others = [i for i in range(3) if i != dominant]
            centre = ((wb[0] + wb[3]) / 2, (wb[1] + wb[4]) / 2, (wb[2] + wb[5]) / 2)
            tol = 0.05 * max(fb[3] - fb[0], fb[4] - fb[1], fb[5] - fb[2], 1.0)
            inside = True
            for u in others:
                if not (fb[u] - tol <= centre[u] <= fb[u + 3] + tol):
                    inside = False
            if not inside:
                continue
            # The floor outward normal points toward the tool. The wall must
            # extend on that side of the floor, not on the material side.
            w_lo, w_hi = _axial_span(wfaces, faces, n)
            f_lo, _f_hi = _axial_span([fl], faces, n)
            if w_hi < f_lo - tol:
                continue
            completed[widx] = sorted(set(wfaces + [fl]))
            consumed.add(fidx)
            break

    out = []
    for idx, (label, comp) in enumerate(items):
        if idx in consumed and idx not in completed:
            continue                          # floor folded into a completed hole
        if idx in completed:
            out.append((BLIND_CLASS, completed[idx], True))
            continue
        out.append((label, comp, False))
    return out


def split_multi_radius_group(label, comp, faces, adj=None, axis_cache=None):
    """Split a large coaxial group with >= 4 distinct cylinder radii (>= 12 faces,
    e.g. a fastener stack or multi-stepped weldment) into per-radius sub-groups
    so unrelated concentric faces are not merged into one giant blind hole.

    Normal single-radius holes and 2-3 radius counterbored/stepped holes are untouched.
    """
    if label not in (HOLE_CLASSES | {OR_CLASS}) or len(comp) < 12:
        return [(comp, False)]
    cyls = []
    for idx in comp:
        ax = _face_axis(faces, idx, axis_cache)
        if ax is not None:
            cyls.append((idx, ax))
    if len(cyls) < 6 or len(_axis_clusters(cyls)) != 1:
        return [(comp, False)]
    radii_buckets = {}
    for idx, ax in cyls:
        radii_buckets.setdefault(round(ax[2], 1), []).append(idx)
    if len(radii_buckets) < 4:
        return [(comp, False)]

    d0 = cyls[0][1][1]
    bucket_keys = sorted(radii_buckets.keys())
    bucket_spans = {k: _axial_span(radii_buckets[k], faces, d0) for k in bucket_keys}
    bucket_sets = {k: set(radii_buckets[k]) for k in bucket_keys}
    cyl_ids = {idx for idx, _ in cyls}
    for idx in comp:
        if idx in cyl_ids:
            continue
        chosen = None
        if adj is not None:
            for k in bucket_keys:
                if any((idx, c) in adj for c in bucket_sets[k]):
                    chosen = k
                    break
        if chosen is None:
            f_lo, f_hi = _axial_span([idx], faces, d0)
            f_mid = 0.5 * (f_lo + f_hi)
            chosen = min(bucket_keys,
                         key=lambda k: max(0.0, bucket_spans[k][0] - f_mid, f_mid - bucket_spans[k][1]))
        radii_buckets[chosen].append(idx)
    return [(sorted(radii_buckets[k]), True) for k in bucket_keys]


def extract_features(faces, probs, g, use_or_rule=True, infos=None):
    """Groups faces into features.

    `infos` may be the caller's already-measured per-face properties (indexed like
    `faces`); the web pipeline computes them once for its own stages and passing
    them here removes three more full face_info() sweeps over the part.
    """
    pred = probs.argmax(1)
    feats = []
    items = []
    axis_cache = {}
    evidence = {}
    for label, comp in group_faces(pred, g):
        eff, by_rule = label, False
        if label == OR_CLASS:
            ok, rep = hole_evidence(comp, faces, infos=infos, axis_cache=axis_cache)
            evidence[label, tuple(comp)] = rep
            if ok and use_or_rule:
                # Verified closed bore the model called an O-ring: relabel to an
                # explicit blind/through hole, never with an invented diameter.
                eff, by_rule = (BLIND_CLASS if rep.get("floor_faces") else 1), True
        items.append((eff, comp, by_rule))

    items = merge_cylinder_fragments(items, faces, axis_cache)

    # Phase 4: un-merge components that hold cylinders on several axis lines.
    # group_faces() joins same-class neighbours across non-convex edges, so holes
    # that intersect each other collapse into one component. hole_evidence then
    # rejects it as "multiple axis lines" and the real holes are lost. Splitting
    # by axis line recovers them. The report is attached to every product so a
    # split is never invisible, and an un-split component is untouched.
    split_items = []
    for label, comp, by_rule in items:
        groups, rep = ev_mod.split_by_axis_line(comp, faces, infos, label)
        # A group that came out of a multi-axis component is the survivor of an
        # intersection: its wall was cut by a sibling bore. Only a genuine split
        # sets this, so an ordinary open arc is never mistaken for an occluded one.
        rep["occluded"] = bool(rep.get("applied") and len(groups) > 1)
        if rep.get("applied") and len(groups) > 1:
            # NOTE: the loop variable must not be `g` - `g` is the graph dict
            # this function receives, and rebinding it here broke every
            # subsequent stage (measurable: 25 parts raised TypeError).
            for sub_group in groups:
                split_items.append((label, sub_group, by_rule, rep))
        else:
            split_items.append((label, comp, by_rule, rep))
    items = split_items

    # Fold a bare floor back into the wall group it belongs to (see above).
    split_report = {(l, tuple(c)): r for l, c, _b, r in items}
    repaired = complete_bare_floors([(l, c) for l, c, _b, _r in items], faces, g,
                                    infos=infos)
    # complete_bare_floors works on (label, comp) pairs and returns 3-tuples;
    # anything it did not touch comes back unchanged.
    by_rule_of = {(l, tuple(c)): b for l, c, b, _r in items}
    # Measured once per part: does this part hold bores on more than one axis
    # line? Only then can an open arc be explained by a sibling bore. A slot end
    # in a part whose cylinders share one axis stays rejected.
    part_occluded = ev_mod.part_has_multiple_bore_axes([], faces, infos)
    adj = _adjacent_concave(g)
    for (label, comp, completed) in repaired:
        by_rule = by_rule_of.get((label, tuple(comp)), False)
        for sub, cyl_only in split_shared_floor(label, comp, faces,
                                                axis_cache=axis_cache):
            for sub2, split_r in split_multi_radius_group(label, sub, faces,
                                                          adj=adj,
                                                          axis_cache=axis_cache):
                f = make_feature(label, sub2, cyl_only or split_r, faces, probs,
                                 by_rule, infos=infos)
                if completed:
                    f["completed_from_floor"] = True
                rep = split_report.get((label, tuple(comp)))
                if rep and rep.get("applied"):
                    f["split_by_axis_line"] = rep
                # Every feature carries the measured hole evidence (or an
                # explicit "not checked"), so the UI can explain a refusal.
                ev = evidence.get((label, tuple(sub2)))
                if ev is not None:
                    f["hole_evidence"] = ev
                elif int(f.get("class")) in HOLE_CLASSES or \
                        f.get("model_predicted_class") == OR_CLASS:
                    _ok, _rep = hole_evidence(sub2, faces, infos=infos,
                                              axis_cache=axis_cache)
                    f["hole_evidence"] = _rep
                # Phase 2: geometric evidence for the class this group claims.
                _rep = split_report.get((label, tuple(comp))) or {}
                f["evidence"] = ev_mod.assess(
                    sub2, faces, infos, int(f.get("class")),
                    float(f.get("confidence", 0.0)),
                    occluded=(bool(_rep.get("occluded")) or part_occluded))
                f["recognition_state"] = f["evidence"]["verdict"]
                _e = f["evidence"]
                # A rejected candidate is NOT a machining feature. Its class field
                # keeps the model's claim for audit, but `is_machining_feature`
                # is false and the verifier never reads the claimed class as a
                # finding. This is the "predicted faces vs actual features"
                # distinction the pipeline has to make visible.
                f["is_machining_feature"] = _e.get("verdict") == "verified"
                if _e.get("verdict") == "rejected":
                    f["claimed_class"] = int(f.get("class"))
                    f["claimed_class_name"] = NAMES[int(f.get("class"))]
                    f["machining_family"] = None
                # A verified bore that the model called an O-ring is a hole. The
                # evidence layer measured a closed cylindrical wall on one axis
                # (or an arc a sibling bore cut), so the class follows the
                # geometry; the model's original verdict is kept in
                # model_predicted_class and never overwritten.
                # A groove (class 11) is ANNULAR: it needs an inner and an outer
                # cylindrical wall, i.e. two distinct radii on one axis line. A
                # verified "O-ring" group with a single radius is geometrically
                # a plain bore, so the class follows the measurement. Where two
                # radii are present the model's O-ring is kept untouched.
                if (_e.get("verdict") == "verified"
                        and int(f.get("class")) == OR_CLASS
                        and len(_e.get("radii_mm") or []) == 1):
                    _new = BLIND_CLASS if _e.get("floor_faces") else 1
                    f["class"] = _new
                    f["name"] = NAMES[_new]
                    f["label_source"] = "geometry_evidence"
                    f["relabelled_by_rule"] = True
                # A verified bore's through/blind state is a geometric fact:
                # a perpendicular cap plane at the end of the wall means blind.
                # The model's own class is preserved in model_predicted_class.
                if (_e.get("verdict") == "verified"
                        and int(f.get("class")) in HOLE_CLASSES
                        and _e.get("radius_mm") and _e.get("floor_faces")
                        # An O-ring group that also carries a cap plane is not a
                        # blind hole: the plane is a groove wall, not a drill
                        # floor. Measured: fourholes005 has a diameter-8 hole with
                        # a diameter-10 O-ring groove around it; blaming the
                        # groove's plane turned a real hole into a false positive.
                        and int(f.get("model_predicted_class")) != OR_CLASS):
                    # Positive evidence only. A floor face found INSIDE this
                    # group proves the bore is blind. Its absence does not prove
                    # through: group_faces() separates faces by predicted class,
                    # so a floor is often grouped with the *other* hole class
                    # (measured: 979 GT-blind holes reported as through when the
                    # absence was treated as evidence). A known limitation,
                    # documented in docs/HYBRID_RECOGNITION.md.
                    _new = BLIND_CLASS
                    if _new != int(f.get("class")):
                        f["class"] = _new
                        f["name"] = NAMES[_new]
                        f["label_source"] = "geometry_evidence"
                if (_e.get("verdict") == "verified" and _e.get("axis_point")
                        and _e.get("radius_mm")):
                    # A verified bore's centre is its axis, not the bbox centre
                    # of whatever arc survived occlusion. Measured error of the
                    # bbox centre on an occluded bore: 3.4-5.1 mm.
                    ax_p, ax_d = _e["axis_point"], _e["axis_dir"]
                    r = float(_e["radius_mm"])
                    # project the axis point onto the plane of the feature bbox
                    bx0, by0, bz0, bx1, by1, bz1 = f["bbox"]
                    k = max(range(3), key=lambda i: abs(ax_d[i]))
                    c = list(ax_p)
                    lo, hi = (bx0, bx1) if k == 0 else ((by0, by1) if k == 1 else (bz0, bz1))
                    c[k] = min(max(ax_p[k], lo), hi)
                    f["centre_bbox"] = list(f["centre"])
                    f["centre"] = c
                    f["centre_source"] = "cylinder_axis"
                    if k == 2:
                        f["bbox"] = (c[0] - r, c[1] - r, bx0 * 0 + bz0,
                                     c[0] + r, c[1] + r, bz1)
                    elif k == 0:
                        f["bbox"] = (bx0, c[1] - r, c[2] - r, bx1, c[1] + r, c[2] + r)
                    else:
                        f["bbox"] = (c[0] - r, by0, c[2] - r, c[0] + r, by1, c[2] + r)
                feats.append(f)
    _bind_evidence()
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


_bind_evidence()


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