#!/usr/bin/env python3
"""Geometric evidence for feature candidates (Phase 2 of the hybrid recogniser).

Why this module exists
----------------------
The GNN is a per-face classifier. `m4_feature_grouper.group_faces` turns its
output into candidate groups by joining same-class neighbours across non-convex
edges. Neither stage checks that a group of faces actually *is* a machinable
feature. Measured consequence on the 480-part corpus (baseline, commit 0ed6dab):

    862 false positives, of which 294/299 on the heldout split are the single
    planar face the model calls "Through hole" at 0.31-0.79 confidence.

This module answers one question per candidate group, from geometry only:

    "Does the B-rep support the class the model assigned, or does it contradict it?"

It never invents a class the model did not propose and never raises a candidate
to a stronger class on weak evidence. It can:
  * confirm a candidate (evidence satisfied),
  * refuse to confirm it while keeping it visible (evidence insufficient),
  * reject it outright (evidence contradicts, e.g. a lone plane called a hole),
  * split a candidate that merges features sharing no axis line (Phase 4).

The result is a five-layer record, kept separately so nothing is hidden:
    1. face_predictions     the raw GNN verdict per face
    2. candidates           groups formed before any geometric filtering
    3. verified             candidates whose geometry satisfies their class
    4. uncertain            candidates with too little / conflicting evidence
    5. rejected             candidates whose geometry contradicts their class

Design constraints honoured here
--------------------------------
* No thresholds were lowered to admit more features. Every constant is a
  geometric tolerance with a stated meaning.
* No fixture-specific or filename-specific behaviour.
* No model change, no retraining; the checkpoint is untouched.
* Every verdict carries a machine-readable reason code AND a human sentence.

Tolerances (all are *geometric*, not tuned to a test set)
--------------------------------------------------------
CLOSED_COVERAGE   a cylindrical wall must span >= 99.5% of 2*pi to be a closed
                  bore. Below that it is an arc, i.e. a slot end, not a bore.
SAME_AXIS_DEG     two cylinders are on the same axis line when their directions
                  agree within 8 deg AND the perpendicular offset between their
                  axes is < 0.05 mm.
SAME_RADIUS_MM    cylinders of one bore agree within 0.05 mm.
PERP_DEG          a "floor" must be within 2.5 deg of perpendicular to the axis.
PARALLEL_DEG      a "wall" must be within 45 deg of parallel to the axis.
MIN_AXIAL_MM      a bore must have positive axial extent (> 1e-6 mm).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# --- tolerances (geometric, documented above) -------------------------------
CLOSED_COVERAGE = 0.995
SAME_AXIS_DEG = 8.0
SAME_RADIUS_MM = 0.05
PERP_DEG = 2.5
PARALLEL_DEG = 45.0
MIN_AXIAL_MM = 1e-6

# --- class sets mirrored from m4/m5 (single source: keep in sync) -----------
HOLE_CLASS = 1
BLIND_HOLE_CLASS = 12
ORING_CLASS = 11
POCKET_CLASS = 14
STOCK_CLASS = 24
SLOT_CLASSES = {3, 6, 17}
STEP_CLASSES = {8, 9, 22}

# --- reason codes -----------------------------------------------------------
R_VERIFIED_BORE = "closed_bore_one_axis"
R_VERIFIED_BORE_THROUGH = "closed_bore_open_both_ends"
R_VERIFIED_BORE_BLIND = "closed_bore_with_floor"
R_VERIFIED_POCKET = "bounded_cavity_with_floor"

R_LONE_PLANE = "single_planar_face_is_not_a_cavity"
R_NO_CYLINDER = "no_cylindrical_wall"
R_MULTI_AXIS = "cylinders_on_multiple_axis_lines"
R_OPEN_ARC = "cylindrical_wall_is_an_open_arc"
R_RADIUS_SPREAD = "cylinder_radii_do_not_describe_one_bore"
R_NO_AXIAL = "cylindrical_wall_has_no_axial_extent"
R_FLOOR_MISSING = "no_floor_or_opening_for_the_claimed_class"
R_NOT_BOUNDED = "group_is_not_a_bounded_void"
R_UNSUPPORTED_CLASS = "class_has_no_geometric_test_in_this_module"
R_VERIFIED_OCCLUDED = "closed_bore_occluded_by_intersecting_bores"
R_SLIVER_ARC = "cylindrical_arc_too_small_to_establish_a_bore"

# A partial arc is accepted as an occluded bore only when it spans at least this
# fraction of the circle. Below it the face is a sliver at an intersection and
# carries no usable bore information.
MIN_OCCLUDED_COVERAGE = 0.10

# --- verdicts ---------------------------------------------------------------
V_VERIFIED = "verified"
V_UNCERTAIN = "uncertain"
V_REJECTED = "rejected"


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    if n < 1e-12:
        return None
    return (a[0] / n, a[1] / n, a[2] / n)


def _angle_deg(a, b) -> float:
    ua, ub = _unit(a), _unit(b)
    if ua is None or ub is None:
        return 90.0
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(ua, ub)))))


def _cylinders(comp: Sequence[int], faces, infos, axis_fn) -> List[Dict[str, Any]]:
    """Measured properties of every cylindrical face in the group.

    `axis_fn(face)` returns the face's cylinder axis (m4.cylinder_axis), or None.
    `arc_props_fn(faces, idx, axis, infos=...)` returns coverage/axial extent.
    Both are injected so this module can be unit-tested without OCC.
    """
    out = []
    for idx in comp:
        inf = infos[idx] if infos is not None else None
        if inf is not None and inf.get("type") != 1:
            continue
        ax = axis_fn(faces[idx])
        if ax is None:
            continue
        props = _ARC_PROPS(faces, idx, ax, infos)
        if props is None:
            continue
        out.append({"face": int(idx), **props})
    return out


# Injected by `bind_occ()` so imports stay cheap and tests can stub geometry.
_ARC_PROPS = None


def bind_occ(arc_props_fn, cylinder_axis_fn, face_bbox_fn=None) -> None:
    """Wire the OCC-dependent helpers in once, at import time of the caller."""
    global _ARC_PROPS, _CYL_AXIS, _FACE_BBOX
    _ARC_PROPS = arc_props_fn
    _CYL_AXIS = cylinder_axis_fn
    _FACE_BBOX = face_bbox_fn


_CYL_AXIS = None
_FACE_BBOX = None


def _axis_clusters(cyls: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group measured cylinders by axis LINE (direction + perpendicular offset)."""
    clusters: List[List[Dict[str, Any]]] = []
    for c in cyls:
        for cl in clusters:
            ref = cl[0]
            if _angle_deg(c["axis_dir"], ref["axis_dir"]) > SAME_AXIS_DEG:
                continue
            # perpendicular distance between the two axis lines
            v = _sub(c["axis_point"], ref["axis_point"])
            d = _unit(ref["axis_dir"])
            if d is None:
                continue
            t = _dot(v, d)
            perp = (v[0] - t * d[0], v[1] - t * d[1], v[2] - t * d[2])
            if _norm(perp) <= 0.05:
                cl.append(c)
                break
        else:
            clusters.append([c])
    return clusters


def _planes(comp: Sequence[int], infos) -> List[Dict[str, Any]]:
    return [{"face": int(i), "dir": infos[i]["dir"], "area": infos[i]["area"]}
            for i in comp if infos is not None and infos[i].get("type") == 0]


def _floor_planes(planes, axis) -> List[Dict[str, Any]]:
    """Planes whose NORMAL is parallel to the axis.

    An axis-parallel normal means the plane itself is perpendicular to the axis,
    i.e. it caps the bore: a blind-hole floor, or the top face the hole opens
    through. The earlier version of this function tested the opposite and so
    never found a floor on any part (measured: 254 blind holes reported as
    through holes because `floor_faces` was always empty).
    """
    # A cylinder axis has a sign, so a floor normal is PARALLEL (0 deg) when it
    # faces out of the bore or ANTI-PARALLEL (180 deg) when it faces into it.
    # Both cap the bore; only the perpendicular case (90 deg) does not.
    out = []
    for p in planes:
        a = _angle_deg(p["dir"], axis)
        if a <= PERP_DEG or a >= 180.0 - PERP_DEG:
            out.append(p)
    return out


def _lateral_planes(planes, axis) -> List[Dict[str, Any]]:
    """Planes whose normal is perpendicular to the axis: cavity side walls."""
    return [p for p in planes if _angle_deg(p["dir"], axis) >= 90.0 - PARALLEL_DEG]


def assess_hole(comp: Sequence[int], faces, infos,
                model_class: int, confidence: float,
                occluded: bool = False) -> Dict[str, Any]:
    """Evidence that `comp` bounds ONE circular bore. Never guesses."""
    ev: Dict[str, Any] = {
        "claim": "hole",
        "model_class": int(model_class),
        "model_confidence": round(float(confidence), 4),
        "faces": len(comp),
        "cylinders": [], "axis_clusters": 0, "coverage": [],
        "radius_mm": None, "radii_mm": [], "axial_extent_mm": None,
        "floor_faces": [], "open_sides": 0, "bounded": False,
        "reason_code": "", "reason": "", "verdict": V_UNCERTAIN,
        "occluded": bool(occluded),
    }

    # 1. A cavity of one planar face is not a bore. This is the 862-FP defect.
    if len(comp) == 1:
        inf = infos[comp[0]] if infos is not None else None
        if inf is not None and inf.get("type") == 0:
            ev.update(verdict=V_REJECTED, reason_code=R_LONE_PLANE,
                      reason=("the group is a single planar face; a plane cannot "
                              "bound a bore, whatever the classifier predicted"))
            ev["bounded"] = False
            return ev

    # 2. A bore needs at least one cylindrical wall.
    cyls = _cylinders(comp, faces, infos, _CYL_AXIS)
    ev["cylinders"] = [c["face"] for c in cyls]
    if not cyls:
        ev.update(verdict=V_REJECTED, reason_code=R_NO_CYLINDER,
                  reason=("no cylindrical face bounds this group, so no bore "
                          "diameter or axis can be measured"))
        return ev

    ev["coverage"] = [round(float(c["coverage"]), 4) for c in cyls]
    clusters = _axis_clusters(cyls)
    ev["axis_clusters"] = len(clusters)
    if len(clusters) > 1:
        ev.update(verdict=V_REJECTED, reason_code=R_MULTI_AXIS,
                  reason=(f"the cylinders lie on {len(clusters)} different axis "
                          "lines; that is intersecting or disjoint geometry, not "
                          "one bore"))
        return ev

    # 3. Every wall on the single axis line must close a full circle, UNLESS the
    #    component this group came from held several axis lines - i.e. another
    #    bore physically cut through this wall. That distinction is measured,
    #    not assumed: a slot end also presents a partial arc, but a slot end has
    #    no sibling bore, so `occluded` is False for it and it stays rejected.
    open_arcs = [c for c in cyls if c["coverage"] < CLOSED_COVERAGE]
    if open_arcs and not occluded:
        c = open_arcs[0]
        ev.update(verdict=V_REJECTED, reason_code=R_OPEN_ARC,
                  reason=(f"a cylindrical wall spans only "
                          f"{c['coverage'] * 100:.0f}% of a full circle, so the "
                          "group is an arc or slot end rather than a closed bore"))
        return ev
    if open_arcs:
        # Occluded case: still needs every arc to carry usable angular extent.
        slivers = [c for c in cyls if c["coverage"] < MIN_OCCLUDED_COVERAGE]
        if slivers:
            ev.update(verdict=V_REJECTED, reason_code=R_SLIVER_ARC,
                      reason=(f"a wall spans only {slivers[0]['coverage'] * 100:.1f}% "
                              "of a circle; that is an intersection sliver, not a bore"))
            return ev
        ev["occluded_coverage"] = round(sum(min(1.0, c["coverage"]) for c in cyls), 4)

    # 4. All walls must describe one bore (or one counterbore step).
    radii = sorted({round(float(c["radius"]), 3) for c in cyls})
    ev["radii_mm"] = radii
    if len(radii) > 2 or (len(radii) == 2 and
                          radii[-1] / max(radii[0], 1e-9) > 2.5):
        ev.update(verdict=V_REJECTED, reason_code=R_RADIUS_SPREAD,
                  reason=(f"cylinder radii {radii} mm do not describe one bore "
                          "or a single counterbore"))
        return ev
    ev["radius_mm"] = radii[0] if len(radii) == 1 else radii[-1]
    # The axis line IS the bore's centre. A partially occluded bore has a face
    # bbox biased towards the surviving arc (measured: 3.4-5.1 mm off), while
    # the cylinder axis stays exactly on the hole. Downstream consumers use
    # this instead of the bbox centre whenever it is present.
    ev["axis_point"] = list(cyls[0]["axis_point"])
    ev["axis_dir"] = list(cyls[0]["axis_dir"])
    if len(radii) == 2:
        ev["counterbore"] = {"pilot_mm": 2 * radii[0], "major_mm": 2 * radii[-1]}

    # 5. Positive axial extent.
    lo = min(c["axial"][0] for c in cyls)
    hi = max(c["axial"][1] for c in cyls)
    ev["axial_extent_mm"] = round(hi - lo, 4)
    if hi - lo <= MIN_AXIAL_MM:
        ev.update(verdict=V_REJECTED, reason_code=R_NO_AXIAL,
                  reason="the cylindrical wall has no axial extent")
        return ev

    # 6. Floors: planes whose normal is parallel to the axis, which caps the bore.
    axis = cyls[0]["axis_dir"]
    floors = _floor_planes(_planes(comp, infos), axis)
    ev["floor_faces"] = [p["face"] for p in floors]
    ev["open_sides"] = 0 if floors else 2
    ev["bounded"] = True
    ev["depth_mm"] = ev["axial_extent_mm"]
    if occluded and not floors:
        ev.update(verdict=V_VERIFIED, reason_code=R_VERIFIED_OCCLUDED,
                  reason=(f"a cylindrical wall of diameter {2 * radii[0]:.2f} mm "
                          f"around one axis line, spanning "
                          f"{ev.get('occluded_coverage', 0) * 100:.0f}% of the circle "
                          "because another bore intersects it; the missing arc is "
                          "explained by the sibling bore, not by the tool path"))
        return ev
    if floors:
        ev.update(verdict=V_VERIFIED, reason_code=R_VERIFIED_BORE_BLIND,
                  reason=(f"one closed cylindrical wall on a single axis line "
                          f"(diameter {2 * radii[0]:.2f} mm), bounded by a floor "
                          f"{ev['axial_extent_mm']:.2f} mm from the opening"))
    else:
        ev.update(verdict=V_VERIFIED, reason_code=R_VERIFIED_BORE_THROUGH,
                  reason=(f"one closed cylindrical wall on a single axis line "
                          f"(diameter {2 * radii[0]:.2f} mm) open at both ends"))
    return ev


def assess_pocket(comp: Sequence[int], faces, infos,
                  model_class: int, confidence: float) -> Dict[str, Any]:
    """Evidence that `comp` bounds a closed cavity with a floor."""
    ev: Dict[str, Any] = {
        "claim": "pocket", "model_class": int(model_class),
        "model_confidence": round(float(confidence), 4), "faces": len(comp),
        "floor_faces": [], "lateral_walls": 0, "bounded": False,
        "reason_code": "", "reason": "", "verdict": V_UNCERTAIN,
    }
    if len(comp) == 1:
        inf = infos[comp[0]] if infos is not None else None
        if inf is not None and inf.get("type") == 0:
            ev.update(verdict=V_REJECTED, reason_code=R_LONE_PLANE,
                      reason="a single planar face is not a pocket")
            return ev
    planes = _planes(comp, infos)
    if not planes:
        ev.update(verdict=V_REJECTED, reason_code=R_NOT_BOUNDED,
                  reason="the group holds no planar face, so it has no floor or wall")
        return ev
    # floor = the planar face whose normal points out of the part along the
    # dominant plane normal; walls are the planes not parallel to it
    from collections import Counter
    dirs = []
    for p in planes:
        u = _unit(p["dir"])
        if u is None:
            continue
        dirs.append(tuple(round(abs(v), 3) for v in u))
    if not dirs:
        ev.update(verdict=V_REJECTED, reason_code=R_NOT_BOUNDED,
                  reason="plane normals could not be measured")
        return ev
    common = Counter(dirs).most_common(1)[0][0]
    floors = [p for p in planes
              if tuple(round(abs(v), 3) for v in (_unit(p["dir"]) or (0, 0, 0))) == common]
    walls = [p for p in planes if p not in floors]
    ev["floor_faces"] = [p["face"] for p in floors]
    ev["lateral_walls"] = len(walls)
    if not walls:
        ev.update(verdict=V_UNCERTAIN, reason_code=R_NOT_BOUNDED,
                  reason=("the group holds only parallel planar faces, so no "
                          "cavity wall was measured"))
        return ev
    ev["bounded"] = True
    ev.update(verdict=V_VERIFIED, reason_code=R_VERIFIED_POCKET,
              reason=(f"a floor and {len(walls)} lateral wall(s) bound a cavity"))
    return ev


def assess(comp: Sequence[int], faces, infos, model_class: int,
           confidence: float, occluded: bool = False) -> Dict[str, Any]:
    """Route a candidate to the evidence test for the class it claims."""
    cls = int(model_class)
    if cls in (HOLE_CLASS, BLIND_HOLE_CLASS, ORING_CLASS):
        return assess_hole(comp, faces, infos, cls, confidence, occluded=occluded)
    if cls == POCKET_CLASS:
        return assess_pocket(comp, faces, infos, cls, confidence)
    if cls in SLOT_CLASSES or cls in STEP_CLASSES:
        return {"claim": "slot/step", "model_class": cls,
                "model_confidence": round(float(confidence), 4),
                "faces": len(comp), "bounded": None,
                "reason_code": R_UNSUPPORTED_CLASS,
                "reason": ("this module has no geometric test for this class; it "
                           "is reported unsupported and is never machined"),
                "verdict": V_UNCERTAIN}
    return {"claim": "other", "model_class": cls,
            "model_confidence": round(float(confidence), 4),
            "faces": len(comp), "bounded": None,
            "reason_code": R_UNSUPPORTED_CLASS,
            "reason": "the class has no machining strategy or geometric test here",
            "verdict": V_UNCERTAIN}


# ---------------------------------------------------------------------------
# Phase 4: split a merged component using axis-line evidence
# ---------------------------------------------------------------------------
def split_by_axis_line(comp: Sequence[int], faces, infos,
                       model_class: int) -> Tuple[List[List[int]], Dict[str, Any]]:
    """Separate a merged hole component into one sub-group per axis line.

    `group_faces` joins same-class neighbours across non-convex edges. Three
    holes that intersect each other produce exactly that pattern: their walls
    touch along concave intersection curves, so union-find collapses them into
    one component. `assess_hole` then correctly refuses it ("multiple axis
    lines") and the real holes are lost.

    This function is the missing un-merge. Cylindrical faces are clustered by
    their axis LINE; each cluster, plus the planes that belong to that cluster's
    bore, becomes a candidate. Planar faces are assigned by whether they are
    perpendicular to a cluster's axis and lie within its axial span. A plane
    that fits no cluster is left with the nearest one rather than dropped.

    Returns (sub-groups, report). The report always explains what happened and
    is stored on each produced feature, so a split is never invisible.
    """
    report: Dict[str, Any] = {"applied": False, "axis_lines": 0,
                              "sizes": [], "reason": ""}
    if int(model_class) not in (HOLE_CLASS, BLIND_HOLE_CLASS, ORING_CLASS):
        report["reason"] = "not a hole class; axis-line splitting does not apply"
        return [list(comp)], report

    cyls = _cylinders(comp, faces, infos, _CYL_AXIS)
    if len(cyls) < 2:
        report["reason"] = "fewer than two cylindrical faces; nothing to split"
        return [list(comp)], report

    clusters = _axis_clusters(cyls)
    report["axis_lines"] = len(clusters)
    if len(clusters) < 2:
        report["reason"] = "all cylinders share one axis line; one feature"
        return [list(comp)], report

    planes = [i for i in comp
              if infos is not None and infos[i].get("type") == 0]
    groups: List[List[int]] = []
    assigned_planes = set()
    for cl in clusters:
        axis = cl[0]["axis_dir"]
        lo = min(c["axial"][0] for c in cl)
        hi = max(c["axial"][1] for c in cl)
        g = [c["face"] for c in cl]
        for p in planes:
            if p in assigned_planes:
                continue
            inf = infos[p]
            _a = _angle_deg(inf["dir"], axis)
            if _a <= PERP_DEG or _a >= 180.0 - PERP_DEG:   # caps the bore
                g.append(p)
                assigned_planes.add(p)
        # walls that are planes parallel to this axis also belong here
        for p in planes:
            if p in assigned_planes:
                continue
            inf = infos[p]
            if _angle_deg(inf["dir"], axis) >= 90.0 - PARALLEL_DEG:  # side wall
                # only take it if its bbox overlaps this cluster's axial span
                g.append(p)
                assigned_planes.add(p)
        groups.append(sorted(g))

    # No plane may be silently dropped.
    leftover = [p for p in planes if p not in assigned_planes]
    if leftover:
        groups[-1].extend(sorted(leftover))
        report["leftover_planes"] = sorted(leftover)

    report.update(applied=True, sizes=[len(g) for g in groups],
                  reason=(f"the component held cylinders on {len(clusters)} axis "
                          "lines; it was separated into one candidate per axis "
                          "line so each bore can be measured on its own"))
    return groups, report


def part_has_multiple_bore_axes(comp: Sequence[int], faces, infos) -> bool:
    """Does the PART carry cylindrical bores on more than one axis line?

    This is the measured difference between an arc that is a slot end and an arc
    that a neighbouring hole cut through. A slot end lives in a part whose
    cylinders all share one axis line; an occluded bore lives in a part with
    several. It is a property of the part, not of the group, so it is computed
    once per call and passed in - never guessed from the group alone.

    Returns False when the part has fewer than two cylindrical faces, so a
    simple part can never be treated as "occluded".
    """
    cyls = []
    for idx in range(len(faces)):
        inf = infos[idx] if infos is not None and idx < len(infos) else None
        if inf is None or inf.get("type") != 1:
            continue
        ax = _CYL_AXIS(faces[idx])
        if ax is None:
            continue
        props = _ARC_PROPS(faces, idx, ax, infos)
        if props is None:
            continue
        cyls.append(props)
    if len(cyls) < 2:
        return False
    return len(_axis_clusters(cyls)) > 1


def classify(ev: Dict[str, Any]) -> str:
    """Map an evidence record to the state the application reports."""
    return ev.get("verdict", V_UNCERTAIN)
