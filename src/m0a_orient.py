"""Orient an imported part into its machining (stock) frame.

Why this module exists
----------------------
The GNN was trained on MFCAD++ parts whose stock block is aligned to the
world X/Y/Z axes (docs/GENERALISATION.md §2.3: 98.6 % of training parts).  Its
face vector stores the raw world-space direction of every face, so a part
authored at an arbitrary angle is out of distribution.  The process planner has
the same assumption from the other side: it models ONE setup and requires every
feature's tool approach to be ``+Z``.

Measured on ``part6_plate.step`` re-exported with a 37 deg / 23 deg rigid
rotation (same geometry, same B-Rep, same 28 faces):

    as imported      mean confidence 0.806   6 faces < 0.60   16 features   0 with an approach
    re-oriented      mean confidence 0.9998  0 faces < 0.60   10 features  10 with an approach

Nothing about the model changed - only which way the part is facing when the
face normals are read.  A part that is already axis-aligned is returned
untouched (bit-identical behaviour, so every existing result is preserved);
only a part that is NOT aligned to the world axes is re-oriented, and the exact
rotation is reported so the UI can say what was done.

The frame is derived from geometry alone (no labels, no class knowledge):
planar face normals give the stock axes, and the tool axis is the one with the
most coaxial cylindrical faces (holes), which is how the part was machined.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ALIGN_TOL = math.radians(0.5)     # a normal is "axis aligned" within 0.5 deg
MIN_AXIS_FACES = 3


# ---------------------------------------------------------------------------
# frame from the B-Rep
# ---------------------------------------------------------------------------
def _unit(v: Sequence[float]) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-12 else a


def stock_axes(infos: Sequence[Dict[str, Any]]) -> Optional[np.ndarray]:
    """Three orthonormal stock axes (unit rows) from the planar face normals.

    The six largest planar faces of a machined block are its stock faces, so the
    area-weighted second moment of the *planar normals* is dominated by them.
    Returns None when the geometry cannot fix a frame.
    """
    planes = [(i["dir"], i["area"]) for i in infos
              if i.get("type") == 0 and i.get("area", 0.0) > 0.0]
    if len(planes) < MIN_AXIS_FACES:
        return None
    d = np.array([p[0] for p in planes], dtype=float)
    w = np.array([p[1] for p in planes], dtype=float)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    w = w / w.sum()
    _vals, vecs = np.linalg.eigh((d * w[:, None]).T @ d)
    axes = vecs[:, ::-1].T                      # rows: dominant -> least
    return _snap_to_normals(axes, d)


def _snap_to_normals(axes: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Replace each noisy eigenvector with the nearest real face normal.

    An eigenvector of a well-built block is already accurate to ~1e-8, but a
    part with a dominant chamfer can tilt it.  Snapping each axis onto an
    actual normal (sign kept) makes the rotation exact for the faces that
    define the stock instead of merely close.
    """
    out = []
    for ax in axes:
        dots = normals @ ax
        k = int(np.argmax(np.abs(dots)))
        cand = normals[k] * (1.0 if dots[k] >= 0 else -1.0)
        out.append(cand)
    return np.array(out)


def is_world_axis_aligned(infos: Sequence[Dict[str, Any]], tol: float = ALIGN_TOL) -> bool:
    """True when every planar normal and cylinder/cone axis already lies on a
    world axis.  Such a part is left exactly as authored."""
    cos_tol = math.cos(tol)
    checked = 0
    for i in infos:
        t = i.get("type")
        if t not in (0, 1, 2):
            continue
        d = np.asarray(i["dir"], dtype=float)
        n = float(np.linalg.norm(d))
        if n < 1e-12:
            continue
        d = d / n
        if float(np.abs(d).max()) < cos_tol:
            return False
        checked += 1
    return checked > 0


def tool_axis(infos: Sequence[Dict[str, Any]], axes: np.ndarray,
              cos_tol: float = math.cos(math.radians(1.0))) -> int:
    """Index of the signed stock axis that is the tool axis.

    A machined block carries its features on one face: the tool axis is
    therefore the axis most cylindrical faces (holes) are parallel to.  Ties
    are broken by the number of perpendicular planar faces and then by area,
    so the choice is deterministic.
    """
    cyl = [np.asarray(i["dir"], float) for i in infos if i.get("type") in (1, 2)]
    plane = [(np.asarray(i["dir"], float), float(i.get("area", 0.0)))
             for i in infos if i.get("type") == 0]
    best, best_key = 0, None
    for k in range(3):
        ax = axes[k]
        n_cyl = sum(1 for d in cyl if abs(float(d @ ax)) >= cos_tol)
        n_plane = sum(1 for d, _a in plane if abs(float(d @ ax)) >= cos_tol)
        area = sum(a for d, a in plane if abs(float(d @ ax)) >= cos_tol)
        key = (n_cyl, n_plane, round(area, 6))
        if best_key is None or key > best_key:
            best, best_key = k, key
    return best


def orientation_matrix(infos: Sequence[Dict[str, Any]]) -> Optional[np.ndarray]:
    """3x3 rotation R (world -> part frame) that puts the tool axis on +Z.

    The remaining two axes are assigned so the longer stock extent runs along
    X.  Any of the four rotations about Z would machine identically; fixing one
    makes the result reproducible.
    """
    axes = stock_axes(infos)
    if axes is None:
        return None
    k = tool_axis(infos, axes)
    z = axes[k]
    rest = [axes[j] for j in range(3) if j != k]
    # longer extent along X: use the span of the face centroids along each axis
    spans = []
    for ax in rest:
        vals = [float(np.asarray(i.get("centre", (0, 0, 0)), float) @ ax)
                for i in infos if i.get("type") == 0]
        spans.append((max(vals) - min(vals)) if vals else 0.0)
    x = rest[0] if spans[0] >= spans[1] else rest[1]
    y = rest[1] if spans[0] >= spans[1] else rest[0]
    R = np.array([_unit(x), _unit(y), _unit(z)], dtype=float)
    # keep a right-handed frame so the rotation has determinant +1
    if np.linalg.det(R) < 0:
        R[1] *= -1.0
    return R


def rotation_about_zs(infos: Sequence[Dict[str, Any]]) -> Optional[np.ndarray]:
    return orientation_matrix(infos)


def angle_between(R1: np.ndarray, R2: np.ndarray) -> float:
    """Rotation angle (degrees) of R1 @ R2.T."""
    c = (float(np.trace(R1 @ R2.T)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# ---------------------------------------------------------------------------
# applying it to an OCC shape
# ---------------------------------------------------------------------------
def rotate_shape(shape, R: np.ndarray):
    """Rotate `shape` by the 3x3 matrix R (a pure rotation about the origin)."""
    from OCP.OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.OCP.gp import gp_Trsf

    tr = gp_Trsf()
    tr.SetValues(float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), 0.0,
                 float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), 0.0,
                 float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), 0.0)
    moved = BRepBuilderAPI_Transform(shape, tr, True)   # copy=True keeps the input
    if not moved.IsDone():
        raise RuntimeError("OpenCASCADE could not apply the orientation transform")
    return moved.Shape()


def orient_shape(shape, faces, infos) -> Tuple[Any, Dict[str, Any]]:
    """Put an arbitrarily oriented part into its machining frame.

    Returns ``(shape, report)``.  When the part is already axis aligned the
    ORIGINAL shape object is returned, so every existing result is unchanged.

    The report is attached to the analysis payload: which way the part was
    turned, why, and the evidence used, so a re-orientation can never happen
    silently.
    """
    report = {"applied": False, "reason": "", "rotation_deg": 0.0,
              "tool_axis": None, "evidence": {}}
    if not infos:
        report["reason"] = "no faces"
        return shape, report
    if is_world_axis_aligned(infos):
        report["reason"] = ("part is already aligned to the world axes; left as "
                            "authored (no transform applied)")
        return shape, report
    R = orientation_matrix(infos)
    if R is None:
        report["reason"] = ("part is not axis aligned and the stock frame could "
                            "not be derived from its planar faces")
        return shape, report
    angle = angle_between(R, np.eye(3))
    if angle < math.degrees(ALIGN_TOL):
        report["reason"] = "part is already aligned to the world axes; left as authored"
        return shape, report
    new_shape = rotate_shape(shape, R)
    report.update({
        "applied": True,
        "rotation_deg": round(angle, 3),
        "matrix": [[round(float(v), 6) for v in row] for row in R],
        "tool_axis": "the stock axis with the most coaxial cylindrical faces",
        "reason": (f"part was authored {angle:.2f} deg away from the world axes; "
                   "the model and the single-setup planner both expect the stock "
                   "block axis-aligned with the tool axis on +Z, so the part was "
                   "rotated into its own stock frame before measurement"),
    })
    return new_shape, report
