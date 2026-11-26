# src/m2d_frame.py
"""Frame-invariant face encoding ("canonical frame v1").

Why this module exists
----------------------
The v1 face vector (`m2_graph_builder.build_graph`) stores each face's plane
normal / cylinder axis in the CAD file's *world* coordinates (x[7:10]).  A part
authored in a different orientation therefore produces a different input vector
for the same physical face.  The shipped model was trained on MFCAD++ blocks
that are all built axis-aligned, and it fails as soon as a part is rotated by an
angle that is not a multiple of 90 degrees (measured: 98.6 % -> 74.3 % face
accuracy under a 37 deg rotation; see docs/GENERALISATION.md).

This module derives a coordinate frame from the part itself, using only
information already in the face vector (surface type + area fraction +
direction).  No labels, no training data, no class knowledge:

  1. area-weighted second moment of the planar face normals
         M = sum_i  w_i * d_i d_i^T        (w_i = face area / total area)
  2. its eigenvectors are the part's three dominant normal directions, ordered
     by eigenvalue (the direction of the largest faces first)
  3. every face direction is expressed in that basis and reduced to |cos|.

The result is invariant to translation, rigid rotation, reflection, and (when
the eigenvalues are distinct) to any permutation of the part's axes.  The sign
is dropped, so a mirrored part yields the same vector.  Surface type, area
fraction and radius/diagonal are already invariant.

Limits (measured, reported in docs/GENERALISATION.md):
  * parts whose two leading eigenvalues are equal (square / cubic stock) have a
    genuine axis-permutation ambiguity; the encoder still returns a deterministic
    answer and the study reports how often the tie fires;
  * sign is dropped, so "floor facing +Z" and "top facing +Z" encode alike; the
    graph edge convexity is what keeps them apart;
  * this is a representation change, not a new dataset: classes absent from
    MFCAD++ remain absent.

Environment note: this machine's numpy 2.2.6 raises a hard access violation for
`a @ b`, `np.dot` and every LAPACK routine (`eigh`, `eigvalsh`, `det`).  All
linear algebra here is therefore written with einsum and a hand-rolled Jacobi
eigen-solver, which are the operations measured to work.
"""
import copy

import numpy as np

ENCODING_WORLD = "world"             # legacy: raw world-space direction in x[7:10]
ENCODING_CANONICAL = "canonical_v1"  # frame from every planar face
ENCODING_STOCK = "canonical_v2"      # frame from the largest (stock) planar faces only

# A tie is "real" when the two leading eigenvalues differ by less than this
# fraction of the largest one: the axis order is then not identifiable.
TIE_RTOL = 0.02

_EYE = np.eye(3)


def _mm(a, b):
    """3x3 (or nx3) matrix product without BLAS matmul."""
    return np.einsum("ij,jk->ik", a, b)


def _det3(m):
    """Determinant of a 3x3 matrix without LAPACK."""
    return float(m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1])
                 - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
                 + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]))


def sym3_eig(m, sweeps=24, tol=1e-18):
    """Eigen-decomposition of a symmetric 3x3 matrix by cyclic Jacobi rotation.

    Returns (values_descending, vectors) with vectors[:, k] the eigenvector of
    values[k].  Jacobi is used because np.linalg.eigh/eigvalsh crash the
    interpreter in this environment (numpy 2.2.6 + this BLAS build).
    """
    a = np.array(m, dtype=float)
    a = 0.5 * (a + a.T)
    v = _EYE.copy()
    for _ in range(sweeps):
        off = a[0, 1] ** 2 + a[0, 2] ** 2 + a[1, 2] ** 2
        if off < tol:
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = a[p, q]
            if abs(apq) < 1e-300:
                continue
            theta = (a[q, q] - a[p, p]) / (2.0 * apq)
            t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + np.sqrt(theta * theta + 1.0))
            c = 1.0 / np.sqrt(t * t + 1.0)
            s = t * c
            j = _EYE.copy()
            j[p, p], j[q, q], j[p, q], j[q, p] = c, c, s, -s
            a = _mm(_mm(j.T, a), j)
            v = _mm(v, j)
    vals = np.array([a[0, 0], a[1, 1], a[2, 2]])
    order = np.argsort(-vals)
    return vals[order], v[:, order]


def _dirs_and_weights(x, top_k=0):
    """Planar face directions and their area weights (all faces if no planes).

    top_k > 0 keeps only the k largest planar faces.  In a machined block the
    six largest planar faces are the stock faces, so a frame built from them is
    the stock frame and carries the same meaning on every part; a frame built
    from all planes is pulled off-axis by large slanted feature faces.
    """
    x = np.asarray(x, dtype=float)
    planes = x[:, 0] > 0.5
    if planes.sum() >= 3:
        d, w = x[planes, 7:10], x[planes, 6]
    else:
        # Fewer than three planar faces cannot fix a frame by themselves; fall
        # back to every directed face so the encoder never returns NaN.
        d, w = x[:, 7:10], x[:, 6]
    if top_k and len(d) > top_k:
        keep = np.argsort(-w)[:top_k]
        d, w = d[keep], w[keep]
    norm = np.sqrt((d * d).sum(1))
    keep = norm > 1e-9
    if not keep.any():
        return np.zeros((0, 3)), np.zeros(0)
    d = d[keep] / norm[keep, None]
    w = w[keep]
    if w.sum() <= 1e-12:
        w = np.ones_like(w)
    return d, w / w.sum()


def _second_moment(d, w):
    """sum_i w_i d_i d_i^T."""
    return np.einsum("i,ij,ik->jk", w, d, d)


def canonical_frame(x, top_k=0):
    """3x3 matrix whose COLUMNS are the part's canonical axes in world space.

    Deterministic and label-free.  Returns None when the geometry gives no
    usable direction at all (the caller then keeps the world encoding).
    """
    d, w = _dirs_and_weights(x, top_k=top_k)
    if len(d) == 0:
        return None
    vals, vecs = sym3_eig(_second_moment(d, w))
    if _det3(vecs) < 0:                             # keep a right-handed basis
        vecs[:, 2] *= -1.0
    return vecs


def frame_eigenvalues(x):
    """Descending eigenvalues of the direction second moment."""
    d, w = _dirs_and_weights(x)
    if len(d) == 0:
        return np.zeros(3)
    return sym3_eig(_second_moment(d, w))[0]


def frame_is_ambiguous(x, rtol=TIE_RTOL):
    """True when the two leading axes are too close to order reliably."""
    vals = frame_eigenvalues(x)
    if vals[0] <= 1e-12:
        return True
    return bool((vals[0] - vals[1]) / vals[0] < rtol)


def encode_directions(x, frame):
    """|cos| of every face direction against the 3 canonical axes."""
    d = np.asarray(x, dtype=float)[:, 7:10]
    norm = np.sqrt((d * d).sum(1))
    unit = d / np.where(norm > 1e-9, norm, 1.0)[:, None]
    return np.abs(_mm(unit, frame))


def encode_graph(g, in_place=False, encoding=ENCODING_CANONICAL):
    """Copy of graph `g` with x[7:10] replaced by the canonical |cos| triplet.

    `g` may be a dict (m2_graph_builder style) or a PyG `Data` object.
    `encoding` selects the frame source: all planar faces (canonical_v1) or the
    six largest planar faces, i.e. the stock faces (canonical_v2).
    """
    import torch

    is_dict = isinstance(g, dict)
    x = np.array(g["x"] if is_dict else g.x, dtype=np.float32, copy=True)
    frame = canonical_frame(x, top_k=6 if encoding == ENCODING_STOCK else 0)
    if frame is None:
        return g if in_place else copy.copy(g)
    x[:, 7:10] = encode_directions(x, frame).astype(np.float32)
    if in_place:
        if is_dict:
            g["x"] = x
        else:
            g.x = torch.tensor(x)
        return g
    g2 = copy.copy(g)
    if is_dict:
        g2["x"] = x
    else:
        g2.x = torch.tensor(x)
    return g2


# ---------------------------------------------------------------------------
# Out-of-distribution transforms used by the generalisation study
# ---------------------------------------------------------------------------
def rotation(axis, degrees):
    """3x3 right-handed rotation matrix about a principal axis."""
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    axis = axis.lower()
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
    raise ValueError("axis must be x, y or z")


MIRROR_X = np.diag([-1.0, 1.0, 1.0])


def apply_to_directions(g, matrix):
    """Rotate/reflect the stored face directions.

    A rigid transform of the part maps every stored normal and axis by the same
    matrix and leaves surface type, area, area fraction, radius, diagonal, edge
    length, edge angle and edge convexity unchanged.  Transforming x[7:10] alone
    is therefore an EXACT simulation of re-authoring the same part in a rotated
    or mirrored frame - no re-tessellation or STEP rewrite needed.
    """
    is_dict = isinstance(g, dict)
    x = np.array(g["x"] if is_dict else g.x, dtype=np.float32, copy=True)
    mat = np.asarray(matrix, dtype=float)
    x[:, 7:10] = np.einsum("ij,kj->ik", x[:, 7:10].astype(float), mat).astype(np.float32)
    if is_dict:
        g2 = copy.copy(g)
        g2["x"] = x
    else:
        import torch
        g2 = copy.copy(g)
        g2.x = torch.tensor(x)
    return g2


if __name__ == "__main__":
    import glob
    import torch

    shard = sorted(glob.glob("C:/cnc-data/processed_v2/test_*.pt"))
    graphs = torch.load(shard[0], weights_only=False)[:300] if shard else []
    worst, ties = 0.0, 0
    for g in graphs:
        base = encode_graph(g).x[:, 7:10].numpy()
        for mat in (rotation("x", 90), rotation("z", 37), MIRROR_X):
            got = encode_graph(apply_to_directions(g, mat)).x[:, 7:10].numpy()
            worst = max(worst, float(np.abs(got - base).max()))
        ties += int(frame_is_ambiguous(np.asarray(g.x)))
    print(f"graphs checked: {len(graphs)}   max |encode(transformed) - encode(base)| = {worst:.3e}")
    print(f"ambiguous frames (tied leading eigenvalues): {ties}/{len(graphs)}")
