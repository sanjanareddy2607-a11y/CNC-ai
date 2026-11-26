"""Tests for the frame-invariant face encoding (src/m2d_frame.py).

Run:  python webapp/tests/test_frame_encoding.py
Exits non-zero on failure, prints one line per check.
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from m2d_frame import (MIRROR_X, apply_to_directions, canonical_frame,  # noqa: E402
                       encode_graph, frame_is_ambiguous, rotation, sym3_eig)
from torch_geometric.data import Data  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    if not cond:
        failures.append(name)


def box_graph(dims=(60.0, 30.0, 10.0)):
    """Axis-aligned box: 6 faces, area fractions and outward normals are exact."""
    L, W, H = dims
    areas = [W * H, W * H, L * H, L * H, L * W, L * W]          # +/-X, +/-Y, +/-Z
    dirs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    total = sum(areas)
    x = np.zeros((6, 11), dtype=np.float32)
    x[:, 0] = 1.0                                               # all planes
    x[:, 6] = np.array(areas) / total
    x[:, 7:10] = np.array(dirs, dtype=np.float32)
    ei = np.array([[0, 1, 2, 3, 4, 5], [1, 0, 3, 2, 5, 4]], dtype=np.int64)
    ea = np.zeros((6, 5), dtype=np.float32)
    ea[:, 0] = 1.0                                              # convex
    return Data(x=torch.tensor(x), edge_index=torch.tensor(ei), edge_attr=torch.tensor(ea))


# 1. Jacobi eigen-solver agrees with a known symmetric matrix.
m = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 5.0]])
vals, vecs = sym3_eig(m)
check("jacobi eigenvalues", np.allclose(sorted(vals), [1.0, 3.0, 5.0], atol=1e-9), str(vals))
res = np.einsum("ij,jk->ik", m, vecs) - np.einsum("ij,j->ij", vecs, vals)
check("jacobi eigenvectors", float(np.abs(res).max()) < 1e-8, f"{float(np.abs(res).max()):.2e}")

# 2. Box frame: distinct dims -> unambiguous; cube -> ambiguous (real tie).
check("box frame unambiguous", not frame_is_ambiguous(np.asarray(box_graph().x)))
check("cube frame ambiguous", frame_is_ambiguous(np.asarray(box_graph((20, 20, 20)).x)))

# 3. Encoding is invariant under rotation and reflection.
g = box_graph()
base = encode_graph(g).x[:, 7:10].numpy()
for name, mat in (("rot_x_37", rotation("x", 37)), ("rot_z_23", rotation("z", 23)),
                  ("mirror_x", MIRROR_X)):
    got = encode_graph(apply_to_directions(g, mat)).x[:, 7:10].numpy()
    check(f"encode invariant: {name}", float(np.abs(got - base).max()) < 1e-5,
          f"maxdiff {float(np.abs(got - base).max()):.2e}")

# 4. Box faces encode as one-hot |cos| triplets (a face is normal to one axis).
tri = np.sort(base, axis=1)
check("box normals are one-hot", np.allclose(tri, [[0, 0, 1]] * 6, atol=1e-5), str(tri[:2]))

# 5. Frame is built from planar faces only, and stays finite for a cylinder-only shape.
x = np.zeros((3, 11), dtype=np.float32)
x[:, 1] = 1.0
x[:, 6] = 1 / 3
x[:, 7:10] = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
gcyl = Data(x=torch.tensor(x), edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, 5)))
enc = encode_graph(gcyl).x[:, 7:10].numpy()
check("cylinder-only encoding finite", np.isfinite(enc).all())

# 6. load_model keeps legacy checkpoints on the world encoding (no behaviour change).
from m3_predict import load_model, predict_probs  # noqa: E402
ckpt = os.path.join(ROOT, "results", "best_gnn.pt")
if os.path.exists(ckpt):
    model = load_model(ckpt)
    check("legacy checkpoint encoding", getattr(model, "encoding", None) == "world",
          str(getattr(model, "encoding", None)))
    check("legacy checkpoint temperature", float(getattr(model, "temperature", 1.0)) == 1.0)
    p = predict_probs(model, {"x": np.asarray(box_graph().x), "edge_index": np.asarray(box_graph().edge_index),
                              "edge_attr": np.asarray(box_graph().edge_attr)})
    check("predict_probs shape", p.shape == (6, 25) and np.allclose(p.sum(1), 1.0, atol=1e-5))
else:
    print("SKIP  checkpoint tests (results/best_gnn.pt missing)")

print()
if failures:
    print(f"{len(failures)} check(s) failed: {failures}")
    sys.exit(1)
print("all frame-encoding checks passed")
