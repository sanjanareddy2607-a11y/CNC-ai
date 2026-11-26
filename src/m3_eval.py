# src/m3_eval.py
"""Evaluation utilities shared by the training script and the generalisation study.

Everything here is measured, never estimated:
  * face-level accuracy / macro-F1 / per-class precision, recall, F1
  * expected calibration error (ECE, 15 equal-width confidence bins) and NLL
  * temperature scaling fitted on a held-out split only (never on test)
  * out-of-distribution conditions built with the exact direction transform
    from m2d_frame (a rigid re-orientation of the same part)

numpy note: this environment's numpy dot/matmul/LAPACK crash the interpreter, so
no linear algebra is done here; only elementwise work and sklearn metrics.
"""
import glob

import numpy as np
import torch
import torch_geometric  # noqa: F401  (needed to unpickle Data objects)
from sklearn.metrics import f1_score, precision_recall_fscore_support

from m2d_frame import (ENCODING_CANONICAL, ENCODING_STOCK, ENCODING_WORLD, MIRROR_X,
                       apply_to_directions, encode_graph, rotation, frame_is_ambiguous)

N_CLASSES = 25

# Out-of-distribution conditions.  A tuple (name, matrix) rotates/reflects the
# stored face directions; "random3d" applies a different 3-D orientation to each
# part, which is what a real CAD file authored in an arbitrary frame looks like.
OOD_CONDITIONS = [
    ("rot_x_90", rotation("x", 90)),
    ("rot_x_37", rotation("x", 37)),
    ("rot_z_90", rotation("z", 90)),
    ("rot_y_61", rotation("y", 61)),
    ("mirror_x", MIRROR_X),
    ("random3d", None),
]


def load_graphs(directory, split, limit=0, offset=0):
    """Loads (up to `limit`) PyG graphs from `<directory>/<split>_*.pt` shards."""
    files = sorted(glob.glob(f"{directory}/{split}_*.pt"))
    if not files:
        raise FileNotFoundError(f"no {split}_*.pt shards in {directory}")
    out = []
    for f in files:
        out += torch.load(f, weights_only=False)
        if limit and len(out) >= limit + offset:
            break
    return out[offset:offset + limit] if limit else out[offset:]


def prepare(graphs, encoding):
    """Applies the requested face encoding to every graph."""
    if encoding == ENCODING_WORLD:
        return list(graphs)
    if encoding in (ENCODING_CANONICAL, ENCODING_STOCK):
        return [encode_graph(g, encoding=encoding) for g in graphs]
    raise ValueError(f"unknown encoding {encoding!r}")


def _batch_logits(model, graphs, batch_size=64):
    """Logits for a list of graphs, in order."""
    from torch_geometric.data import Batch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(graphs), batch_size):
            chunk = graphs[i:i + batch_size]
            out.append(model(Batch.from_data_list(chunk)))
    return torch.cat(out)


def predict_logits(model, graphs, batch_size=64):
    return _batch_logits(model, graphs, batch_size).numpy()


def probs_from_logits(logits, temperature=1.0):
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(probs, y, bins=15):
    """Expected calibration error over equal-width confidence bins."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total, err = 0, 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i else (conf >= lo) & (conf <= hi)
        n = int(m.sum())
        if n:
            total += n
            err += n * abs(correct[m].mean() - conf[m].mean())
    return float(err / max(total, 1))


def nll(probs, y):
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.log(p).mean())


def metrics(probs, y, classes=N_CLASSES):
    """Face-level metrics: accuracy, macro-F1, per-class P/R/F1, ECE, NLL."""
    pred = probs.argmax(1)
    labels = list(range(classes))
    p, r, f, support = precision_recall_fscore_support(
        y, pred, labels=labels, zero_division=0)
    return {
        "faces": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
        "ece": ece(probs, y),
        "nll": nll(probs, y),
        "mean_confidence": float(probs.max(1).mean()),
        "majority_baseline": float(np.bincount(y, minlength=classes).max() / len(y)),
        "per_class": {
            int(c): {"precision": float(p[c]), "recall": float(r[c]),
                     "f1": float(f[c]), "support": int(support[c])}
            for c in labels if support[c]
        },
    }


def fit_temperature(logits, y, grid=None):
    """Temperature that minimises NLL on the given (validation) logits.

    Fitted on validation data only; the test split is never used to choose it.
    """
    if grid is None:
        grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 61))
    best_t, best_nll = 1.0, float("inf")
    for t in grid:
        v = nll(probs_from_logits(logits, t), y)
        if v < best_nll:
            best_t, best_nll = float(t), v
    return best_t, best_nll


def apply_area_scale(g, factor):
    """Multiply the area-fraction column (x[:,6]) by `factor`.

    A compound of N solids normalised globally divides every face area by the
    area of ALL N bodies, so each part's area fractions shrink by about 1/N.
    Scaling the column reproduces exactly that input shift without re-reading
    any CAD file.
    """
    import copy

    is_dict = isinstance(g, dict)
    x = np.array(g["x"] if is_dict else g.x, dtype=np.float32, copy=True)
    x[:, 6] = x[:, 6] * float(factor)
    g2 = copy.copy(g)
    if is_dict:
        g2["x"] = x
    else:
        g2.x = torch.tensor(x)
    return g2


# Area-fraction shifts equivalent to 2, 5 and 10 bodies sharing one compound.
COMPOUND_SCALES = [("compound_2_bodies", 0.5), ("compound_5_bodies", 0.2),
                   ("compound_10_bodies", 0.1)]


def random_rotations(n, seed=0):
    """n independent 3-D rotation matrices (a real part can be authored in any)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a, b, c = rng.uniform(0, 2 * np.pi, 3)
        rz1, ry, rz2 = rotation("z", np.degrees(a)), rotation("y", np.degrees(b)), rotation("z", np.degrees(c))
        out.append(np.einsum("ij,jk->ik", np.einsum("ij,jk->ik", rz1, ry), rz2))
    return out


def ood_report(model, raw_graphs, encoding, temperature=1.0):
    """Accuracy / confidence / agreement for each out-of-distribution condition.

    `raw_graphs` must hold the ORIGINAL world-coordinate face vectors.  Each
    condition is applied there and the result is then encoded with the model's
    own encoding - the order a re-authored CAD file goes through in production.
    Transforming an already-encoded graph would corrupt a canonical encoding and
    would not test the deployed path.
    """
    graphs = prepare(raw_graphs, encoding)
    base_logits = predict_logits(model, graphs)
    base_probs = probs_from_logits(base_logits, temperature)
    base_pred = base_probs.argmax(1)
    y = np.concatenate([g.y.numpy() for g in graphs])
    rows = {"clean": {
        "accuracy": float((base_pred == y).mean()),
        "mean_confidence": float(base_probs.max(1).mean()),
        "prediction_agreement": 1.0,
        "faces": int(len(y)),
    }}
    rots = random_rotations(len(raw_graphs))
    for name, mat in OOD_CONDITIONS:
        if mat is None:
            moved = [apply_to_directions(g, r) for g, r in zip(raw_graphs, rots)]
        else:
            moved = [apply_to_directions(g, mat) for g in raw_graphs]
        variant = prepare(moved, encoding)
        logits = predict_logits(model, variant)
        probs = probs_from_logits(logits, temperature)
        pred = probs.argmax(1)
        rows[name] = {
            "accuracy": float((pred == y).mean()),
            "mean_confidence": float(probs.max(1).mean()),
            "prediction_agreement": float((pred == base_pred).mean()),
            "faces": int(len(y)),
        }
    for name, factor in COMPOUND_SCALES:
        variant = prepare([apply_area_scale(g, factor) for g in raw_graphs], encoding)
        logits = predict_logits(model, variant)
        probs = probs_from_logits(logits, temperature)
        pred = probs.argmax(1)
        rows[name] = {
            "accuracy": float((pred == y).mean()),
            "mean_confidence": float(probs.max(1).mean()),
            "prediction_agreement": float((pred == base_pred).mean()),
            "faces": int(len(y)),
        }
    return rows


def ambiguity_rate(graphs):
    """Share of graphs whose canonical frame has tied leading axes."""
    return float(np.mean([frame_is_ambiguous(np.asarray(g.x)) for g in graphs])) if graphs else 0.0
