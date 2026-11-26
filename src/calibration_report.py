"""
src/calibration_report.py
Calibration and reliability evaluation of the GNN's per-face predictions.

The web app reports the model's softmax as an *uncalibrated* confidence. This
script produces the numbers that would justify or refute that label, and nothing
else: every figure below is computed from labelled faces of a split that exists on
disk. If the splits are missing it says so and exits without inventing a number.

Reported
--------
  ECE                expected calibration error, 15 equal-width confidence bins
                     (weighted mean of |accuracy - confidence| per bin)
  MCE                maximum calibration error over those bins
  Brier              multi-class Brier score, mean over faces of
                     sum_k (p_ik - onehot_ik)^2   (lower is better, 0..2)
  NLL                mean negative log-likelihood of the true label
  reliability table  bin, count, mean confidence, accuracy, gap
  per-class          precision, recall, F1, support (also written as CSV)
  confusion matrix   25x25, written as CSV
  OOD probe          mean max-probability and normalised entropy on optional
                     out-of-distribution STEP files, next to the in-distribution
                     reference from the same split

Usage (from the project root):

    python src/calibration_report.py --data data/processed --split test \
        --ckpt results/best_gnn.pt --out results/calibration \
        --ood ext_step/as1-oc-214.stp

The splits are the same `{split}_*.pt` PyG files that m3_train.py consumes, so
this script never re-uses the training graphs for evaluation as long as you point
--split at val or test.
"""
import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402


def load_split(data_dir: str, split: str, limit: int = 0):
    items = []
    files = sorted(glob.glob(os.path.join(data_dir, f"{split}_*.pt")))
    for f in files:
        items += torch.load(f, weights_only=False)
        if limit and len(items) >= limit:
            break
    return items[:limit] if limit else items


def collect(model, ds, batch: int = 32, dev: str = "cpu"):
    """Returns (true labels, softmax probabilities) over the whole split."""
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=batch):
            b = b.to(dev)
            ps.append(torch.softmax(model(b), 1).cpu().numpy())
            ys.append(b.y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def expected_calibration_error(y, p, n_bins: int = 15):
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows, ece, mce = [], 0.0, 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf < hi) if i < n_bins - 1 else (conf >= lo) & (conf <= hi)
        n = int(m.sum())
        if n == 0:
            rows.append({"bin": f"{lo:.2f}-{hi:.2f}", "count": 0,
                         "confidence": None, "accuracy": None, "gap": None})
            continue
        c, a = float(conf[m].mean()), float(acc[m].mean())
        gap = abs(a - c)
        ece += (n / len(y)) * gap
        mce = max(mce, gap)
        rows.append({"bin": f"{lo:.2f}-{hi:.2f}", "count": n,
                     "confidence": round(c, 4), "accuracy": round(a, 4),
                     "gap": round(gap, 4)})
    return float(ece), float(mce), rows


def brier(y, p, n_classes: int) -> float:
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def nll(y, p) -> float:
    eps = 1e-12
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], eps, 1.0))))


def per_class(y, p, n_classes: int):
    pred = p.argmax(axis=1)
    rows, cm = [], np.zeros((n_classes, n_classes), dtype=int)
    for t, pr in zip(y, pred):
        cm[int(t), int(pr)] += 1
    for k in range(n_classes):
        tp = int(cm[k, k])
        fp = int(cm[:, k].sum() - tp)
        fn = int(cm[k, :].sum() - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"class": k, "support": int(cm[k, :].sum()),
                     "precision": round(prec, 4), "recall": round(rec, 4),
                     "f1": round(f1, 4)})
    return rows, cm


def ood_probe(model, paths, names):
    """Mean max-probability and entropy on files outside the training set."""
    from m1_cad_reader import load_step, get_faces
    from m2_graph_builder import build_graph
    from m2c_canonical import canonical_axes
    from m4_feature_grouper import predict_probs

    out = []
    for path in paths:
        try:
            shape = load_step(path)
            _, faces = get_faces(shape)
            probs = predict_probs(model, canonical_axes(build_graph(shape)))
            conf = probs.max(axis=1)
            ent = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)
            out.append({"file": str(path), "faces": int(len(faces)),
                        "mean_max_probability": round(float(conf.mean()), 4),
                        "mean_normalised_entropy": round(
                            float((ent / math.log(probs.shape[1])).mean()), 4),
                        "fraction_below_0.60": round(float((conf < 0.60).mean()), 4)})
        except Exception as e:
            out.append({"file": str(path), "error": f"{type(e).__name__}: {e}"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--split", default="test", choices=["val", "test", "train"])
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    ap.add_argument("--out", default="results/calibration")
    ap.add_argument("--classes", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ood", nargs="*", default=[])
    ap.add_argument("--names", default="tables/classes.txt")
    args = ap.parse_args()

    ds = load_split(args.data, args.split, args.limit)
    if not ds:
        print("CALIBRATION NOT AVAILABLE")
        print(f"  No labelled '{args.split}' split found in {args.data} "
              f"(looked for {args.split}_*.pt).")
        print("  ECE, Brier, reliability and per-class metrics need per-face labels")
        print("  from a split that was not used for training. The MFCAD++ graph")
        print("  splits are not present in this workspace, so no calibration number")
        print("  is reported rather than inventing one.")
        print("  To produce the report: rebuild the splits with src/m2b_convert_mfcad.py")
        print("  and rmtree, then run this script with --split val or --split test.")
        return 0

    if not Path(args.ckpt).exists():
        print(f"Checkpoint not found: {args.ckpt}")
        return 1

    from m3_predict import load_model
    model = load_model(args.ckpt)

    print(f"split '{args.split}': {len(ds)} graphs, {args.limit or 'all'} used")
    y, p = collect(model, ds)
    print(f"labelled faces: {len(y)}")

    ece, mce, rows = expected_calibration_error(y, p)
    b = brier(y, p, args.classes)
    l = nll(y, p)
    pc, cm = per_class(y, p, args.classes)
    acc = float((p.argmax(1) == y).mean())
    majority = float(np.bincount(y).min() / len(y))  # placeholder replaced below
    majority = float(np.bincount(y).max() / len(y))

    names = []
    try:
        names = [ln.strip().split(" ", 1)[1] for ln in
                 Path(args.names).read_text(encoding="utf-8").splitlines() if ln.strip()]
    except Exception:
        names = [str(i) for i in range(args.classes)]

    print(f"\naccuracy {acc:.4f}   majority-class baseline {majority:.4f}")
    print(f"ECE {ece:.4f}   MCE {mce:.4f}   Brier {b:.4f}   NLL {l:.4f}")
    print("\nreliability (confidence vs accuracy):")
    for r in rows:
        if r["count"]:
            print(f"  {r['bin']}  n={r['count']:6d}  conf {r['confidence']:.3f}  "
                  f"acc {r['accuracy']:.3f}  gap {r['gap']:.3f}")
    worst = sorted((r for r in pc if r["support"]),
                   key=lambda r: r["f1"])[:5]
    print("\nlowest-F1 classes:")
    for r in worst:
        nm = names[r["class"]] if r["class"] < len(names) else "?"
        print(f"  {r['class']:2d} {nm:<28} P {r['precision']:.3f} "
              f"R {r['recall']:.3f} F1 {r['f1']:.3f} (n={r['support']})")

    ood = ood_probe(model, args.ood, names) if args.ood else []
    if ood:
        print("\nOOD probe:")
        for o in ood:
            print(f"  {o}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"calibration_{args.split}.json").write_text(json.dumps({
        "split": args.split,
        "graphs": len(ds),
        "faces": int(len(y)),
        "accuracy": round(acc, 4),
        "majority_baseline": round(majority, 4),
        "ece_15bin": round(ece, 4),
        "mce_15bin": round(mce, 4),
        "brier_multiclass": round(b, 4),
        "nll": round(l, 4),
        "reliability": rows,
        "per_class": pc,
        "ood": ood,
        "note": ("Computed from per-face labels of the requested split only. "
                 "ECE/Brier describe calibration of the softmax on this split; they "
                 "do not transfer to a different CAD distribution."),
    }, indent=2), encoding="utf-8")
    np.savetxt(out / f"confusion_{args.split}.csv", cm, fmt="%d", delimiter=",")
    print(f"\nwritten: {out / f'calibration_{args.split}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
