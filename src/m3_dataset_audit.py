# src/m3_dataset_audit.py
"""Measured audit of the training data and of the shipped model's fit.

Reports, from the actual files on disk (nothing assumed):
  * MFCAD++ split sizes, faces per part, class support, class balance
  * whether the training parts are axis-aligned (the OOD trigger) and how often
    the canonical frame is ambiguous
  * solids per part in a STEP sample (assembly coverage of the training set)
  * the feature mix of the in-repo CAD parts (what the model is asked about in
    practice, and which classes it has never seen)
  * the shipped checkpoint's accuracy on TRAIN vs TEST graphs (overfit gap)

Usage: python src/m3_dataset_audit.py --data C:/cnc-data/processed_v2 --out results/gen_study
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch_geometric  # noqa: F401

from m3_eval import load_graphs, predict_logits, probs_from_logits
from m3_predict import load_model
from m2d_frame import canonical_frame, frame_is_ambiguous

_CLASSES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables", "classes.txt")
CLASSES = [l.strip().split(" ", 1)[1] for l in open(_CLASSES_FILE) if l.strip()]


def graph_stats(graphs, label):
    axis_hits, faces, edges, amb, cls = 0, [], [], 0, {}
    for g in graphs:
        x = np.asarray(g.x, dtype=float)
        y = g.y.numpy()
        # Is the PART authored in the same frame as the training set?  That is
        # true when its canonical frame is an axis permutation (every column has
        # exactly one component of magnitude ~1).  Individual feature faces may
        # still be slanted - that is what tests generic plane angles.
        frame = canonical_frame(x)
        if frame is not None:
            dominates = (np.abs(frame) > 1 - 1e-3).sum(0)
            axis_hits += int(bool((dominates == 1).all()))
        faces.append(len(x))
        edges.append(int(g.edge_index.shape[1]))
        amb += int(frame_is_ambiguous(x))
        for c in y:
            cls[int(c)] = cls.get(int(c), 0) + 1
    n = len(graphs)
    total_faces = int(sum(faces))
    return {
        "graphs": n,
        "faces": total_faces,
        "faces_per_part_mean": float(np.mean(faces)),
        "directed_edges_per_face": float(sum(edges) / max(total_faces, 1)),
        "fully_axis_aligned_parts": axis_hits,
        "fully_axis_aligned_share": axis_hits / max(n, 1),
        "ambiguous_frame_share": amb / max(n, 1),
        "class_support": {CLASSES[c]: int(v) for c, v in sorted(cls.items())},
        "classes_present": len(cls),
        "classes_missing": [CLASSES[c] for c in range(25) if c not in cls],
        "class_max_share": max(cls.values()) / max(total_faces, 1),
        "label": label,
    }


def step_solid_sample(root, split="train", n=60):
    """Solids/shells per part in the STEP sample (assembly coverage)."""
    from m1_cad_reader import count_subshapes, load_step

    files = sorted(glob.glob(os.path.join(root, "step", split, "*.st*p")))[:n]
    solids, shells, bad = [], [], 0
    for f in files:
        try:
            s, sh, _ = count_subshapes(load_step(f))
            solids.append(s)
            shells.append(sh)
        except Exception:
            bad += 1
    return {"parts_checked": len(solids), "read_failures": bad,
            "solids_per_part": {"min": int(min(solids)), "max": int(max(solids)),
                                "mean": float(np.mean(solids))} if solids else {},
            "multi_solid_parts": int(sum(1 for s in solids if s > 1))}


def inrepo_parts(dirs):
    kinds, cats, n = {}, {}, 0
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            meta = json.load(open(f))
            n += 1
            cats[meta.get("category", "?")] = cats.get(meta.get("category", "?"), 0) + 1
            for feat in meta.get("features", []):
                kinds[feat["kind"]] = kinds.get(feat["kind"], 0) + 1
    return {"parts": n, "feature_kinds": kinds, "categories": cats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="C:/cnc-data/processed_v2")
    ap.add_argument("--mfcad-root", default="C:/cnc-data/MFCAD_dataset/MFCAD++_dataset")
    ap.add_argument("--out", default=os.path.join("results", "gen_study"))
    ap.add_argument("--graph-sample", type=int, default=3000)
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    train = load_graphs(a.data, "train", limit=a.graph_sample)
    test = load_graphs(a.data, "test", limit=a.graph_sample)
    out = {
        "mfcad_train_sample": graph_stats(train, "train"),
        "mfcad_test_sample": graph_stats(test, "test"),
        "mfcad_step_sample": step_solid_sample(a.mfcad_root),
        "inrepo_parts": inrepo_parts([os.path.join("data", "raw", d)
                                      for d in ("bench", "heldout", "fresh3", "overlap")]),
    }

    if os.path.exists(a.ckpt):
        model = load_model(a.ckpt)
        for name, graphs in (("train", train[:1500]), ("test", test[:1500])):
            logits = predict_logits(model, graphs, 64)
            y = np.concatenate([g.y.numpy() for g in graphs])
            p = probs_from_logits(logits, getattr(model, "temperature", 1.0))
            out[f"shipped_model_{name}"] = {
                "accuracy": float((p.argmax(1) == y).mean()),
                "mean_confidence": float(p.max(1).mean()),
                "faces": int(len(y)),
            }
        out["shipped_model_overfit_gap"] = (
            out["shipped_model_train"]["accuracy"] - out["shipped_model_test"]["accuracy"])

    with open(os.path.join(a.out, "dataset_audit.json"), "w") as f:
        json.dump(out, f, indent=2)

    for k, v in out.items():
        if isinstance(v, dict):
            print(k, json.dumps(v)[:600])
        else:
            print(k, v)


if __name__ == "__main__":
    main()
