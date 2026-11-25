# src/feedback_retrain.py
"""Human-in-the-loop retraining and evaluation workflow (research feature 2, CLI).

This is the ONLY path by which expert corrections can reach a model. It never
touches results/best_gnn.pt: it trains a candidate checkpoint into
results/feedback/ and reports metrics so a human decides whether to promote it.

Label provenance (stated honestly in the output):
  * faces of a corrected feature  -> expert-verified label
  * every other face              -> the production model's prediction, marked as
                                     a WEAK label (no expert confirmation)

Splitting is per part, so no part contributes faces to both train and validation.

Usage (from the project root):

    python src/feedback_retrain.py --parts data/raw/fresh3 \
        --corrections results/feedback/corrections.jsonl --epochs 60

Corrections are matched to a part by job_id when the STEP file for that job is
present as <job_id>.step in --parts, otherwise by feature bounding box (tolerance
--bbox-tol mm) against the features recognised in each part.
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "webapp"))
sys.path.insert(0, str(ROOT / "src"))
os.chdir(str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from m1_cad_reader import load_step, get_faces  # noqa: E402
from m2_graph_builder import build_graph, to_pyg  # noqa: E402
from m2c_canonical import canonical_axes  # noqa: E402
from m3_predict import load_model  # noqa: E402
from m3_gnn_model import FaceGNN  # noqa: E402
from m4_feature_grouper import predict_probs, extract_features, bbox_of  # noqa: E402


def load_corrections(path):
    rows = []
    if not Path(path).exists():
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def bbox_close(a, b, tol):
    if not a or not b or len(a) != 6 or len(b) != 6:
        return False
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def build_dataset(parts, corrections, model, bbox_tol):
    samples = []
    expert_faces = 0
    weak_faces = 0
    unmatched = []

    for path in parts:
        shape = load_step(path)
        _, faces = get_faces(shape)
        g = canonical_axes(build_graph(shape))
        probs = predict_probs(model, g)
        pred = probs.argmax(1)
        feats = extract_features(faces, probs, g)

        labels = pred.copy()
        verified = np.zeros(len(labels), dtype=bool)
        used = set()
        for ci, c in enumerate(corrections):
            if ci in used:
                continue
            matched = None
            if c.get("job_id") and Path(path).stem == c["job_id"]:
                matched = next((f for f in feats
                                if f["bbox"] and bbox_close(f["bbox"],
                                                            c.get("geometry", {}).get("bbox"),
                                                            bbox_tol)), None)
            else:
                gb = (c.get("geometry") or {}).get("bbox")
                for f in feats:
                    if bbox_close(f["bbox"], gb, bbox_tol):
                        matched = f
                        break
            if matched is None:
                continue
            used.add(ci)
            for fi in matched["faces"]:
                labels[fi] = int(c["corrected_class"])
                verified[fi] = True

        expert_faces += int(verified.sum())
        weak_faces += int((~verified).sum())
        samples.append({
            "part": Path(path).name,
            "data": to_pyg(g),
            "labels": torch.tensor(labels, dtype=torch.long),
            "verified": torch.tensor(verified),
        })
        for ci, c in enumerate(corrections):
            if ci not in used:
                unmatched.append(c)

    return samples, expert_faces, weak_faces, unmatched


def train_eval(samples, epochs, seed, lr, val_frac):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    order = list(range(len(samples)))
    rng.shuffle(order)
    n_val = max(1, int(round(len(samples) * val_frac))) if len(samples) > 1 else 0
    val_idx, train_idx = order[:n_val], order[n_val:]
    if not train_idx:
        train_idx, val_idx = val_idx, []

    model = FaceGNN(n_classes=25)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    losses = []

    for epoch in range(epochs):
        model.train()
        total = 0.0
        for i in train_idx:
            s = samples[i]
            opt.zero_grad()
            logits = model(s["data"])
            # expert-verified faces are weighted 3x; weak labels are not trusted equally
            w = torch.where(s["verified"], torch.tensor(3.0), torch.tensor(1.0))
            loss = F.cross_entropy(logits, s["labels"], reduction="none")
            loss = (loss * w).mean()
            loss.backward()
            opt.step()
            total += float(loss)
        losses.append(total / max(1, len(train_idx)))

    model.eval()
    metrics = {"per_class": {}, "accuracy": None, "verified_accuracy": None}
    y_true, y_pred, ver_true, ver_pred = [], [], [], []
    with torch.no_grad():
        for i in val_idx:
            s = samples[i]
            p = model(s["data"]).argmax(1)
            y_true.extend(s["labels"].tolist())
            y_pred.extend(p.tolist())
            mask = s["verified"]
            if mask.any():
                ver_true.extend(s["labels"][mask].tolist())
                ver_pred.extend(p[mask].tolist())

    if y_true:
        metrics["accuracy"] = round(float(np.mean(np.array(y_true) == np.array(y_pred))), 4)
    if ver_true:
        metrics["verified_accuracy"] = round(
            float(np.mean(np.array(ver_true) == np.array(ver_pred))), 4)

    # per-class precision / recall / F1
    classes = sorted(set(y_true))
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        metrics["per_class"][str(c)] = {
            "support": sum(1 for t in y_true if t == c),
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        }
    if y_true:
        cm = defaultdict(Counter)
        for t, p in zip(y_true, y_pred):
            cm[t][p] += 1
        metrics["confusion"] = {str(k): dict(v) for k, v in cm.items()}
    metrics["loss_curve"] = [round(v, 4) for v in losses[::max(1, len(losses) // 20)]]
    return model, metrics, len(train_idx), len(val_idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True,
                    help="directory of STEP files used in the review session")
    ap.add_argument("--corrections", default="results/feedback/corrections.jsonl")
    ap.add_argument("--out", default="results/feedback")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--val-frac", type=float, default=0.3)
    ap.add_argument("--bbox-tol", type=float, default=0.5)
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    a = ap.parse_args()

    corrections = load_corrections(a.corrections)
    parts = sorted(Path(a.parts).glob("**/*.st*p"))
    print(f"parts: {len(parts)}  corrections: {len(corrections)}")
    if not parts:
        print("No STEP files in --parts.")
        return
    if not corrections:
        print("No corrections recorded yet, so there is nothing to learn from. "
              "Use the Research Lab tab (or POST /api/feedback) to record expert "
              "corrections first.")
        return

    model_dir = a.ckpt if os.path.isabs(a.ckpt) else str(ROOT / a.ckpt)
    prod = load_model(model_dir)
    samples, expert_faces, weak_faces, unmatched = build_dataset(
        parts, corrections, prod, a.bbox_tol)

    print(f"expert-verified face labels: {expert_faces}")
    print(f"weak (model-derived) labels: {weak_faces}")
    if unmatched:
        print(f"WARNING: {len(unmatched)} correction(s) could not be matched to any "
              "face; they are ignored.")
    if expert_faces == 0:
        print("No correction matched a recognised feature. Check --bbox-tol or the "
              "corrections file.")
        return

    if len(samples) < 2:
        print("WARNING: fewer than two parts, so no held-out validation is possible. "
              "Training the candidate anyway and reporting training-fit only.")

    candidate, metrics, n_train, n_val = train_eval(
        samples, a.epochs, a.seed, a.lr, a.val_frac)

    out = ROOT / a.out
    os.makedirs(out, exist_ok=True)
    ckpt_path = out / "candidate_gnn.pt"
    torch.save(candidate.state_dict(), ckpt_path)
    metrics.update({
        "parts": len(samples),
        "train_parts": n_train,
        "val_parts": n_val,
        "expert_verified_face_labels": expert_faces,
        "weak_model_labels": weak_faces,
        "epochs": a.epochs,
        "seed": a.seed,
        "note": "Candidate only. results/best_gnn.pt was not modified. Promote by "
                "deliberate replacement after reviewing these metrics.",
        "label_provenance": "expert-corrected faces are verified; all other faces "
                            "carry the production model's prediction as a weak label",
    })
    (out / "candidate_metrics.json").write_text(json.dumps(metrics, indent=2),
                                               encoding="utf-8")

    print(f"\nvalidation accuracy      : {metrics['accuracy']}")
    print(f"verified-face accuracy   : {metrics['verified_accuracy']}")
    print(f"candidate checkpoint     : {ckpt_path}")
    print(f"metrics                  : {out / 'candidate_metrics.json'}")
    print("\nThe production model was NOT changed. Review the metrics, then promote "
          "manually if the candidate is better on held-out parts.")


if __name__ == "__main__":
    main()
