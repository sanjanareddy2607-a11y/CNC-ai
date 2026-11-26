# src/m3_train.py
"""Train the face GNN and measure it honestly.

New in this version (all defaults preserve the old behaviour):

  --encoding {world,canonical_v1}
        "world" is the original 11-D face vector (raw world-space directions).
        "canonical_v1" is the frame-invariant vector from m2d_frame: the same
        geometry expressed in the part's own axes, so a re-oriented or mirrored
        CAD file produces the same input.  The encoding is stored inside the
        checkpoint and applied automatically at inference (m3_predict.load_model).

  --tag, --val-limit, --test-limit, --ood-graphs
        Keep experiments (e.g. the controlled world-vs-canonical comparison)
        separate and cheap.

Reported after training, on data the model never trained on:
  * face accuracy / macro-F1 / per-class precision, recall, F1
  * expected calibration error before and after temperature scaling
    (temperature fitted on the validation split only)
  * accuracy and mean confidence under rigid re-orientations of the same test
    parts (exact transform, see m2d_frame.apply_to_directions)
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report
from torch_geometric.loader import DataLoader

from m2d_frame import ENCODING_CANONICAL, ENCODING_STOCK, ENCODING_WORLD
from m3_eval import (ambiguity_rate, fit_temperature, load_graphs, metrics,
                     ood_report, predict_logits, prepare, probs_from_logits)
from m3_gnn_model import FaceGNN, FaceMLP

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed")
ap.add_argument("--model", default="gnn", choices=["gnn", "mlp"])
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--classes", type=int, default=25)
ap.add_argument("--limit", type=int, default=0, help="max graphs per split (0 = all)")
ap.add_argument("--val-limit", type=int, default=3000,
                help="graphs used for per-epoch validation (0 = all)")
ap.add_argument("--test-limit", type=int, default=0, help="graphs used for the test report (0 = all)")
ap.add_argument("--ood-graphs", type=int, default=1000,
                help="test graphs used for the re-orientation report (0 = skip)")
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--encoding", default=ENCODING_WORLD,
                choices=[ENCODING_WORLD, ENCODING_CANONICAL, ENCODING_STOCK])
ap.add_argument("--tag", default="", help="suffix for output files")
ap.add_argument("--out", default="results")
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed)
np.random.seed(args.seed)

train_ds = load_graphs(args.data, "train", limit=args.limit)
val_ds = load_graphs(args.data, "val", limit=args.val_limit or args.limit)
test_ds = load_graphs(args.data, "test", limit=args.test_limit or args.limit)
print(f"raw graphs: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}", flush=True)
raw_test = list(test_ds)          # world-coordinate graphs, kept for the OOD report

t0 = time.perf_counter()
train_ds, val_ds, test_ds = (prepare(train_ds, args.encoding),
                             prepare(val_ds, args.encoding),
                             prepare(test_ds, args.encoding))
print(f"encoding={args.encoding}  prepared in {time.perf_counter() - t0:.1f}s", flush=True)

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, flush=True)
if args.model == "gnn":
    model = FaceGNN(hidden=args.hidden, n_classes=args.classes)
else:
    model = FaceMLP(hidden=args.hidden, n_classes=args.classes)
model = model.to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
print("parameters:", sum(p.numel() for p in model.parameters()), flush=True)


def val_metrics():
    logits = predict_logits(model, val_ds, args.batch)
    y = np.concatenate([g.y.numpy() for g in val_ds])
    p = probs_from_logits(logits, 1.0)
    acc = float((p.argmax(1) == y).mean())
    m = metrics(p, y, classes=args.classes)
    return acc, m["macro_f1"], logits, y


best_f1, best_path = -1.0, os.path.join(args.out, f"best_{args.model}{args.tag}.pt")
history = []
for ep in range(1, args.epochs + 1):
    model.train()
    total, nb, te = 0.0, 0, time.perf_counter()
    for b in DataLoader(train_ds, batch_size=args.batch, shuffle=True):
        b = b.to(dev)
        opt.zero_grad()
        loss = F.cross_entropy(model(b), b.y)
        loss.backward()
        opt.step()
        total += loss.item()
        nb += 1
    acc, f1, _, _ = val_metrics()
    history.append({"epoch": ep, "train_loss": total / max(nb, 1),
                    "val_accuracy": acc, "val_macro_f1": f1,
                    "epoch_seconds": round(time.perf_counter() - te, 1)})
    print(f"epoch {ep:2d}  train loss {total / max(nb, 1):.4f}  val acc {acc:.4f}  "
          f"val macro-F1 {f1:.4f}  ({history[-1]['epoch_seconds']:.0f}s)", flush=True)
    if f1 > best_f1:
        best_f1 = f1
        torch.save({"state_dict": model.state_dict(),
                    "encoding": args.encoding,
                    "hidden": args.hidden,
                    "classes": args.classes,
                    "temperature": 1.0,
                    "epoch": ep,
                    "val_macro_f1": f1,
                    "trained_on": os.path.abspath(args.data),
                    "train_graphs": len(train_ds),
                    "seed": args.seed}, best_path)
        print(f"  saved {best_path}", flush=True)

bundle = torch.load(best_path, map_location=dev, weights_only=False)
model.load_state_dict(bundle["state_dict"])
model.eval()
print(f"best validation macro-F1 {best_f1:.4f} (epoch {bundle['epoch']})", flush=True)

# ---- calibration: fit the temperature on VALIDATION only -------------------
_, fit_f1, val_logits, val_y = val_metrics()
temperature, val_nll = fit_temperature(val_logits, val_y)
print(f"temperature (fitted on val): {temperature:.3f}  val NLL {val_nll:.4f}", flush=True)
bundle["temperature"] = temperature
torch.save(bundle, best_path)

# ---- final report on the untouched test split ------------------------------
test_logits = predict_logits(model, test_ds, args.batch)
test_y = np.concatenate([g.y.numpy() for g in test_ds])
raw = probs_from_logits(test_logits, 1.0)
cal = probs_from_logits(test_logits, temperature)
rep = metrics(raw, test_y, classes=args.classes)
rep_cal = metrics(cal, test_y, classes=args.classes)
print(f"\nTEST ({args.model}, encoding={args.encoding}): {len(test_y)} faces")
print(f"  accuracy {rep['accuracy']:.4f}  macro-F1 {rep['macro_f1']:.4f}  "
      f"(always guessing the most common class: {rep['majority_baseline']:.4f})")
print(f"  ECE {rep['ece']:.4f} -> {rep_cal['ece']:.4f} after temperature scaling "
      f"({temperature:.3f}); mean confidence {rep['mean_confidence']:.3f}")
print(classification_report(test_y, raw.argmax(1), digits=4, zero_division=0))

ood = {}
if args.ood_graphs:
    sample = raw_test[:args.ood_graphs]
    ood = ood_report(model, sample, args.encoding, temperature)
    print("re-orientation robustness (same parts, rigidly re-authored):")
    for name, row in ood.items():
        print(f"  {name:9s} accuracy {row['accuracy']:.4f}  "
              f"confidence {row['mean_confidence']:.3f}  "
              f"agreement with clean {row['prediction_agreement']:.4f}")
    print("canonical-frame ambiguity on the evaluated graphs: "
          f"{ambiguity_rate(sample):.3f}")

tag = args.tag or ""
with open(os.path.join(args.out, f"{args.model}{tag}_test_report.txt"), "w") as f:
    f.write(classification_report(test_y, raw.argmax(1), digits=4, zero_division=0))
with open(os.path.join(args.out, f"{args.model}{tag}_metrics.json"), "w") as f:
    json.dump({
        "model": args.model, "encoding": args.encoding, "tag": tag,
        "params": sum(p.numel() for p in model.parameters()),
        "train_graphs": len(train_ds), "val_graphs": len(val_ds),
        "test_faces": int(len(test_y)), "epochs": args.epochs, "seed": args.seed,
        "best_val_macro_f1": fit_f1, "temperature": temperature,
        "test": rep, "test_calibrated": {"ece": rep_cal["ece"], "nll": rep_cal["nll"]},
        "ood": ood, "history": history,
    }, f, indent=2)
print(f"\nwrote {args.out}/{args.model}{tag}_metrics.json")
