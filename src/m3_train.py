# src/m3_train.py
import os, glob, argparse, json
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from m3_gnn_model import FaceGNN, FaceMLP

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed")
ap.add_argument("--model", default="gnn", choices=["gnn", "mlp"])
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--classes", type=int, default=25)
ap.add_argument("--limit", type=int, default=0, help="max graphs per split (0 = all)")
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--out", default="results")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(0)
np.random.seed(0)


def load_split(name):
    items = []
    for f in sorted(glob.glob(os.path.join(args.data, f"{name}_*.pt"))):
        items += torch.load(f, weights_only=False)
        if args.limit and len(items) >= args.limit:
            break
    return items[:args.limit] if args.limit else items


train_ds, val_ds, test_ds = load_split("train"), load_split("val"), load_split("test")
print(f"graphs: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)
if args.model == "gnn":
    model = FaceGNN(hidden=args.hidden, n_classes=args.classes)
else:
    model = FaceMLP(hidden=args.hidden, n_classes=args.classes)
model = model.to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
print("parameters:", sum(p.numel() for p in model.parameters()))


def predict(ds):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=args.batch):
            b = b.to(dev)
            ys.append(b.y.cpu().numpy())
            ps.append(model(b).argmax(1).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


best_f1, ckpt = -1.0, os.path.join(args.out, f"best_{args.model}.pt")
for ep in range(1, args.epochs + 1):
    model.train()
    total, nb = 0.0, 0
    for b in DataLoader(train_ds, batch_size=args.batch, shuffle=True):
        b = b.to(dev)
        opt.zero_grad()
        loss = F.cross_entropy(model(b), b.y)
        loss.backward()
        opt.step()
        total += loss.item()
        nb += 1
    y, p = predict(val_ds)
    acc, f1 = accuracy_score(y, p), f1_score(y, p, average="macro")
    print(f"epoch {ep:2d}  train loss {total/nb:.4f}  val acc {acc:.4f}  val macro-F1 {f1:.4f}")
    if f1 > best_f1:
        best_f1 = f1
        torch.save(model.state_dict(), ckpt)

model.load_state_dict(torch.load(ckpt, map_location=dev))
y, p = predict(test_ds)
acc, f1 = accuracy_score(y, p), f1_score(y, p, average="macro")
majority = np.bincount(y).max() / len(y)
print(f"\nTEST ({args.model}): accuracy {acc:.4f}  macro-F1 {f1:.4f}")
print(f"(always guessing the most common class would give accuracy {majority:.4f})")

report = classification_report(y, p, digits=4, zero_division=0)
print(report)
with open(os.path.join(args.out, f"{args.model}_test_report.txt"), "w") as f:
    f.write(report)
np.savetxt(os.path.join(args.out, f"{args.model}_confusion.csv"),
           confusion_matrix(y, p, labels=list(range(args.classes))), fmt="%d", delimiter=",")
with open(os.path.join(args.out, f"{args.model}_metrics.json"), "w") as f:
    json.dump({"model": args.model, "test_accuracy": acc, "test_macro_f1": f1,
               "majority_baseline": majority, "epochs": args.epochs,
               "train_graphs": len(train_ds)}, f, indent=2)