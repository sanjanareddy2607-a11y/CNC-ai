# src/eval_overlap.py   (run in the cnc environment, from the cnc-ai folder)
import os, glob, json, math, csv, argparse
from m1_cad_reader import load_step, get_faces
from m2_graph_builder import build_graph
from m2c_canonical import canonical_axes
from m3_predict import load_model
from m4_feature_grouper import predict_probs, extract_features, bbox_of

TOL = 3.0          # centre tolerance in mm
GROUP = {}
for k in (1, 12):
    GROUP[k] = "hole"
for k in (13, 14, 15, 16):
    GROUP[k] = "pocket"
for k in (5, 6, 7, 17, 18, 19):
    GROUP[k] = "slot"
for k in (8, 9, 10, 20, 21, 22):
    GROUP[k] = "step"
for k in (2, 3, 4):
    GROUP[k] = "passage"
for k in (0, 11, 23):
    GROUP[k] = "other"


def detections(feats, stock):
    out = []
    for f in feats:
        bb = f.get("bbox")
        if bb is None:
            continue
        bx0, by0, _, bx1, by1, _ = bb
        out.append({"group": GROUP.get(f["class"], "other"), "name": f["name"],
                    "x": (bx0 + bx1) / 2 - stock["xmin"], "y": (by0 + by1) / 2 - stock["ymin"],
                    "d": f.get("diameter"), "size": f.get("size")})
    return out


def match(gt, dets):
    used, matched = set(), {}
    for gi, g in enumerate(gt):
        best = None
        for di, d in enumerate(dets):
            if di in used or d["group"] != g["kind"]:
                continue
            dist = math.dist((g["x"], g["y"]), (d["x"], d["y"]))
            if dist < TOL and (best is None or dist < best[0]):
                best = (dist, di)
        if best is not None:
            used.add(best[1])
            matched[gi] = best[1]
    return matched, used


def strict_ok(g, d):
    if g["kind"] == "hole":
        return d["d"] is not None and abs(d["d"] - g["d"]) < 0.5
    if d["size"] is None:
        return False
    a, b = sorted(d["size"]), sorted([g["sx"], g["sy"]])
    return abs(a[0] - b[0]) < 1.0 and abs(a[1] - b[1]) < 1.0


def score(gt, dets):
    matched, used = match(gt, dets)
    row = {"gt": len(gt), "tp": len(matched), "fp": len(dets) - len(used),
           "tp_strict": sum(1 for gi, di in matched.items() if strict_ok(gt[gi], dets[di])),
           "gt_ov": sum(1 for g in gt if g["in_overlap"]),
           "tp_ov": sum(1 for gi in matched if gt[gi]["in_overlap"]),
           "gt_other": sum(1 for g in gt if not g["in_overlap"]),
           "tp_other": sum(1 for gi in matched if not gt[gi]["in_overlap"])}
    row["missed"] = [f"{g['kind']}@({g['x']:.0f},{g['y']:.0f})" + ("*" if g["in_overlap"] else "")
                     for gi, g in enumerate(gt) if gi not in matched]
    row["extra"] = [f"{d['name']}@({d['x']:.0f},{d['y']:.0f})"
                    for di, d in enumerate(dets) if di not in used]
    return row


def prf(tp, gt, fp):
    rec = tp / gt if gt else 0.0
    pre = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * pre * rec / (pre + rec) if (pre + rec) else 0.0
    return rec, pre, f1


def summarize(rows, title):
    print(f"\n==== {title} ====")
    for label, sel in (("clean parts", [r for r in rows if r["category"] == "clean"]),
                       ("overlapping parts", [r for r in rows if r["category"] != "clean"])):
        if not sel:
            continue
        gt, tp, fp = sum(r["gt"] for r in sel), sum(r["tp"] for r in sel), sum(r["fp"] for r in sel)
        st = sum(r["tp_strict"] for r in sel)
        rec, pre, f1 = prf(tp, gt, fp)
        full = sum(1 for r in sel if r["tp"] == r["gt"] and r["fp"] == 0)
        print(f"  {label} (n={len(sel)}): features {gt}, found {tp}, extra {fp} | "
              f"recall {rec:.3f}  precision {pre:.3f}  F1 {f1:.3f} | size also right {st}/{gt} | "
              f"parts fully correct {full}/{len(sel)}")
    ov = [r for r in rows if r["category"] != "clean"]
    if ov:
        g1, t1 = sum(r["gt_ov"] for r in ov), sum(r["tp_ov"] for r in ov)
        g2, t2 = sum(r["gt_other"] for r in ov), sum(r["tp_other"] for r in ov)
        print(f"    features INSIDE the overlap groups : recall {t1}/{g1} = {t1 / max(g1, 1):.3f}")
        print(f"    other features in the same parts   : recall {t2}/{g2} = {t2 / max(g2, 1):.3f}")
        for cat in sorted({r["category"] for r in ov}):
            sel = [r for r in ov if r["category"] == cat]
            g1, t1 = sum(r["gt_ov"] for r in sel), sum(r["tp_ov"] for r in sel)
            fp = sum(r["fp"] for r in sel)
            full = sum(1 for r in sel if r["tp"] == r["gt"] and r["fp"] == 0)
            print(f"      {cat:10s} n={len(sel):2d}  overlap-feature recall {t1}/{g1} = {t1 / max(g1, 1):.3f}"
                  f"  extra detections {fp}  parts fully correct {full}/{len(sel)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("data", "raw", "overlap"))
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    ap.add_argument("--limit", type=int, default=0, help="parts per category (0 = all)")
    ap.add_argument("--out", default=os.path.join("results", "overlap_baseline.csv"))
    a = ap.parse_args()

    model = load_model(a.ckpt)
    count, parts = {}, []
    for step in sorted(glob.glob(os.path.join(a.dir, "*.step"))):
        meta = json.load(open(step[:-5] + ".json"))
        cat = meta["category"]
        count[cat] = count.get(cat, 0) + 1
        if a.limit and count[cat] > a.limit:
            continue
        parts.append((os.path.splitext(os.path.basename(step))[0], step, meta))

    rows = {"raw": [], "fixed": []}
    for name, step, meta in parts:
        gt = meta["features"]
        shape = load_step(step)
        _, faces = get_faces(shape)
        x0, y0, z0, x1, y1, z1 = bbox_of(faces)
        stock = {"xmin": x0, "ymin": y0, "zmin": z0, "xmax": x1, "ymax": y1, "zmax": z1}
        g_raw = build_graph(shape)
        for mode, g in (("raw", g_raw), ("fixed", canonical_axes(g_raw))):
            feats = extract_features(faces, predict_probs(model, g), g)
            r = score(gt, detections(feats, stock))
            r.update({"part": name, "category": meta["category"]})
            rows[mode].append(r)
        rr, rf = rows["raw"][-1], rows["fixed"][-1]
        print(f"{name:14s} truth {rr['gt']:2d} | raw: found {rr['tp']:2d} extra {rr['fp']:2d} | "
              f"with axis fix: found {rf['tp']:2d} extra {rf['fp']:2d}")

    summarize(rows["raw"], "WITHOUT the axis fix (model exactly as trained)")
    summarize(rows["fixed"], "WITH the axis fix")

    bad = [r for r in rows["fixed"] if r["missed"] or r["extra"]]
    print(f"\nFAILING PARTS WITH THE AXIS FIX: {len(bad)} of {len(rows['fixed'])}   (* = feature inside an overlap group)")
    for r in bad[:25]:
        print(f"  {r['part']:14s} missed: {', '.join(r['missed']) or '-'}  | extra: {', '.join(r['extra']) or '-'}")
    if len(bad) > 25:
        print(f"  ... and {len(bad) - 25} more (all are in the csv)")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mode", "part", "category", "gt", "tp", "fp", "tp_strict", "gt_ov", "tp_ov",
                    "gt_other", "tp_other", "missed", "extra"])
        for mode in ("raw", "fixed"):
            for r in rows[mode]:
                w.writerow([mode, r["part"], r["category"], r["gt"], r["tp"], r["fp"], r["tp_strict"],
                            r["gt_ov"], r["tp_ov"], r["gt_other"], r["tp_other"],
                            " ; ".join(r["missed"]), " ; ".join(r["extra"])])
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()