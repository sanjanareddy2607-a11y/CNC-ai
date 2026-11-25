# src/eval_overlap.py   (VERSION 2: also checks through/blind class and the review flag)
import os, glob, json, math, csv, argparse
from m1_cad_reader import load_step, get_faces, face_info
from m2_graph_builder import build_graph
from m2c_canonical import canonical_axes
from m3_predict import load_model
from m4_feature_grouper import predict_probs, extract_features, bbox_of
from m4c_validate import load_allowed
from run_pipeline import review_reasons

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


def detections(feats, flags, stock):
    out = []
    for f, flag in zip(feats, flags):
        bb = f.get("bbox")
        if bb is None:
            continue
        bx0, by0, _, bx1, by1, _ = bb
        out.append({"group": GROUP.get(f["class"], "other"), "cls": f["class"], "name": f["name"],
                    "x": (bx0 + bx1) / 2 - stock["xmin"], "y": (by0 + by1) / 2 - stock["ymin"],
                    "flag": bool(flag)})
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


def class_ok(g, d):
    if g["kind"] == "hole":
        return d["cls"] == (1 if g["through"] else 12)     # through = class 1, blind = class 12
    return d["cls"] == 14                                   # rectangular pocket


def tag(d):
    return "[flagged]" if d["flag"] else "[NOT flagged]"


def score(gt, dets):
    matched, used = match(gt, dets)
    cls_ok = {gi: class_ok(gt[gi], dets[di]) for gi, di in matched.items()}
    unmatched = [dets[di] for di in range(len(dets)) if di not in used]
    wrong_class = [(gt[gi], dets[matched[gi]]) for gi, ok in cls_ok.items() if not ok]
    wrong = unmatched + [d for _, d in wrong_class]
    row = {"gt": len(gt), "tp": len(matched), "fp": len(unmatched),
           "tp_class": sum(1 for ok in cls_ok.values() if ok),
           "gt_ov": sum(1 for g in gt if g["in_overlap"]),
           "tp_ov": sum(1 for gi in matched if gt[gi]["in_overlap"]),
           "tp_ov_class": sum(1 for gi, ok in cls_ok.items() if ok and gt[gi]["in_overlap"]),
           "gt_other": sum(1 for g in gt if not g["in_overlap"]),
           "tp_other": sum(1 for gi in matched if not gt[gi]["in_overlap"])}
    row["wrong_n"] = len(wrong)
    row["wrong_flagged"] = sum(1 for d in wrong if d["flag"])
    row["failing"] = bool(row["tp_class"] < row["gt"] or row["fp"] > 0)
    row["silent"] = bool(row["failing"] and row["wrong_flagged"] == 0)
    row["missed"] = [f"{g['kind']}@({g['x']:.0f},{g['y']:.0f})" + ("*" if g["in_overlap"] else "")
                     for gi, g in enumerate(gt) if gi not in matched]
    row["extra"] = [f"{d['name']}@({d['x']:.0f},{d['y']:.0f}) {tag(d)}" for d in unmatched]
    row["classwrong"] = [f"{g['kind']}@({g['x']:.0f},{g['y']:.0f}) called {d['name']} {tag(d)}"
                         for g, d in wrong_class]
    return row


def prf(tp, gt, fp):
    rec = tp / gt if gt else 0.0
    pre = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * pre * rec / (pre + rec) if (pre + rec) else 0.0
    return rec, pre, f1


def line(sel, label):
    gt, tp, fp = sum(r["gt"] for r in sel), sum(r["tp"] for r in sel), sum(r["fp"] for r in sel)
    tpc = sum(r["tp_class"] for r in sel)
    rec, pre, f1 = prf(tp, gt, fp)
    fail = [r for r in sel if r["failing"]]
    silent = [r for r in fail if r["silent"]]
    print(f"  {label} (n={len(sel)}): features {gt}, found {tp}, class also right {tpc}, extra {fp} | "
          f"recall {rec:.3f} precision {pre:.3f} F1 {f1:.3f} | class-aware recall {tpc / max(gt, 1):.3f} | "
          f"failing parts {len(fail)} (review flag silent on {len(silent)})")


def summarize(rows, title):
    print(f"\n==== {title} ====")
    clean = [r for r in rows if r["category"] == "clean"]
    over = [r for r in rows if r["category"] != "clean"]
    if clean:
        line(clean, "clean parts")
    if over:
        line(over, "overlapping parts")
        g1 = sum(r["gt_ov"] for r in over)
        print(f"    features INSIDE the overlap groups: found {sum(r['tp_ov'] for r in over)}/{g1}, "
              f"class also right {sum(r['tp_ov_class'] for r in over)}/{g1}")
        for cat in sorted({r["category"] for r in over}):
            sel = [r for r in over if r["category"] == cat]
            g1 = sum(r["gt_ov"] for r in sel)
            fail = [r for r in sel if r["failing"]]
            print(f"      {cat:14s} n={len(sel):2d} overlap features: found {sum(r['tp_ov'] for r in sel)}/{g1}, "
                  f"class right {sum(r['tp_ov_class'] for r in sel)}/{g1} | extra {sum(r['fp'] for r in sel)} | "
                  f"failing parts {len(fail)} (silent {sum(1 for r in fail if r['silent'])})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("data", "raw", "overlap"))
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    ap.add_argument("--sigs", default="results/signatures.json")
    ap.add_argument("--limit", type=int, default=0, help="parts per category (0 = all)")
    ap.add_argument("--out", default=os.path.join("results", "overlap_v2.csv"))
    a = ap.parse_args()

    model = load_model(a.ckpt)
    allowed = load_allowed(a.sigs, 0.005) if os.path.exists(a.sigs) else None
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
        infos = [face_info(f) for f in faces]
        x0, y0, z0, x1, y1, z1 = bbox_of(faces)
        stock = {"xmin": x0, "ymin": y0, "zmin": z0, "xmax": x1, "ymax": y1, "zmax": z1}
        g_raw = build_graph(shape)
        for mode, g in (("raw", g_raw), ("fixed", canonical_axes(g_raw))):
            feats = extract_features(faces, predict_probs(model, g), g)
            flags = [bool(review_reasons(f, infos, allowed)) for f in feats]
            r = score(gt, detections(feats, flags, stock))
            r.update({"part": name, "category": meta["category"]})
            rows[mode].append(r)
        rr, rf = rows["raw"][-1], rows["fixed"][-1]
        print(f"{name:17s} truth {rr['gt']:2d} | raw: class-right {rr['tp_class']:2d} wrong-detections {rr['wrong_n']:2d}"
              f" | axis fix: class-right {rf['tp_class']:2d} wrong-detections {rf['wrong_n']:2d}")

    summarize(rows["raw"], "WITHOUT the axis fix (model exactly as trained)")
    summarize(rows["fixed"], "WITH the axis fix")

    bad = [r for r in rows["fixed"] if r["failing"]]
    print(f"\nFAILING PARTS WITH THE AXIS FIX: {len(bad)} of {len(rows['fixed'])}   (* = inside an overlap group)")
    for r in bad[:40]:
        bits = []
        if r["missed"]:
            bits.append("missed " + ", ".join(r["missed"]))
        if r["classwrong"]:
            bits.append("wrong class: " + ", ".join(r["classwrong"]))
        if r["extra"]:
            bits.append("extra " + ", ".join(r["extra"]))
        print(f"  {r['part']:17s} " + " | ".join(bits) + ("   <<SILENT: nothing flagged>>" if r["silent"] else ""))
    if len(bad) > 40:
        print(f"  ... and {len(bad) - 40} more (all are in the csv)")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mode", "part", "category", "gt", "tp", "tp_class", "fp", "gt_ov", "tp_ov", "tp_ov_class",
                    "failing", "silent", "wrong_n", "wrong_flagged", "missed", "extra", "classwrong"])
        for mode in ("raw", "fixed"):
            for r in rows[mode]:
                w.writerow([mode, r["part"], r["category"], r["gt"], r["tp"], r["tp_class"], r["fp"], r["gt_ov"],
                            r["tp_ov"], r["tp_ov_class"], r["failing"], r["silent"], r["wrong_n"],
                            r["wrong_flagged"], " ; ".join(r["missed"]), " ; ".join(r["extra"]),
                            " ; ".join(r["classwrong"])])
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()