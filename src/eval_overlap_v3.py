# src/eval_overlap_v3.py   (VERSION 3: 4 modes: raw/fixed x rule-on/rule-off, false-alarm rate, relabel tracking)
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
                    "flag": bool(flag),
                    "relabelled_by_rule": bool(f.get("relabelled_by_rule", False))})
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
    
    # False-alarm rate: share of correct detections (matched with right class) carrying a review flag
    row["correct_flagged"] = sum(1 for gi, di in matched.items() if cls_ok[gi] and dets[di]["flag"])
    # Features relabelled by O-ring rule and how many of those are flagged
    row["relabelled"] = sum(1 for d in dets if d["relabelled_by_rule"])
    row["relabelled_flagged"] = sum(1 for d in dets if d["relabelled_by_rule"] and d["flag"])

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
    c_flagged = sum(r["correct_flagged"] for r in sel)
    fa_rate = c_flagged / tpc if tpc else 0.0
    rel = sum(r["relabelled"] for r in sel)
    rel_fl = sum(r["relabelled_flagged"] for r in sel)
    print(f"  {label} (n={len(sel)}): features {gt}, found {tp}, class also right {tpc}, extra {fp} | "
          f"recall {rec:.3f} precision {pre:.3f} F1 {f1:.3f} | class-aware recall {tpc / max(gt, 1):.3f} | "
          f"false-alarm rate {fa_rate:.3f} ({c_flagged}/{tpc}) | "
          f"relabelled_by_rule {rel} ({rel_fl} flagged) | "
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
        tp_ov = sum(r["tp_ov"] for r in over)
        tp_ov_cls = sum(r["tp_ov_class"] for r in over)
        print(f"    features INSIDE the overlap groups: found {tp_ov}/{g1}, "
              f"class also right {tp_ov_cls}/{g1} (class-aware recall {tp_ov_cls / max(g1, 1):.3f})")
        for cat in sorted({r["category"] for r in over}):
            sel = [r for r in over if r["category"] == cat]
            g1_cat = sum(r["gt_ov"] for r in sel)
            tp_cat = sum(r["tp_ov"] for r in sel)
            tpc_cat = sum(r["tp_ov_class"] for r in sel)
            fp_cat = sum(r["fp"] for r in sel)
            fail = [r for r in sel if r["failing"]]
            sil = sum(1 for r in fail if r["silent"])
            rel_cat = sum(r["relabelled"] for r in sel)
            rel_fl_cat = sum(r["relabelled_flagged"] for r in sel)
            print(f"      {cat:14s} n={len(sel):2d} overlap features: found {tp_cat}/{g1_cat}, "
                  f"class right {tpc_cat}/{g1_cat} | extra {fp_cat} | relabelled {rel_cat} ({rel_fl_cat} fl) | "
                  f"failing parts {len(fail)} (silent {sil})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("data", "raw", "overlap"))
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    ap.add_argument("--sigs", default="results/signatures.json")
    ap.add_argument("--limit", type=int, default=0, help="parts per category (0 = all)")
    ap.add_argument("--out", default=os.path.join("results", "overlap_v3.csv"))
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

    modes = [("raw_norule", False, False),
             ("raw_rule", False, True),
             ("fixed_norule", True, False),
             ("fixed_rule", True, True)]
    rows = {m[0]: [] for m in modes}

    for name, step, meta in parts:
        gt = meta["features"]
        shape = load_step(step)
        _, faces = get_faces(shape)
        infos = [face_info(f) for f in faces]
        x0, y0, z0, x1, y1, z1 = bbox_of(faces)
        stock = {"xmin": x0, "ymin": y0, "zmin": z0, "xmax": x1, "ymax": y1, "zmax": z1}
        
        g_raw = build_graph(shape)
        g_fixed = canonical_axes(g_raw)
        probs_raw = predict_probs(model, g_raw)
        probs_fixed = predict_probs(model, g_fixed)

        for mname, use_fixed, use_rule in modes:
            g = g_fixed if use_fixed else g_raw
            probs = probs_fixed if use_fixed else probs_raw
            feats = extract_features(faces, probs, g, use_or_rule=use_rule)
            flags = [bool(review_reasons(f, infos, allowed)) for f in feats]
            r = score(gt, detections(feats, flags, stock))
            r.update({"part": name, "category": meta["category"]})
            rows[mname].append(r)

        r_rn, r_rr = rows["raw_norule"][-1], rows["raw_rule"][-1]
        r_fn, r_fr = rows["fixed_norule"][-1], rows["fixed_rule"][-1]
        print(f"{name:17s} truth {r_fr['gt']:2d} | raw [no-rule: {r_rn['tp_class']:2d} ok, rule: {r_rr['tp_class']:2d} ok]"
              f" | axis-fixed [no-rule: {r_fn['tp_class']:2d} ok, rule: {r_fr['tp_class']:2d} ok, wrong: {r_fr['wrong_n']:2d}]")

    summarize(rows["raw_norule"], "RAW (WITHOUT axis fix, WITHOUT O-ring rule)")
    summarize(rows["raw_rule"], "RAW + O-RING RULE (WITHOUT axis fix, WITH O-ring rule)")
    summarize(rows["fixed_norule"], "AXIS FIX ONLY (WITH axis fix, WITHOUT O-ring rule)")
    summarize(rows["fixed_rule"], "AXIS FIX + O-RING RULE (WITH axis fix, WITH O-ring rule)")

    bad = [r for r in rows["fixed_rule"] if r["failing"]]
    print(f"\nFAILING PARTS WITH AXIS FIX + O-RING RULE: {len(bad)} of {len(rows['fixed_rule'])}   (* = inside an overlap group)")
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
                    "failing", "silent", "wrong_n", "wrong_flagged", "correct_flagged", "relabelled", "relabelled_flagged",
                    "missed", "extra", "classwrong"])
        for mname, _, _ in modes:
            for r in rows[mname]:
                w.writerow([mname, r["part"], r["category"], r["gt"], r["tp"], r["tp_class"], r["fp"], r["gt_ov"],
                            r["tp_ov"], r["tp_ov_class"], r["failing"], r["silent"], r["wrong_n"],
                            r["wrong_flagged"], r["correct_flagged"], r["relabelled"], r["relabelled_flagged"],
                            " ; ".join(r["missed"]), " ; ".join(r["extra"]), " ; ".join(r["classwrong"])])
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
