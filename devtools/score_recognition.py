#!/usr/bin/env python3
"""Recognition scorer: compares the pipeline against the corpus ground truth.

Corpus: the 480 annotated fixtures under data/raw/ (bench / fresh3 / heldout /
overlap). Each .json lists the features the part is *supposed* to have:
  hole   : x, y, d, depth, through, in_overlap
  pocket : x, y, sx, sy, depth, in_overlap

Matching rule (deliberately strict and unchanged from src/eval_overlap.py so the
numbers are comparable with earlier runs): a detection matches a ground-truth
feature when it lands in the same family (hole / pocket / slot / step / passage /
other) and its centre is within TOL mm in XY. One detection matches at most one
ground-truth feature and vice versa.

What this reports
  - per-family precision / recall / F1
  - per-class (through vs blind) agreement
  - detections that match nothing  -> false positives
  - ground truth that matched nothing -> false negatives
  - of the false positives / false negatives, how many the system flagged for
    review and how many it produced silently

This is EVALUATION ON THE EXISTING CURATED CORPUS, not independent external
validation. The 480 fixtures were authored for this project; they are not the
model's training data, but they are also not an external benchmark.

Usage:
  python devtools/score_recognition.py                     # all 480
  python devtools/score_recognition.py --split heldout
  python devtools/score_recognition.py --split threeholes  # by filename prefix
  python devtools/score_recognition.py --json out.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import devtools.occ_compat  # noqa: F401,E402

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "webapp"))

TOL = 3.0  # mm, same as src/eval_overlap.py

FAMILY = {}
for k in (1, 12):
    FAMILY[k] = "hole"
for k in (13, 14, 15, 16):
    FAMILY[k] = "pocket"
for k in (5, 6, 7, 17, 18, 19):
    FAMILY[k] = "slot"
for k in (8, 9, 10, 20, 21, 22):
    FAMILY[k] = "step"
for k in (2, 3, 4):
    FAMILY[k] = "passage"
for k in (0, 11, 23):
    FAMILY[k] = "other"


def load_gt(json_path: str) -> list[dict]:
    meta = json.load(open(json_path))
    return meta.get("features", [])


COUNTABLE_STATES = ("verified",)


def detections(feats, stock, states=COUNTABLE_STATES) -> list[dict]:
    """Detections that count towards precision/recall.

    A candidate the evidence layer REJECTED is not a detection: its geometry
    contradicts the class the model gave it. Counting it as one would keep the
    wrong answer in the precision figure, which is the opposite of what the
    evidence layer is for. Rejected and uncertain candidates are reported
    separately by `layer_counts()` so nothing is hidden.
    """
    out = []
    for f in feats:
        bb = f.get("bbox")
        if bb is None:
            continue
        bx0, by0, _, bx1, by1, _ = bb
        cls = int(f.get("class", -1))
        st = f.get("recognition_state")
        if states is not None and st is not None and st not in states:
            continue
        out.append({
            "family": FAMILY.get(cls, "other"),
            "cls": cls,
            "name": f.get("name"),
            "x": (bx0 + bx1) / 2 - stock["xmin"],
            "y": (by0 + by1) / 2 - stock["ymin"],
            "flagged": bool(f.get("needs_review") or f.get("review_required")),
            "state": f.get("recognition_state"),
            "reason_code": (f.get("evidence") or {}).get("reason_code"),
        })
    return out


def match(gt, dets):
    """Greedy nearest-centre matching inside the same family."""
    used, matched = set(), {}
    for gi, g in enumerate(gt):
        best = None
        for di, d in enumerate(dets):
            if di in used or d["family"] != g["kind"]:
                continue
            dist = math.dist((g["x"], g["y"]), (d["x"], d["y"]))
            if dist < TOL and (best is None or dist < best[0]):
                best = (dist, di)
        if best is not None:
            used.add(best[1])
            matched[gi] = best[1]
    return matched, used


def class_ok(g, d) -> bool:
    if g["kind"] == "hole":
        return d["cls"] == (1 if g.get("through") else 12)
    return d["cls"] == 14


def score(rows: list[dict]) -> dict:
    """Aggregate already-collected per-part rows."""
    agg = collections.Counter()
    per_family = collections.defaultdict(collections.Counter)
    per_class = collections.defaultdict(collections.Counter)
    for r in rows:
        for g in r["gt"]:
            agg["gt"] += 1
            per_family[g["kind"]]["gt"] += 1
            key = ("hole_through" if g.get("through") else "hole_blind") \
                if g["kind"] == "hole" else g["kind"]
            per_class[key]["gt"] += 1
        for gi, di in r["matched"].items():
            g, d = r["gt"][gi], r["dets"][di]
            agg["tp"] += 1
            per_family[g["kind"]]["tp"] += 1
            key = ("hole_through" if g.get("through") else "hole_blind") \
                if g["kind"] == "hole" else g["kind"]
            per_class[key]["tp"] += 1
            if class_ok(g, d):
                agg["tp_class"] += 1
                per_class[key]["tp_class"] += 1
        fn = [i for i in range(len(r["gt"])) if i not in r["matched"]]
        fp = [i for i in range(len(r["dets"])) if i not in r["used"]]
        agg["fn"] += len(fn)
        agg["fp"] += len(fp)
        agg["fp_flagged"] += sum(1 for i in fp if r["dets"][i]["flagged"])
        agg["fn_flagged"] += sum(1 for i in fn if r["gt"][i].get("in_overlap"))
        agg["flagged_total"] += sum(1 for d in r["dets"] if d["flagged"])
        agg["dets"] += len(r["dets"])
    def prf(c):
        tp, gt, fp = c["tp"], c["gt"], c["fp"]
        rec = tp / gt if gt else 0.0
        pre = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = 2 * pre * rec / (pre + rec) if (pre + rec) else 0.0
        return rec, pre, f1
    rec, pre, f1 = prf(agg)
    return {
        "parts": len(rows),
        "gt_features": agg["gt"],
        "detections": agg["dets"],
        "true_positives": agg["tp"],
        "tp_class_correct": agg["tp_class"],
        "false_positives": agg["fp"],
        "false_negatives": agg["fn"],
        "fp_flagged": agg["fp_flagged"],
        "fp_silent": agg["fp"] - agg["fp_flagged"],
        "flagged_detections": agg["flagged_total"],
        "recall": round(rec, 4), "precision": round(pre, 4), "f1": round(f1, 4),
        "class_aware_recall": round(agg["tp_class"] / agg["gt"], 4) if agg["gt"] else 0.0,
        "per_family": {
            k: dict(v, **_prf(v)) for k, v in sorted(per_family.items())
        },
        "per_class": {
            k: dict(v, **_prf(v)) for k, v in sorted(per_class.items())
        },
    }


def _prf(c):
    tp, gt, fp = c["tp"], c["gt"], c["tp"]
    rec = tp / gt if gt else 0.0
    pre = tp / (c["tp"] + c.get("fp", 0)) if c["tp"] else 0.0
    return {"recall": round(rec, 4), "precision": round(pre, 4)}


def layer_counts(feats) -> dict:
    """The five layers the application must keep separate."""
    import collections as _c
    states = _c.Counter(f.get("recognition_state") for f in feats)
    return {
        "candidates": len(feats),
        "verified": states.get("verified", 0),
        "uncertain": states.get("uncertain", 0),
        "rejected": states.get("rejected", 0),
        "unassessed": states.get(None, 0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--split", default="", help="bench|fresh3|heldout|overlap, or a name prefix")
    ap.add_argument("--ckpt", default=str(ROOT / "results" / "best_gnn.pt"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", default="")
    ap.add_argument("--verbose", action="store_true", help="list every failure")
    ap.add_argument("--count-states", default="verified",
                    help="comma list of recognition states that count as detections "
                         "(default: verified). Use 'all' to ignore the evidence layer.")
    a = ap.parse_args()

    from m0_preprocess import load_and_measure, build_model_graph
    from m3_predict import load_model, predict_probs
    from m4_feature_grouper import extract_features, bbox_of
    from m5_process_planner import plan_operations_detailed

    model = load_model(a.ckpt)
    json_files = sorted(glob.glob(os.path.join(a.dir, "*", "*.json")))
    if a.split:
        json_files = [j for j in json_files if Path(j).parent.name == a.split
                      or Path(j).stem.startswith(a.split)]
    if a.limit:
        json_files = json_files[:a.limit]

    rows, failures = [], []
    for j in json_files:
        step = os.path.splitext(j)[0] + ".step"
        if not os.path.exists(step):
            continue
        gt = load_gt(j)
        try:
            me = load_and_measure(step)
            g = build_model_graph(me["shape"], me["faces"], me["infos"])["graph"]
            probs = predict_probs(model, g)
            feats = extract_features(me["faces"], probs, g, infos=me["infos"])
            x0, y0, z0, x1, y1, z1 = bbox_of(me["faces"])
        except Exception as e:  # an import/recognition failure is itself a result
            failures.append({"part": Path(step).stem, "error": f"{type(e).__name__}: {e}"})
            continue
        stock = {"xmin": x0, "ymin": y0, "zmin": z0, "xmax": x1, "ymax": y1, "zmax": z1}
        ops, skipped, excl = plan_operations_detailed(feats, stock)
        # mark review state on each feature without changing the pipeline
        planned = {o["feature"] for o in ops}
        for i, f in enumerate(feats):
            f["_planned"] = i in planned
            f["_excluded"] = i in excl
        if a.count_states == "all":
            dets = detections(feats, stock, states=None)
        else:
            dets = detections(feats, stock,
                              states=tuple(a.count_states.split(",")))
        m, u = match(gt, dets)
        rows.append({"part": Path(step).stem, "gt": gt, "dets": dets,
                     "matched": m, "used": u, "exclusions": len(excl),
                     "features": len(feats), "planned": len(ops),
                     "layers": layer_counts(feats),
                     "raw_features": len(feats)})
        fn = [gt[i] for i in range(len(gt)) if i not in m]
        fp = [dets[i] for i in range(len(dets)) if i not in u]
        if fn or fp:
            failures.append({"part": Path(step).stem,
                             "false_negatives": [f"{g['kind']}@({g['x']:.0f},{g['y']:.0f})"
                                                 for g in fn],
                             "false_positives": [f"{d['name']}@({d['x']:.0f},{d['y']:.0f})"
                                                 for d in fp]})

    s = score(rows)
    print(f"\n===== RECOGNITION SCORE ({a.split or 'all'}) =====")
    print("Evaluation on the existing curated corpus - NOT independent external validation.")
    print(f"  parts                 : {s['parts']}")
    print(f"  ground-truth features : {s['gt_features']}")
    print(f"  detections            : {s['detections']}")
    print(f"  true positives        : {s['true_positives']}")
    print(f"  false positives       : {s['false_positives']} "
          f"(flagged {s['fp_flagged']}, SILENT {s['fp_silent']})")
    print(f"  false negatives       : {s['false_negatives']}")
    print(f"  recall / precision / F1: {s['recall']:.4f} / {s['precision']:.4f} / {s['f1']:.4f}")
    print(f"  class-aware recall    : {s['class_aware_recall']:.4f}")
    lay = collections.Counter()
    for r in rows:
        for k, v in r["layers"].items():
            lay[k] += v
    print(f"  layers (all candidates kept visible): {dict(lay)}")
    print("\n  per family:")
    for k, v in s["per_family"].items():
        print(f"    {k:9s} gt={v['gt']:5d} tp={v['tp']:5d} "
              f"recall={v['recall']:.3f} precision={v['precision']:.3f}")
    print("\n  per class:")
    for k, v in s["per_class"].items():
        print(f"    {k:14s} gt={v['gt']:5d} tp={v['tp']:5d} "
              f"recall={v['recall']:.3f} precision={v['precision']:.3f}")
    if failures:
        print(f"\n  failing parts: {len(failures)}")
        if a.verbose:
            for f in failures:
                if "error" in f:
                    print(f"    {f['part']}: IMPORT/RECOGNITION ERROR {f['error']}")
                else:
                    print(f"    {f['part']}: missed={f['false_negatives']} "
                          f"extra={f['false_positives']}")
    if a.json:
        slim = [{k: v for k, v in r.items() if k not in ("used",)}
                for r in rows]
        for r in slim:
            r["matched"] = {str(k): v for k, v in r["matched"].items()}
        Path(a.json).write_text(json.dumps({"summary": s, "failures": failures,
                                            "rows": slim}, indent=1))
        print(f"\n  written to {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
