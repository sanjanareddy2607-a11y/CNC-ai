# src/m3_generalisation_study.py
"""Feature-level generalisation study on CAD parts the model never saw.

What is measured
----------------
For each part in data/raw/heldout and data/raw/fresh3 (486 CadQuery parts with
feature-level ground truth in the sibling .json, generated after - and
independently of - the MFCAD++ training set):

  * detected features vs ground-truth features, matched by kind (hole / pocket)
    and bounding-box centre within 3 mm - the same rule eval_overlap_v3 uses;
  * per-class precision / recall / F1 at feature level;
  * how many detected features the process planner refused, by reason category
    (this is the "excessive skipped features" symptom);
  * confidence statistics (mean, share below the 0.60 abstain floor).

Every part is also run a second time after a rigid re-orientation of the B-Rep
(37 deg about X composed with 23 deg about Z).  Recognition should not depend on
the frame a part was authored in; detected centres are mapped back through the
inverse transform before matching.  The single-+Z-setup planner cannot machine a
tilted part at all, so machinability is reported separately from recognition.

Usage:
    python src/m3_generalisation_study.py --out results/gen_study \
        --model production=results/best_gnn.pt --model canonical=results/gen_study/best_gnn_canon.pt
"""
import argparse
import json
import math
import os
import time

import numpy as np

from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf

from m1_cad_reader import face_info, get_faces, load_step
from m2_graph_builder import build_graph
from m2c_canonical import canonical_axes
from m3_predict import load_model
from m4_feature_grouper import bbox_of, extract_features, predict_probs
from m5_process_planner import plan_operations_detailed

# MFCAD++ class -> feature kind used by the in-repo ground truth.
KIND = {}
for c in (1, 12):
    KIND[c] = "hole"
for c in (13, 14, 15, 16):
    KIND[c] = "pocket"
for c in (5, 6, 7, 17, 18, 19):
    KIND[c] = "slot"
for c in (8, 9, 10, 20, 21, 22):
    KIND[c] = "step"
for c in (2, 3, 4):
    KIND[c] = "passage"

TOL_MM = 3.0
ABSTAIN_CONF = 0.60


def _rotation(x_deg=37.0, z_deg=23.0):
    trsf = gp_Trsf()
    trsf.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), math.radians(x_deg))
    trsf2 = gp_Trsf()
    trsf2.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), math.radians(z_deg))
    trsf = trsf.Multiplied(trsf2)
    return trsf


def _map_back(point, trsf):
    p = gp_Pnt(*point)
    p.Transform(trsf.Inverted())
    return (p.X(), p.Y(), p.Z())


def _detections(feats, origin, inverse=None):
    """Feature centres in the ORIGINAL part frame.

    `origin` is the (xmin, ymin, zmin) of the original stock and is subtracted
    LAST, after the detection has been mapped back through the inverse of the
    rigid transform.  Subtracting the tilted part's own minimum first would mix
    two coordinate frames.
    """
    out = []
    for f in feats:
        bb = f.get("bbox")
        if bb is None:
            continue
        c = [(bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2, (bb[2] + bb[5]) / 2]
        if inverse is not None:
            c = _map_back(c, inverse)
        out.append({"kind": KIND.get(int(f["class"]), "other"),
                    "cls": int(f["class"]), "name": f["name"],
                    "x": c[0] - origin[0], "y": c[1] - origin[1],
                    "confidence": float(f.get("confidence", 0.0))})
    return out


def _match(gt, dets):
    used, pairs = set(), []
    for gi, g in enumerate(gt):
        best = None
        for di, d in enumerate(dets):
            if di in used or d["kind"] != g["kind"]:
                continue
            dist = math.dist((g["x"], g["y"]), (d["x"], d["y"]))
            if dist < TOL_MM and (best is None or dist < best[0]):
                best = (dist, di)
        if best is not None:
            used.add(best[1])
            pairs.append((gi, best[1]))
    return pairs, used


def _prf(tp, n_gt, n_det):
    prec = tp / n_det if n_det else 0.0
    rec = tp / n_gt if n_gt else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def expected_class(g):
    """Ground-truth kind refined to the MFCAD class the pipeline should emit."""
    if g["kind"] == "hole":
        return "hole_through" if g.get("through") else "hole_blind"
    return "pocket_rect" if g["kind"] == "pocket" else g["kind"]


CLASS_ID = {"hole_through": 1, "hole_blind": 12, "pocket_rect": 14}


class Accum:
    def __init__(self):
        self.gt = {}
        self.det = {}
        self.tp = {}
        self.gt_cls = {}
        self.tp_cls = {}
        self.conf = []
        self.refused = {}
        self.n_det_total = 0
        self.gt_total = 0

    def add(self, gt, dets, refused):
        for g in gt:
            self.gt[g["kind"]] = self.gt.get(g["kind"], 0) + 1
            k = expected_class(g)
            self.gt_cls[k] = self.gt_cls.get(k, 0) + 1
            self.gt_total += 1
        for d in dets:
            self.det[d["kind"]] = self.det.get(d["kind"], 0) + 1
            self.n_det_total += 1
            self.conf.append(d["confidence"])
        pairs, _ = _match(gt, dets)
        for gi, di in pairs:
            self.tp[gt[gi]["kind"]] = self.tp.get(gt[gi]["kind"], 0) + 1
            k = expected_class(gt[gi])
            if dets[di]["cls"] == CLASS_ID.get(k):
                self.tp_cls[k] = self.tp_cls.get(k, 0) + 1
        for cat, n in refused.items():
            self.refused[cat] = self.refused.get(cat, 0) + n

    def report(self):
        per_class = {}
        for k in sorted(set(self.gt) | set(self.det)):
            per_class[k] = {"support": self.gt.get(k, 0), "detected": self.det.get(k, 0),
                            "true_positive": self.tp.get(k, 0),
                            **_prf(self.tp.get(k, 0), self.gt.get(k, 0), self.det.get(k, 0))}
        tp_all = sum(self.tp.values())
        tp_cls_all = sum(self.tp_cls.values())
        conf = np.array(self.conf) if self.conf else np.zeros(1)
        class_exact = {
            k: {"support": self.gt_cls[k], "true_positive": self.tp_cls.get(k, 0),
                "recall": self.tp_cls.get(k, 0) / max(self.gt_cls[k], 1)}
            for k in sorted(self.gt_cls)
        }
        return {
            "ground_truth_features": self.gt_total,
            "detected_features": self.n_det_total,
            "true_positives": tp_all,
            "true_positives_class_exact": tp_cls_all,
            "overall": _prf(tp_all, self.gt_total, self.n_det_total),
            "class_exact_recall": tp_cls_all / max(self.gt_total, 1),
            "per_class_exact": class_exact,
            "per_class": per_class,
            "confidence": {"mean": float(conf.mean()),
                           "below_0.60": int((conf < ABSTAIN_CONF).sum()),
                           "share_below_0.60": float((conf < ABSTAIN_CONF).mean())},
            "refused_by_planner": dict(sorted(self.refused.items())),
            "refused_total": int(sum(self.refused.values())),
        }


def run_part(shape, faces, model, stock_for_plan, origin, inverse=None):
    g = canonical_axes(build_graph(shape))
    probs = predict_probs(model, g)
    feats = extract_features(faces, probs, g)
    _, _, exclusions = plan_operations_detailed(feats, stock_for_plan)
    refused = {}
    for ex in exclusions.values():
        refused[ex["category"]] = refused.get(ex["category"], 0) + 1
    dets = _detections(feats, origin, inverse=inverse)
    return dets, refused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", default=[])
    ap.add_argument("--limit", type=int, default=40, help="parts per directory")
    ap.add_argument("--model", action="append", default=[],
                    help="label=path checkpoint (repeatable); default production only")
    ap.add_argument("--out", default=os.path.join("results", "gen_study"))
    a = ap.parse_args()

    dirs = a.dir or [os.path.join("data", "raw", "heldout"), os.path.join("data", "raw", "fresh3")]
    models = a.model or ["production=results/best_gnn.pt"]
    ckpts = [(lab, load_model(path)) for lab, path in (m.split("=", 1) for m in models)]
    os.makedirs(a.out, exist_ok=True)

    acc = {(lab, cond): Accum() for lab, _ in ckpts for cond in ("original", "reoriented")}
    trsf = _rotation()
    files = []
    for d in dirs:
        found = sorted(f for f in os.listdir(d) if f.endswith(".step"))
        files += [(d, f) for f in found[:a.limit]]
    print(f"parts: {len(files)} from {dirs}", flush=True)

    t0 = time.time()
    for n, (d, f) in enumerate(files, 1):
        path = os.path.join(d, f)
        meta = json.load(open(path[:-5] + ".json"))
        gt = meta["features"]
        try:
            base = load_step(path)
            _, base_faces = get_faces(base)
            base_infos = [face_info(x) for x in base_faces]
            x0, y0, z0, x1, y1, z1 = bbox_of(base_faces)
            stock = {"xmin": x0, "ymin": y0, "zmin": z0, "xmax": x1, "ymax": y1, "zmax": z1}

            tilted = BRepBuilderAPI_Transform(base, trsf, True).Shape()
            _, t_faces = get_faces(tilted)
            t_infos = [face_info(x) for x in t_faces]
            # The tilted part's own bounding box, so detection centres are in its frame.
            tx0, ty0, tz0, tx1, ty1, tz1 = bbox_of(t_faces)
            t_stock = {"xmin": tx0, "ymin": ty0, "zmin": tz0, "xmax": tx1, "ymax": ty1, "zmax": tz1}
        except Exception as e:                                     # noqa: BLE001
            print(f"  skip {f}: {e}", flush=True)
            continue

        origin = (x0, y0, z0)
        for lab, model in ckpts:
            dets, refused = run_part(base, base_faces, model, stock, origin)
            acc[(lab, "original")].add(gt, dets, refused)
            dets_t, refused_t = run_part(tilted, t_faces, model, t_stock, origin,
                                         inverse=trsf)
            acc[(lab, "reoriented")].add(gt, dets_t, refused_t)

        if n % 10 == 0:
            print(f"  {n}/{len(files)}  ({(time.time() - t0) / 60:.1f} min)", flush=True)

    out = {}
    for (lab, cond), a_ in acc.items():
        out[f"{lab}|{cond}"] = a_.report()
        r = out[f"{lab}|{cond}"]
        print(f"\n{lab} / {cond}: truth {r['ground_truth_features']}  "
              f"detected {r['detected_features']}  TP {r['true_positives']}  "
              f"P {r['overall']['precision']:.3f} R {r['overall']['recall']:.3f} "
              f"F1 {r['overall']['f1']:.3f}  class-exact recall {r['class_exact_recall']:.3f}")
        for k, v in r["per_class"].items():
            print(f"   {k:8s} support {v['support']:4d} detected {v['detected']:4d} "
                  f"P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f}")
        for k, v in r["per_class_exact"].items():
            print(f"   {k:13s} support {v['support']:4d} class-exact TP {v['true_positive']:4d} "
                  f"recall {v['recall']:.3f}")
        print(f"   confidence mean {r['confidence']['mean']:.3f}, "
              f"below 0.60: {r['confidence']['share_below_0.60']:.3f}; "
              f"refused {r['refused_total']} {r['refused_by_planner']}")

    with open(os.path.join(a.out, "feature_level.json"), "w") as fh:
        json.dump({"parts": len(files), "dirs": dirs, "results": out}, fh, indent=2)
    print(f"\nwrote {os.path.join(a.out, 'feature_level.json')}")


if __name__ == "__main__":
    main()
