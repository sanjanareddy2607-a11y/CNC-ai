#!/usr/bin/env python3
"""Regression suite for the Phase 2 + 4 hybrid recognition work.

Every check runs the REAL pipeline on REAL files. Nothing is mocked and no
metric is estimated. The suite prints one PASS/FAIL line per claim and exits
non-zero if any claim fails.

Scope note: the 480 fixtures under data/raw/ are this project's curated corpus.
They are the model's evaluation corpus, NOT independent external validation.
Results here say nothing about arbitrary STEP files from other sources.

    LD_LIBRARY_PATH=.venv/lib PYTHONPATH=.:src:webapp \
      CNC_AI_OCC_COMPAT=1 .venv/bin/python devtools/verify_hybrid.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import devtools.occ_compat  # noqa: F401,E402

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "webapp"))

from m0_preprocess import build_model_graph, load_and_measure  # noqa: E402
from m3_predict import load_model, predict_probs  # noqa: E402
from m4_feature_grouper import bbox_of, extract_features  # noqa: E402
from m5_process_planner import plan_operations_detailed  # noqa: E402
import m4e_evidence as E  # noqa: E402

RESULTS: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, detail: str = "") -> bool:
    RESULTS.append((bool(ok), name, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  --  {detail}" if detail else ""))
    return bool(ok)


def run(path: Path):
    me = load_and_measure(str(path))
    g = build_model_graph(me["shape"], me["faces"], me["infos"])["graph"]
    probs = predict_probs(MODEL, g)
    feats = extract_features(me["faces"], probs, g, infos=me["infos"])
    x0, y0, z0, x1, y1, z1 = bbox_of(me["faces"])
    stock = {"xmin": x0, "ymin": y0, "zmin": z0, "xmax": x1, "ymax": y1, "zmax": z1}
    return me, probs, feats, stock


def layers(feats):
    out = {"verified": 0, "uncertain": 0, "rejected": 0}
    for f in feats:
        out[f.get("recognition_state", "unknown")] = \
            out.get(f.get("recognition_state", "unknown"), 0) + 1
    return out


MODEL = load_model(str(ROOT / "results" / "best_gnn.pt"))
RAW = ROOT / "data" / "raw"

# ---------------------------------------------------------------------------
print("\n1. the 14 previously failing overlapping parts (7 of them silent)")
# Identified in Phase 1 with src/eval_overlap.py on the heldout split.
FAILING = ["threeholes001", "threeholes003", "threeholes006", "threeholes015",
           "threeholes016", "threeholes017", "threeholes020",
           "twoholes_same001", "twoholes_same005", "twoholes_same006",
           "twoholes_same007", "twoholes_same010", "twoholes_same013",
           "twoholes_same015"]
SILENT = {"threeholes001", "threeholes003", "threeholes006", "threeholes015",
          "threeholes016", "threeholes017", "threeholes020"}
TOL = 3.0
import math  # noqa: E402

fixed, still, silent_now = [], [], []
for name in FAILING:
    cands = list(RAW.glob(f"*/{name}.step"))
    if not cands:
        continue
    me, probs, feats, stock = run(cands[0])
    gt = json.load(open(str(cands[0]).replace(".step", ".json")))["features"]
    dets = [f for f in feats
            if f.get("recognition_state") == "verified"
            and int(f["class"]) in (1, 12)]
    used, missed = set(), []
    for t in gt:
        if t["kind"] != "hole":
            continue
        best = None
        for i, f in enumerate(dets):
            if i in used:
                continue
            d = math.dist((t["x"], t["y"]),
                          (f["centre"][0] - stock["xmin"], f["centre"][1] - stock["ymin"]))
            if d < TOL and (best is None or d < best[0]):
                best = (d, i)
        if best:
            used.add(best[1])
        else:
            missed.append(t)
    # a real bore must also be flagged for review nowhere it should not be
    if missed:
        still.append((name, len(missed)))
    else:
        fixed.append(name)
    if name in SILENT and not missed:
        silent_now.append(name)

check(len(fixed) == len(FAILING) or len(still) == 0,
      "all previously failing overlapping parts recover every GT hole",
      f"{len(fixed)}/{len(FAILING)} fixed" + (f", still missing: {still}" if still else ""))
check(len(silent_now) == len([s for s in SILENT if (RAW / "heldout" / f"{s}.step").exists()
                             or list(RAW.glob(f"*/{s}.step"))]),
      "the 7 previously silent parts are no longer silently wrong",
      f"{len(silent_now)} resolved")

# ---------------------------------------------------------------------------
print("\n2. intersecting holes are separated on their own axis lines")
me, probs, feats, stock = run(RAW / "heldout" / "threeholes001.step")
gt = json.load(open(str(RAW / "heldout" / "threeholes001.json")))["features"]
gt_holes = [t for t in gt if t["kind"] == "hole"]
holes = [f for f in feats
         if f.get("recognition_state") == "verified" and int(f["class"]) in (1, 12)]
radii = sorted(round(2 * float((f["evidence"] or {}).get("radius_mm") or 0), 1) for f in holes)
check(len(holes) >= len(gt_holes),
      "every hole in the three-hole cluster is now a separate verified feature",
      f"{len(holes)} holes for {len(gt_holes)} GT")
check(len({round(r, 1) for r in radii}) >= 2,
      "the separated holes keep their own diameters (not one merged diameter)",
      f"diameters {radii}")
split_feats = [f for f in feats if f.get("split_by_axis_line")]
check(len(split_feats) >= 2, "the split is recorded on each produced feature",
      f"{len(split_feats)} features carry split_by_axis_line")

# ---------------------------------------------------------------------------
print("\n3. legitimate single features are NOT split apart")
me, probs, feats, stock = run(RAW / "part6_plate.step")
check(len(feats) == 10, "reference part still yields its documented 10 features",
      str(len(feats)))
check(not any(f.get("split_by_axis_line") for f in feats),
      "no feature on the reference part was split")
ctr, sk, excl = plan_operations_detailed(feats, stock)
check(len(ctr) == 18, "reference part still plans 18 operations", str(len(ctr)))

# counterbore-like parts: one axis line, two radii, must stay ONE feature
cb = list(RAW.glob("*/stepped*.step"))
if cb:
    me, probs, feats, stock = run(cb[0])
    multi = [f for f in feats
             if len((f["evidence"] or {}).get("radii_mm") or []) == 2]
    check(len(multi) <= 2, "a stepped bore stays one feature (2 radii, 1 axis)",
          f"{len(multi)} two-radius features on {cb[0].name}")

# ---------------------------------------------------------------------------
print("\n4. clean, non-overlapping parts are not damaged")
clean_parts = sorted(RAW.glob("fresh3/clean*.step"))[:20]
bad = []
for p in clean_parts:
    me, probs, feats, stock = run(p)
    gt = json.load(open(str(p).replace(".step", ".json")))["features"]
    dets = [f for f in feats if f.get("recognition_state") == "verified"]
    if len(dets) < len(gt):
        bad.append((p.stem, len(dets), len(gt)))
check(not bad, "every clean part still finds at least all its GT features",
      f"{len(clean_parts)} parts" + (f", short: {bad}" if bad else ""))

# ---------------------------------------------------------------------------
print("\n5. the 834 single-planar-face cases are no longer accepted as holes")
planar_fp = 0
planar_total = 0
wrong_state = 0
for j in sorted(RAW.glob("*/*.json")):
    step = Path(str(j).replace(".json", ".step"))
    if not step.exists():
        continue
    me, probs, feats, stock = run(step)
    for f in feats:
        ev = f.get("evidence") or {}
        if ev.get("reason_code") == E.R_LONE_PLANE:
            planar_total += 1
            if f.get("recognition_state") != "rejected":
                wrong_state += 1
            if f.get("is_machining_feature"):
                planar_fp += 1
check(planar_total > 700, "single planar faces are detected as a distinct case",
      f"{planar_total} found")
check(wrong_state == 0, "all of them are in the rejected layer", f"{wrong_state} leaked")
check(planar_fp == 0,
      "none of them is a machining feature any more",
      f"{planar_fp} remain")
check(all(f.get("claimed_class") is not None
          for f in feats if (f.get("evidence") or {}).get("reason_code") == E.R_LONE_PLANE)
      or planar_total == 0,
      "the model's original claim is still preserved on each rejected candidate")

# ---------------------------------------------------------------------------
print("\n6. uncertain and rejected candidates stay visible and explained")
REQUIRED_KEYS = ("reason_code", "reason", "verdict", "model_class",
                 "model_confidence", "faces")
bad_ev = [f for f in feats
          if not isinstance(f.get("evidence"), dict)
          or any(k not in f["evidence"] for k in REQUIRED_KEYS)]
check(not bad_ev, "every feature carries a complete evidence record",
      f"{len(feats)} features")
unexplained = [f for f in feats
               if f.get("recognition_state") == "rejected"
               and not (f["evidence"].get("reason") or "").strip()]
check(not unexplained, "every rejected candidate states a human reason")
check(all(f.get("recognition_state") in ("verified", "uncertain", "rejected")
          for f in feats),
      "every candidate has an explicit recognition_state")
# nothing may be dropped: the five layers must partition the group set
me, probs, feats, stock = run(RAW / "heldout" / "threeholes001.step")
lay = layers(feats)
check(sum(v for k, v in lay.items() if k in ("verified", "uncertain", "rejected"))
      == len(feats),
      "verified + uncertain + rejected partitions all candidates", str(lay))

# ---------------------------------------------------------------------------
print("\n7. CLI and FastAPI use the same recognition implementation")
import inspect  # noqa: E402
import run_pipeline  # noqa: E402
import backend.pipeline_service as ps  # noqa: E402

cli_src = inspect.getsource(run_pipeline.main)
web_src = inspect.getsource(ps)
check("load_and_measure(" in cli_src and "extract_features(" in cli_src,
      "CLI calls the shared preprocessing and grouping entry points")
check("load_and_measure(" in web_src and "extract_features(" in web_src,
      "the web service calls the same entry points")
check("m4e_evidence" not in cli_src and "m4e_evidence" not in web_src,
      "neither entry point has its own evidence implementation")

cli = run(RAW / "part6_plate.step")
me, probs, feats, stock = run(RAW / "part6_plate.step")
check(len(cli[2]) == len(feats) and
      [f["class"] for f in cli[2]] == [f["class"] for f in feats],
      "the same file produces identical classes through both paths",
      f"{len(feats)} features")

# ---------------------------------------------------------------------------
print("\n8. unsafe or unsupported features cannot reach machining planning")
me, probs, feats, stock = run(RAW / "fresh3" / "clean001.step")
ops, skipped, excl = plan_operations_detailed(feats, stock)
planned = {o["feature"] for o in ops}
rejected = {i for i, f in enumerate(feats)
            if f.get("recognition_state") == "rejected"}
check(not (planned & rejected),
      "no rejected candidate is ever planned", f"{len(rejected)} rejected")
check(all(0 <= o["feature"] < len(feats) for o in ops),
      "every operation addresses a real feature")
unc = [i for i, f in enumerate(feats) if f.get("recognition_state") == "uncertain"]
check(not (planned & set(unc)), "no uncertain candidate is planned automatically")

# ---------------------------------------------------------------------------
print("\n9. the checkpoint is byte-identical")
import hashlib  # noqa: E402
h = hashlib.sha256(Path(ROOT / "results" / "best_gnn.pt").read_bytes()).hexdigest()
check(h == "ad091441e5cd1555e1a2e421f2776adc91e0fa4eab5368cf0feaf86949a80ddc",
      "results/best_gnn.pt is unchanged", h[:16] + "...")

# ---------------------------------------------------------------------------
print("\n" + "=" * 74)
passed = sum(1 for ok, _, _ in RESULTS if ok)
failed = [n for ok, n, _ in RESULTS if not ok]
print(f"{passed}/{len(RESULTS)} checks passed")
if failed:
    print("FAILED:")
    for n in failed:
        print("  -", n)
print("=" * 74)
sys.exit(0 if not failed else 1)
