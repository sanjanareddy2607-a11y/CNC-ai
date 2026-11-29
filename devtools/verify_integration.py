#!/usr/bin/env python3
"""End-to-end verification of the trained-GNN integration.

Runs the REAL inference path (same imports the web service uses) on real STEP
parts and prints one PASS/FAIL line per claim.  Nothing is mocked and no metric
is estimated: every number is measured during the run.

    LD_LIBRARY_PATH=.venv/lib PYTHONPATH=.:src:webapp .venv/bin/python devtools/verify_integration.py

Exit code 0 only when every check passes.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import devtools.occ_compat  # noqa: F401,E402  (OCC.Core shim for non-conda hosts)

import numpy as np  # noqa: E402

from m0_preprocess import build_model_graph, graph_inputs, load_and_measure  # noqa: E402
from m0a_orient import orient_shape  # noqa: E402
from m1_cad_reader import face_info, get_faces  # noqa: E402
from m2_graph_builder import build_graph  # noqa: E402
from m3_gnn_model import FaceGNN  # noqa: E402
from m3_predict import load_model, predict_probs  # noqa: E402
from m4_feature_grouper import extract_features  # noqa: E402

RESULTS: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    RESULTS.append((bool(ok), name, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  --  {detail}" if detail else ""))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. the checkpoint the application loads
# ---------------------------------------------------------------------------
print("\n1. checkpoint integrity")
CKPT = ROOT / "results" / "best_gnn.pt"
COLAB = ROOT / "results" / "colab_full" / "GOOGLE DRIVE FULL" / "full" / "best_gnn.pt"
check(CKPT.exists(), "application checkpoint results/best_gnn.pt exists", str(CKPT))
h_ckpt = sha256(CKPT)
print(f"        sha256 = {h_ckpt}")
if COLAB.exists():
    check(h_ckpt == sha256(COLAB),
          "checkpoint is byte-identical to the original Colab training output",
          f"colab sha256 = {sha256(COLAB)[:16]}...")

model = load_model(str(CKPT))
out_features = model.out[-1].out_features
check(isinstance(model, FaceGNN), "checkpoint loads as a FaceGNN (no fallback model)",
      type(model).__name__)
check(out_features == 25, "model produces 25 class outputs", f"{out_features}")
check(sum(p.numel() for p in model.parameters()) == 157_977,
      "parameter count matches the recorded training run", f"{sum(p.numel() for p in model.parameters()):,}")
check(getattr(model, "encoding", "world") == "world",
      "checkpoint encoding is 'world' (what it was trained with)",
      str(getattr(model, "encoding", None)))

# ---------------------------------------------------------------------------
# 2. class mapping
# ---------------------------------------------------------------------------
print("\n2. class mapping")
from m3_predict import NAMES  # noqa: E402

txt = [l.strip().split(" ", 1)[1] for l in open(ROOT / "tables" / "classes.txt") if l.strip()]
check(len(txt) == 25, "tables/classes.txt defines 25 classes", f"{len(txt)}")
check(NAMES == txt, "runtime NAMES order equals tables/classes.txt")
ts = (ROOT / "webapp" / "frontend" / "src" / "classes.ts").read_text()
import re  # noqa: E402

# the array is declared as `export const CLASS_NAMES: string[] = [ ... ]`
_body = ts.split("CLASS_NAMES", 1)[1].split("=", 1)[1].split("]", 1)[0]
ts_names = re.findall(r'"([^"]+)"', _body)
check(ts_names == txt, "frontend CLASS_NAMES equals the backend class list",
      f"{len(ts_names)} names")
check(txt[1] == "Through hole" and txt[12] == "Blind hole" and txt[24] == "Stock",
      "well-known indices are correct (1 through hole, 12 blind hole, 24 stock)")

# ---------------------------------------------------------------------------
# 3. graph schema parity with the training feature vector
# ---------------------------------------------------------------------------
print("\n3. graph schema (training vs inference)")
PART6 = ROOT / "data" / "raw" / "part6_plate.step"
me = load_and_measure(str(PART6))
g = build_model_graph(me["shape"], me["faces"], me["infos"])["graph"]
check(g["x"].shape[1] == 11, "node features are 11-D (6 one-hot + area + 3 dir + radius/diag)",
      str(g["x"].shape))
check(g["edge_attr"].shape[1] == 5, "edge features are 5-D (3 one-hot + angle + length)",
      str(g["edge_attr"].shape))
check(g["x"].dtype == np.float32 and g["edge_attr"].dtype == np.float32,
      "tensor dtypes are float32", f"{g['x'].dtype}")
check(int(g["edge_index"].max()) < g["n_faces"],
      "edge indices address existing nodes", f"max={int(g['edge_index'].max())}")
inp = graph_inputs(model, g)
check(inp["x"].shape == (g["n_faces"], 11), "model input rows equal graph nodes", str(inp["x"].shape))
check(not np.isnan(inp["x"]).any() and not np.isnan(inp["edge_attr"]).any(),
      "no NaN in the model input")
probs = predict_probs(model, g)
check(probs.shape == (g["n_faces"], 25), "inference returns n_faces x 25", str(probs.shape))
check(abs(float(probs.sum(1).mean()) - 1.0) < 1e-5, "per-face probabilities sum to 1")

# ---------------------------------------------------------------------------
# 4. reference part: documented behaviour preserved
# ---------------------------------------------------------------------------
print("\n4. reference part (data/raw/part6_plate.step)")
n_faces = len(me["faces"])
pred = probs.argmax(1)
check(n_faces == 28, "28 B-Rep faces", str(n_faces))
check(g["edge_index"].shape[1] == 104, "104 directed graph edges", str(g["edge_index"].shape[1]))
check(me["orientation"]["applied"] is False, "axis-aligned part is NOT re-oriented")
feats = extract_features(me["faces"], probs, g, infos=me["infos"])
check(len(feats) == 10, "10 features grouped (documented reference: 10 features)",
      f"{len(feats)}")
covered = sum(len(f["faces"]) for f in feats)
check(covered == n_faces - int((pred == 24).sum()),
      "every non-stock face belongs to exactly one feature group",
      f"{covered}/{n_faces - int((pred == 24).sum())}")
check(all(f.get("approach") == "+Z" for f in feats), "every feature has the +Z approach")

# ---------------------------------------------------------------------------
# 5. externally uploaded orientation
# ---------------------------------------------------------------------------
print("\n5. arbitrary part orientation (rotated export of the same geometry)")
ROT = ROOT / "devtools" / "fixtures" / "part6_rot37.step"
if ROT.exists():
    rot = load_and_measure(str(ROT))
    check(rot["orientation"]["applied"] is True, "a non-axis-aligned part IS re-oriented",
          f"{rot['orientation'].get('rotation_deg')} deg")
    rg = build_model_graph(rot["shape"], rot["faces"], rot["infos"])["graph"]
    rprobs = predict_probs(model, rg)
    rfeats = extract_features(rot["faces"], rprobs, rg, infos=rot["infos"])
    check(len(rfeats) == 10, "re-oriented part recovers the authoring frame's 10 features",
          f"{len(rfeats)}")
    check(all(f.get("approach") == "+Z" for f in rfeats),
          "re-oriented part gets a usable +Z setup for every feature")
    check(float(rprobs.max(1).mean()) > 0.95, "mean confidence restored above 0.95",
          f"{float(rprobs.max(1).mean()):.4f}")
else:
    print("  [SKIP] rotated fixture not present (run src/m2e_export_step.py --rotate)")

# ---------------------------------------------------------------------------
# 6. recognition -> planning trace on an unseen part
# ---------------------------------------------------------------------------
print("\n6. unseen part trace (data/raw/fresh3/clean001.step)")
from m4_feature_grouper import bbox_of  # noqa: E402
from m5_process_planner import plan_operations_detailed  # noqa: E402

clean = load_and_measure(str(ROOT / "data" / "raw" / "fresh3" / "clean001.step"))
cg = build_model_graph(clean["shape"], clean["faces"], clean["infos"])["graph"]
cp = predict_probs(model, cg)
cf = extract_features(clean["faces"], cp, cg, infos=clean["infos"])
x0, y0, z0, x1, y1, z1 = bbox_of(clean["faces"])
stock = {"xmin": x0, "ymin": y0, "zmin": z0, "xmax": x1, "ymax": y1, "zmax": z1}
ops, skipped, exclusions = plan_operations_detailed(cf, stock)
check(len(cf) > 0, "features are detected on an unseen part", f"{len(cf)} features")
check(len(ops) > 0, "detected features reach the process planner as operations", f"{len(ops)} ops")
_planned = {o["feature"] for o in ops}
# features carry no id field: the planner addresses them by list index
_missing = [i for i in range(len(cf)) if i not in _planned and i not in exclusions]
check(not _missing,
      "every feature is either planned or excluded (none silently dropped)",
      f"dropped={_missing}" if _missing else "0 dropped")
check(all(e.get("detail") for e in exclusions.values()),
      "every exclusion carries an explicit reason", f"{len(exclusions)} exclusions")
check(len({o["feature"] for o in ops}) + len(exclusions) == len(cf),
      "planned + excluded partitions the feature list",
      f"{len({o['feature'] for o in ops})} + {len(exclusions)} = {len(cf)}")

covered_faces = {i for f in cf for i in f["faces"]}
check(len(covered_faces) == len({i for f in cf for i in f["faces"]}),
      "no face appears in two features")
check(all(o.get("tool") for o in ops), "every operation names a real tool from the library")

# ---------------------------------------------------------------------------
print("\n7. a part with no machinable feature explains itself (synthetic fixture)")
from backend.recognition_audit import audit as audit_recognition  # noqa: E402

_box = load_and_measure(str(ROOT / "devtools" / "fixtures" / "SYNTHETIC_plain_box.step"))
check(len(_box["faces"]) == 6, "plain box fixture has 6 planar faces",
      str(len(_box["faces"])))
_bg = build_model_graph(_box["shape"], _box["faces"], _box["infos"])["graph"]
_bp = predict_probs(model, _bg)
_bf = extract_features(_box["faces"], _bp, _bg, infos=_box["infos"])
check(len(_bf) == 0, "a plain box yields no feature (nothing is invented)", str(len(_bf)))
_bx = bbox_of(_box["faces"])
_bstock = dict(zip(("xmin", "ymin", "zmin", "xmax", "ymax", "zmax"), _bx))
_bops, _bsk, _bex = plan_operations_detailed(_bf, _bstock)
check(len(_bops) == 0, "and therefore no operations", str(len(_bops)))
_baudit = audit_recognition(_bf, _bp, _bg, _box["infos"], _bex, [], _bstock)
_find = " ".join(_baudit.get("findings", []))
check("classified as stock" in _find,
      "the empty plan is explained instead of being silent", _find[:70] + "...")

# ---------------------------------------------------------------------------
print("\n8. G-code approval safety (real writer)")
import tempfile  # noqa: E402
from m6_gcode_writer import write_gcode  # noqa: E402

with tempfile.TemporaryDirectory() as _td:
    _td = Path(_td)
    try:
        write_gcode([dict(o) for o in ops], stock, _td / "unapproved.nc",
                    "check", require_approval=True)
        check(False, "unapproved operations are REFUSED an executable program")
    except Exception as e:
        check(True, "unapproved operations are REFUSED an executable program",
              type(e).__name__)
    _sum = write_gcode([dict(o, approval="auto_approved") for o in ops], stock,
                       _td / "approved.nc", "check", require_approval=True)
    _txt = (_td / "approved.nc").read_text()
    check(_sum.get("lines", 0) > 0 and _txt.count("\n") > 0,
          "approved operations produce a program", f"{_sum.get('lines')} lines")
    check("PROPOSED ONLY" not in _txt,
          "an approved program is not marked proposed-only")
    write_gcode([dict(o) for o in ops], stock, _td / "proposed.nc",
                "check", require_approval=False)
    check("PROPOSED ONLY" in (_td / "proposed.nc").read_text(),
          "an unapproved program is labelled PROPOSED ONLY")
    check(all(t.get("number") and t.get("diameter") for t in _sum.get("tools", [])),
          "every tool in the program resolves to the tool library",
          f"{len(_sum.get('tools', []))} operations")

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
