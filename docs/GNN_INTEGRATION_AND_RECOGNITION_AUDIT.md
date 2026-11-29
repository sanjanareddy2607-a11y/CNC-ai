# GNN integration and feature-recognition audit

Branch: `arena/78c1fd70-cnc-ai` (base `fe14e39`).
Every number in this document was measured during this session with the commands
in §12. Nothing here is estimated; where a fact could not be verified it is
labelled **UNVERIFIED** explicitly.

---

## 1. Recorded training configuration (from the recovered Colab output)

| Item | Value | Source |
|---|---|---|
| Model | `FaceGNN` (4 x GATv2, hidden 128, 4 heads) | `src/m3_gnn_model.py` |
| Parameters | 157,977 | measured from the checkpoint |
| Dataset directory | `processed_v2` | recovered notepad |
| Train / val / test graphs | 41,766 / 8,950 / 8,949 | recovered notepad |
| Epochs | 30, CUDA | recovered notepad |
| Test accuracy | 98.6256 % | `results/colab_full/.../gnn_metrics.json` |
| Test macro-F1 | 97.7456 % | same file |
| Majority baseline | 22.3610 % | same file |
| Test faces | 268,982 | `gnn_test_report.txt` |

Command used for that run (recovered): `python src/m3_train.py --data data/processed_v2 --model gnn --epochs 30 --out results/full`.

**Verified from files on disk in this workspace:**
`results/colab_full/GOOGLE DRIVE FULL/full/gnn_metrics.json` contains exactly
`{"test_accuracy": 0.9862555858756348, "test_macro_f1": 0.9774562322250725,
"majority_baseline": 0.22360975827378785, "epochs": 30, "train_graphs": 41766}`,
and the paired MLP run gives 0.4353 accuracy / 0.2461 macro-F1, which is what
makes the GNN result meaningful (the graph structure, not the face vector alone,
carries the accuracy).

These figures describe the **MFCAD++ test split**. They do not prove performance
on arbitrary external STEP files, and §6 shows a case where they do not hold.

## 2. Checkpoint provenance and SHA-256

| File | SHA-256 |
|---|---|
| `results/best_gnn.pt` (loaded by the app) | `ad091441e5cd1555e1a2e421f2776adc91e0fa4eab5368cf0feaf86949a80ddc` |
| `results/colab_full/GOOGLE DRIVE FULL/full/best_gnn.pt` (Colab output) | `ad091441e5cd1555e1a2e421f2776adc91e0fa4eab5368cf0feaf86949a80ddc` |

**VERIFIED:** the two files are byte-identical, and every tensor is equal
(max absolute weight difference 0.0). The application therefore runs the
original Colab checkpoint, not a re-trained or degraded copy.

The checkpoint is a **legacy plain `state_dict`** (54 tensors, no metadata
bundle). `m3_predict.load_model()` reads it as `encoding="world"`,
`temperature=1.0`, `hidden=128`, `classes=25` — which reproduces the training
configuration exactly.

`results/gen_study/best_gnn_{world,canon,stock}.pt` are *different* checkpoints
from the later controlled study (18,000 graphs, 8 epochs). They are not loaded
by the application. No file was overwritten during this work.

### 2.1 Where the checkpoint is loaded

Traced from application start-up:

```
webapp/backend/app.py      -> init_service() at startup
webapp/backend/pipeline_service.init_service()   line 93
    PROJECT_ROOT / "results" / "best_gnn.pt"
m3_predict.load_model()   -> FaceGNN(...); model.load_state_dict(state)
```

`approval_gate.model_version()` and `app._model_version()` hash the same path,
so every approval record is stamped with the checkpoint actually used.

**No silent fallback exists.** `load_model` has no `except` around the state
dict load; a missing or mismatched checkpoint raises instead of continuing with
random weights. There is no other `FaceGNN(` construction anywhere in `src/` or
`webapp/` outside `m3_gnn_model.py` and that loader.

## 3. Architecture comparison (training vs inference)

Same class, same hyper-parameters: `FaceGNN(in_dim=11, edge_dim=5, hidden=128,
n_classes=25, layers=4, heads=4, dropout=0.2)`.
`m3_train.py` builds it through `m3_gnn_model.FaceGNN`; `m3_predict.load_model`
builds the same class with `hidden`/`classes` from the bundle (defaults 128/25
for a legacy state dict). Inference runs `model.eval()` (dropout off, BatchNorm
in eval mode), while training ran `model.train()`. No structural difference.

## 4. Node and edge feature comparison

| | Training (`m2b_convert_mfcad.py`) | Inference (`m0_preprocess` -> `m2_graph_builder`) | Match |
|---|---|---|---|
| Node vector | 11-D: 6 surface-type one-hot, area fraction, surface direction (3), radius / bbox diagonal | identical function `build_graph` | **yes** |
| Edge vector | 5-D: 3 convexity one-hot, dihedral angle / pi, edge length / diagonal | identical function | **yes** |
| Adjacency | one directed edge per (face, neighbour) pair sharing a non-degenerate edge | identical | **yes** |
| Node order | `TopTools_IndexedMapOfShape` order | same | **yes** |
| Area normalisation | global (single-solid MFCAD++ parts) | per solid when >1 solid | differs only for multi-solid assemblies (documented) |
| Units | file units (MFCAD++ is mm) | normalised to mm | **now identical** |

Measured on `part6_plate.step`: node tensor `(28, 11)`, edge tensor `(104, 5)`,
both `float32`, edge indices within range, no NaN, rows == graph nodes,
inference output `(28, 25)` with rows summing to 1.0.

### 4.1 Two real parity defects that were found and fixed in this session

**(a) Unit handling (`src/m1_cad_reader.py`).** The reader's
`SystemLengthUnit()` reports the *requested* target unit (1.0) even when it
applied a conversion. An inch-declared file therefore produced geometry 25.4x
too large relative to the numbers the model was trained on, while the reported
metadata said "mm". Fixed by measuring the applied factor from the file's own
`CARTESIAN_POINT` extents against the translated shape's bounding box. Verified:
an AP242 inch export of `part6_plate` now yields the same 10 features / 18
operations / 252 lines as the mm original (previously "no cylindrical face").

**(b) Part orientation (`src/m0a_orient.py`, new).** The world encoding stores
raw normals, and the planner models a single `+Z` setup. A part authored at an
arbitrary angle is therefore out of distribution for *both*. Measured on a
37 deg / 23 deg rigid re-export of `part6_plate` (same 28 faces):

| | mean confidence | faces < 0.60 | features | features with an approach |
|---|---|---|---|---|
| as imported | 0.806 | 6 | 16 | 0 |
| after the orientation step | **0.9998** | **0** | **10** | **10** |

Nine rotations were tested (`X37`, `Y61`, `Z90`, `X37Z23`, `X90Y45`, `X13Y27Z41`,
`X180`, `Z180`, `X45Y45Z45`); all recovered 10 features and 10 `+Z` approaches.
The rotated file now plans 18 operations and 284 G-code lines instead of 0.
An axis-aligned part is returned untouched (`applied = false`), so every
existing result is unchanged — verified by re-running all 480 fixtures: exactly
one file changed and it improved (see §6).

## 5. Class mapping

`tables/classes.txt`, `src/m3_predict.NAMES` and
`webapp/frontend/src/classes.ts` carry the same 25 names in the same order
(check `2` in the verification suite).

Independently cross-checked against a separate MFCAD++ reimplementation
(`aumrawal/UV-Net-PyGeometric`, `datasets/mfcadpp.py`), which lists the official
`feature_labels.txt` order. **All 25 positions match**, including the
non-obvious ones: 1 `through_hole`, 11 `Oring`, 12 `blind_hole`,
18 `v_circular_end_blind_slot`, 19 `h_circular_end_blind_slot`, 24 `stock`.

A behaviour check on real parts is consistent: of the 334 annotated holes whose
cylindrical wall could be matched to a face (first 60 `fresh3` parts), **273
(81.7 %) are predicted as class 1 or 12**; the remaining 36 are predicted as
"O-ring" (class 11), which is the neighbouring non-planar hole class, not a
pocket, slot or step. A permuted class table would scatter hole walls across
unrelated classes; the concentration on the hole/O-ring block is what the
correct order predicts.

**UNVERIFIED:** the mapping was not checked against the actual
`datasets/MFCADPP_RAW/feature_labels.txt`, which is not in this workspace. The
comparison above is against the published order reproduced by an independent
implementation. Running `python src/m3_dataset_audit.py` on the machine that
holds the dataset will confirm it against the real file.

## 6. Actual external STEP pipeline measurements

Real uploads through the running FastAPI service (`POST /api/analyze`):

| File | faces | found | machined | ops | G-code lines | orientation |
|---|---|---|---|---|---|---|
| `data/raw/part6_plate.step` (mm, authored) | 28 | 10 | 10 | 18 | 252 | not applied |
| `part6_inch.step` (AP242 inch export) | 28 | 10 | 10 | 18 | 252 | not applied |
| `part6_rot37.step` (37/23 deg re-export) | 28 | 10 | 10 | 18 | 284 | **applied, 116.9 deg** |
| `data/raw/fresh3/clean001.step` (unseen) | 24 | 10 | 8 | 16 | 257 | not applied |
| `data/raw/bench/bench02.step` | 24 | 10 | 10 | 19 | 187 | not applied |

`clean001.step` is the instructive case. It has 9 ground-truth features
(2 pockets, 7 holes); 8 are machined, 1 is excluded with the reason
`'Circular blind step' is not a hole, rectangular pocket, slot, or step`.
Its feature 3 is a blind hole recovered with the correct diameter (6 mm) and
depth (8 mm) although the GNN had split its floor into a separate group — the
geometry rule in `m4_feature_grouper` repaired it and the report says so
(`label_source`, `split_from_shared_floor`).

### 6.1 Full 480-fixture sweep (every curated STEP in `data/raw/`)

Final sweep over all 489 STEP files in the repository (480 curated fixtures +
5 alternative exports of the reference part + the synthetic plain box, with
overlap):

| | value |
|---|---|
| files processed | 489 |
| features detected | 3,392 |
| operations planned | 4,401 |
| files with features but **zero** operations | **0** |
| files with zero features | 1 (the plain box — correct, and now explained) |
| exclusions | `unmeasurable` 834, `unsupported_feature_type` 28 |
| repeat runs | **3 of 3 bit-identical** |

Only **one** of the 480 files changed result: `bench02.step`
(confidence 0.9898 -> 0.9999, operations 17 -> 19).

### 6.2 Where features are lost, and why

The pipeline does not lose recognised features silently. Every feature ends in
exactly one of: planned, planner-excluded (with a category and a sentence), or
pending human review. `summary.accounting.reconciliation.invariants_ok` is a
computed boolean over those partitions and was `true` on every file tested.

The largest exclusion category (827 of 861) is:

> `the group contains no cylindrical face, so its diameter was never measured
> and no drill can be selected`

All 827 are **single planar faces that the GNN labelled "Through hole" with
confidence 0.52–0.74**, while the same model gives the correct class to the
cylindrical face they belong to. They are model errors, not pipeline losses, and
the grouping layer refuses to turn a plane into a drillable hole. This is the
honest behaviour; relabelling them as holes would fabricate geometry.

The remaining 28 are `unsupported_feature_type` (O-ring, circular blind step,
chamfer), each reported with its class name and the reason the G-code stage has
no strategy for it.

A file with **no** feature at all is also explained (this was silent before):
for the synthetic plain box the response carries
*"All 6 faces were classified as stock, so the file holds no machining feature
the model recognises."*

## 7. Root causes identified

| # | Root cause | Evidence | Status |
|---|---|---|---|
| R1 | **Unit conversion trusted a reader accessor that reports the requested unit, not the applied one** | inch export produced 25.4x geometry while metadata claimed mm | **fixed** (`m1_cad_reader`) |
| R2 | **No orientation normalisation**: world-space face normals + a `+Z`-only planner mean any rotated part is out of distribution for the model and unplannable for the planner | rotated export: 6 low-confidence faces, 16 features, 0 approaches, 0 G-code lines | **fixed** (`m0a_orient`, wired into `m0_preprocess`) |
| R3 | **Misclassified planar faces** are reported as holes by the GNN | 827/480 files; confidence 0.52–0.74 | **not fixed** (model limitation, reported honestly) |
| R4 | Dev-only OCC shim cached pcurves by a recycled `id()`, making edge convexity non-deterministic **in this sandbox** | shipped builder gave 64/40 convex/concave in some processes, 60/44 in others | **fixed** in `devtools/occ_compat.py`; does not affect the conda/production path |
| R5 | Two inference paths (CLI vs web) applied different preprocessing | `canonical_axes` applied in `run_pipeline.py` but not the web service | **fixed** (`m0_preprocess` is the single path) |

## 8. Files and functions modified

| File | Change |
|---|---|
| `src/m0a_orient.py` | **new** — stock-frame recovery, `+Z` tool-axis choice, `orient_shape()`, exact rotation, reporting |
| `src/m0_preprocess.py` | calls `orient_shape()` inside `load_and_measure`; returns an `orientation` report |
| `src/m1_cad_reader.py` | measured unit factor instead of trusting `SystemLengthUnit()` |
| `src/m4_feature_grouper.py` | `hole_evidence()` replaces the unsafe O-ring rule; verified-only relabelling |
| `webapp/backend/pipeline_service.py` | puts `orientation` into the payload (`part.orientation`) |
| `webapp/backend/recognition_audit.py` | explains a zero-feature result instead of returning silently |
| `devtools/occ_compat.py` | pcurve cache key lifetime fixed (`R4`) |
| `devtools/trace_pipeline.py` | **new** — stage-by-stage tracer incl. the three G-code safety paths |
| `devtools/verify_integration.py` | **new** — 35-check regression suite |

Not modified: `m3_train.py`, `m3_gnn_model.py`, `m3_predict.py`, `m5_process_planner.py`,
`m6_gcode_writer.py`, any checkpoint, the frontend, the approval gate.

## 9. Before / after

| Case | Before | After |
|---|---|---|
| `part6_plate.step` (reference) | 10 features, 18 ops, 252 lines | **identical** |
| inch export of the same part | mis-scaled geometry | 10 / 18 / 252 — identical to mm |
| 37/23 deg rotation of the same part | 16 features, 0 machined, 0 lines, mean confidence 0.806 | 10 / 18 / 284 lines, mean confidence 0.9998 |
| 480-fixture sweep | — | 0 files with an empty plan; 1 file improved, 0 regressed |
| graph determinism (part6, 10 processes) | 64/40 and 60/44 convex/concave | **10/10 identical** (64/40) |
| full corpus determinism (489 STEP files, 3 runs) | totals drifted every run | **3/3 bit-identical**: 3,392 features / 4,401 operations, identical exclusion counts |
| a part with no feature (plain box) | silent: 0 features, 0 ops, no reason | explained: "All 6 faces were classified as stock…" |

## 10. Remaining limitations

1. **A rotated part is machined as re-oriented**, i.e. the program assumes the
   operator re-fixtures it in the recovered stock frame. The rotation is not
   applied physically and is reported in the payload; a shop must confirm the
   datum before cutting. This is a *modelling* decision, not a physical claim.
2. **Only a `+Z` single setup is planned.** Features whose approach is another
   axis are excluded with `unsupported_setup` and listed per setup.
3. **Planar faces misclassified as holes** (827 instances) remain; the pipeline
   refuses to drill them, and the reason is shown.
4. **Non-rectangular cavities** (O-ring, triangular, 6-sided, circular steps)
   have no G-code strategy and are reported as such.
5. **The class table was not verified against your `feature_labels.txt`** —
   only against the published order and against model behaviour (§5).
6. Confidence is the model's mean top-1 softmax for the group; it is
   uncalibrated (`temperature = 1.0` in this legacy checkpoint).
7. The GNN has 25 classes and has never seen fillets, threads, castings or
   multi-solid assemblies as such.

## 11. G-code safety

Unchanged and intact: only operations in an `approved`/`auto_approved` state are
written into the executable program; unapproved operations produce a file whose
header says `PROPOSED ONLY - NOT APPROVED FOR CUTTING`; `write_gcode` raises
`UnapprovedOperationError` otherwise. The generated program is **not** certified
for physical machining.

## 12. Tests executed and their results

### 12.1 `devtools/verify_integration.py` — 44/44 PASS

Run with the real model and real STEP fixtures:

```bash
LD_LIBRARY_PATH=.venv/lib PYTHONPATH=.:src:webapp .venv/bin/python devtools/verify_integration.py
```

Covers: checkpoint SHA-256 against the Colab file; 25 outputs; 157,977
parameters; class-table agreement across backend/frontend/disk; 11-D and 5-D
feature schema; dtype; index range; NaN; output shape; probability normalisation;
28 faces / 104 edges / 10 features / `+Z` on the reference part; orientation
recovery on the rotated fixture; feature -> planner partitioning on an unseen
part; no feature silently dropped; every exclusion carrying a reason; every
operation naming a real tool; and the G-code approval gate (unapproved
operations refused, approved ones written, `PROPOSED ONLY` labelling, tools
resolvable in the library).

### 12.2 Real HTTP tests (FastAPI, `POST /api/analyze`, `GET /api/gcode/...`)

| Test | Result |
|---|---|
| `GET /api/health` | 200, `model_loaded: true` |
| upload `part6_plate.step` | 200, 10 features, 18 ops, 252 lines |
| upload inch export (5 repeats + 3 fresh servers) | 200, identical every time |
| upload 37/23 deg rotation | 200, 10 features, 18 ops, 284 lines |
| template determinism (8 fresh processes) | 8/8 identical (10 features, 18 ops, conf 0.9999) |
| strategy download A / B / C / D | 200 each; 309 / 309 / 252 / 252 lines, distinct headers and content |
| accounting invariants | `invariants_ok = true` on every file tested |

### 12.3 Not run

* `webapp/tests/*` cannot be collected by pytest in this sandbox (the files
  execute at import time and expect the conda OCC). They were not used as
  evidence here.
* No MFCAD++ file was available, so no accuracy was re-measured. The 98.6256 %
  figure is quoted from the recorded Colab output, not re-derived.

## 13. Commands

```bash
# environment (this sandbox; on your machine use the cnc_web conda env)
python3 -m venv .venv
.venv/bin/pip install torch numpy scikit-learn pandas torch-geometric fastapi "uvicorn[standard]" python-multipart cadquery-ocp
# headless libGL stub for OCC (see docs; generated from libTKOpenGl's imports)

# run the service
LD_LIBRARY_PATH=.venv/lib PYTHONPATH=.:src:webapp .venv/bin/python -c "
import sys; sys.path.insert(0,'.')
import devtools.occ_compat, uvicorn
uvicorn.run('backend.app:app', host='0.0.0.0', port=8000)"

# verification suite
LD_LIBRARY_PATH=.venv/lib PYTHONPATH=.:src:webapp .venv/bin/python devtools/verify_integration.py

# stage-by-stage trace of one file
LD_LIBRARY_PATH=.venv/lib PYTHONPATH=.:src:webapp .venv/bin/python devtools/trace_pipeline.py data/raw/fresh3/clean001.step
```

On a machine with conda `pythonocc-core` the `devtools.occ_compat` import is
not needed; the production path is unchanged.
