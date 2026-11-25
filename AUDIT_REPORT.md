# CNC-AI CAM Studio — Audit, Restoration and Research Report

Date: 2026-11-25
Scope: existing application in this repository. No frontend redesign, no stack replacement.

Everything below was executed in this session unless marked otherwise. Anything not
verified is listed as not verified.

---

## A. What the project actually is

`cnc-ai` is a **Python research pipeline** with a **React/Vite front end** bolted on.
There is no Node backend and no database.

```
cnc-ai/
├─ src/                 research pipeline (m1 … m6) + experiment scripts
├─ tables/              tool library, cutting parameters, class names
├─ results/             best_gnn.pt, signatures.json, paper tables
├─ data/raw/            sample + benchmark STEP files (with .json labels)
├─ data/gcode_out/      generated .nc programs
└─ webapp/
   ├─ backend/          FastAPI: app.py, pipeline_service.py, mesh.py, gcode_preview.py
   ├─ frontend/         Vite + React + TS + three.js (nested package.json)
   ├─ tests/            smoke_test.py, test_part6_quick.py, ...
   └─ start_webapp.ps1  launcher
```

Data flow for an upload:

1. `POST /api/analyze` → FastAPI streams the upload to `webapp/runtime/upload_<hex>.stp` (25 MB cap).
2. `pipeline_service.run_pipeline_analysis` takes a global `threading.Lock` (OCC/PyTorch
   are not concurrency safe) and calls the same functions as `src/run_pipeline.py`:
   `load_step` → `get_faces` → `build_graph` → `canonical_axes` → `predict_probs`
   (GNN) → `extract_features` (geometric grouping + O-ring rule) → `plan_operations`
   (tool selection from CSV tables) → 4 sequences (A–D) → `write_gcode` per strategy.
3. `mesh.py` tessellates each B-Rep face with `BRepMesh_IncrementalMesh`;
   `gcode_preview.py` parses the .nc into line segments for the 3D viewer.
4. Response JSON: part meta, features, strategies, G-code preview, toolpath, mesh.
5. Uploaded temp file deleted in `finally`; G-code kept in `runtime/` (1 h auto-clean).

Classification is **learned, not rule based**: a 4-layer GATv2 face classifier
(`FaceGNN`, 11 input features per face, 5 per edge, 25 MFCAD++ classes) loaded from
`results/best_gnn.pt`. Rules appear only after the model: face grouping by class +
concavity, the multi-axis "O-ring → overlapping blind holes" relabel, and
signature-based review flags mined from `results/signatures.json`.

---

## B. Why `npm run dev` failed (and what the correct command is)

```
npm error path ...\cnc-ai\package.json  (ENOENT)
```

Root cause: **there is no `package.json` at the repository root.** The root
`package-lock.json` is an empty stub (`"packages": {}`). The real frontend is nested:

```
webapp/frontend/package.json   (name: frontend, vite 8, react 19, three 0.186)
```

This is not a monorepo/workspace; there is no root manifest to run. Nothing was
deleted — the layout is simply nested.

Correct commands (PowerShell, from the repository root):

```powershell
# 1. backend  (needs the cnc_web conda env: pythonocc-core, torch, torch_geometric, ortools)
C:\Users\sanja\anaconda3\envs\cnc_web\python.exe run_backend.py

# 2. frontend (second terminal)
cd webapp\frontend
npm install          # only if node_modules is missing
npm run dev          # -> http://127.0.0.1:5173

# 3. tests
C:\Users\sanja\anaconda3\envs\cnc_web\python.exe webapp\tests\smoke_test.py
C:\Users\sanja\anaconda3\envs\cnc_web\python.exe webapp\tests\test_part6_quick.py
C:\Users\sanja\anaconda3\envs\cnc_web\python.exe webapp\tests\test_digital_twin.py
```

`webapp\start_webapp.ps1` does 1 + 2 and polls `/api/health`, but it hard-codes the
`cnc_web` interpreter path — keep that path in sync if the environment moves.

---

## C. Bug-fix report

### C1. Backend never started → every analysis request failed  **[critical]**

- **Evidence**: `webapp/runtime/backend_err.log`:
  `ModuleNotFoundError: No module named 'backend'`.
- **Root cause**: `run_backend.py` put only the repository root on `sys.path`, but the
  package lives at `webapp/backend`. The webapp was moved into `webapp/` after the
  wrapper was written; nothing ever served port 8000.
- **Fix**: `run_backend.py` also inserts `<root>/webapp`.
- **Verification**: `/api/health` → 200, `model_loaded: true`; sample and upload
  analyses both 200.

### C2. `ERR_ALPN_NEGOTIATION_FAILED` against `localhost:8000`

- **Finding**: at the time of the report nothing was listening on port 8000 at all
  (`netstat` empty), which is consistent with a connection-level failure before any
  HTTP exchange. The backend crash in C1 explains why *all* requests failed.
- **Secondary defect**: the frontend used `http://localhost:8000` while uvicorn binds
  `127.0.0.1`. On Windows `localhost` resolves to `::1` first; the IPv4-only listener
  cannot answer the v6 attempt. This is a real, avoidable source of flaky failures,
  especially behind VPN/antivirus interception.
- **Fix**: `API_BASE_URL = "http://127.0.0.1:8000"` (single constant, still one place),
  and network failures now raise an actionable message naming the start command.
- **Not proven**: I could not reproduce the ALPN error itself on this machine; it is
  reported as *most likely* connection-level, not as a TLS misconfiguration.

### C3. The "WebSocket … Back-Forward Cache" console line

This is Vite's HMR client warning after the page enters the bfcache. It is unrelated to
STEP analysis and is not an error in the application. No change made.

### C4. Invalid STEP files returned HTTP 500 with a generic message

- **Before**: `Pipeline processing failed: Could not read STEP file: ...\upload_x.step`.
- **Fix**: `m1_cad_reader.validate_step_file()` checks the ISO-10303-21 header,
  `HEADER;`/`DATA;` sections and the `END-ISO-10303-21` terminator, and raises
  `StepFileError` (a `ValueError`), which `/api/analyze` maps to **422** with the
  failing check spelled out.
- **Verified**: text file → 422 "This is not a STEP (ISO-10303-21) exchange file …";
  truncated copy → 422 "…terminator is missing"; 0-byte → 400 "empty (0 bytes)",
  1-byte-perfect `.STEP` (upper-case extension) → 200.

### C5. Unit handling (my own first hypothesis was wrong — recorded for honesty)

External AP203 assembly reported a 5080 × 2209.8 × 3810 mm stock. I first assumed the
raw inch numbers were being treated as mm and added a ×25.4 normalisation. Testing
showed the opposite: **OpenCascade's `STEPControl_Reader` already converts the declared
unit to mm**, so the 5080 mm figure was the correct 200 in × 25.4. The extra scaling
produced 129032 mm. The scaling was reverted; unit detection is now *reporting only*
(`LAST_STEP_META.unit`, `unit_applied_by_opencascade`), and `load_step` documents that
`normalize_units=True` must never be used to "fix" a size that already looks right.
A misleading warning ("units … could not be normalised") was replaced with an accurate
"the file declares inch units; the reader converted them to mm".

### C6. Health endpoint lied

`/api/health` hard-coded `"model_loaded": true`. It now reports the real state, and the
model is loaded in the startup hook so the first request is not slower than the rest.

### C7. Optimizer latency (the new feature was not shippable as first written)

First measurement: 13.4 s per analysis (baseline was ~5 s) — 8.2 s of it in the
optimizer. Profiling showed the cost was **OR-Tools TSP (`order_points`, 1 s time limit)
being re-run four extra times** to rebuild strategies B and D, not the genetic search.
Baseline sequences are now computed once (and passed in from the pipeline, which
already had them). Optimizer cost: **0.2 s**; end-to-end analysis: **5.1–5.4 s**,
matching the original 4–8 s expectation.

---

## D. STEP compatibility report

External files were downloaded during the session (`ext_step/`) and pushed through
`POST /api/analyze` and the lab runner.

| File | Schema declared | Units | Faces | Solids | Geometry | Analysis | Notes |
|---|---|---|---|---|---|---|---|
| `part6_plate.step` (repo) | AP214 | mm | 28 | 1 | ok | 200, 10 features | reference anchors pass |
| `as1-ac-214.stp` (AutoCAD) | AP214 | mm | 160 | n/a | ok | 200, 73 features | assembly-like |
| `as1-oc-214.stp` (OpenCASCADE) | AP214 | mm | 160 | n/a | ok | 200, 44 features | |
| `as1-ug-214.stp` (Unigraphics) | AP214 | mm | 125 | n/a | ok | 200, 69 features | |
| `as1_pe_203.stp` (Pro/E, AP203) | AP203 (CCD) | inch | 160 | 18 | ok | 200, 73 features | 51 flagged; out of distribution |
| `valve.stp` (ST-ACIS) | AP203 | mm | 44 | n/a | ok | 200, 19 features | 7 × 21 × 3 mm |
| `weldment_asm_solid.stp` (Pro/E) | AP203 | inch | 1999 | n/a | ok | 200, 815 features | 17 s, assembly |
| `fake.step` (text) | – | – | – | – | rejected | 422 | clear message |
| `truncated.step` | – | – | – | – | rejected | 422 | terminator missing |
| `empty.step` | – | – | – | – | rejected | 400 | 0 bytes |

Scale / path robustness also verified: `.STEP` upper-case, filename with spaces and
parentheses (`My Part (1) Export.stp`), and a 1.7 MB assembly.

**Honest conclusion**: the *parser* is general across AP203/AP214 and several exporters.
The *recognition* is not: assemblies and non-prismatic parts yield dozens of junk
features (815 found / 16 machined / 701 flagged on the weldment). That is an
out-of-distribution limitation of a GNN trained on single-solid MFCAD++ parts, not an
upload bug. **AP242 was not tested — no AP242 file was available in this session.**

Reproduce: `python src/step_lab_bench.py --dirs ext_step --analyze` →
`results/step_lab/step_lab_benchmark.{csv,json}`.

---

## E. Accuracy and confidence — what the numbers actually mean

- **Confidence shown in the UI** is `mean(softmax probability of the winning class over
  the feature's faces)` computed in `m4_feature_grouper.make_feature`. It is a real
  model quantity, **not calibrated**: the shipped checkpoint has no calibration split,
  and the UI now says so in the evidence panel.
- **100 %** values are reachable because the softmax saturates on clean MFCAD-style
  geometry; on the repo's own samples every feature is 1.00. This is not a bug, but it
  is also not a calibrated probability.
- New: each feature now carries entropy, top-1/top-2 margin, three class alternatives,
  geometric evidence and an explicit `confident / ambiguous / abstain` decision with
  fixed thresholds (0.90 / 0.25 / 0.35, ambiguous floor 0.60). Abstentions add a review
  flag instead of silently feeding G-code.
- **Existing measured performance** (from the repository's own verified tables, *not*
  re-run in this session): `results/paper_tables/T1_model_comparison.csv` gives the GNN
  per-class F1 on the MFCAD++ test split — 0.907 (rectangular through slot) to 0.998,
  versus an MLP baseline on identical face inputs at 0.00–0.78. `T5` reports 209/209
  features correct over 25 benchmark plates.
- **Not done**: no independent re-annotation of external files, so no precision/recall
  is claimed for the external assemblies. That is the main open validation task.

---

## F. Machining calculations — independent checks

Reproduced exactly (hard anchors, `webapp/tests/test_part6_quick.py` passes):

| Metric | Value |
|---|---|
| Features on `part6_plate` | 10 |
| Strategy A | 18 tool changes, 444.9 mm XY travel |
| Strategy D | 5 tool changes, 849.8 mm XY travel |

- **The "≈91 % more travel" claim** is computed in `PlanTab` as `(D−A)/A` for the
  *current part*: (849.8−444.9)/444.9 = **+91.0 %** — correct for this plate. It is
  **not** a global figure: the 25-plate average in `T5` is (778.99−445.66)/445.66 =
  **+74.8 %**. The UI text is per-part and stays accurate, but the paper must use 75 %.
- Cycle time model: `cut_min + rapid_mm/5000 + changes × t_change/60`, identical
  assumptions for A–D (verified by reading `time_at` and the writer's bookkeeping).
  It includes tool changes, rapid and cutting time; it does **not** include spindle
  ramp, acceleration, tool-load probing or coolant — stated in the assumptions list.
- Pareto vs baselines (part6, seed 12345, 20×16): best cycle time **1.093 min** vs
  Strategy D **1.098 min** (0.5 % better), best travel 826.9 mm vs 849.8 mm (−2.7 %),
  same 5 tool changes. Modest, and reported as modest.
- Estimator cross-check: the optimizer's analytic model scores D at 1.098 min while the
  G-code writer reports 1.26 min (**ratio 0.871**). The gap is the analytic model's
  simplification of pecking/pocket geometry; it is now returned in the API response
  rather than hidden.

---

## G. G-code validation (independent digital twin)

`webapp/backend/gcode_verify.py` re-parses the `.nc` text, tracks modal state, and
simulates a 2.5D height field; it never imports the writer.

Clean `part6_plate` strategy D program (210 commands, 5 tool changes, M30 present):

```
status=pass  violations=0  collisions=0  unmachined=0  overcut=0
```

Fault injection (`webapp/tests/test_digital_twin.py`, 5/5 caught):

| Injected fault | Detected as |
|---|---|
| `G0 X5 Y5 Z-3` (sideways rapid below retract plane) | fail — collision risk |
| `G1 Z-99` (80 mm too deep) | fail — below stock bottom |
| `M30` removed | review — no end of program |
| `M5` then `G1` | fail — cut with spindle stopped |
| all `F` words stripped | fail — invalid/missing feed |

Header/modal audit: `G21 G90 G17 G54 G40 G49 G80 G94`, `M5` → `T.. M6` → `S.. M3`,
peck drilling as G0/G1 (no canned cycles), `M30` at end. No spindle-start before tool
selection, no rapid at cutting depth, no XY outside the stock envelope.

**Not verified / not simulated** (returned in every report): tool-holder and fixture
collision, controller macros, machine kinematics, thermal and deflection effects,
3-axis undercuts. This is not a safety certification.

---

## H. New research features

### 1. STEP Generalization & Geometry Intelligence Lab
`webapp/backend/step_lab.py` (+ `POST /api/step-lab`, CLI `src/step_lab_bench.py`).
Reports schema, units and whether the reader converted them, solid/shell/face/edge
counts, surface-type histogram, total area, bbox, per-solid boxes, disconnected-solid
groups, PMI presence, parse time, verdict (`ok` / `ok_with_warnings` / `invalid_file` /
`unreadable_geometry`) and actionable warnings. Batch mode writes per-file CSV/JSON
with the failure stage and compares detected feature count with `.json` ground truth
when present. Independent of the ML pipeline by design.

### 2. Explainable recognition + uncertainty + human in the loop
`webapp/backend/explain.py` (+ per-feature `explanation` in the API, panel in
`FeaturesTab`). Evidence is derived from actual B-Rep data (surface mix, diameter
consistency across cylinder faces, floor face presence, bbox depth along the approach
axis, internal-edge convexity counts, which rule fired). Uncertainty is normalised
entropy plus top-1/top-2 margin, with an explicit abstention policy. Corrections are
stored by `POST /api/feedback` in `results/feedback/corrections.jsonl` with the model
SHA-256, geometry, timestamp and `review_status: unverified`; the live model is never
retrained automatically. `src/feedback_retrain.py` trains a *candidate* on a per-part
split, reports accuracy, per-class P/R/F1 and a confusion matrix, and writes
`results/feedback/candidate_gnn.pt` + `candidate_metrics.json` without touching
`results/best_gnn.pt`. Label provenance is explicit: corrected faces are verified,
all other faces carry the production model's prediction as a weak label.

### 3. Multi-objective optimizer (NSGA-II)
`webapp/backend/optimizer.py` (+ Pareto table and baseline comparison in the Research
Lab, CLI `src/optimize_multiobjective.py`). Constrained NSGA-II over operation
permutations; objectives cycle time, XY travel, tool changes; energy, tool wear and cost
reported per candidate. It is warm-started with the A–D sequences, so the front can
never be worse than the published strategies. Precedence (spot before drill) is a
constraint with feasibility-first dominance. Objective rationale is returned with the
result: tool wear is order-invariant, so searching it would add no pressure.

### 4. G-code digital twin
`webapp/backend/gcode_verify.py` (+ verification block in `GcodeTab` and the Research
Lab, test above). Independent parser, modal state, envelope/depth/feed/spindle checks,
2.5D removal simulation, overcut measured against recognised footprints, unmachined
detection with coverage fractions, explicit list of checks it cannot perform.

---

## I. Frontend preservation

Untouched: `index.css` rules, layout, theme tokens, typography, spacing, Header,
Footer, UploadSection, PlanTab, AboutTab, Viewer3D geometry logic.

Changed, all minimal and functional:

| File | Change | Why |
|---|---|---|
| `src/api.ts` | base URL → `127.0.0.1`; added lab/feedback calls; better error text | C2 and to reach the new endpoints |
| `src/types.ts` | added optional diagnostic/explanation/verification/optimizer types | type the new payload |
| `src/App.tsx` | one extra tab button + one render line | expose the Research Lab |
| `src/components/FeaturesTab.tsx` | collapsed "Why this prediction?" block | show evidence without altering layout |
| `src/components/GcodeTab.tsx` | one status line | surface the twin verdict |
| `src/components/ResearchTab.tsx` | **new** | the four modules' UI, built from existing classes |
| `src/index.css` | **appended** rules only (`xai-*`, `research-*`, `feedback-*`) | style the new blocks; no existing selector changed |

Verified in the browser: upload screen unchanged; sample analysis renders 10 feature
cards with confidence and the new evidence disclosure; the Research Lab tab shows all
four sections with live values (Strategy A 1.28 min / 444.9 mm / 18 changes, Pareto
front, twin `pass`).

---

## J. Remaining limitations (explicit)

1. **AP242 untested** — no AP242 sample was available; the code path is the same
   `STEPControl_Reader`, but no claim is made.
2. **Assemblies / multi-solid parts are parsed but not modelled**: the stock is the
   whole-model bbox and each solid would need its own setup. Recognition quality on
   them is poor and flagged, not fixed.
3. **Feature recognition is limited to holes and rectangular pockets** for G-code;
   other recognised classes are reported as skipped with a reason.
4. **Confidence is uncalibrated.** Temperature/Platt calibration needs a held-out split;
   `src/feedback_retrain.py` does not calibrate either.
5. **No independent ground truth for external files**, so no accuracy claim there.
6. **Digital twin is 2.5D** and has no holder/fixture/kinematics model.
7. **Optimizer improvement over Strategy D is small (0.5 % time, 2.7 % travel)** on one
   plate; statistical validation across the 25-plate suite was not run in this session.
8. **No authentication**; the API is loopback-only with strict CORS, which is
   appropriate for a local research tool and not for shared deployment.
9. **Cycle times are estimates** from a stated model, not machine measurements.
10. **Chunk-size warning** from Vite (>500 kB bundle, three.js) — pre-existing, no
    change made.

---

## K. Research novelty assessment (source-backed)

Prior art consulted in this session (real URLs, no invented citations):

- BRepGAT, *J. Computational Design and Engineering* 2023 — GNN face segmentation on
  MFCAD18++, 99.1 % accuracy — https://academic.oup.com/jcde/article/10/6/2384/7453688
- AAGNet, *Robotics and Computer-Integrated Manufacturing* 2024 — multi-task gAAG GNN
  with instance segmentation — https://www.sciencedirect.com/science/article/pii/S0736584523001369
- Hierarchical CADNet, *Computer-Aided Design* 2022 — B-Rep hierarchical learning —
  https://www.sciencedirect.com/science/article/pii/S0010448522000240
- UV-Net, CVPR 2021 — https://openaccess.thecvf.com/content/CVPR2021/papers/Jayaraman_UV-Net_Learning_From_Boundary_Representations_CVPR_2021_paper.pdf
- BrepMFR, *CAGD* 2024 — domain adaptation for MFR —
  https://www.sciencedirect.com/science/article/abs/pii/S0167839624000529
- MFTReCAD / multi-task MFR + topology, *Advanced Engineering Informatics* 2024 —
  https://www.sciencedirect.com/science/article/pii/S1474034624003690
- Gradient-based visual explanations for 3D-CNN MFR, *Scientific Reports* 2022 (cited
  in the Yeo et al. 2021 related-content list) — https://www.nature.com/articles/s41598-021-01313-3
- NSGA-II for integrated process planning & scheduling, *PLOS One* 2024 —
  https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0306024
- NSGA-II cutting-parameter optimisation, *IJAMT* 2024 —
  https://link.springer.com/article/10.1007/s00170-024-14478-8
- VERICUT NC verification (commercial baseline) —
  https://en.dmgmori.com/products/digitization/work-preparation/cnc-simulation/cgtech-vericut
- Virtual machine tool / digital twin program verification, *BioResources* 2024 —
  https://bioresources.cnr.ncsu.edu/wp-content/uploads/2024/10/BioRes_19_4_9708_Zivanovic_DFSDV_Advan_Flexibl_Progam_Verification_CNC_Woodworking_23741.pdf

| Contribution | Existing approaches | Ours | Demonstrable difference | Validation required |
|---|---|---|---|---|
| STEP interoperability diagnostics + per-file failure attribution + external-source benchmark | MFR papers report accuracy on curated benchmarks (MFCAD++, MFTRCAD); domain adaptation (BrepMFR) | `step_lab`: schema/units/topology/failure-stage record per file, CSV/JSON, same code path as the app | Diagnostic-first ("why did this file fail") instead of accuracy-on-benchmark; runs the real product pipeline | Systematic run across exporters/schemas incl. AP242; failure taxonomy frequency study |
| Explainable MFR with uncertainty + abstention + expert-feedback dataset | Gradient saliency for voxel/3D-CNN MFR; instance-segmentation networks (AAGNet) with no uncertainty output | Evidence from B-Rep features + entropy/margin + fixed abstention policy + stored corrections with model hash | Uncertainty is decision-linked (abstain → review flag) and tied to geometry, not to an image saliency map | Human study; calibration study on a held-out split; ECE before/after expert corrections |
| NSGA-II over *operation sequences* of recognised features | NSGA-II widely used for cutting parameters / IPPS scheduling | Seeded multi-objective sequencing with A–D baselines scored by one estimator | Objective space is sequence choice over a recognised feature set, not parameter values; warm start guarantees ≥ baseline | Statistical comparison over the 25-plate suite, multiple seeds, hypervolume/IGD |
| Independent G-code twin with overcut/unmachined comparison to recognised features | VERICUT, CAMotics, virtual machine tools (full kinematics) | Open, dependency-light parser + 2.5D height field inside the CAM pipeline | Coupled to the recognition result: compares simulated removal to *recognised* features automatically | Validation against a real cut / VERICUT on the same programs |

Honest positioning: (1) and (2) are the strongest candidates for a contribution — an
integration + measurement story, not a new network. (3) is an application of a standard
algorithm. (4) is engineering; VERICUT-class tools are far ahead in fidelity. None of
these is a new algorithmic contribution, and no experiment in this session establishes
statistical superiority over published methods.
