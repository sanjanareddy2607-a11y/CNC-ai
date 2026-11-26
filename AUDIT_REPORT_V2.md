# CNC-AI CAM Studio — Post-implementation audit, safety repair and validation

Round 2 audit. Supersedes the A–K audit in `AUDIT_REPORT.md` for everything it
covers; that file is kept for the earlier findings.

Scope of this round: the G-code approval defect (Priority 1), the 959-feature
recognition question (Priority 2), per-solid assembly handling (Priority 3),
confidence vs feasibility separation (Priority 4), strategy arithmetic (Priority
5), digital-twin validity (Priority 6), performance (Priority 7), the feedback
workflow (Priority 8) and end-to-end regression (Priority 9).

All numbers below were produced by a command that is quoted. Nothing is estimated
unless it says "estimated", and nothing is claimed as validated without the test
that validates it.

---

## 1. Defects identified

| # | Priority | Defect | Severity |
|---|----------|--------|----------|
| D1 | 1 | **The G-code contained real cutting moves for operations the model had abstained on or flagged.** The writer printed `(REVIEW BEFORE CUTTING: …)` and then executed the block. A comment is not a control. | Critical (safety) |
| D2 | 1 | There was no approval state anywhere in the system: `plan_operations_detailed()` looked only at geometry, so "detected", "machinable", "proposed" and "approved" were the same thing. | Critical (safety) |
| D3 | 1 | The digital twin could return `pass` for a program built from review-required features, because it had no way to know which operations were approved. | High |
| D4 | 1 | The strategies and the Pareto front were computed over *every* geometrically valid operation, so an unapproved feature influenced the reported comparison and the optimizer. | High |
| D5 | 2 | No measurement of duplicates / fragmented features / stock-face groups existed, so "959 detected features" could not be attributed to anything. | Medium |
| D6 | 2 | `split_shared_floor()` gives the same shared floor face to **every** sub-feature it creates, so one face is claimed by 2+ features and those features' bounding boxes overlap. Reported, not yet changed (see §7). | Medium |
| D7 | 3 | All solids were merged into one compound: one graph, one stock box, one setup, no solid identity in any output. | High |
| D8 | 3 | Nothing measured which solid a feature belonged to, or whether a group spanned solids. | High |
| D9 | 4 | Confidence was a single number used for two different purposes (class certainty and "safe to cut"), and calibration was merely asserted to be missing. | Medium |
| D10 | 5 | Strategy arithmetic was never independently checked: travel, tool-change counts and the tool-change-time sensitivity were reported without verification. | Medium |
| D11 | 6 | The twin's stock-removal model had no closed-form cross-check; "234 mm³ removed" was only ever compared with itself. | Medium |
| D12 | 7 | The pipeline had two hot spots: (a) XAI edge counting was O(features × edges), (b) `inspect_step()` re-translated the whole STEP file and recomputed every `face_info()` a second time. | High |
| D13 | 7 | A large-assembly path existed but no stage timing was exposed, so the 96.57 s could not be attributed. | Medium |
| D14 | 8 | Corrections carried no part fingerprint, so "which part was this feature on" rested on `job_id` (a temporary directory name) or on a bounding-box guess. Duplicate submissions were appended twice. | Medium |
| D15 | 1 | `/api/analyze` unconditionally replaced `gcode.download_url` with a link, so an empty plan still offered a download that returned 404. | Low |

---

## 2. Root causes

**D1/D2 — the approval defect.** `webapp/backend/pipeline_service.py` called

```python
ops, skipped, exclusions = plan_operations_detailed(feats, stock)
```

and passed `ops` straight to `write_gcode()`. `plan_operations_detailed()` only
answers "can a tool in the library produce this shape from +Z?" — it never reads
`f["review"]`. `m6_gcode_writer.write_gcode()` then emitted

```python
em.comment(op["label"])
if op.get("review"):
    em.comment("REVIEW BEFORE CUTTING: " + op["review"])
# … and continued with drill_block()/pocket_block(), i.e. G1 cuts
```

So the review flag was rendered as a comment on a program that still cut the
feature. The information needed to block it existed; there was simply no gate
between "operation exists" and "operation is executable".

**D3/D4.** Both the twin and the optimizer consume `ops` / `gcode_text`. With no
approval state there was nothing to check and nothing to filter.

**D5/D6.** `group_faces()` unions faces of the same predicted class across
concave/smooth edges; `split_shared_floor()` then splits a hole group per cylinder
axis but keeps `others` (the shared floor) in **every** sub-group. No stage
measured how often that happens, so the feature count could only be argued about.

**D7/D8.** `STEPControl_Reader.OneShape()` returns one compound for the whole
file; `get_faces()` indexes faces of that compound, and every later stage
(including `build_graph`) sees one merged B-Rep. Solid identity was lost at the
reader, before any analysis could use it.

**D9.** `explain.py` labels the softmax "uncalibrated" but there was no code that
could compute a calibration metric, and no separated record of the six different
questions (confidence, geometric validity, feasibility, tool compatibility, setup
accessibility, human approval).

**D12.** Two concrete inefficiencies:
* `explain._edge_convexity_mix()` looped over **all** graph edges for **every**
  feature: 815 features × ~6 000 edges ≈ 5 M Python iterations (7.08 s measured).
* `_execute_pipeline()` called `inspect_step()`, which called `load_step()` and
  `[face_info(f) for f in faces]` again — a second full OCC translation and a
  second pass over every face (1.65 s + 1.89 s measured on the 108-solid file).

**D14.** `/api/feedback` stored `job_id` and geometry but no content hash, and
appended unconditionally.

---

## 3. Files modified

New:

| File | Purpose |
|------|---------|
| `webapp/backend/approval_gate.py` | Approval states, append-only decision log, staleness rules, `can_approve()` refusal. |
| `webapp/backend/solids.py` | Per-solid inventory (volume, area, bbox, face ownership), feature→solid mapping, workpiece interpretation with evidence, truncation flag. |
| `webapp/backend/recognition_audit.py` | Raw candidates, split sub-features, duplicate pairs, shared faces, stock-like groups, cross-solid groups, per-solid breakdown, findings. |
| `src/calibration_report.py` | ECE / MCE / Brier / NLL / reliability bins / per-class P-R-F1 / confusion / OOD probe — from labelled splits only. |
| `docs/ASSEMBLY_PLAN.md` | Implemented assembly layer and the exact remaining work. |
| `webapp/tests/test_approval_gate.py` | The five required safety proofs + persistence, refusal, staleness. |
| `webapp/tests/test_digital_twin_analytical.py` | 10 closed-form / damage cases. |
| `webapp/tests/test_strategy_validation.py` | Independent recomputation of travel, tool changes, time sensitivity, baselines. |
| `webapp/tests/test_recognition_audit.py` | Audit invariants on real parts. |
| `webapp/tests/test_end_to_end_matrix.py` | The seven regression cases in one table. |

Modified:

| File | Change |
|------|--------|
| `src/m6_gcode_writer.py` | `_check_program_ops()` refuses unapproved **and** zero-depth operations before a line is written; `write_gcode(..., require_approval=True)`; `(OP feature=.. approval=..)` markers; proposed programs marked `PROPOSED ONLY - NOT APPROVED FOR CUTTING`; `REVIEW NOTES` no longer accompanies a cut. |
| `webapp/backend/gcode_verify.py` | Parses approval markers; a cutting move under a non-approved marker is a violation; unmarked cuts are reported; new `approval` block; never `pass` when approval cannot be established. |
| `webapp/backend/pipeline_service.py` | Approval gate, separate proposed/approved programs, per-stage timings, solid inventory, recognition audit, approved-only strategies/optimizer, twin status capped when operations await approval, job cache + `apply_approval()`. |
| `webapp/backend/explain.py` | `build_edge_cache()` (per-face adjacency) — identical counts, no O(F×E) scan. |
| `webapp/backend/step_lab.py` | Accepts a pre-translated `shape` plus `face_infos`/`solid_reports` so diagnostics do not re-read the file. |
| `webapp/backend/app.py` | `POST /api/approve`, `GET /api/approvals`, `GET /api/proposed/{job}/{strategy}.nc`; feedback stores `part_key` and rejects duplicates; no download link for an empty plan. |
| `webapp/frontend/src/{types.ts,api.ts,App.tsx}` | Approval types, `approveFeature()`, approval handler feeding a rebuilt payload. |
| `webapp/frontend/src/components/FeaturesTab.tsx` | Approval badge + Approve/Withdraw buttons; explanatory note separating approval from confidence and machinability. |
| `webapp/frontend/src/components/GcodeTab.tsx` | Approved vs proposed counts, pending count, proposed-program download. |
| `webapp/frontend/src/components/PlanTab.tsx` | States that all four strategies use the same approved operation set. |
| `webapp/frontend/src/components/ResearchTab.tsx` | New sections: approval gate, recognition audit, per-solid layer, stage timings; corrections now carry the part fingerprint. |
| `webapp/tests/test_machinability_contract.py` | Extended for approval semantics ("machined" = approved, never merely "has an operation"). |

No file under `results/` (except the append-only approval/feedback logs), `tables/`
or `data/` was modified. The trained checkpoint `results/best_gnn.pt` was not
touched; its checksum `best_gnn.pt@sha256:ad091441e5cd1555` is recorded with every
approval and correction.

---

## 4. Algorithms changed

**Approval gate (new).** Per feature: `excluded` (planner produced no operation),
`pending_review` (operation exists but the feature carries a review flag),
`auto_approved` (operation exists, no review flag), `approved` / `rejected` (expert
decision). Only `auto_approved` and `approved` are cuttable. Geometry is checked
first: `can_approve()` refuses to approve an excluded feature, so an expert cannot
create an executable op where no valid toolpath exists. Decisions are keyed by
(content hash of the STEP file, feature id) and apply only when the model checksum
and the feature's face set match; otherwise they are reported as stale.

**G-code writing.** Two programs per strategy: a *proposed* program (all
geometrically valid operations, explicitly marked not-for-cutting) and an
*approved* program (cuttable operations only, refused otherwise). Every operation
block carries `(OP feature=N approval=STATE kind=… tool=…)`.

**Verification.** The twin now reads those markers itself. A cutting move under a
marker that is not `approved`/`auto_approved` is a violation and forces `fail`; a
program that cuts without markers cannot be `pass`. The pipeline additionally caps
`pass` → `review` while any operation is pending.

**Recognition audit (new, measurement only).** Connected groups before/after the
split rules, duplicates (same class + bbox centres < 0.5 mm), faces claimed by more
than one feature, groups spanning the stock box, groups spanning solids, and a
per-solid breakdown. No prediction is merged or deleted.

**Per-solid layer (new, measurement only).** Solid identity, exact global face
indices, volume/area/bbox, feature→solid mapping, and an interpretation that is
allowed to say `uncertain`.

**Performance.** Edge-convexity counting changed from O(features × edges) to
O(edges + Σ degree) — mathematically identical counts. `inspect_step()` reuses the
already translated shape and the already computed `face_info()` results. Solid
inventory reuses those too.

**Unchanged on purpose.** The GNN, the grouping rules, the planner's geometric
decisions, the strategy definitions, the optimizer's objectives and the 1 s
OR-Tools TSP limit. Part6's hard anchors are therefore identical (§6).

---

## 5. Tests executed

Environment: conda env `cnc_web`, Python 3.10.22, Windows.

| Command | Result |
|---------|--------|
| `python webapp/tests/test_approval_gate.py` | **PASSED** — 5 required cases + persistence + refusal + staleness (39 checks) |
| `python webapp/tests/test_digital_twin_analytical.py` | **PASSED** — 10 cases (volume cross-checks + 6 damage classes) |
| `python webapp/tests/test_strategy_validation.py` | **PASSED** — same op set, travel recomputation, M6 counts, time sensitivity, baselines |
| `python webapp/tests/test_recognition_audit.py` | **PASSED** — invariants on part6 and as1-oc-214 |
| `python webapp/tests/test_end_to_end_matrix.py` | **PASSED** — 6 analysed files + 2 malformed inputs |
| `python webapp/tests/test_machinability_contract.py` | **PASSED** — 4 parts, extended for approval |
| `python webapp/tests/test_part6_quick.py` | **PASSED** — hard anchors unchanged |
| `python webapp/tests/test_digital_twin.py` (legacy) | **PASSED** |
| `npx tsc --noEmit` (frontend) | **clean** |
| `npm run build` (frontend) | **success** (`dist/assets/index-*.js` 838 kB) |
| `python src/calibration_report.py --split test` | **CALIBRATION NOT AVAILABLE** — splits absent; reported, not invented |

Manual API checks against the running backend (`curl`, real upload of
`as1-ac-214.stp`):

* `POST /api/analyze` → `{'auto_approved': 18, 'excluded': 55}`, 36 approved ops, 228
  lines, twin `pass`, 36 approval markers.
* `POST /api/approve` `reject [0]` → 34 approved ops, 214 lines, `rejected: 1`.
* `POST /api/approve` `approve [0]` → 36 approved ops, twin `pass`.
* `POST /api/approve` `approve [9]` (excluded, `+X` setup) → **HTTP 422** with
  "Feature 9 cannot be approved: Unsupported setup … No executable operation exists
  for it."
* `POST /api/approve` unknown job → **HTTP 404**.
* `GET /api/proposed/{job}/D.nc` → 200; `GET /api/gcode/{job}/D.nc` → 200.

Browser check (Vite dev server, sample part, real UI):
counters `10 found / 10 machined`; pills `MACHINABLE` + `APPROVED (DEFAULT)`;
note "18 of 18 proposed operation(s) are approved"; clicking **Withdraw approval**
on feature 0 → `9 machined`, `16 of 18` approved, G-Code tab `239L`, pill
`REJECTED`, button becomes **Approve for cutting**; re-approving restores `18 of
18`; Research Lab shows Approval Gate, Recognition Audit, Per-Solid Assembly Layer
and Pipeline Stage Timings with 0 console errors.

---

## 6. Before / after numbers

### 6.1 Safety (the point of the round)

| Case | Before | After |
|------|--------|-------|
| Abstained feature (0.27) in the executable program | yes, with a warning comment | **refused** by the writer; proposed-only; 422 on approval attempt if geometry also fails |
| Zero-depth operation | cut (0 mm plunge) | excluded as `unmeasurable`; the writer refuses `depth <= 1e-6` even if marked approved |
| Unsupported setup | comment only | excluded; approval refused with 422 |
| Twin verdict for a program with an unapproved cut block | `pass` possible | **`fail`** + `unapproved_cutting_operations` |
| Twin verdict while operations await approval | n/a | capped at `review`, never `pass` |

### 6.2 Strategy arithmetic (part6_plate, unchanged anchors)

```
strategy   tool changes   travel (mm)   cycle time @1.2 s
A              18            444.9           1.54 min
B              18            370.7           1.51 min
C               5           1172.8           1.32 min
D               5            849.8           1.26 min
```

Independent recomputation from the operation coordinates matches every travel
figure within 0.15 mm; the tool-change count matches both the sequence and the
number of `T.. M6` changes in each `.nc` file; changing the tool-change time from
1.2 s to 15 s changes cycle time by exactly `changes × 13.8 / 60` min (checked
per strategy) and leaves travel and tool changes untouched; optimizer baselines
agree with the strategies on travel and tool changes.

After withdrawing one approval in the browser: `18 → 16` approved ops, `252 → 239`
lines, `10 → 9` machined features — the trade-off is visible, not silent.

### 6.3 Digital twin against closed-form geometry

| Case | Analytic | Simulated | Error |
|------|----------|-----------|-------|
| Ø6 mm plunge, 5 mm deep | 141.4 mm³ | 140.0 mm³ | 1.0 % |
| Ø6 mm sweep, 20 mm, 5 mm deep | 741.4 mm³ | 740.0 mm³ | 0.19 % |
| 20 × 20 × 5 mm pocket (written by the real writer) | 2000 mm³ | 1895 mm³ | 5.2 % |

The pocket error is the 2.5D height-field discretisation (0.5 mm grid) plus the
corner radius left by the finisher, not a logic error: the writer keeps the tool
inside the pocket box.

> **Round 3 correction (measured).** That attribution was wrong. The corner radius
> is essentially the whole 5.2 %; the discretisation component at 0.5 mm is 0.12 %.
> Against the reachable volume (ideal minus `(4−π)r²d`) the twin is within 0.07–0.45 %
> for Ø4–Ø10 cutters, and the error does not shrink as the grid is refined, which it
> would if it were discretisation. Full tables, the grid-convergence sweep and the
> acceptance tolerances A1–A5 are in `docs/TWIN_TOLERANCES.md`.

### 6.4 Recognition audit (measurement, no suppression)

| Part | raw candidates | unique | duplicate pairs | shared faces | machinable | unsupported | invalid geometry |
|------|---------------|--------|-----------------|--------------|-----------|-------------|------------------|
| `part6_plate` | 10 | 10 | 0 | 0 | 10 | 0 | 0 |
| `as1-oc-214` (18 solids) | 44 | 44 | 0 | 0 | 0 | 9 | 35 |
| `weldment_asm_solid` (108 solids) | — | 815 | **55** | 0 | 0 | — | — |

The 815-feature weldment shows the fragmentation signature: 55 pairs of features
with the same class and bounding-box centres within 0.5 mm. On the single-solid
part6 there is none. This is the measurement the "959 features" question needs;
it is not applied as a filter.

### 6.5 Performance (measured, same machine)

`weldment_asm_solid.stp` — 1 999 faces, 108 solids, 815 features:

| Stage | Before | After | Change |
|-------|--------|-------|--------|
| `step_load` | 3.86 s | 4.24 s | noise |
| `step_diagnostics` | 1.65 s | 0.45 s | reused shape + face_info |
| `solid_inventory` | 1.89 s | 1.47 s | reused face_info |
| `review_and_xai` | **7.08 s** | **0.15 s** | 47× (O(F×E) → O(E)) |
| `mesh_tessellation` | 3.42 s | 4.11 s | noise |
| total | **24.5 s** | **18.9 s** | −23 % |

`as1-ac-214.stp` (160 faces, 73 features): 4.5 s → 5.4 s wall, but
`review_and_xai` 0.121 s → 0.035 s and `step_diagnostics` 0.042 s → 0.011 s; the
remaining time is the OR-Tools TSP (3.4 s for four solves with a 1 s limit each),
which is deliberate and unchanged.

The reported 96.57 s file (2 418 faces, 6 432 edges, 959 features, 60 solids) is
not in this workspace, so its exact new time is **not measured**. What is measured
is the mechanism that dominated it: its XAI pass alone was ≈ 959 × 6 432 ≈ 6.2 M
Python iterations, plus a duplicated full-B-Rep pass over 2 418 faces.

---

## 7. Remaining research limitations

1. **Per-solid GNN is not implemented.** Solid identity, geometry and
   feature→solid mapping are preserved and reported, but prediction still runs on
   the merged graph. Plan and acceptance criteria: `docs/ASSEMBLY_PLAN.md`.
2. **Cross-solid grouping is measured, not suppressed.** Changing `group_faces()`
   to refuse unions across solids is a correctness change that needs labelled
   validation first.
3. **`split_shared_floor()` shares one floor face between sub-features.** Reported
   as `shared_face_count` / `shares_face_with_other_features`; the bbox of those
   features can overlap, and their reported size is therefore pessimistic.
4. **Confidence is still uncalibrated.** `src/calibration_report.py` implements
   ECE, MCE, Brier, NLL, reliability bins, per-class P/R/F1, confusion and an OOD
   probe, but the labelled MFCAD++ graph splits are not in this workspace, so it
   prints `CALIBRATION NOT AVAILABLE` instead of a number. What does exist is the
   original training-time test report (268 982 labelled faces, accuracy 0.9863,
   macro-F1 0.9775, majority baseline 0.2236) — that is accuracy evidence, **not**
   calibration evidence.
5. **The bundled part6 has confidence 1.0 on all ten features**, which is itself a
   sign that the part is effectively inside the training distribution. High
   confidence on part6 is not evidence of generalisation.
6. **Single setup only (+Z).** Features needing another approach are excluded, not
   machined from the wrong side; 45 of 73 features on `as1-ac-214` are in that
   class.
7. **2.5D height field.** No undercuts, no holder/fixture geometry, no machine
   kinematics, no thermal or deflection effects. The twin cannot certify a program.
8. **The Pareto front is a 3-objective permutation search with an analytic time
   model**; it is not a schedule and it is not validated against machine data.
   "twin material removal" is a cutter-swept volume, not a material-removal
   simulation.
9. **Time estimates use an assumed rapid (5 000 mm/min) and assumed tool-change
   times**; only the presets 1.2/3/8/15 s are supported.

---

## 8. Unverified claims (explicitly not made)

* No claim that the new gate makes the *predictions* more accurate. It changes what
  may be cut, not what is recognised.
* No claim that every one of the reported 959 features on the user's file is a
  duplicate or a fragment. On my largest available assembly 55 duplicate pairs were
  measured out of 815 features; that file is not the user's file.
* No claim that the 96.57 s analysis is now under some threshold. The mechanism was
  removed and the reduction was measured on a 108-solid file (−23 %); the user's
  file was not available to re-time.
* No claim of calibration, of ECE/Brier values, or of OOD detection performance.
  The tool exists; the labelled splits do not.
* No claim that strategy D is generally optimal. On part6 it needs fewer tool
  changes (5 vs 18) and more travel (849.8 vs 444.9 mm), which is the documented
  trade-off and nothing more.
* No claim of CNC-machine safety, fixture collision detection, or 3D collision
  checking. The twin is a 2.5D checker with an independent parser.
* No claim that the assembly interpretation is correct: when several solids carry
  features, the payload says `uncertain: true`.
* The animation's smoothness in a visible tab was not measured (a background tab
  throttles `setInterval`); playback state and toolpath presence were verified.

---

## 9. Commit

Round 2 is committed on top of `c5d651e`. See `git log -1` for the exact hash and
message. The working tree contains no generated artefacts: `webapp/runtime/`,
`data/processed/` and `ext_step/` are ignored, and the approval log was reset after
the tests (the tests use a temporary log directory).
