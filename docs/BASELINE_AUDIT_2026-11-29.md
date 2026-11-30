# Baseline audit — 2026-11-29 (Arena session, branch `arena/78c1fd70-cnc-ai`)

Repository: `sanjanareddy2607-a11y/CNC-ai`
Starting commit: `fe14e39` — *"Prepare CNC-AI backend for Render deployment"*
(direct parent of `main`'s merge commit `c776f31`; the branch named in the brief,
`cnc-ai-local-latest-2026-11-29`, is this commit — no newer branch exists on origin).

## Environment facts (measured, not assumed)

| Item | Result |
|---|---|
| `datasets/MFCADPP_RAW/` | **absent** (`find / -iname '*MFCAD*'` → no match). No MFCAD++ data in the workspace. |
| `ext_step/` | **absent** — gitignored; fixtures the recording used (Mounting-Flange.STEP, as1-ac-214.stp, valve.stp, Trimpot) are not in the repo. |
| `results/best_gnn.pt` | legacy plain `state_dict` (no encoding / class map / temperature metadata), GATv2 4 layers, hidden 128, 25 classes. Requires `encoding="world"`. |
| `results/approvals/` | absent (gitignored). Approval log survived in the recording only. |
| `results/feedback/corrections.jsonl` | 6 records, incl. the two accidental ones (`correct it right now ! `, and one more test note). |
| Python here | 3.11 + PyPI `cadquery-ocp` (OCCT 8.0.1) — the repo targets conda `pythonocc-core`; see `devtools/occ_compat.py`. |

## Pipeline actually executed (not just read)

`run_pipeline_analysis('data/raw/part6_plate.step', 1.2)` reproduces the recording exactly:

```
faces 28   features 10   proposed ops 18   approved ops 18
gcode 252 lines (strategy D)   toolpath cuts 90   twin status: pass
```
Strategies are **distinct** on disk (A/B 309 lines, C/D 252 lines, different headers,
different operation order), so the G-code selector defect is a UI/API-contract defect,
not a generator defect.

## Confirmed root causes

### R1 — GNN face vector is world-coordinate based, checkpoint has no metadata
`src/m2_graph_builder.py::build_graph` stores each face direction in world coordinates
(`x[7:10]`) and the shipped legacy checkpoint has no `encoding` key, so
`m3_predict.load_model` defaults to `encoding="world"`. `src/m2d_frame.py` (frame-invariant
`canonical_v1`/`canonical_v2` encoders) exists but **is not used by the shipped
checkpoint**, and `m2c_canonical.axis_flip` is documented as *"UNTESTED"* — it is
applied unconditionally in `m4_feature_grouper.__main__` but **not** in
`pipeline_service`, so CLI and webapp feed the model *different* graphs for the same file.
This is the "same geometry, different predictions" class of defect.

### R2 — the O-ring→Blind-hole rule can manufacture a diameter
`m4_feature_grouper.overlapping_blind_holes()` accepts any group the model called
O-ring that contains ≥2 cylinders on different axes plus one perpendicular plane, then
`make_feature` sets `diameter = 2 * cyl_r[0]` (the first cylindrical face's radius) and
`apply_geometry` prefers `max(radii)` as `counterbore_diameter`. Nothing checks that the
cylinders are *full* circles sharing one axis, or that the plane bounds them, so a
kidney/arc slot with two arc faces can be relabelled "Blind hole" with an invented
diameter (the recording's 40 mm hole), then drilled. `split_shared_floor` and
`merge_cylinder_fragments` can also glue unrelated coaxial fragments.

### R3 — feature grouping depends on the predicted labels
`group_faces()` unions only faces whose argmax label is **identical**, so one physical
cavity becomes several one-face features whenever floor and wall disagree (the recording's
zero-depth unmachinable fragments). `complete_bare_floors` repairs only one narrow pattern
(one-face planar class-12 neighbouring a one-face cylindrical group of class 11/12/1).

### R4 — status/confidence reporting contradicts itself
`make_feature` reports `confidence` = mean top-1 softmax even when a rule assigned a
different class; the UI then shows "Model confidence ≥99.5%" beside a rule-relabelled
class, and `RULE APPLIED` carries no rejection information. `_assemble` computes
`machined_count` from cuttable state but `flagged_count` from the review list, so
"8 of 19 not accepted" and "9 SKIPPED" can both be true of different denominators with no
reconciliation shown.

### R5 — digital twin certifies only approved operations
`gcode_verify.verify_gcode(features=features_out)` skips every feature whose
`status != "machined"` and never compares the simulated stock with the target STEP solid.
A part whose 4 of 10 features were skipped (unsupported/no-approach) therefore reports
"0 unmachined findings" — the exact recording symptom.

### R6 — G-code strategy selector is not a selector
`GcodeTab` keeps `selectedStrat` and only changes the download URL. The preview text,
line count and strategy label all come from `result.gcode` which is **hardcoded to
strategy D** (`pipeline_service`), and there is no endpoint returning per-strategy text.
`/api/gcode/{job}/{strategy}.nc` works, so the preview/download mismatch is UI-side.

### R7 — NSGA-II front duplicates and mixed ATC assumptions
`optimizer.optimize` copies candidate dicts with `dict(p)` for non-dominated sorting but
rebuilds the front from `population` (which holds the dicts whose `dominated` lists were
rebound), so several distinct `chrom` records can end up with identical objective rows;
measured: **20 Pareto rows, only 4 distinct objective vectors** on part6. The response
does use the caller's `tool_change_s`, but the front is presented without stating which
ATC assumption produced it, and Strategy D (G-code-writer time) and Pareto rows
(analytic time) are different estimators placed in the same table without a note.

### R8 — About table columns mismatch the CSV schema
`AboutTab` reads `T5_machining_strategies.csv`, whose columns are
`dataset,features,correct,extra,plates_correct,A_changes,...`, but renders `row.part`
and `row.gt_features` (undefined → blank cells shifting every value one column left),
and does not state that the table is static reference data, not the current part.

### R9 — filename is the internal ID
`/api/analyze` writes `runtime/upload_<jobhex>.step` and `_execute_pipeline` sets
`file_name = Path(step_path).name`, so uploads show `upload_<hash>.step`.

### R10 — approvals persist across runs of the same part
`part_key` is the file content hash and `approval_gate.latest_decisions(part_key)` loads
**all** historical decisions. Test runs that reuse `data/raw/part6_plate.step` therefore
inherit the recording's rejections (measured here: a run with 1.2 s ATC produced 16
approved operations instead of 18 because `results/approvals/approvals.jsonl` was
present). This makes regression tests order-dependent and can silently drop real
operations from a user's program.

### R11 — external upload loses simulation controls when no program is approved
`Viewer3D` gates Play on `toolpath.cuts.length > 0`; the backend only falls back to the
proposed toolpath when *no* approved program exists, and `gcode.text` is always D's.
Uploads that need approval therefore lose Play even though a proposed toolpath exists.

### Smaller P3 items confirmed in code
`PlanTab` preset "3.0s (Chip-to-Chip)" mixes tool-to-tool and chip-to-chip terms;
the tool-change slider note does not say it only affects cycle-time estimates;
`Hide Toolpath` + `Isolate` removes all context; `AboutTab` scope text still claims only
holes and rectangular pockets.

## Tests run before any change (real results)

The repo's `webapp/tests/*.py` are **scripts**, not pytest tests (only
`test_part6_quick.py` is a pytest module). Run with `devtools/occ_compat`:

| Script | Result |
|---|---|
| `test_approval_gate.py` | PASS |
| `test_digital_twin.py` | PASS |
| `test_digital_twin_analytical.py` | PASS |
| `test_frame_encoding.py` | PASS |
| `test_interpolated_bore.py` | PASS |
| `test_pipeline_probe.py` | PASS |
| `test_proposed_fallback.py` | PASS |
| `test_trimpot_regression.py` | SKIP (fixture absent) |
| `test_strategy_validation.py` | FAIL — requires stable approvals across two runs (R10) |
| `test_optimisation_identity.py` | FAIL — `ext_step/as1-oc-214.stp` absent; also `edge_attr` differs (OCP vs pythonocc edge orientation, environment artefact) |
| `test_assembly_inference.py` | FAIL — batched vs separate probabilities differ (environment: OCP edge normals) |
| `test_fourholes_group.py` | FAIL — 6 of 7 groups (also unfixed grouping, R3) |
| `test_end_to_end_matrix.py`, `test_grouping_planning_accounting.py`, `test_machinability_contract.py`, `test_recognition_audit.py`, `test_uncertainty_states.py` | ERROR — `ext_step/` fixtures absent |
| `check_backend_matches_cli.py`, `smoke_test.py` | ERROR — hardcoded `C:\Users\sanja\...` interpreter path |
| `profile_before_after.py` | FAIL — timing regression flag (informational) |
