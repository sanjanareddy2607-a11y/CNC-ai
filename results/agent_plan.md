# Agent Plan: CNC-AI Phase 5 & Phase 8 Completion

## 1. Reconnaissance Findings & Discrepancies
- **Google Drive Colab files**: The brief noted that `gnn_test_report.txt`, `gnn_metrics.json`, `gnn_confusion.csv`, `mlp_test_report.txt`, `mlp_metrics.json`, and `mlp_confusion.csv` might not be on disk and might require asking the user. During recon, all six files were found locally in `results/colab_full/GOOGLE DRIVE FULL/full/`. Thus, Table T1 can be constructed directly from local files without disturbing the user.
- **Repository Structure**:
  - `src/`: contains all pipeline files (`m1_cad_reader.py` through `m6_gcode_writer.py`, `m2c_canonical.py`), benchmark scripts (`benchmark_strategies.py`, `check_gcode.py`), evaluators (`eval_overlap.py`, `eval_overlap_v1.py`), and part generators (`make_overlap_parts.py`, `make_heldout_parts.py`).
  - `tables/`: contains `cutting_params.csv`, `tool_library.csv`, `classes.txt`.
  - `data/raw/`: contains `bench/` (25 plates), `overlap/` (100 parts), `heldout/` (160 parts).
  - `results/`: contains `best_gnn.pt`, baseline texts, validation results, and frozen outputs.
- **Environment**:
  - `CNC_PY`: `C:\Users\sanja\anaconda3\envs\cnc\python.exe` (frozen to `results/env_cnc_freeze.txt`)
  - `CQ_PY`: `C:\Users\sanja\anaconda3\envs\cq\python.exe` (frozen to `results/env_cq_freeze.txt`)

## 2. Milestone Execution Plan

### Milestone M0: Read-Only Recon (DONE)
- Packages recorded into `results/env_cnc_freeze.txt` and `results/env_cq_freeze.txt`.
- Verification of repository layout, scripts, and inputs.
- Plan documented in `results/agent_plan.md` and logged in `results/agent_log.md`.

### Milestone M1: Freeze v3
- Copy `src/m4_feature_grouper.py` to `src/m4_feature_grouper_v3_frozen.py`.
- Compute SHA-256 for all files in `src/` (excluding `__pycache__`), `tables/*.csv`, and `results/best_gnn.pt`. Save manifest to `results/freeze_manifest_v3.txt`.
- Create archive `results/freeze_v3.zip` containing `src/` (excluding `__pycache__`) and `tables/`.

### Milestone M2: Regression Baseline Before Any Edit
- Run pipeline and verification scripts:
  - `run_pipeline.py` on `part6_plate.step`, `twoholes010.step`, `twoholes_same001.step`, `threeholes001.step`.
  - `benchmark_strategies.py`
  - `check_gcode.py`
- Verify exact match against HARD anchors:
  - Benchmark: 209/209 features correct, 0 extra wrong, 25/25 plates correct.
  - Check G-code: 50/50 programs passed, 0 failures, 8872 G0/G1 checks.
  - Part 6 plate: 10 features, strategy A (18 changes, 444.9 mm), D (5 changes, 849.8 mm), times matching anchors.
- Log outputs to `results/reg_before_*.txt`.

### Milestone M3: Rule Switch
- Backup `src/m4_feature_grouper.py` to `src/m4_feature_grouper_backup_m3.py`.
- Add optional `use_or_rule=True` to `extract_features` and helpers in `src/m4_feature_grouper.py` without changing default behavior.
- Re-run M2 regression commands and compare outputs byte-for-byte or character-by-character against M2 outputs.
- If not identical: restore backup and trigger Hard Stop H1/H4.

### Milestone M4: Evaluation Script v3
- Create `src/eval_overlap_v3.py` (copy of `eval_overlap.py` with 4 modes: raw/fixed x rule-on/rule-off).
- Add metrics: review-flag false alarm rate, relabelled_by_rule counts, category & overlap-only breakdown, per-part CSV output.
- Validate on `data/raw/overlap` with rule ON matching v2 counts.

### Milestone M5: Fresh Set 3 Generator & Generation
- Create `src/make_fresh3_parts.py` (using `CQ_PY`), introducing `fourholes` group, `H2-` seeds, and 195 target parts across 10 categories.
- Output to `data/raw/fresh3/`.
- Validate all STEP files load with `CNC_PY` via `m1_cad_reader.load_step`.

### Milestone M6: The One Evaluation of Set 3
- Verify manifest hashes of `src/` against `results/freeze_manifest_v3.txt` (grouper matching M3).
- Run `eval_overlap_v3.py` on `data/raw/fresh3/` ONCE, saving `results/fresh3_eval.txt` and `results/fresh3_eval.csv`.
- Run on `data/raw/overlap` and `data/raw/heldout` (both labeled DEVELOPMENT).

### Milestone M7: Diagnostics & Failure Cases
- Run `inspect_faces.py` and `compare_axis_modes.py` on failing parts from Set 3 and the 4 failing parts from Set 2.
- Generate `results/failure_cases.txt` with plain-English analysis and explicit hypothesis tags.
- Select top 3 failure cases for the paper.

### Milestone M8: Regression After
- Re-run `benchmark_strategies.py` and `check_gcode.py` saving `results/reg_after_*.txt`.
- Check against HARD anchors.

### Milestone M9: Phase 8 Tables and Figures
- Generate Tables T1 to T7 in text and CSV formats under `results/paper_tables/`.
- Generate confusion matrix plot, `make_graph_figure.py` graph visualization, and `results/figures/README.txt`.

### Milestone M10: Final Report & Handoff
- Write `results/agent_final_summary.txt`.
- Write `results/agent_handoff_delta.txt`.
