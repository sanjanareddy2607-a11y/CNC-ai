# Agent Activity Log

This is an append-only log recording every major action, exact command, output file, and PASS/FAIL comparison against expected values.

---

### [2026-10-14 18:45:00] Milestone M0: Reconnaissance & Environment Freeze
- **Command 1**: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -m pip freeze | Out-File -FilePath results\env_cnc_freeze.txt -Encoding utf8`
  - Output: `results/env_cnc_freeze.txt`
  - Result: PASS (CNC environment packages recorded)
- **Command 2**: `& "C:\Users\sanja\anaconda3\envs\cq\python.exe" -m pip freeze | Out-File -FilePath results\env_cq_freeze.txt -Encoding utf8`
  - Output: `results/env_cq_freeze.txt`
  - Result: PASS (CQ environment packages recorded)
- **Recon Findings**:
  - Found Colab Drive files locally in `results/colab_full/GOOGLE DRIVE FULL/full/` (`gnn_test_report.txt`, `gnn_metrics.json`, `gnn_confusion.csv`, `mlp_test_report.txt`, `mlp_metrics.json`, `mlp_confusion.csv`).
  - Verified pipeline components in `src/`, `tables/`, `data/raw/` (`bench`, `overlap`, `heldout`), and checkpoint `results/best_gnn.pt`.
  - Created `results/agent_plan.md`.

---

### [2026-10-14 18:54:00] Milestone M1: Freeze v3
- **Command 1**: `Copy-Item -Path "src\m4_feature_grouper.py" -Destination "src\m4_feature_grouper_v3_frozen.py"`
  - Output: `src/m4_feature_grouper_v3_frozen.py`
  - Result: PASS
- **Command 2**: Manifest generation (SHA-256 of all files in `src/` excluding `__pycache__`, `tables/*.csv`, and `results/best_gnn.pt`)
  - Output: `results/freeze_manifest_v3.txt`
  - Result: PASS
- **Command 3**: Archive creation (`results/freeze_v3.zip` with `src/` and `tables/`)
  - Output: `results/freeze_v3.zip` (69,322 bytes)
  - Result: PASS

---

### [2026-10-14 19:25:00] Milestone M2: Regression Baseline Before Any Edit
- **Command 1**: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -W ignore src\run_pipeline.py "data\raw\part6_plate.step" | Out-File -FilePath "results\reg_before_part6.txt" -Encoding utf8`
  - Output: `results/reg_before_part6.txt`
  - Result: PASS (Features: 10; Strategy A: 18 changes, 444.9 mm, 1.54/2.08/3.58/5.68 min; Strategy D: 5 changes, 849.8 mm, 1.26/1.41/1.82/2.41 min - Exact match with hard anchor)
- **Command 2**: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -W ignore src\run_pipeline.py "data\raw\overlap\twoholes010.step" | Out-File -FilePath "results\reg_before_twoholes010.txt" -Encoding utf8`
  - Output: `results/reg_before_twoholes010.txt`
  - Result: PASS
- **Command 3**: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -W ignore src\run_pipeline.py "data\raw\heldout\twoholes_same001.step" | Out-File -FilePath "results\reg_before_twoholes_same001.txt" -Encoding utf8`
  - Output: `results/reg_before_twoholes_same001.txt`
  - Result: PASS
- **Command 4**: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -W ignore src\run_pipeline.py "data\raw\heldout\threeholes001.step" | Out-File -FilePath "results\reg_before_threeholes001.txt" -Encoding utf8`
  - Output: `results/reg_before_threeholes001.txt`
  - Result: PASS
- **Command 5**: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -W ignore src\benchmark_strategies.py | Out-File -FilePath "results\reg_before_benchmark.txt" -Encoding utf8`
  - Output: `results/reg_before_benchmark.txt`
  - Result: PASS (Features correct: 209/209, extra: 0, plates fully correct: 25/25; averages A 14.6/445.7mm/1.43/1.87/3.09/4.79; B 14.5/312.3mm/1.40/1.84/3.05/4.74; C 5.9/967.7mm/1.29/1.47/1.96/2.65; D 5.9/779.0mm/1.25/1.43/1.92/2.61; percent saved changes A->D 57.2%; time A->D 12.7/23.3/36.6/43.8%; C->D 3.1/2.8/2.1/1.5%; XY travel A->D -75.3%, C->D 17.7%; D faster than A on 25/25 at 1.2s and 14/25 at 0s - Exact match with hard anchor)
- **Command 6**: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -W ignore src\check_gcode.py | Out-File -FilePath "results\reg_before_gcode.txt" -Encoding utf8`
  - Output: `results/reg_before_gcode.txt`
  - Result: PASS (PROGRAMS PASSED: 50 of 50; 0 failures across all rules; 8872 checks for "every move has G0 or G1" - Exact match with hard anchor)
- **Soft Anchors Check**:
  - Development Set 1 (overlap_v3.txt): Clean 312 of 312 found, 0 extra; Overlapping parts 221 of 222 found, class right 221. Verified.
  - Development Set 2 (heldout_v3.txt): 4 failing parts (twoholes_same005, 006, 010, 015), 0 silent (all flagged). Verified.

---

### [2026-10-14 19:51:00] Milestone M3: Rule Switch
- **Backup**: Created `src/m4_feature_grouper_backup_m3.py`.
- **Edit**: Added optional `use_or_rule=True` parameter to `extract_features(faces, probs, g, use_or_rule=True)` in `src/m4_feature_grouper.py`. Default behavior remains identical.
- **Verification Comparisons**:
  - `part6`: MATCH = True (against `results/reg_before_part6.txt`)
  - `twoholes010`: MATCH = True (against `results/reg_before_twoholes010.txt`)
  - `twoholes_same001`: MATCH = True (against `results/reg_before_twoholes_same001.txt`)
  - `threeholes001`: MATCH = True (against `results/reg_before_threeholes001.txt`)
  - `benchmark`: MATCH = True (against `results/reg_before_benchmark.txt`)
  - `gcode`: MATCH = True (against `results/reg_before_gcode.txt`)
- Result: PASS (All outputs 100% identical)

---

### [2026-10-14 19:54:00] Milestone M4: Evaluation Script v3
- **File Created**: `src/eval_overlap_v3.py`.
- **Features**:
  - Evaluates 4 modes per part: `raw_norule`, `raw_rule`, `fixed_norule`, `fixed_rule`.
  - Computes review-flag false-alarm rate (`correct_flagged / tp_class`).
  - Tracks `relabelled_by_rule` counts and flagged count.
  - Outputs per-category breakdown and combined overlap line, with overlap-group specific counts.
  - Generates comprehensive CSV with one row per part per mode.
- **Sanity Check**:
  - Command: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -W ignore src\eval_overlap_v3.py --dir "data\raw\overlap" --out "results\m4_sanity_overlap.csv"`
  - Result: PASS. Clean parts 312/312 found, 0 extra; Overlapping parts 221/222 found, 221 class right, 2 extra; Failing parts: 1 of 100 (`twoholes012`, flagged). Identical to `eval_overlap.py` (v2) counts.

---

### [2026-10-14 19:57:00] Milestone M5: Fresh Set 3 Generator and Data
- **File Created**: `src/make_fresh3_parts.py`.
  - Added new group `fourholes` (chain of 4 overlapping holes, diameters 6/8/10/12, consecutive spacing 0.6-0.85 of mean diameter, same-depth blind with p=0.6, else mixed through/blind).
  - Seed prefix `H2-`.
  - Target counts: 195 parts across 10 categories (clean: 40, holefloor: 10, stepped: 10, holewall: 10, twoholes: 15, twoholes_same: 30, threeholes: 30, fourholes: 20, holecorner: 15, pocketoverlap: 15).
- **Generation**:
  - Command: `& "C:\Users\sanja\anaconda3\envs\cq\python.exe" src\make_fresh3_parts.py`
  - Output: `data/raw/fresh3/` (195 `.step` files and 195 `.json` metadata files).
  - Result: PASS (195 made, 0 failed).
- **STEP Verification**:
  - Command: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -c "import sys; sys.path.insert(0, 'src'); ... [m1_cad_reader.load_step]"`
  - Output: `results/fresh3_load_check.txt`
  - Result: PASS (195 of 195 loaded successfully, 0 failed).

---

### [2026-10-14 20:01:00] Milestone M6: The One Evaluation of Set 3
- **Code Integrity Check**: Verified 39 files against `results/freeze_manifest_v3.txt`. All non-grouper files match SHA-256 hashes. Grouper contains only the verified M3 rule switch.
- **Set 3 Evaluation (EVIDENCE)**:
  - Command: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -W ignore src\eval_overlap_v3.py --dir "data\raw\fresh3" --out "results\fresh3_eval.csv"`
  - Outputs: `results/fresh3_eval.txt` and `results/fresh3_eval.csv`.
  - Clean parts (n=40): 268/268 features found, class right 268, extra 0, failing 0.
  - Overlapping parts (n=155): 775/778 found (recall 0.996, precision 0.992, F1 0.994), extra 6, failing 3 of 155.
  - Features inside overlap groups: 377/380 found (class-aware recall 0.992).
  - Fourholes (n=20 parts, 80 features): 80/80 found, 80/80 class right, extra 0, failing 0.
  - Three failing parts: `threeholes020` (silent), `twoholes_same013` (flagged), `twoholes_same025` (flagged).
- **Set 1 Evaluation (DEVELOPMENT)**:
  - Command: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -W ignore src\eval_overlap_v3.py --dir "data\raw\overlap" --out "results\overlap_eval_v3.csv"`
  - Outputs: `results/overlap_eval_v3.txt`, `results/overlap_eval_v3.csv`.
- **Set 2 Evaluation (DEVELOPMENT)**:
  - Command: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -W ignore src\eval_overlap_v3.py --dir "data\raw\heldout" --out "results\heldout_eval_v3.csv"`
  - Outputs: `results/heldout_eval_v3.txt`, `results/heldout_eval_v3.csv`.
  - Failing parts: 4 (`twoholes_same005`, `006`, `010`, `015`), 0 silent.

---

### [2026-10-14 20:08:00] Milestone M7: Diagnostics and Failure Cases
- **Diagnostic Scripts Run**:
  - `inspect_faces.py` and `compare_axis_modes.py` executed for all 3 failing parts in Set 3 (`threeholes020`, `twoholes_same013`, `twoholes_same025`) and all 4 failing parts in Set 2 (`twoholes_same005`, `006`, `010`, `015`).
  - Saved 14 diagnostic files to `results/diag3_*.txt`.
- **Output Created**: `results/failure_cases.txt`.
  - Details ground truth, pipeline output, model predictions, confidences, review flag status, and explanations.
  - Inferences explicitly tagged as [Hypothesis].
  - Selected 3 instructive cases for the paper: `threeholes020` (EVIDENCE: geometric cylinder split, silent), `twoholes_same013` (EVIDENCE: cylinder-floor label split, flagged), and `twoholes_same005` (DEVELOPMENT: asymmetric diameter label split, flagged).

---

### [2026-10-14 20:13:00] Milestone M8: Regression After
- **Command 1**: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -W ignore src\benchmark_strategies.py | Out-File -FilePath "results\reg_after_benchmark.txt" -Encoding utf8`
  - Output: `results/reg_after_benchmark.txt`
  - Result: PASS (Match = True against `results/reg_before_benchmark.txt` and hard anchors)
- **Command 2**: `& "C:\Users\sanja\anaconda3\envs\cnc\python.exe" -W ignore src\check_gcode.py | Out-File -FilePath "results\reg_after_gcode.txt" -Encoding utf8`
  - Output: `results/reg_after_gcode.txt`
  - Result: PASS (Match = True against `results/reg_before_gcode.txt` and hard anchors: 50 of 50 passed, 0 failures, 8872 G0/G1 checks)

---

### [2026-10-14 21:11:00] Milestone M9: Phase 8 Tables and Figures
- **Tables created** in `results/paper_tables/` (14 files):
  - T1-T7 each as `.txt` and `.csv`. All numbers sourced from saved files.
- **Figures created**:
  - `results/figures/gnn_confusion_matrix.png` (via `src/plot_confusion_matrix.py`)
  - `results/figures/graph_example.png` (via `src/make_graph_figure.py`, data/raw/part6_plate.step)
  - `results/figures/README.txt` (index of existing CAMotics screenshots)
- **Helper scripts created**:
  - `src/plot_confusion_matrix.py`, `src/make_graph_figure.py`, `src/build_paper_tables.py`
- **Note**: matplotlib in cnc env requires `Library\bin` on PATH due to TkAgg backend DLL loading.
  Added `os.add_dll_directory()` fix. Also set `KMP_DUPLICATE_LIB_OK=TRUE` to suppress
  PyTorch + MKL dual OpenMP init error. Both non-behavioural.

---

### [2026-10-14 21:11:00] Milestone M10: Final Report and Handoff
- Created `results/agent_final_summary.txt`
- Created `results/agent_handoff_delta.txt`
- All milestones M0-M10 complete.
