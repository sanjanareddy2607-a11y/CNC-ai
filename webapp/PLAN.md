# CNC-AI Webapp — Build Plan

## Status: W0 RECON complete — writing files now

### Environment Confirmed
- Node.js: v24.15.0 ✓
- npm: 11.12.1 ✓
- CNC_PY: `C:\Users\sanja\anaconda3\envs\cnc\python.exe` (verified in summary)
- `cnc_web` env: **does not exist yet** — to be created by cloning `cnc`
- `webapp\` dir: **created**

### Frozen areas — NOT TOUCHED
- `src\`, `tables\`, `results\`, `data\`, conda envs `cnc` / `cq`

### Function signatures confirmed from source
| Function | Location | Signature |
|---|---|---|
| `load_step` | m1_cad_reader.py | `load_step(path) → shape` |
| `get_faces` | m1_cad_reader.py | `get_faces(shape) → (fmap, faces)` |
| `build_graph` | m2_graph_builder.py | `build_graph(shape) → g` |
| `canonical_axes` | m2c_canonical.py | `canonical_axes(g) → g_fixed` |
| `load_model` | m3_predict.py | `load_model(ckpt_path) → model` |
| `predict_probs` | m3_predict.py | `predict_probs(model, g) → probs` |
| `extract_features` | m4_feature_grouper.py | `extract_features(faces, probs, g, use_or_rule=True) → feats` |
| `bbox_of` | m4_feature_grouper.py | `bbox_of(faces) → (x0,y0,z0,x1,y1,z1)` |
| `plan_operations` | m5_process_planner.py | `plan_operations(features, stock) → (ops, skipped)` |
| `optimize_sequence` | m5_process_planner.py | `optimize_sequence(ops) → seq` |
| `sequence_metrics` | m5_process_planner.py | `sequence_metrics(seq) → stats` |
| `write_gcode` | m6_gcode_writer.py | `write_gcode(seq, stock, path, title) → dict` |

### Key Notes
- `m5_process_planner.py` loads `tables/tool_library.csv` at **import time** (line 18) using relative path — backend must set CWD to project root
- `write_gcode` returns `{est_min, tool_changes, rapid_mm, cut_min, tools, lines}`
- Stock dict format: `{xmin, ymin, zmin, xmax, ymax, zmax}`
- Hard anchors for part6_plate: 10 features, Strategy A: 18 changes/444.9mm, D: 5 changes/849.8mm

### Milestones
- [x] W0 — Recon + PLAN.md
- [ ] W1 — Frozen manifest SHA-256 (running)
- [ ] W2 — cnc_web env clone
- [ ] W3 — Backend pipeline_service.py + regression
- [ ] W4 — mesh.py + gcode_preview.py
- [ ] W5 — API (app.py) + smoke test
- [ ] W6 — Frontend scaffold (Vite + React + TS)
- [ ] W7 — Results screens (3D, features, plan, gcode, about)
- [ ] W8 — Extras (JSON export, print, localStorage)
- [ ] W9 — Final checks + README

### Discrepancies Found (none vs repo, trust repo)
None. All function signatures match the session summary.
