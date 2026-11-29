# Generalisation of the AI feature recogniser

This document reports what was measured, what was changed, and what is still
missing. Every number below comes from a command in the "Reproduce" section; no
figure is estimated. All experiments ran on the local CPU-only environment
(`cnc_web`, torch 2.14.1+cpu, PyG 2.8.0, numpy 2.2.6).

## 1. What the system actually is

| Component | Fact |
|---|---|
| Face classifier | `FaceGNN`, 4 x GATv2 layers, hidden 128, 4 heads, dropout 0.2, 157,977 parameters |
| Face input | 11 numbers: 6 surface-type one-hot, area fraction, world-space direction (3), radius / bbox diagonal |
| Edge input | 5 numbers: convexity one-hot (convex / concave / smooth), dihedral angle / pi, edge length / diagonal |
| Training data | MFCAD++ STEP files at `C:/cnc-data/MFCAD_dataset/MFCAD++_dataset` (41,766 train / 8,950 val / 8,949 test parts) |
| Graph cache | `C:/cnc-data/processed_v2` (468 MB, built by `src/m2b_convert_mfcad.py`) |
| Post-processing | `m4_feature_grouper`: same-class faces joined across concave/smooth edges, then two hand-written rules (O-ring, shared-floor split) |
| Confidence in the app | mean softmax of the grouped faces, uncalibrated (`webapp/backend/explain.py`) |

The GNN is a *face* classifier. Machining features are produced by the grouping
rules on top of it, so any generalisation failure can come from three places:
the face vector, the model, or the grouping/planner stage. The experiments below
separate them.

## 2. Diagnosis: what was limiting generalisation

### 2.1 Not overfitting

The shipped checkpoint classifies the training split at 99.09 % and the held-out
test split at 98.60 % (`results/gen_study/dataset_audit.json`,
`shipped_model_overfit_gap = 0.0049`). A 0.49 pp gap on 1.7 M training faces is
not overfitting. It is also far above the majority-class baseline (22.36 %).

### 2.2 Not undertrained

Training for 8 epochs on 18,000 graphs from scratch reaches 95.70 % test
accuracy / 88.30 macro-F1, from a first-epoch validation F1 of 0.73. The
learning curve is smooth and still rising slowly; more epochs help a little, but
the ceiling is the representation, not the optimiser (see 2.3).

### 2.3 The real defect: the face vector is tied to the file's coordinate frame

`x[7:10]` holds each face's normal or cylinder axis **in world coordinates**.
The training set is authored in one orientation: 98.6 % of MFCAD++ parts have
their box stock aligned to the world X/Y/Z axes (measured on 3,000 training
graphs), and every part is a single solid.

Consequence, measured on 1,000 test parts with the shipped checkpoint:

| Condition | Face accuracy | Mean confidence |
|---|---|---|
| original | 98.58 % | 0.988 |
| rotated 90 deg (axis permutation) | 98.59 % | 0.988 |
| rotated 37 deg about X | 74.29 % | 0.827 |
| rotated 23 deg about Z | 81.50 % | 0.894 |
| rotated 61 deg about Y | 78.19 % | 0.868 |
| random 3-D orientation per part | **65.62 %** | **0.745** |

Rotations by multiples of 90 deg only permute the three direction components and
are harmless. Any other angle is out of distribution, and the model stays
confident while it is wrong - the worst possible failure mode for a system that
gates G-code on confidence.

### 2.4 A second, independent defect: area normalisation across solids

`build_graph` divided every face area by the area of the **whole** shape. When a
file holds N solids, every part's area fractions shrink by about 1/N, so each
body's face vectors leave the single-solid training distribution. Measured on
`ext_step/as1-ac-214.stp` (18 solids, 160 faces) with the shipped model:

| Area normalisation | Features found | Mean confidence | Below 0.60 (abstain) | Refused by planner |
|---|---|---|---|---|
| global (old) | 68 | 0.735 | 34 % | 50 |
| per solid (new) | **37** | **0.947** | **0 %** | **19** |

This alone produced most of the "excessive skipped features and near-zero
confidence on unfamiliar geometry" symptom on assemblies. Note that *zero* graph
edges cross solids (measured: 0 of 1,106 directed edges on that file), so the
merged graph never invented face adjacencies; the damage was purely the area
denominator.

The same shift, applied to single-solid test parts, shows why: scaling the area
fraction as if 2 / 5 / 10 bodies shared the compound drops face accuracy on the
shipped model from 98.58 % to 95.51 % / 87.55 % / 74.96 %.

### 2.5 Class coverage and dataset diversity

* MFCAD++ has 25 classes, all single-solid, all block stock, all authored
  axis-aligned; 60/60 sampled parts are one solid.
* Classes absent from ordinary real CAD: fillets/rounds as machinable features,
  non-block stock (castings, cylindrical bar), freeform surfaces, compound
  assemblies, chamfers of non-45 deg, threads.
* The in-repo CadQuery parts (480 files) use only two feature kinds (1,942
  holes, 650 pockets); they are a valid *unseen* set for position/class checking,
  but they are not new feature classes.

This is a **data limitation that no amount of re-training on MFCAD++ removes**.
Section 6 states what data would have to be acquired.

## 3. What was changed

### 3.1 Frame-invariant face encoding (`src/m2d_frame.py`)

The part's own frame is derived from the geometry already in the face vector:

    M = sum_i w_i d_i d_i^T          (w_i = face area / solid area, d_i = plane normal)
    eigenvectors of M                -> the part's three dominant directions
    x[7:10] := |cos(angle to each axis)|, axes ordered by eigenvalue

No labels, no training data, no class knowledge. Verified invariant under
rotation and reflection to 4e-6 (floating point) on 300 real graphs
(`python src/m2d_frame.py`), and exactly invariant end-to-end (agreement 1.0000).

Two frame sources are provided:

* `canonical_v1` - frame from every planar face
* `canonical_v2` - frame from the six largest planar faces (the stock faces),
  which keeps the axis meaning identical across parts

Known, measured limits: the sign of a direction is dropped (a floor and a top
facing the same axis encode alike; edge convexity is what separates them), and
when the two leading eigenvalues tie (square stock) the axis order is
unidentifiable - 3.3 % of test graphs (`frame_is_ambiguous`).

### 3.2 Per-solid area normalisation (`src/m2_graph_builder.py`)

Face area is divided by the owning solid's area when the shape has more than one
solid; a single solid is bit-identical to the previous behaviour.

### 3.3 Checkpoint now carries its own contract (`src/m3_predict.py`)

`load_model` accepts the legacy plain `state_dict` and a bundle
`{state_dict, encoding, hidden, classes, temperature}`. The encoding and
calibration temperature travel with the weights, so no caller can feed the wrong
feature vector. Legacy checkpoints behave exactly as before (`encoding="world"`,
`temperature=1.0`, covered by `webapp/tests/test_frame_encoding.py`).

### 3.4 Calibration (`src/m3_eval.py`)

Temperature scaling fitted on the **validation** split only, stored in the
checkpoint and applied in `predict_probs`. Reported on test: ECE 0.0104 -> 0.0076
(world) and 0.0080 -> 0.0054 (canonical_v1). The models were already well
calibrated in-distribution; the important defect was *out*-of-distribution
confidence, which the encoding fixes at the source.

### 3.5 Unchanged

Frontend, grouping rules, planner, G-code writer, approval gate and digital twin
are untouched by this study. The class set is unchanged: nothing was merged to
hide errors and no confidence was rescaled upward. (A later, separate change gave
the planner an interpolated-bore strategy for hole diameters no library drill
matches, covered by `webapp/tests/test_interpolated_bore.py`.)

## 4. Controlled before/after experiment

Identical budget for every arm: 18,000 training graphs, 8 epochs, batch 64, lr
1e-3, seed 0, 1,000-graph OOD subset, full 8,949-part / 268,982-face test split.
Only the encoding differs.

| Model | Encoding | Test accuracy | Test macro-F1 | ECE (calibrated) |
|---|---|---|---|---|
| Shipped (41.7k graphs, 30 epochs, GPU) | world | 98.60 % | 97.75 % | not fitted |
| Control (equal budget) | world | 95.70 % | 88.30 % | 0.0104 (0.0076) |
| Candidate v1 (equal budget) | canonical_v1 | 94.63 % | 87.08 % | 0.0080 (0.0054) |
| Candidate v2 (equal budget) | canonical_v2 | see §4.2 | | |

The equal-budget control is *not* meant to beat the shipped model - it exists so
that the encoding comparison is fair (same data, same epochs, same seed).

### 4.1 Re-orientation (1,000 test parts, same physical parts, re-authored frame)

| Condition | Control (world) accuracy | Control confidence | canonical_v1 accuracy | canonical_v1 confidence |
|---|---|---|---|---|
| original | 96.44 % | 0.968 | 95.42 % | 0.954 |
| rotated 90 deg X | 96.42 % | 0.968 | 95.42 % | 0.954 |
| rotated 37 deg X | 77.88 % | 0.840 | **95.42 %** | 0.954 |
| rotated 90 deg Z | 96.44 % | 0.967 | 95.42 % | 0.954 |
| rotated 61 deg Y | 80.84 % | 0.872 | **95.42 %** | 0.954 |
| mirrored X | 96.41 % | 0.968 | 95.42 % | 0.954 |
| random 3-D orientation | 71.02 % | 0.811 | **95.42 %** | 0.954 |

Prediction agreement with the clean run is 1.0000 for every canonical row, i.e.
the model's answer no longer depends on how the part was authored. The
in-distribution cost of that guarantee is 1.02 pp accuracy (96.44 -> 95.42).

### 4.2 Compound area shift (simulating the old global normalisation)

| Condition | Control accuracy | canonical_v1 accuracy |
|---|---|---|
| 2 bodies | 95.51 % | 94.55 % |
| 5 bodies | 87.55 % | 92.78 % |
| 10 bodies | 74.96 % | 91.71 % |

The canonical encoding is far less sensitive, and the source of the shift is now
removed by per-solid normalisation (§3.2), so real assemblies no longer see it
(§2.4).

## 5. End-to-end recognition on genuinely unseen CAD

80 CadQuery parts from `data/raw/heldout` and `data/raw/fresh3` (517 ground-truth
features; never used in training; separate generator and stock sizes from
MFCAD++). Each part is analysed twice: as authored, and after a rigid
re-orientation of the B-Rep (37 deg about X composed with 23 deg about Z), with
detected centres mapped back through the inverse transform before matching
(3 mm, kind + class).

| Model | Orientation | Truth | Detected | P | R | F1 | Class-exact recall | Mean confidence | Below 0.60 | Planner refusals |
|---|---|---|---|---|---|---|---|---|---|---|
| shipped | as authored | 517 | 517 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 % | 0 |
| shipped | re-oriented | 517 | **997** | **0.519** | 1.000 | 0.683 | 1.000 | **0.645** | **62 %** | 997 (`no_approach`) |
| canonical_v1 | as authored | 517 | 517 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 0 % | 0 |
| canonical_v1 | re-oriented | 517 | **517** | **1.000** | 1.000 | **1.000** | 1.000 | **0.999** | **0 %** | 517 (`no_approach`) |

Per class (as authored, both models): blind hole 253/253, through hole 145/145,
rectangular pocket 119/119, class-exact.

The 480 extra features the shipped model invents on a re-oriented part are
"passage" faces produced by its tilted stock faces; they disappear with the
invariant encoding. This is the "excessive skipped features" symptom reproduced
and fixed on a held-out set.

### 5.1 What the refusals mean

On a re-oriented part **every** feature is still refused by the planner with
`no_approach`, because the process planner only models a single +Z setup with
axis-aligned faces. Recognition is now frame-independent; **machining setup is
not**. That is a planner limitation, reported rather than hidden, and it is the
main piece of remaining work for arbitrary-orientation parts.

## 6. Missing coverage and how to acquire it legitimately

The model has never seen, and therefore cannot recognise:

1. multi-solid assemblies as *sets of independent bodies* (the graph is still one
   merged compound; only area normalisation was fixed);
2. parts authored with a non-block stock (castings, bar stock, welded frames);
3. fillets/rounds, real chamfers, draft angles, threads, undercuts;
4. features on non-planar or non-orthogonal faces (curved walls, 5-axis);
5. tolerance/PMI intent and near-duplicate manufacturing features.

A defensible acquisition plan, in order of cost:

1. **Re-author existing data** (free): rotate/mirror/unit-scale the 42 k MFCAD++
   parts with OpenCASCADE and keep the face labels. This is exact, cheap, and
   would let a *world-frame* model learn the invariance. It is now unnecessary
   for orientation (the encoding handles it) but useful for testing.
2. **Label from construction history** (cheap, exact): generate parts with
   CadQuery/FreeCAD/pythonOCC scripts and diff the face sets before and after
   each boolean; the new faces are exactly the feature's faces. This is how
   MFCAD++ was made, and it can cover fillets, non-block stock and multi-solid
   assemblies. `src/make_*_parts.py` already builds the geometry; the missing
   piece is face-level labels, which the face-diff gives for free.
3. **Public corpora**: MFCAD, MFInstSeg, Fusion 360 Gallery segmentation, ABC
   (unlabelled; needs 2 above or manual annotation).
4. **Human-in-the-loop from the app itself**: every approval/rejection in the
   review gate is a labelled example for the feature that was reviewed. Storing
   `(face group, accepted class, geometry signature)` turns normal use into
   training data; this is the only path that captures this shop's real parts.

None of these is implemented here. Until they are, the honest statement is: the
25 MFCAD++ classes are learned; nothing outside them is.

## 7. Files changed

| File | Change |
|---|---|
| `src/m2d_frame.py` | **new** - canonical frame, invariant encoding, exact rigid transforms, Jacobi 3x3 eigen-solver |
| `src/m3_eval.py` | **new** - held-out metrics, per-class P/R/F1, ECE, temperature fitting, OOD/compound reports |
| `src/m3_dataset_audit.py` | **new** - dataset/model audit with measured numbers |
| `src/m3_generalisation_study.py` | **new** - end-to-end feature-level study on unseen parts, incl. re-oriented B-Rep |
| `src/m3_train.py` | encoding flag, checkpoint bundle, calibration, OOD report, per-class metrics |
| `src/m3_predict.py` | encoding-aware `load_model` / `predict_probs`, temperature applied |
| `src/m4_feature_grouper.py` | `predict_probs` delegates to the encoding-aware implementation |
| `src/m2_graph_builder.py` | per-solid area normalisation; reports `solid_of_face` and `area_normalisation` |
| `webapp/tests/test_frame_encoding.py` | **new** - invariance, eigen-solver, legacy-checkpoint compatibility |
| `results/gen_study/*` | metrics JSON, logs, audit, feature-level results |

## 8. Reproduce

```bash
PY="C:/Users/sanja/anaconda3/envs/cnc_web/python.exe"

# dataset + model audit (overfit gap, class support, authoring frame)
PYTHONPATH=src "$PY" src/m3_dataset_audit.py --out results/gen_study

# controlled comparison, same budget, one variable
cd src
"$PY" m3_train.py --data C:/cnc-data/processed_v2 --encoding world        --tag _world --epochs 8 --limit 18000 --out ../results/gen_study
"$PY" m3_train.py --data C:/cnc-data/processed_v2 --encoding canonical_v1 --tag _canon --epochs 8 --limit 18000 --out ../results/gen_study
"$PY" m3_train.py --data C:/cnc-data/processed_v2 --encoding canonical_v2 --tag _stock --epochs 8 --limit 18000 --out ../results/gen_study

# end-to-end on unseen CadQuery parts, in both orientations
cd ..
PYTHONPATH=src "$PY" src/m3_generalisation_study.py --limit 40 \
    --model production=results/best_gnn.pt \
    --model canonical=results/gen_study/best_gnn_stock.pt

# encoding unit tests
"$PY" webapp/tests/test_frame_encoding.py
```

## 9. Limitations of this study

* CPU budget: 18,000 of 41,766 training graphs and 8 epochs per arm. The
  shipped checkpoint (full data, 30 epochs, GPU) remains the accuracy reference.
* The unseen CadQuery parts are block stock with holes and pockets; they test
  orientation, dimensions and combinations, not new feature classes.
* No ground truth exists for the real assembly (`as1-ac-214.stp`); the
  assembly numbers are feature counts, confidence and refusal categories, not
  precision/recall.
* Frame ambiguity (square stock) is measured (3.3 %) but not eliminated.
* Machining a re-oriented part is still impossible: the planner is +Z only.
