# Phase 1 — Architecture audit and implementation plan

Date: 2026-11-29. Branch `arena/78c1fd70-cnc-ai` @ `3c3a292`.
Every number here was measured in this workspace during this audit; the command
that produces it is named. Nothing is estimated. Claims I could not verify are
marked **UNVERIFIED**.

---

## 1. What the system actually is

| Layer | Implementation | Fact |
|---|---|---|
| STEP import | `src/m1_cad_reader.py` | OCCT `STEPControl_Reader`; units measured, not trusted; re-orientation added |
| Orientation | `src/m0a_orient.py` | recovers the stock frame, rotates into it, reports the angle |
| Face measurement | `m1.face_info` | **6 numbers per face**: surface type (6-way), area, direction (3), radius |
| Graph | `src/m2_graph_builder.py` | 11-D node vector, 5-D edge vector, one directed edge per face pair sharing a non-degenerate edge |
| Classifier | `src/m3_gnn_model.py` | `FaceGNN`, 4× GATv2, hidden 128, 4 heads, 157,977 params |
| Grouping | `src/m4_feature_grouper.py` | same-class faces joined across concave/smooth edges, then hand-written repair rules |
| Uncertainty | `webapp/backend/uncertainty.py` | top-1 / margin / entropy + a mined signature table |
| Planning | `src/m5_process_planner.py` | 100% hand-written; GNN contributes only the class label |

**The GNN is a per-face classifier, not a feature detector.** A "feature" is
manufactured downstream by `group_faces()` + `apply_geometry()`. Every
generalisation failure therefore has one of three origins: the face vector, the
model, or the grouping/planner stage. This audit separates them.

### 1.1 The face vector can express almost nothing

`m1.face_info` returns `{type, area, dir, radius}`. Consequences:

* `type` is a 6-way one-hot, but only planes (0) and cylinders (1) occur in the
  corpus (§3.4) — indices 2–5 (cone, sphere, torus, other) are **always zero**.
* **No axis location.** A cylinder contributes only a direction and a radius.
  Two parallel holes on different axis lines are indistinguishable to the model.
  This is exactly the intersecting-hole failure in §3.3.
* **No positional information at all** — no centroid, no depth, no extent.
* No curvature, no boundary loop, no edge count, no adjacency degree.

### 1.2 The model's output is not a machining feature

`group_faces(pred, g)` unions neighbouring faces of the same predicted class
across non-convex edges. There is no notion of a cavity, a boundary loop, or an
opening. Two concentric faces can be a counterbore, a boss, or unrelated; the
grouper cannot tell, and does not try.

---

## 2. The 25-class ontology, and what is actually supported

`tables/classes.txt`, `src/m3_predict.NAMES` and `webapp/frontend/src/classes.ts`
agree position-for-position, and match the published MFCAD++ order (verified
earlier against an independent reimplementation).

Classes are **MFCAD++ synthetic-machining labels**. They are not a general
ontology: there is no counterbore, countersink, chamfer-with-angle, boss, rib,
groove, thread, fillet-blend-as-feature, or tapered cavity class.

### 2.1 Classes the model ever emits on real geometry — measured

Command: inference over all 480 annotated fixtures, counting predicted labels at
face level and feature level.

```
files=480  faces=9329  features=3355

cls name                            faces  features  emitted?
  0 Chamfer                            0         0  NEVER
  1 Through hole                    1742      1655  YES
  2 Triangular passage                 0         0  NEVER
  3 Rectangular passage                0         0  NEVER
  4 6-sided passage                    0         0  NEVER
  5 Triangular through slot            0         0  NEVER
  6 Rectangular through slot           0         0  NEVER
  7 Circular through slot              0         0  NEVER
  8 Rectangular through step           0         0  NEVER
  9 2-sided through step               0         0  NEVER
 10 Slanted through step               0         0  NEVER
 11 O-ring                           198        28  YES
 12 Blind hole                       1227      1022  YES
 13 Triangular pocket                  0         0  NEVER
 14 Rectangular pocket               3282       650  YES
 15 6-sided pocket                     0         0  NEVER
 16 Circular end pocket                0         0  NEVER
 17 Rectangular blind slot             0         0  NEVER
 18 Vertical circular end blind slot   0         0  NEVER
 19 Horizontal circular end blind slot 0         0  NEVER
 20 Triangular blind step              0         0  NEVER
 21 Circular blind step                0         0  NEVER
 22 Rectangular blind step              0         0  NEVER
 23 Round                              0         0  NEVER
 24 Stock                            2880         0  faces only
```

**5 of 25 classes are ever emitted** (1, 11, 12, 14 + stock). The other 20 are
never produced on this corpus. That is a property of these parts, not proof the
model cannot emit them — MFCAD++ contains those classes and the recorded test
set scored 98.63 % on all 25. But on real geometry this workspace can test,
**the effective output alphabet is 4 feature classes plus stock.**

This is the single most important number in the audit: the application advertises
25 classes and, on every real part available, exercises 4.

### 2.2 Planner coverage of the emitted alphabet

| Class | Planner state |
|---|---|
| 1 Through hole, 12 Blind hole | machinable (drill / bore) |
| 14 Rectangular pocket | machinable (end mill) |
| 11 O-ring | `unsupported_feature_type` |
| 24 Stock | not a feature |

So of 4 emittable feature classes, **3 are machinable**. The other 21 classes
all map to `UNSUPPORTED_CLASS_REASONS` in `m5_process_planner.py` — reported, never
machined.

---

## 3. The prediction path, stage by stage, with measured losses

### 3.1 Path

```
STEP → load_step (units) → orient_shape (frame) → get_faces → face_info
     → build_graph (11-D / 5-D) → FaceGNN → softmax (n_faces × 25)
     → group_faces (union-find on same class, non-convex edges)
     → hole_evidence / merge_cylinder_fragments / complete_bare_floors
     → split_shared_floor / split_multi_radius_group → apply_geometry
     → plan_operations_detailed → approval gate → write_gcode
```

Both entry points share this exactly: `src/run_pipeline.py` and
`webapp/backend/pipeline_service.py` call the same functions
(`load_and_measure`, `build_model_graph`, `predict_probs`, `extract_features`,
`plan_operations_detailed`). Verified head-to-head on two files in the handover;
still true after this audit because nothing was changed.

### 3.2 Measured loss on the 480-file corpus

| Stage | Count | Note |
|---|---|---|
| B-Rep faces | 9,329 | |
| faces predicted stock (24) | 2,880 | 30.9 % of faces |
| faces inside a feature group | 6,449 | |
| feature groups | 3,355 | |
| planned operations | 4,401 | over 489 files in the wider sweep |
| exclusions | 862 | 834 `unmeasurable` + 28 `unsupported_feature_type` |

*Command: `devtools/trace_pipeline.py`, `/tmp/sweep.py` equivalent.*

### 3.3 The dominant failure mode: intersecting features merge

`src/eval_overlap.py` on the 160-part `heldout` split, real ground truth:

```
==== WITH the axis fix ====
  clean parts (n=40):       features 249, found 249, class right 249, extra 0
                            recall 1.000  precision 1.000  F1 1.000
  overlapping parts (n=120): features 554, found 522, class right 522, extra 15
                            recall 0.942  precision 0.972  F1 0.957
  14 of 160 parts fail; the review flag is silent on 7 of them
```

Every one of the 14 failures is the same mechanism, e.g.:

```
threeholes001  missed hole@(130,64), hole@(127,69), hole@(124,72)
               extra O-ring@(128,67)            <<SILENT: nothing flagged>>
```

Three intersecting holes on different axis lines are predicted as **one O-ring**
group. `hole_evidence()` correctly rejects it — three axis lines, not one bore —
so it is not drilled. But the three real holes are then lost, because the grouper
cannot split one connected component into per-axis-line sub-features.

**Root cause, traced:** `group_faces` unions any same-class neighbours joined by a
non-convex edge. Three holes drilling into each other produce exactly that: the
cylindrical walls touch across concave intersection curves, so union-find merges
them. `hole_evidence` detects "multiple axis lines" *after* the merge and refuses,
but nothing re-segments. **The merge is not wrong; the failure to un-merge is.**

### 3.4 What the geometry pipeline never sees — measured

Surface types across all 9,329 faces in the corpus:

```
plane     7320  (78.5%)
cylinder  2009  (21.5%)
cone         0
sphere       0
torus        0
```

`_TYPE_MAP` does handle cone/sphere/torus and `face_info` reads a cone's axis
direction. But with zero occurrences in the corpus, **no countersink, chamfer
blend, fillet, spherical pocket or toroidal groove has ever been through this
pipeline.** A probe on a synthetic cone produced low-confidence noise
(0.443–0.613) and no coherent chamfer, which is consistent with it being out of
distribution — but with no labelled cone data that is **UNVERIFIED** as a general
statement.

### 3.5 The 834 planar-face misclassifications — characterised

Measured over the 480 files, exactly:

| Property | Value |
|---|---|
| count | 834 |
| faces per group | **834 / 834 are exactly one face** |
| surface types in those groups | **all planar** (zero cylindrical faces) |
| model's class | **"Through hole" in 834 / 834** |
| confidence | 0.31 – 0.79 |
| outcome | `unmeasurable`, with an explicit sentence |

The current `apply_geometry()` already refuses to give these a diameter, because
`hole_evidence` requires a closed cylindrical wall. So the *repo* already
implements "do not classify a single planar face as a hole without geometric
evidence" — but only in the machinability path. They still appear in the feature
list as "Through hole" with `machining_family: None`. The honest label is *not a
hole*, and that is the gap Phase 2 must close.

### 3.6 Uncertainty is uncalibrated and mis-specified

`webapp/backend/uncertainty.py` composes top-1, margin, entropy and a mined
signature table. Two problems measured:

1. `PROBABILITY_KIND = "uncalibrated softmax probability"` — no calibration split.
2. It is an **in-distribution** signal. The `threeholes001` O-ring scored high
   confidence and was **not flagged**, while being wrong. High softmax on a
   wrong answer is exactly what an OOD situation looks like, and softmax cannot
   detect it.

---

## 4. Honest assessment of scope

You have asked for phases 1–7 covering counterbores, bosses, ribs, grooves,
fillets, tapered features, intersection handling and a blind evaluation with
independent ground truth.

| Phase | Feasible in this workspace now? | Why |
|---|---|---|
| 1 Audit | **Done** (this document) | measured |
| 2 Hybrid recognition | **Partly** | the analytical layer can be built and tested; calibration needs a held-out split the model was not trained on — absent |
| 3 Broader coverage | **No, not honestly** | counterbore/boss/groove/fillet support requires labelled examples. The corpus has **zero** cones, spheres, tori and no ground truth for any of them. Adding detectors without test data would be untested code presented as coverage |
| 4 Feature relationships | **Yes, the highest-value item** | §3.3 gives real labelled failures to fix: splitting merged components by axis line |
| 5 Blind evaluation | **Partly** | 480 fixtures are *not* independent of the model's weaknesses; genuine unseen files from an independent source are not in this workspace and I will not fabricate labels |
| 6 Pipeline integration | **Yes** | one code path already; must stay that way |
| 7 Deliverables | **Yes** | docs + tests + honest report |

I am not going to claim Phase 3 coverage I cannot test, and I will not generate
synthetic cone/boss parts and present recognition on them as generalisation.

---

## 5. Implementation plan

### Phase 2 — Analytical verification layer (`src/m4e_evidence.py`, new)

A single module that produces, per feature group, a machine-readable evidence
record, and which the grouper and the uncertainty layer both consume. It adds
*no* model changes and does not touch the checkpoint.

| Check | Measured from | Purpose |
|---|---|---|
| `surface_composition` | `face_info` | exact plane/cylinder/cone/… mix per group |
| `bore_axis` | existing `arc_properties` | axis line, radius, coverage, axial span |
| `bounded_void` | new: boundary-loop traversal on the group's faces | does the group enclose a void, or is it an open surface? |
| `opening_faces` | adjacency to stock-classified faces | is there a way in for the tool? |
| `perpendicular_floor` | plane normals vs axis | floor / through / blind |
| `depth_measurable` | floor-to-opening distance | replaces the current "diameter present" proxy |

**Rule to enforce:** a feature may carry a hole/pocket class only if the
evidence record satisfies that class's geometry. Otherwise it is relabelled
`unknown_geometry` and stays visible for review. This is what finally removes
"single planar face = Through hole" rather than merely refusing to machine it.

### Phase 4 — Interaction handling (the real fix)

Order of work, each step independently verified:

1. **Split by axis line.** If a component holds cylinders on >1 axis line, split
   it into per-axis-line sub-groups and re-run `hole_evidence` on each. Directly
   addresses the 14 failing parts / 522-found-vs-554 case.
2. **Split by connectivity through the void**, not through the stock surfaces.
3. **Record relationships** — `interacts_with`, `nested_in`, `intersects` — on the
   feature dict, so merged/occluded geometry is described rather than lost.
4. **Preserve** every sub-feature in the output with its own evidence.

### Phase 2/5 — Uncertainty

1. Replace the ad-hoc composite with an explicit state machine whose inputs are
   *measured* (evidence satisfied? signature seen? in-distribution?) rather than
   softmax alone.
2. Add **evidence-based abstention**: a feature that fails its class's geometry is
   `unrecognised_geometry` regardless of softmax.
3. **Calibration needs a split I do not have.** The checkpoint was trained on
   MFCAD++; the 480 fixtures are our own. I can measure calibration on the 480
   but that is *not* a clean calibration set. I will report it as indicative and
   say so.

### Phase 5 — Evaluation

* Use the 480 annotated fixtures with their **existing** Ground truth
  (`kind: hole|pocket`, x/y, diameter/depth). Per-class precision/recall/F1 vs the
  current pipeline, before/after.
* Report the 20 never-emitted classes explicitly as **not evaluable here** rather
  than scoring them 0 or 1.
* **The 480 fixtures are not the model's training set** but they are also not an
  independent external benchmark. I will label the report accordingly.
* Ask you for genuinely external STEP+label files before making any
  generalisation claim. Until then the report says "measured on 480 curated
  fixtures".

### Phase 6 — Integration

Keep the single path. All new code sits inside `load_and_measure` /
`extract_features`, which both entry points already call. No new call site.

### Phase 7 — Deliverables

`docs/HYBRID_RECOGNITION.md` (architecture + ontology + limitations),
`docs/EVALUATION_PHASE5.md` (per-class tables, before/after),
`devtools/verify_hybrid.py` (regression), updated audit.

---

## 6. Safeguards I will observe

* **Checkpoint never modified.** Before each significant change:
  `sha256sum results/best_gnn.pt` must equal `ad091441…`. I will record it before
  and after every phase.
* **No retraining.** No `m3_train.py` invocation at all.
* **No fixture-specific rules.** Every rule is expressed in measurable geometry
  (coverage, axis lines, normals) and is tested on parts it was not written
  against.
* **No threshold lowering** to inflate feature counts. If a change reduces
  counts, that is a finding to report, not to tune away.
* **No fabricated labels or metrics.** Every number quoted with the command that
  reproduces it.
* **Nothing silently dropped.** Unchanged invariant: planned + excluded +
  review partitions the feature list.

---

## 7. What I need from you before Phase 5 can be honest

1. **Genuinely external STEP files with independent labels** — the only thing
   that can support a generalisation claim.
2. **Decision on the effective alphabet.** Do you want the product to keep
   presenting 25 classes, or to state that 4 are exercised on your geometry?
   Affects UI copy and the audit, not the model.
3. **Confirmation that a small drop in `unmeasurable`-excluded count is
   acceptable** if it comes from correct behaviour change (a planar face is
   relabelled *not a hole* instead of *Through hole, unmeasurable*). The feature
   count may go **down**, and that is the honest direction.

Unless you say otherwise I will proceed with Phase 2 + Phase 4 + the honest parts
of Phase 5 first, since those are the only ones with real labelled evidence
behind them, and leave Phase 3 as documented-and-refused rather than
silently-claimed.
