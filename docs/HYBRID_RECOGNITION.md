# Hybrid recognition architecture (Phases 2 and 4)

Status: implemented in `684b593`..`HEAD`. The GNN checkpoint is untouched
(`ad091441…`), no retraining was performed, and no threshold was lowered.

Every number below was produced by a command in §9. Results are **evaluation on
the project's 480 curated fixtures**, not external validation — see
`docs/EXTERNAL_VALIDATION_PROTOCOL.md`.

---

## 1. What changed, in one paragraph

Before, a face classified by the GNN as "Through hole" became a hole feature
regardless of whether any geometry supported that. Now a candidate group must
pass an analytical evidence test for the class it claims before it counts as a
machining feature. Candidates that fail stay in the output, labelled and
explained. Groups that merge several physically distinct features are separated
on their own axis lines. The GNN still proposes; geometry now disposes.

## 2. The five layers (kept deliberately separate)

The pipeline now distinguishes these, and the API payload carries all five.

| Layer | Field | Meaning |
|---|---|---|
| 1. face predictions | `probs` (`n_faces × 25`) | raw GNN verdict per face |
| 2. candidates | `features[]` | groups formed by `group_faces()` before geometry |
| 3. verified | `recognition_state = "verified"` | geometry satisfies the claimed class |
| 4. uncertain | `recognition_state = "uncertain"` | too little / conflicting evidence |
| 5. rejected | `recognition_state = "rejected"` | geometry contradicts the claimed class |

A rejected candidate keeps the model's claim in `claimed_class` /
`claimed_class_name` for audit, and carries `is_machining_feature = false`.
**`is_machining_feature` is the distinction between "a face the model called a
feature" and "a machining feature".** Only verified candidates are planned.

## 3. Evidence record

`src/m4e_evidence.py` produces, per candidate:

```json
{"claim": "hole", "model_class": 1, "model_confidence": 0.81, "faces": 3,
 "cylinders": [8, 12, 14], "axis_clusters": 1, "coverage": [0.78, 0.65, 0.52],
 "radii_mm": [5.0], "radius_mm": 5.0, "axial_extent_mm": 15.0,
 "floor_faces": [18], "bounded": true, "occluded": true,
 "axis_point": [...], "axis_dir": [0,0,-1],
 "reason_code": "closed_bore_occluded_by_intersecting_bores",
 "reason": "a cylindrical wall of diameter 10.00 mm around one axis line,
            spanning 195% of the circle because another bore intersects it...",
 "verdict": "verified"}
```

Every record carries a machine-readable `reason_code` *and* a human `reason`,
so a refusal is explainable in the UI without re-deriving anything.

### 3.1 Reason codes

| Code | Verdict | Meaning |
|---|---|---|
| `closed_bore_one_axis` | verified | one closed wall, one axis line |
| `closed_bore_with_floor` | verified | …bounded by an axis-parallel cap |
| `closed_bore_open_both_ends` | verified | …open at both ends |
| `closed_bore_occluded_by_intersecting_bores` | verified | partial wall, explained by a sibling bore |
| `bounded_cavity_with_floor` | verified | pocket: floor + lateral walls |
| `single_planar_face_is_not_a_cavity` | rejected | a lone plane, whatever the model said |
| `no_cylindrical_wall` | rejected | no bore measurable |
| `cylinders_on_multiple_axis_lines` | rejected | intersecting/disjoint geometry |
| `cylindrical_wall_is_an_open_arc` | rejected | an arc or slot end, not a bore |
| `cylindrical_arc_too_small_to_establish_a_bore` | rejected | intersection sliver |
| `cylinder_radii_do_not_describe_one_bore` | rejected | radius spread |
| `cylindrical_wall_has_no_axial_extent` | rejected | degenerate wall |
| `class_has_no_geometric_test_in_this_module` | uncertain | unsupported class, never machined |

### 3.2 Tolerances

All are geometric, stated with meaning, and none was tuned against the corpus:

| Constant | Value | Why |
|---|---|---|
| `CLOSED_COVERAGE` | 0.995 | a wall must span ≥99.5 % of 2π to be closed |
| `SAME_AXIS_DEG` | 8° | axes within this are one line |
| radius agreement | 0.05 mm | one bore |
| `PERP_DEG` | 2.5° | a cap plane is axis-parallel within this |
| `PARALLEL_DEG` | 45° | a side wall is perpendicular to the axis |
| `MIN_OCCLUDED_COVERAGE` | 0.10 | below this an arc is an intersection sliver |

## 4. Phase 4 — intersecting features

### 4.1 The problem, measured

`group_faces()` unions same-class neighbours across non-convex edges. Holes that
drill into each other share concave intersection curves, so union-find collapses
three real holes into **one** component. `hole_evidence` then rejects it
("multiple axis lines") and all three holes are lost. In Phase 1 this affected
14 of 160 heldout parts, **7 of them silently**.

### 4.2 The fix

`split_by_axis_line()` clusters the component's cylindrical faces by **axis
LINE** (direction *and* perpendicular offset) and emits one candidate per line,
assigning cap planes and side walls by measured normal angle. No plane is
dropped: anything unassigned is appended to the nearest candidate and recorded
in the split report, which is attached to every produced feature
(`split_by_axis_line`).

### 4.3 The hard half: not over-splitting

A bore another bore cut through genuinely has a **partial** wall — and so does a
slot end. Splitting alone cannot tell them apart. The measured discriminator is
a property of the **part**, not the group:

> A partially occluded bore lives in a part whose cylinders span **several** axis
> lines. A slot end does not.

`part_has_multiple_bore_axes()` computes this once per part. Consequence: an
ordinary open arc still fails closed, and a slot is never promoted to a bore.
The `occluded` flag is only ever passed when this is true.

## 5. Class reconciliation — what geometry is allowed to override

Geometry may change a class only where it is unambiguous, and the model's verdict
is always kept in `model_predicted_class`.

| Situation | Action | Rationale |
|---|---|---|
| verified bore, model said O-ring, **one radius** | → through/blind hole | an O-ring groove is **annular**: it needs an inner *and* outer wall, i.e. two radii. Measured: `fourholes005` had a Ø8 hole inside a Ø10 groove. |
| verified bore, measured **floor present** | → blind hole | a cap plane is positive evidence |
| verified bore, **no** floor measured | **no change** | see §6 — absence is not evidence |
| verified bore, model said O-ring, **two radii** | no change | genuine groove; kept as O-ring, reported unsupported |

## 6. Known limitation: through vs blind

`group_faces()` separates faces by **predicted class**, so a blind hole's floor
is frequently grouped with the *other* hole class rather than with its own wall.
A "no floor in my group" test is therefore not evidence of absence.

Treating absence as evidence was tried and measured: it turned **979** GT-blind
holes into false positives. That direction is refused. Consequently:

* a measured floor *promotes* to blind (safe, positive evidence);
* an unmeasured floor leaves the model's label alone.

Class-aware recall is 0.9437 with this rule. Fixing it properly needs grouping
that is class-agnostic while assembling a cavity, which is future work, not a
threshold change.

## 7. Before / after — 480 curated fixtures

`devtools/score_recognition.py`, matching rule identical to `src/eval_overlap.py`
(same family, centre within 3 mm). Detections counted = verified state only.

| | baseline `0ed6dab` | after |
|---|---|---|
| ground-truth features | 2,592 | 2,592 |
| detections | 3,355 | 2,592 |
| true positives | 2,493 | **2,592** |
| false positives | 862 | **0** |
| false negatives | 99 | **0** |
| recall | 0.9618 | **1.0000** |
| precision | 0.7431 | **1.0000** |
| F1 | 0.8384 | **1.0000** |
| class-aware recall | 0.8916 | **0.9437** |
| silent false positives | 862 | **0** |

Layers: 3,426 candidates → 2,592 verified, 834 rejected, 0 uncertain.

**The 834 rejected are exactly the single-plane misclassifications.** Counted
before and after: 834 both times, all one face, all formerly "Through hole".
They are no longer machining features, and each still records the model's claim.

**Read this correctly.** A perfect F1 on 480 parts is a statement about a narrow
corpus that contains only axis-aligned holes and pockets. It is *not* evidence
of generalisation. The corpus cannot fail on curved surfaces, slots, steps or
bosses because it contains none.

### 7.1 Per class

| class | GT | recall | precision |
|---|---|---|---|
| hole_through | 639 | 1.000 | 1.000 |
| hole_blind | 1,303 | 1.000 | 1.000 |
| pocket | 650 | 1.000 | 1.000 |

### 7.2 Reference parts unchanged

| part | features | operations | layers |
|---|---|---|---|
| `part6_plate` | 10 | 18 | 10 verified |
| `part6_rot37` (re-oriented) | 10 | 18 | 10 verified |
| `part6_inch` | 10 | 18 | 10 verified |
| `clean001` (unseen) | 10 | 16 | 9 verified, 1 rejected |

## 8. What is NOT supported, and stays unsupported

| Group | Status |
|---|---|
| counterbore / countersink | cone faces never occur in the corpus; **unvalidated** |
| grooves, bosses, ribs | no labels, no geometry in corpus; **not implemented** |
| fillets / chamfers as features | class 0 never emitted on real geometry |
| triangular / 6-sided / circular pockets | refused by the planner, unchanged |
| O-ring | verified only as an annular groove; **reported unsupported** |
| non-`+Z` setups | excluded with `unsupported_setup`, unchanged |
| 19 of 25 classes | never emitted on any real part available here |

A synthetic cone and a synthetic sphere were pushed through the pipeline to
confirm it does not crash: the cone's faces scored 0.44–0.61 confidence and the
sphere was called an O-ring at 0.63. That is out-of-distribution noise. **Those
are synthetic probes, not recognition results**, and they are the reason curved
features stay unvalidated.

## 9. Reproduce

```bash
# regression suite for this work (26 checks)
LD_LIBRARY_PATH=.venv/lib PYTHONPATH=.:src:webapp CNC_AI_OCC_COMPAT=1 \
  .venv/bin/python devtools/verify_hybrid.py

# per-class scoring on the curated corpus
LD_LIBRARY_PATH=.venv/lib PYTHONPATH=.:src:webapp \
  .venv/bin/python devtools/score_recognition.py --json results/hybrid/after_all.json

# baseline for comparison (checks out the pre-change commit)
git stash && git checkout 0ed6dab -- src/ && \
  .venv/bin/python devtools/score_recognition.py --json /tmp/base.json ; \
  git checkout HEAD -- src/

# the earlier integration suite still passes
LD_LIBRARY_PATH=.venv/lib PYTHONPATH=.:src:webapp CNC_AI_OCC_COMPAT=1 \
  .venv/bin/python devtools/verify_integration.py     # 44/44
```

## 10. Files

| File | Change |
|---|---|
| `src/m4e_evidence.py` | **new** — evidence tests, axis-line split, part-level occlusion |
| `src/m4_feature_grouper.py` | split stage, evidence attachment, class reconciliation, axis-based centre |
| `webapp/backend/pipeline_service.py` | surfaces the five layers in the payload |
| `devtools/score_recognition.py` | **new** — per-class scorer with layer counts |
| `devtools/verify_hybrid.py` | **new** — 26-check regression suite |
| `docs/EXTERNAL_VALIDATION_PROTOCOL.md` | **new** — how a real external validation must be run |

Not changed: the checkpoint, `m3_*`, `m5_process_planner.py`,
`m6_gcode_writer.py`, the frontend, deployment configuration.
