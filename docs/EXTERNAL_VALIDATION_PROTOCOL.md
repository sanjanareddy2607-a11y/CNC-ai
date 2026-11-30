# External validation protocol (Phase 5 preparation)

Status: **protocol only — no external validation has been performed.**
Every number quoted elsewhere in this work is evaluation on the project's own
curated corpus. Nothing here is evidence of generalisation to arbitrary STEP
files, and no such claim is made anywhere.

---

## 1. Why the current corpus is not external validation

| Source | Location | Rows | Status |
|---|---|---|---|
| MFCAD++ (model's training data) | `C:\cnc-data\MFCAD_dataset\MFCAD++_dataset`, cache `C:\cnc-data\processed_v2` | 41,766 / 8,950 / 8,949 | **absent from this workspace** |
| `datasets/MFCADPP_RAW/` | project root | — | **absent** (gitignored, not present here) |
| Curated fixtures | `data/raw/{bench,fresh3,heldout,overlap}` | 480 parts, 2,592 features | present |

So: **no MFCAD++ file exists in this workspace**, and none of the 480 fixtures
is a MFCAD++ derivative. There is therefore no overlap between the evaluation
corpus and the model's training data *in this repository*.

That is not the same as being independent. The fixtures were authored for this
project, by the same people who know the pipeline, and they cover only holes and
pockets on axis-aligned stock. They are a **regression corpus**, and must be
described as one.

**Action required on a machine that has MFCAD++:** run

```bash
python - <<'EOF'
import hashlib, glob, os
def h(p):
    return hashlib.sha256(open(p,'rb').read()).hexdigest()
train = set()
for split in ("train", "val", "test"):
    for p in glob.glob(rf"C:\cnc-data\MFCAD_dataset\MFCAD++_dataset\step\{split}\*.step"):
        train.add(h(p))
ours = {h(p) for p in glob.glob("data/raw/*/*.step")}
print("MFCAD++ files hashed:", len(train))
print("our fixtures:", len(ours))
print("overlap:", len(train & ours))
EOF
```

Expected `overlap: 0`. Record the output in this file. Until that runs, the
overlap claim is **UNVERIFIED**.

---

## 2. How to source genuinely external STEP files

Ranked by how much independence they actually buy.

### 2.1 Public part libraries (best available without a licence)

| Source | What it gives | Label availability | Licence caveat |
|---|---|---|---|
| GrabCAD / TraceParts / 3D ContentCentral | real production-ish parts as STEP | **none** — you must label | per-model terms; check before redistribution |
| ABC dataset (CAD models) | 1M+ real CAD models, **with STEP** | none | research licence |
| Fusion 360 Gallery | ~8,600 human-designed parts | segmentation subsets only | research licence |
| Thingiverse / Printables (STEP exports) | hobbyist parts | none | per-model CC |
| Onshape public documents | real parametric parts | none | per-document |

**Realistic plan:** download ~120–200 parts, prefer varied provenance and
authoring tool (SolidWorks, Fusion, FreeCAD, CATIA), and label by hand.

### 2.2 What to do about labels

Automatic labelling is not available for external parts: there is no oracle.
Hand annotation is the only honest route. Budget ~5–10 min per part for the
restricted label set below.

---

## 3. Annotation protocol

### 3.1 Label set (deliberately restricted)

Annotate only what the pipeline claims to support, plus an explicit *unknown*
bucket. Do **not** force a label.

| Label | Definition | Measured by |
|---|---|---|
| `hole_through` | closed cylindrical wall, open at both ends | diameter, axis, depth |
| `hole_blind` | closed cylindrical wall with a floor | diameter, depth |
| `pocket_rect` | floor + 4 lateral walls, axis-aligned | sx, sy, depth |
| `other_supported` | a class the planner can machine but we cannot yet verify | class name from `tables/classes.txt` |
| `unknown_feature` | clearly a machining feature, no matching class | free text |
| `not_a_feature` | fillets, chamfers, cosmetic geometry, datum faces | free text |

Only `hole_through`, `hole_blind` and `pocket_rect` are scored per class. The
rest are counted and reported, never scored as correct or incorrect — scoring a
class the model was never trained to emit would be meaningless.

### 3.2 Record format (one JSON beside each STEP, same shape as the corpus)

```json
{"source": "grabcad", "url": "...", "annotator": "initials", "date": "YYYY-MM-DD",
 "stock": [x, y, z],
 "features": [{"kind": "hole", "through": true,  "x": 12.5, "y": 30.0, "d": 6.0, "depth": 20.0},
              {"kind": "pocket", "x": 40.0, "y": 25.0, "sx": 20.0, "sy": 12.0, "depth": 5.0}]}
```

`x`,`y` are the feature centre in the stock frame, `d`/`sx`,`sy`/`depth` in mm —
the same fields `devtools/score_recognition.py` already consumes, so the
external set can be scored with no code change:

```bash
python devtools/score_recognition.py --dir data/external --json results/hybrid/external.json
```

### 3.3 Rules that keep the evaluation honest

1. **Annotate before running the pipeline.** Never look at the prediction first.
2. **Freeze the set.** Once scored, no tuning against it. Any change after that
   requires a fresh unseen set.
3. **Record import failures as results**, not as exclusions. A part the STEP
   reader cannot open is a real limitation.
4. **Report `unknown_feature` counts separately.** They are the honest measure of
   coverage gap, and they are the most valuable number in the study.
5. **Two annotators on 20 parts** to measure label agreement; report the
   disagreements rather than resolving them silently.

---

## 4. What will be reported

| Metric | Definition |
|---|---|
| per-class precision / recall / F1 | for `hole_through`, `hole_blind`, `pocket_rect` only |
| macro-F1 | over those three |
| false positives / false negatives | listed per part, not just totalled |
| unknown-feature detection | count of `unknown_feature` GT items the pipeline output *something* for |
| import failures | files that could not be opened, with the error |
| unsupported geometry | parts where the pipeline refused for a stated reason |

Separated into: **known classes**, **unseen feature types**, **unsupported
geometry** — never blended into one accuracy number.

---

## 5. Honest expectation

From the Phase 1 audit, the following will very likely show up as failures on
external parts, and the protocol must be able to *report* them rather than hide
them:

* **Curved features.** Zero cone/sphere/torus faces exist in the corpus. Any
  countersink, fillet or spherical pocket is outside what has ever been tested.
* **Non-rectangular pockets.** Only class 14 is machinable; triangular, 6-sided
  and circular pockets are refused.
* **19 of 25 classes are never emitted** on current data.
* **Non-axial setups.** Only a single `+Z` setup is planned.
* **Through/blind on merged groups.** The current rule only promotes to blind on
  *positive* floor evidence (see `docs/HYBRID_RECOGNITION.md` §6); a floor that
  groups with the other class leaves the model's label in place.

None of those are fixed by this protocol. The protocol exists so they become
*measured* rather than assumed.
