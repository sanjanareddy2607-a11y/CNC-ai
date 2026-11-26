# Per-solid assembly processing — implemented layer and remaining work

This note records exactly what the audit round implemented for multi-solid STEP
files, what it deliberately did **not** do, and what the remaining work is. It is
referenced from `webapp/backend/pipeline_service.py` and
`webapp/backend/solids.py`.

## The problem

`STEPControl_Reader.OneShape()` returns one compound for the whole file. The
pipeline then builds **one** B-Rep adjacency graph over that compound, so on a
60-solid assembly:

* faces of different parts can become graph neighbours, so the GNN sees
  relationships that do not exist in any single part;
* `group_faces()` can join faces across solids into one "feature";
* the stock box spans the whole file, so the single +Z setup is meaningless for
  most solids;
* a feature count measured on the merged graph (e.g. 959 features on 2 418 faces)
  is not comparable with a single-part count.

## Implemented in this round (measurement, not suppression)

`webapp/backend/solids.py`

* `solid_inventory(shape)` — per solid: index, global face indices, face count,
  bounding box, volume (mm³), surface area (mm²), sampled surface-type mix, plus
  the total shell count and the number of faces not owned by any solid.
* `feature_solids(feats, solid_of_face, solid_count)` — maps every feature to the
  solid owning the majority of its faces and flags groups that span solids.
* `interpretation(solids, feature_map)` — names a workpiece only when the file has
  a single solid, or when exactly one solid carries every recognised feature. In
  every other case it returns `uncertain: true` with the evidence, because a
  fixture, a second component and a workpiece are not distinguishable from
  geometry alone.
* Face identity is the same global index used by `get_faces()` and the GNN graph,
  so solid ↔ face ↔ feature mapping is exact and does not depend on re-ordering.

The API exposes this as `part.assembly` and draws it on the Research Lab tab. It
does **not** change recognition: `per_solid_gnn` is reported as `false`.

## Not implemented (honest scope)

1. Per-solid graph construction and per-solid GNN inference.
2. Per-solid stock box and per-solid setup planning.
3. Suppression of cross-solid face grouping inside `group_faces()`.
4. Component role classification (workpiece / fixture / clamp) beyond the
   evidence rule above.
5. Assembly-level coordinate transforms beyond what the STEP reader applies
   (each solid's own placement is already baked into its geometry by OCCT).

Cross-solid feature groups are **counted and reported**, not deleted: deleting
them without labels would be an unvalidated change to the research output.

## Plan for the remaining work

1. **Split the shape** (`BRep_Builder` / `TopoDS_Compound` per solid) and keep a
   `solid_id -> local face indices` map. Deterministic ordering by solid index.
2. **Per-solid graphs**: call `build_graph()` on each solid compound. Reuse the
   existing per-face features. Cost is linear in faces plus OCC constant overhead
   per solid (~5–20 ms per solid measured on this machine).
3. **Per-solid prediction**: batch the graphs into one forward pass
   (`DataLoader` with the same batching used in training). This keeps GPU/CPU
   throughput and avoids per-solid model reloads.
4. **Per-solid stock + setup**: derive the stock box and +Z setup per solid, then
   plan and sequence each solid independently. Report an assembly-level summary
   that never mixes programs between solids.
5. **Cross-solid grouping guard**: restrict `group_faces()` unions to edges whose
   two faces belong to the same solid. This is a correctness change that must be
   validated on labelled data before it becomes the default.
6. **Validation**: compare feature counts on the 60-solid test assembly before and
   after, and require that every single-solid benchmark part keeps its exact
   current feature count (part6 = 10, bench11 = 6, fresh3 fourholes001 = 4). Any
   change on those is a regression.
7. **Effort**: roughly 1–2 days for steps 1–4 and the validation above; step 5
   needs the labelled comparison and should be treated as a separate change.

## Acceptance criteria for the next round

* Every single-solid benchmark part keeps its current feature count and G-code.
* On a multi-solid file, per-solid feature counts sum to the total and no feature
  spans two solids.
* The assembly payload states, per solid, its volume, faces and features.
* No claim of "assembly understood" is made when `interpretation.uncertain` is
  true.
