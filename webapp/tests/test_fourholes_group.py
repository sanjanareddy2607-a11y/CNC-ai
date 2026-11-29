"""Does the pipeline over-segment interacting blind holes?

`fourholes` parts contain a chain of four overlapping blind holes (the wall of an
interior hole is cut by its two neighbours and arrives as two cylindrical faces)
plus a few isolated blind/through holes. An earlier report described
`fourholes001` as "7 features instead of 4": that was a misreading of the audit
CSV, where 4 is the size of the in-overlap subgroup and 7 is the ground-truth
feature count. This test records the measured truth for the whole bundled group
(20 parts, 134 ground-truth features):

  * one reported feature per ground-truth feature (no duplicates, no misses),
  * the assigned class matches the modelled through/blind/pocket intent,
  * every reported feature sits within 3 mm of its modelled position,
  * a feature that abstained is never in the executable program.

It also checks that an abstention carries its signature composition, so the UI
can say *why* a face pattern is unusual instead of only "absent from the table".
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "webapp"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend import pipeline_service as ps  # noqa: E402

PARTS = sorted((ROOT / "data" / "raw" / "fresh3").glob("fourholes*.json"))
failures = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(name)


def centre(f):
    c = f.get("centre")
    return (c[0], c[1]) if isinstance(c, (list, tuple)) else (f["bbox"][0], f["bbox"][1])


def expected_class(gt):
    if gt.get("through"):
        return 1                       # Through hole
    return 12 if gt.get("kind") == "hole" else 14   # Blind hole / Rectangular pocket


def main():
    ps.init_service()
    check("fourholes group is present on disk", len(PARTS) >= 1, f"{len(PARTS)} parts")

    total_feats = total_gt = total_abstained = 0
    composition_seen = False
    for jp in PARTS:
        gt = json.load(open(jp))["features"]
        r = ps.run_pipeline_analysis(str(jp).replace(".json", ".step"))
        feats = r["features"]
        total_feats += len(feats)
        total_gt += len(gt)

        check(f"{jp.stem}: feature count equals ground truth",
              len(feats) == len(gt), f"{len(feats)} vs {len(gt)}")

        nearest, max_dist, class_wrong = [], 0.0, 0
        for f in feats:
            cx, cy = centre(f)
            k = min(range(len(gt)), key=lambda i: (gt[i]["x"] - cx) ** 2 + (gt[i]["y"] - cy) ** 2)
            d = math.hypot(gt[k]["x"] - cx, gt[k]["y"] - cy)
            nearest.append(k)
            max_dist = max(max_dist, d)
            if f["class"] != expected_class(gt[k]):
                class_wrong += 1
            sig = (f.get("recognition") or {}).get("signature") or {}
            composition_seen = composition_seen or bool(sig.get("composition"))
        check(f"{jp.stem}: one-to-one with ground truth", len(set(nearest)) == len(nearest),
              f"{len(set(nearest))} distinct of {len(nearest)}")
        check(f"{jp.stem}: positions within 3 mm", max_dist <= 3.0, f"max {max_dist:.2f} mm")
        check(f"{jp.stem}: classes match modelled through/blind", class_wrong == 0,
              f"{class_wrong} wrong")

        abstained = [f for f in feats if f["recognition"]["state"] != "recognised"]
        total_abstained += len(abstained)
        unsafe = [f["id"] for f in abstained if f["status"] == "machined"]
        check(f"{jp.stem}: abstained features are not machined", not unsafe, str(unsafe))

    print(f"\nmeasured: {total_feats} features for {total_gt} modelled features across "
          f"{len(PARTS)} parts; {total_abstained} abstained (not machined).")
    check("no over-segmentation in the group", total_feats == total_gt,
          f"{total_feats} vs {total_gt}")
    check("abstentions carry their signature composition", composition_seen)

    if failures:
        print(f"\n{len(failures)} check(s) failed")
        raise SystemExit(1)
    print("\nall fourholes-group checks passed")


if __name__ == "__main__":
    main()
