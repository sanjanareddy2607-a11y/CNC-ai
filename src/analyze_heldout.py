# src/analyze_heldout.py   (run from the cnc-ai folder, in the cnc environment)
import csv, glob, json, os

result = {}
with open(os.path.join("results", "heldout_baseline.csv")) as fh:
    for r in csv.DictReader(fh):
        if r["mode"] == "fixed":
            result[r["part"]] = "FAIL" if (r["missed"] or r["extra"]) else "ok"

for cat in ("twoholes_same", "threeholes"):
    print(f"\n{cat}: part, overlapping holes (diameter/depth/through), all blind with the same depth?, result")
    stats = {True: [0, 0], False: [0, 0]}
    for p in sorted(glob.glob(os.path.join("data", "raw", "heldout", cat + "*.json"))):
        name = os.path.splitext(os.path.basename(p))[0]
        ov = [f for f in json.load(open(p))["features"] if f.get("in_overlap")]
        same = all(not f["through"] for f in ov) and len({f["depth"] for f in ov}) == 1
        res = result.get(name, "unknown")
        stats[same][0] += 1
        stats[same][1] += 1 if res == "FAIL" else 0
        desc = ", ".join(f"D{f['d']}/{f['depth']}/{'T' if f['through'] else 'B'}" for f in ov)
        print(f"  {name:18s} {desc:36s} same-depth blind: {str(same):5s} {res}")
    print(f"  all blind with the same depth: {stats[True][0]} parts, {stats[True][1]} failed")
    print(f"  everything else              : {stats[False][0]} parts, {stats[False][1]} failed")