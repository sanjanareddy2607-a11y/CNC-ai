# src/analyze_twoholes.py   (run from the cnc-ai folder, in the cnc environment)
import csv, glob, json, os

result = {}
with open(os.path.join("results", "overlap_baseline.csv")) as fh:
    for r in csv.DictReader(fh):
        if r["mode"] == "fixed" and r["category"] == "twoholes":
            result[r["part"]] = "FAIL" if (r["missed"] or r["extra"]) else "ok"

print(f"{'part':13s} {'diameters':10s} {'type':16s} {'depths':9s} {'shared floor':13s} {'dist/avg D':10s} result")
stats = {True: [0, 0], False: [0, 0]}
for p in sorted(glob.glob(os.path.join("data", "raw", "overlap", "twoholes*.json"))):
    name = os.path.splitext(os.path.basename(p))[0]
    ov = [f for f in json.load(open(p))["features"] if f.get("in_overlap")]
    a, b = ov[0], ov[1]
    if a["through"] and b["through"]:
        kind = "through+through"
    elif (not a["through"]) and (not b["through"]):
        kind = "blind+blind"
    else:
        kind = "blind+through"
    shared = (not a["through"]) and (not b["through"]) and a["depth"] == b["depth"]
    dist = ((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2) ** 0.5
    frac = dist / ((a["d"] + b["d"]) / 2.0)
    res = result.get(name, "unknown")
    stats[shared][0] += 1
    stats[shared][1] += 1 if res == "FAIL" else 0
    print(f"{name:13s} D{a['d']}/D{b['d']:<5} {kind:16s} {a['depth']}/{b['depth']:<6} {str(shared):13s} {frac:<10.2f} {res}")

print(f"\nblind+blind with the SAME depth (shared floor): {stats[True][0]} parts, {stats[True][1]} failed")
print(f"all other pairs                                : {stats[False][0]} parts, {stats[False][1]} failed")