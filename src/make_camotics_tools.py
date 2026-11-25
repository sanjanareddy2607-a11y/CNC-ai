# src/make_camotics_tools.py   (run from the cnc-ai folder)
import os, re, sys, json
import pandas as pd


def main():
    if len(sys.argv) < 2:
        print("usage: python src/make_camotics_tools.py data\\gcode_out\\bench\\bench04_D.nc")
        return
    path = sys.argv[1]
    text = open(path).read()
    lib = {r["tool_id"]: r for r in pd.read_csv("tables/tool_library.csv").to_dict("records")}
    used = sorted({int(n) for n in re.findall(r"^T(\d+)\s+M6", text, flags=re.M)})
    m = re.search(r"stock size X([\d.]+) Y([\d.]+) Z([\d.]+)", text)
    out = {}
    for n in used:
        t = lib[f"T{n}"]
        d = float(t["diameter_mm"])
        out[str(n)] = {"number": n, "units": "metric", "shape": "cylindrical",
                       "length": float(t["cut_length_mm"]), "radius": d / 2,
                       "description": f"T{n} {t['type']} D{d:g}"}
    jpath = os.path.splitext(path)[0] + "_tools.json"
    with open(jpath, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {jpath}  (tools: {', '.join('T' + str(n) for n in used)})")
    if m:
        sx, sy, sz = (float(v) for v in m.groups())
        print("\nCAMotics workpiece (Manual):")
        print(f"  Dimension  X {sx:g}   Y {sy:g}   Z {sz:g}")
        print(f"  Offset     X 0   Y 0   Z {-sz:g}")
    name = os.path.basename(path).split("_")[0]
    gpath = os.path.join("data", "raw", "bench", name + ".json")
    if os.path.exists(gpath):
        feats = json.load(open(gpath))["features"]
        th = [f for f in feats if f["kind"] == "hole" and f["through"]]
        bl = [f for f in feats if f["kind"] == "hole" and not f["through"]]
        pk = [f for f in feats if f["kind"] == "pocket"]
        print(f"\nEXPECTED in the simulation ({name}):")
        print(f"  through holes (visible from the bottom): {len(th)}")
        for f in th:
            print(f"    D{f['d']} at X{f['x']} Y{f['y']}")
        print(f"  blind holes (NOT visible from the bottom): {len(bl)}")
        for f in bl:
            print(f"    D{f['d']} depth {f['depth']} at X{f['x']} Y{f['y']}")
        print(f"  pockets: {len(pk)}")
        for f in pk:
            print(f"    {f['sx']} x {f['sy']} depth {f['depth']} at X{f['x']} Y{f['y']}")


if __name__ == "__main__":
    main()