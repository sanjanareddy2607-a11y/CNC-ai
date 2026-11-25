# src/check_axis_convention.py   (run in the cnc environment, from the cnc-ai folder)
import os, sys, glob
import numpy as np
from m1_cad_reader import load_step
from m2_graph_builder import build_graph


def get(g, key):
    return g[key] if isinstance(g, dict) else getattr(g, key)


def tally(path, c):
    g = build_graph(load_step(path))
    x = np.asarray(get(g, "x"), dtype=float)
    ei = np.asarray(get(g, "edge_index"))
    ea = np.asarray(get(g, "edge_attr"), dtype=float)
    for i in range(x.shape[0]):
        if x[i, 1] < 0.5:                      # not a cylinder
            continue
        c["cylinders"] += 1
        d = x[i, 7:10]
        dots = []
        for e in np.where(ei[0] == i)[0]:
            j = int(ei[1, e])
            if x[j, 0] > 0.5 and ea[e, 1] > 0.5:           # a plane joined by a CONCAVE edge (a floor)
                dot = float(np.dot(d, x[j, 7:10]))
                if abs(dot) > 0.99:                          # floor perpendicular to the axis
                    dots.append(dot)
        if not dots:
            c["no floor (through hole or other)"] += 1
        elif all(v > 0 for v in dots):
            c["axis points the same way as the floor normal"] += 1
        elif all(v < 0 for v in dots):
            c["axis points OPPOSITE to the floor normal"] += 1
        else:
            c["mixed"] += 1


def main():
    root = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    files = [root] if os.path.isfile(root) else sorted(glob.glob(os.path.join(root, "*.step")))[:n]
    c = {k: 0 for k in ["cylinders", "no floor (through hole or other)",
                        "axis points the same way as the floor normal",
                        "axis points OPPOSITE to the floor normal", "mixed"]}
    bad = 0
    for p in files:
        try:
            tally(p, c)
        except Exception as ex:
            bad += 1
            print("  skipped", p, ex)
    print(f"{root}: {len(files)} files ({bad} skipped)")
    for k, v in c.items():
        print(f"  {k:48s} {v:6d}")


if __name__ == "__main__":
    main()