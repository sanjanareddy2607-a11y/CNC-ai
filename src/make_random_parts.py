# src/make_random_parts.py   (run from the cnc-ai folder)
import os, json, random, argparse
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.gp import gp_Ax2, gp_Pnt, gp_Dir
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs

EDGE = 8.0   # keep features this far from the plate edge (mm)
GAP = 6.0    # keep features this far from each other (mm)


def cut_hole(shape, H, x, y, dia, depth, through):
    z0 = -1.0 if through else H - depth
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z0), gp_Dir(0, 0, 1)),
                                   dia / 2, H + 1 - z0).Shape()
    return BRepAlgoAPI_Cut(shape, cyl).Shape()


def cut_pocket(shape, H, cx, cy, sx, sy, depth):
    cutter = BRepPrimAPI_MakeBox(gp_Pnt(cx - sx / 2, cy - sy / 2, H - depth),
                                 sx, sy, depth + 1).Shape()
    return BRepAlgoAPI_Cut(shape, cutter).Shape()


def clash(a, b):
    return not (a[2] + GAP <= b[0] or b[2] + GAP <= a[0] or
                a[3] + GAP <= b[1] or b[3] + GAP <= a[1])


def place(rng, L, W, hx, hy, boxes):
    for _ in range(300):
        cx = round(rng.uniform(EDGE + hx, L - EDGE - hx), 1)
        cy = round(rng.uniform(EDGE + hy, W - EDGE - hy), 1)
        box = (cx - hx, cy - hy, cx + hx, cy + hy)
        if all(not clash(box, b) for b in boxes):
            boxes.append(box)
            return cx, cy
    return None


def make_part(i, outdir):
    rng = random.Random(1000 + i)
    L = rng.choice([140, 160, 180, 200])
    W = rng.choice([90, 100, 120])
    H = rng.choice([20, 25, 30])
    shape = BRepPrimAPI_MakeBox(L, W, H).Shape()
    boxes, feats = [], []

    for _ in range(rng.randint(1, 3)):                     # pockets first (they are bigger)
        sx, sy = rng.choice([24, 30, 36, 40]), rng.choice([16, 20, 24, 30])
        depth = rng.choice([4, 6, 8])
        pos = place(rng, L, W, sx / 2, sy / 2, boxes)
        if pos is None:
            continue
        shape = cut_pocket(shape, H, pos[0], pos[1], sx, sy, depth)
        feats.append({"kind": "pocket", "x": pos[0], "y": pos[1], "sx": sx, "sy": sy, "depth": depth})

    for _ in range(rng.randint(4, 10)):
        dia = rng.choice([6, 8, 10, 12])
        through = rng.random() < 0.5
        depth = H if through else rng.choice([8, 10, 12, 15])
        pos = place(rng, L, W, dia / 2, dia / 2, boxes)
        if pos is None:
            continue
        shape = cut_hole(shape, H, pos[0], pos[1], dia, depth, through)
        feats.append({"kind": "hole", "x": pos[0], "y": pos[1], "d": dia,
                      "depth": depth, "through": through})

    name = f"bench{i:02d}"
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    w.Write(os.path.join(outdir, name + ".step"))
    with open(os.path.join(outdir, name + ".json"), "w") as fh:
        json.dump({"stock": [L, W, H], "features": feats}, fh, indent=1)
    return name, len(feats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--out", default=os.path.join("data", "raw", "bench"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for i in range(1, a.n + 1):
        name, k = make_part(i, a.out)
        print(f"{name}: {k} features")
    print(f"saved {a.n} parts in {a.out}")