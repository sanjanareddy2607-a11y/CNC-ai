# src/make_heldout_parts.py   (run in the cq environment, from the cnc-ai folder)
import os, json, math, random, argparse
import cadquery as cq
from make_overlap_parts import (cut_hole, cut_pocket, place, hole_depth, pocket_f, hole_f,
                                clean_features, GROUPS as OLD_GROUPS)


def group_twoholes_same(rng, L, W, H, boxes):
    d1, d2 = rng.choice([6, 8, 10, 12]), rng.choice([6, 8, 10, 12])
    dist = rng.uniform(0.55, 0.85) * (d1 + d2) / 2.0
    half = dist / 2.0 + max(d1, d2) / 2.0 + 0.5
    pos = place(rng, L, W, half, half, boxes)
    if pos is None:
        return None
    cx, cy = pos
    a = rng.uniform(0, math.pi)
    ux, uy = math.cos(a), math.sin(a)
    depth = rng.choice([8, 10, 12, 15])
    return [hole_f(cx - ux * dist / 2, cy - uy * dist / 2, d1, depth, False, True),
            hole_f(cx + ux * dist / 2, cy + uy * dist / 2, d2, depth, False, True)]


def group_threeholes(rng, L, W, H, boxes):
    ds = [rng.choice([6, 8, 10]) for _ in range(3)]
    d12 = rng.uniform(0.6, 0.85) * (ds[0] + ds[1]) / 2.0
    d23 = rng.uniform(0.6, 0.85) * (ds[1] + ds[2]) / 2.0
    total = d12 + d23
    half = total / 2.0 + max(ds) / 2.0 + 0.5
    pos = place(rng, L, W, half, half, boxes)
    if pos is None:
        return None
    cx, cy = pos
    a = rng.uniform(0, math.pi)
    ux, uy = math.cos(a), math.sin(a)
    offs = [-total / 2.0, -total / 2.0 + d12, total / 2.0]
    same = rng.random() < 0.5
    dd = rng.choice([8, 10, 12, 15])
    out = []
    for d, o in zip(ds, offs):
        through, depth = (False, dd) if same else hole_depth(rng, H)
        out.append(hole_f(cx + ux * o, cy + uy * o, d, depth, through, True))
    return out


def group_holecorner(rng, L, W, H, boxes):
    sx, sy = rng.choice([30, 36, 40]), rng.choice([20, 24, 30])
    p = rng.choice([4, 6])
    d = rng.choice([6, 8, 10])
    r = d / 2.0
    pos = place(rng, L, W, sx / 2 + d, sy / 2 + d, boxes)
    if pos is None:
        return None
    cx, cy = pos
    off = rng.uniform(0.25, 0.6) * r             # hole centre sits just outside the corner, biting both walls
    hx = cx + rng.choice([-1, 1]) * (sx / 2 + off)
    hy = cy + rng.choice([-1, 1]) * (sy / 2 + off)
    through = rng.random() < 0.3
    depth = H if through else p + rng.choice([6, 8])
    return [pocket_f(cx, cy, sx, sy, p, True), hole_f(hx, hy, d, depth, through, True)]


def group_pocketoverlap(rng, L, W, H, boxes):
    sxa, sya = rng.choice([24, 30, 36]), rng.choice([20, 24, 30])
    sxb, syb = rng.choice([24, 30, 36]), rng.choice([20, 24, 30])
    pa = rng.choice([4, 6])
    pb = pa + rng.choice([2, 4])
    dx = rng.choice([-1, 1]) * rng.uniform(0.4, 0.7) * (sxa + sxb) / 2.0
    dy = rng.choice([-1, 1]) * rng.uniform(0.3, 0.6) * (sya + syb) / 2.0
    minx, maxx = min(-sxa / 2.0, dx - sxb / 2.0), max(sxa / 2.0, dx + sxb / 2.0)
    miny, maxy = min(-sya / 2.0, dy - syb / 2.0), max(sya / 2.0, dy + syb / 2.0)
    pos = place(rng, L, W, max(abs(minx), abs(maxx)), max(abs(miny), abs(maxy)), boxes)
    if pos is None:
        return None
    cx, cy = pos
    return [pocket_f(cx, cy, sxa, sya, pa, True), pocket_f(cx + dx, cy + dy, sxb, syb, pb, True)]


GROUPS = dict(OLD_GROUPS)
GROUPS.update({"twoholes_same": group_twoholes_same, "threeholes": group_threeholes,
               "holecorner": group_holecorner, "pocketoverlap": group_pocketoverlap})

COUNTS = [("clean", 40), ("holefloor", 10), ("stepped", 10), ("holewall", 10), ("twoholes", 15),
          ("twoholes_same", 15), ("threeholes", 20), ("holecorner", 20), ("pocketoverlap", 20)]


def make_part(cat, i, outdir):
    for attempt in range(25):
        rng = random.Random(f"H-{cat}-{i}-{attempt}")       # "H-" keeps these seeds different from the first set
        L = rng.choice([140, 160, 180, 200])
        W = rng.choice([90, 100, 120])
        H = rng.choice([20, 25, 30])
        boxes, feats = [], []
        if cat == "clean":
            n_p, n_h = rng.randint(1, 2), rng.randint(3, 7)
        else:
            group = GROUPS[cat](rng, L, W, H, boxes)
            if group is None:
                continue
            feats += group
            n_p, n_h = rng.randint(0, 1), rng.randint(1, 3)
        feats += clean_features(rng, L, W, H, boxes, n_p, n_h)
        solid = cq.Workplane("XY").box(L, W, H, centered=False)
        for f in feats:
            if f["kind"] == "pocket":
                solid = cut_pocket(solid, H, f["x"], f["y"], f["sx"], f["sy"], f["depth"])
            else:
                solid = cut_hole(solid, H, f["x"], f["y"], f["d"], f["depth"], f["through"])
        try:
            val = solid.val()
            ok = val.isValid() and solid.solids().size() == 1 and val.Volume() < L * W * H - 1.0
        except Exception:
            ok = False
        if not ok:
            continue
        name = f"{cat}{i:03d}"
        cq.exporters.export(solid, os.path.join(outdir, name + ".step"))
        with open(os.path.join(outdir, name + ".json"), "w") as fh:
            json.dump({"category": cat, "stock": [L, W, H], "features": feats}, fh, indent=1)
        return name, len(feats), attempt + 1
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("data", "raw", "heldout"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    made, failed = 0, 0
    for cat, n in COUNTS:
        for i in range(1, n + 1):
            res = make_part(cat, i, a.out)
            if res is None:
                failed += 1
                print(f"{cat}{i:03d}: FAILED after 25 attempts")
            else:
                made += 1
                print(f"{res[0]}: {res[1]} features (attempt {res[2]})")
    print(f"\nmade {made} parts, failed {failed}, saved in {a.out}")