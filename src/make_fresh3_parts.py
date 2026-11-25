# src/make_fresh3_parts.py   (run in the cq environment, from the cnc-ai folder)
import os, json, math, random, argparse
import cadquery as cq
from make_overlap_parts import (cut_hole, cut_pocket, place, hole_depth, pocket_f, hole_f,
                                clean_features)
from make_heldout_parts import GROUPS as HELDOUT_GROUPS


def group_fourholes(rng, L, W, H, boxes):
    ds = [rng.choice([6, 8, 10, 12]) for _ in range(4)]
    d01 = rng.uniform(0.6, 0.85) * (ds[0] + ds[1]) / 2.0
    d12 = rng.uniform(0.6, 0.85) * (ds[1] + ds[2]) / 2.0
    d23 = rng.uniform(0.6, 0.85) * (ds[2] + ds[3]) / 2.0
    total = d01 + d12 + d23
    half = total / 2.0 + max(ds) / 2.0 + 0.5
    pos = place(rng, L, W, half, half, boxes)
    if pos is None:
        return None
    cx, cy = pos
    a = rng.uniform(0, math.pi)
    ux, uy = math.cos(a), math.sin(a)
    offs = [-total / 2.0, -total / 2.0 + d01, -total / 2.0 + d01 + d12, total / 2.0]
    same = rng.random() < 0.6
    dd = rng.choice([8, 10, 12, 15])
    out = []
    for d, o in zip(ds, offs):
        through, depth = (False, dd) if same else hole_depth(rng, H)
        out.append(hole_f(cx + ux * o, cy + uy * o, d, depth, through, True))
    return out


GROUPS = dict(HELDOUT_GROUPS)
GROUPS["fourholes"] = group_fourholes

COUNTS = [
    ("clean", 40),
    ("holefloor", 10),
    ("stepped", 10),
    ("holewall", 10),
    ("twoholes", 15),
    ("twoholes_same", 30),
    ("threeholes", 30),
    ("fourholes", 20),
    ("holecorner", 15),
    ("pocketoverlap", 15),
]


def make_part(cat, i, outdir):
    for attempt in range(25):
        rng = random.Random(f"H2-{cat}-{i}-{attempt}")       # "H2-" keeps these seeds distinct for set 3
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
    ap.add_argument("--out", default=os.path.join("data", "raw", "fresh3"))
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
