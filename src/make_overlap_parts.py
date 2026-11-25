# src/make_overlap_parts.py   (run in the cq environment, from the cnc-ai folder)
import os, json, math, random, argparse
import cadquery as cq

EDGE = 8.0   # keep features this far from the plate edge (mm)
GAP = 6.0    # keep different groups this far from each other (mm)


def cut_hole(solid, H, x, y, d, depth, through):
    z0 = -1.0 if through else H - depth
    cyl = (cq.Workplane("XY").workplane(offset=z0).center(x, y).circle(d / 2.0)
           .extrude(H + 1.0 - z0))
    return solid.cut(cyl)


def cut_pocket(solid, H, cx, cy, sx, sy, depth):
    cutter = (cq.Workplane("XY").workplane(offset=H - depth).center(cx, cy).rect(sx, sy)
              .extrude(depth + 1.0))
    return solid.cut(cutter)


def clash(a, b):
    return not (a[2] + GAP <= b[0] or b[2] + GAP <= a[0] or
                a[3] + GAP <= b[1] or b[3] + GAP <= a[1])


def place(rng, L, W, hx, hy, boxes):
    """Find a centre for a group with half-size hx, hy that does not clash with earlier groups."""
    if L - 2 * EDGE - 2 * hx <= 0 or W - 2 * EDGE - 2 * hy <= 0:
        return None
    for _ in range(300):
        cx = round(rng.uniform(EDGE + hx, L - EDGE - hx), 1)
        cy = round(rng.uniform(EDGE + hy, W - EDGE - hy), 1)
        box = (cx - hx, cy - hy, cx + hx, cy + hy)
        if all(not clash(box, b) for b in boxes):
            boxes.append(box)
            return cx, cy
    return None


def hole_depth(rng, H):
    through = rng.random() < 0.35
    return through, (H if through else rng.choice([8, 10, 12, 15]))


def pocket_f(x, y, sx, sy, depth, ov):
    return {"kind": "pocket", "x": round(x, 1), "y": round(y, 1), "sx": sx, "sy": sy,
            "depth": depth, "in_overlap": ov}


def hole_f(x, y, d, depth, through, ov):
    return {"kind": "hole", "x": round(x, 1), "y": round(y, 1), "d": d, "depth": depth,
            "through": through, "in_overlap": ov}


# ---------- overlapping groups (each returns a list of features, or None) ----------
def group_holefloor(rng, L, W, H, boxes):
    sx, sy = rng.choice([30, 36, 40]), rng.choice([24, 30])
    p = rng.choice([4, 6])
    d = rng.choice([6, 8, 10])
    pos = place(rng, L, W, sx / 2, sy / 2, boxes)
    if pos is None:
        return None
    cx, cy = pos
    mx, my = sx / 2 - d / 2 - 3.0, sy / 2 - d / 2 - 3.0
    hx, hy = cx + rng.uniform(-mx, mx), cy + rng.uniform(-my, my)
    through = rng.random() < 0.35
    depth = H if through else p + rng.choice([8, 10])
    return [pocket_f(cx, cy, sx, sy, p, True), hole_f(hx, hy, d, depth, through, True)]


def group_stepped(rng, L, W, H, boxes):
    sx, sy = rng.choice([36, 40, 44]), rng.choice([26, 30, 34])
    p1 = rng.choice([4, 6])
    p2 = p1 + rng.choice([4, 6])
    sx2, sy2 = max(12, round(sx * 0.5)), max(12, round(sy * 0.5))
    pos = place(rng, L, W, sx / 2, sy / 2, boxes)
    if pos is None:
        return None
    cx, cy = pos
    mx, my = sx / 2 - sx2 / 2 - 3.0, sy / 2 - sy2 / 2 - 3.0
    ix, iy = cx + rng.uniform(-mx, mx), cy + rng.uniform(-my, my)
    return [pocket_f(cx, cy, sx, sy, p1, True), pocket_f(ix, iy, sx2, sy2, p2, True)]


def group_twoholes(rng, L, W, H, boxes):
    d1, d2 = rng.choice([6, 8, 10, 12]), rng.choice([6, 8, 10, 12])
    dist = rng.uniform(0.55, 0.85) * (d1 + d2) / 2.0
    half = dist / 2.0 + max(d1, d2) / 2.0 + 0.5
    pos = place(rng, L, W, half, half, boxes)
    if pos is None:
        return None
    cx, cy = pos
    a = rng.uniform(0, math.pi)
    ux, uy = math.cos(a), math.sin(a)
    t1, dep1 = hole_depth(rng, H)
    t2, dep2 = hole_depth(rng, H)
    return [hole_f(cx - ux * dist / 2, cy - uy * dist / 2, d1, dep1, t1, True),
            hole_f(cx + ux * dist / 2, cy + uy * dist / 2, d2, dep2, t2, True)]


def group_holewall(rng, L, W, H, boxes):
    sx, sy = rng.choice([30, 36, 40]), rng.choice([20, 24, 30])
    p = rng.choice([4, 6])
    d = rng.choice([6, 8, 10])
    r = d / 2.0
    pos = place(rng, L, W, sx / 2 + d, sy / 2 + d, boxes)
    if pos is None:
        return None
    cx, cy = pos
    off = rng.uniform(0.3, 0.7) * r          # hole centre is this far OUTSIDE the wall, so the hole bites into it
    side = rng.choice(["left", "right", "top", "bottom"])
    if side in ("left", "right"):
        along = rng.uniform(-(sy / 2 - r - 3.0), sy / 2 - r - 3.0)
        hx = cx + (sx / 2 + off) * (1 if side == "right" else -1)
        hy = cy + along
    else:
        along = rng.uniform(-(sx / 2 - r - 3.0), sx / 2 - r - 3.0)
        hy = cy + (sy / 2 + off) * (1 if side == "top" else -1)
        hx = cx + along
    through = rng.random() < 0.3
    depth = H if through else p + rng.choice([6, 8])
    return [pocket_f(cx, cy, sx, sy, p, True), hole_f(hx, hy, d, depth, through, True)]


GROUPS = {"holefloor": group_holefloor, "stepped": group_stepped,
          "twoholes": group_twoholes, "holewall": group_holewall}


def clean_features(rng, L, W, H, boxes, n_pockets, n_holes):
    feats = []
    for _ in range(n_pockets):
        sx, sy = rng.choice([24, 30, 36, 40]), rng.choice([16, 20, 24, 30])
        depth = rng.choice([4, 6, 8])
        pos = place(rng, L, W, sx / 2, sy / 2, boxes)
        if pos is not None:
            feats.append(pocket_f(pos[0], pos[1], sx, sy, depth, False))
    for _ in range(n_holes):
        d = rng.choice([6, 8, 10, 12])
        through, depth = hole_depth(rng, H)
        pos = place(rng, L, W, d / 2, d / 2, boxes)
        if pos is not None:
            feats.append(hole_f(pos[0], pos[1], d, depth, through, False))
    return feats


def make_part(cat, i, outdir):
    for attempt in range(25):
        rng = random.Random(f"{cat}-{i}-{attempt}")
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
    ap.add_argument("--n-clean", type=int, default=50)
    ap.add_argument("--n-over", type=int, default=50)
    ap.add_argument("--out", default=os.path.join("data", "raw", "overlap"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cats = list(GROUPS)
    plan = [("clean", a.n_clean)]
    for k, c in enumerate(cats):
        plan.append((c, a.n_over // len(cats) + (1 if k < a.n_over % len(cats) else 0)))
    made, failed = 0, 0
    for cat, n in plan:
        for i in range(1, n + 1):
            res = make_part(cat, i, a.out)
            if res is None:
                failed += 1
                print(f"{cat}{i:03d}: FAILED after 25 attempts")
            else:
                made += 1
                print(f"{res[0]}: {res[1]} features (attempt {res[2]})")
    print(f"\nmade {made} parts, failed {failed}, saved in {a.out}")