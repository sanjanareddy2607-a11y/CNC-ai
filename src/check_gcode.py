# src/check_gcode.py   (run from the cnc-ai folder)
import os, re, json, glob, math, argparse
import pandas as pd
from m1_cad_reader import load_step, get_faces
from m2_graph_builder import build_graph
from m2c_canonical import canonical_axes
from m3_predict import load_model
from m4_feature_grouper import predict_probs, extract_features, bbox_of
from m5_process_planner import plan_operations, optimize_sequence, R_PLANE, THROUGH_EXTRA
from m6_gcode_writer import write_gcode, TOOL_CHANGE_Z

TOOLS = {r["tool_id"]: r for r in pd.read_csv("tables/tool_library.csv").to_dict("records")}
WORD = re.compile(r"([A-Za-z])\s*(-?\d+\.?\d*)")
TOL = 0.01


class Tally:
    def __init__(self):
        self.total, self.bad, self.msgs = {}, {}, []

    def check(self, rule, ok, msg=""):
        self.total[rule] = self.total.get(rule, 0) + 1
        if not ok:
            self.bad[rule] = self.bad.get(rule, 0) + 1
            self.msgs.append(f"{rule}: {msg}")
        return ok

    def merge(self, other):
        for k, v in other.total.items():
            self.total[k] = self.total.get(k, 0) + v
        for k, v in other.bad.items():
            self.bad[k] = self.bad.get(k, 0) + v


def parse(path):
    lines = open(path).read().splitlines()
    stock = None
    for raw in lines:
        m = re.search(r"stock size X([\d.]+) Y([\d.]+) Z([\d.]+)", raw)
        if m:
            stock = tuple(float(v) for v in m.groups())
    moves, pos, mode = [], [None, None, None], None
    tool, pending, spindle, last_code = None, None, False, ""
    for n, raw in enumerate(lines, 1):
        line = re.sub(r"\(.*?\)", "", raw).strip()
        if not line:
            continue
        last_code = line
        coords = {}
        for letter, val in WORD.findall(line):
            letter, val = letter.upper(), float(val)
            if letter == "G" and val in (0.0, 1.0):
                mode = int(val)
            elif letter == "T":
                pending = f"T{int(val)}"
            elif letter == "M":
                if int(val) == 6:
                    tool = pending
                elif int(val) == 3:
                    spindle = True
                elif int(val) == 5:
                    spindle = False
            elif letter in "XYZ":
                coords[letter] = val
        if coords:
            start = list(pos)
            for i, k in enumerate("XYZ"):
                if k in coords:
                    pos[i] = coords[k]
            moves.append({"line": n, "mode": mode, "start": start, "end": list(pos),
                          "tool": tool, "spindle": spindle})
    return stock, moves, last_code


def check_program(stock, moves, last_code, t):
    sx, sy, sz = stock
    first = moves[0] if moves else None
    t.check("starts at safe height",
            first is not None and first["mode"] == 0 and first["end"][0] is None
            and first["end"][1] is None and first["end"][2] is not None
            and abs(first["end"][2] - TOOL_CHANGE_Z) <= TOL,
            "first move is not a G0 Z move to the tool-change height")
    t.check("ends with M30", last_code.startswith("M30"), f"last line is: {last_code}")
    cut_depth = {}
    for m in moves:
        where = f"line {m['line']}"
        x, y, z = m["end"]
        t.check("every move has G0 or G1", m["mode"] in (0, 1), where)
        if m["mode"] == 1:
            t.check("spindle on and tool chosen while cutting", m["spindle"] and m["tool"] is not None, where)
            t.check("tool exists in tool library", m["tool"] in TOOLS, f"{where}: {m['tool']}")
        if x is not None and y is not None:
            t.check("inside plate footprint", -TOL <= x <= sx + TOL and -TOL <= y <= sy + TOL,
                    f"{where}: X{x} Y{y}")
        if z is not None:
            t.check("not deeper than plate + breakthrough allowance", z >= -(sz + THROUGH_EXTRA) - TOL,
                    f"{where}: Z{z}")
        xy_changed = m["start"][0] != x or m["start"][1] != y
        if m["mode"] == 0:
            if xy_changed:
                zs = [v for v in (m["start"][2], z) if v is not None]
                t.check("sideways rapids stay at safe height", bool(zs) and min(zs) >= R_PLANE - TOL, where)
            elif z is not None and z < -TOL and x is not None and y is not None:
                key = (round(x, 3), round(y, 3))
                t.check("rapid down only into already-cut spots",
                        key in cut_depth and z >= cut_depth[key] - TOL,
                        f"{where}: rapid to Z{z} at X{x} Y{y}")
        elif m["mode"] == 1 and z is not None and z < -TOL and x is not None and y is not None:
            key = (round(x, 3), round(y, 3))
            cut_depth[key] = min(cut_depth.get(key, 0.0), z)


def cutting_events(moves):
    ev = []
    for m in moves:
        if m["mode"] != 1 or m["tool"] not in TOOLS or None in m["end"]:
            continue
        tl = TOOLS[m["tool"]]
        ev.append({"x": m["end"][0], "y": m["end"][1], "z": m["end"][2],
                   "type": tl["type"], "d": float(tl["diameter_mm"])})
    return ev


def check_coverage(gt, moves, t):
    ev = cutting_events(moves)
    holes = [f for f in gt if f["kind"] == "hole"]
    pockets = [f for f in gt if f["kind"] == "pocket"]
    for h in holes:
        tag = f"hole at X{h['x']} Y{h['y']} D{h['d']}"
        near = [e for e in ev if math.dist((e["x"], e["y"]), (h["x"], h["y"])) < 0.05]
        spot = [e["z"] for e in near if e["type"] == "center_drill"]
        t.check("each true hole has a spot drill", bool(spot) and min(spot) < -0.5, tag)
        dr = [e["z"] for e in near if e["type"] == "drill" and abs(e["d"] - h["d"]) < 0.01]
        if not t.check("each true hole has a drill of the right diameter", bool(dr), tag):
            continue
        zmin = min(dr)
        if h["through"]:
            t.check("through holes break through", zmin < -h["depth"] - 1e-6, f"{tag}: deepest Z{zmin}")
        else:
            t.check("blind hole depth correct", abs(zmin + h["depth"]) <= TOL,
                    f"{tag}: deepest Z{zmin}, wanted {-h['depth']}")
    xy = {(round(e["x"], 2), round(e["y"], 2)) for e in ev if e["type"] in ("center_drill", "drill")}
    for (x, y) in sorted(xy):
        t.check("no drilling at places without a true hole",
                any(math.dist((x, y), (h["x"], h["y"])) < 0.05 for h in holes), f"X{x} Y{y}")
    for p in pockets:
        tag = f"pocket at X{p['x']} Y{p['y']} {p['sx']}x{p['sy']}"
        x0, x1 = p["x"] - p["sx"] / 2, p["x"] + p["sx"] / 2
        y0, y1 = p["y"] - p["sy"] / 2, p["y"] + p["sy"] / 2
        pts = [e for e in ev if e["type"] == "end_mill" and x0 - TOL <= e["x"] <= x1 + TOL
               and y0 - TOL <= e["y"] <= y1 + TOL]
        if not t.check("each true pocket has end-mill cuts", bool(pts), tag):
            continue
        zmin = min(e["z"] for e in pts)
        t.check("pocket depth correct", abs(zmin + p["depth"]) <= TOL,
                f"{tag}: deepest Z{zmin}, wanted {-p['depth']}")
        deep = [e for e in pts if e["z"] <= zmin + TOL]
        r = deep[0]["d"] / 2
        ok = (abs(min(e["x"] for e in deep) - (x0 + r)) <= TOL and abs(max(e["x"] for e in deep) - (x1 - r)) <= TOL
              and abs(min(e["y"] for e in deep) - (y0 + r)) <= TOL and abs(max(e["y"] for e in deep) - (y1 - r)) <= TOL)
        t.check("pocket walls reached by the finishing pass", ok, tag)


def check_file(path, gt):
    t = Tally()
    stock, moves, last_code = parse(path)
    if stock is None:
        t.check("stock size comment found", False, path)
        return t
    check_program(stock, moves, last_code, t)
    check_coverage(gt, moves, t)
    return t


def selftest(path, gt):
    text = open(path).read()
    lines = text.splitlines()
    variants = {}
    variants["goes 80 mm too deep"] = "\n".join(lines[:-4] + ["G1 Z-99.000 F100"] + lines[-4:]) + "\n"
    variants["program has no M30"] = "\n".join(lines[:-1]) + "\n"
    variants["sideways rapid inside the plate"] = "\n".join(lines[:-1] + ["G0 X1.000 Y1.000 Z-1.000", "M30"]) + "\n"
    if "G1 Z-1.000" in text:
        variants["first spot drill too shallow"] = text.replace("G1 Z-1.000", "G1 Z-0.100", 1)
    base = check_file(path, gt)
    print(f"original program: {'PASS' if not base.msgs else 'FAIL'}")
    all_caught = not base.msgs
    for name, body in variants.items():
        vp = os.path.join(os.path.dirname(path), "selftest_variant.nc")
        with open(vp, "w") as fh:
            fh.write(body)
        t = check_file(vp, gt)
        caught = bool(t.msgs)
        all_caught = all_caught and caught
        print(f"damage '{name}': {'caught' if caught else 'MISSED'}")
        if t.msgs:
            print("    first message:", t.msgs[0])
    print("SELF-TEST", "PASSED" if all_caught else "FAILED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("data", "raw", "bench"))
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    ap.add_argument("--out-dir", default=os.path.join("data", "gcode_out", "bench"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    model = load_model(a.ckpt)
    overall, passed, total = Tally(), 0, 0
    for step in sorted(glob.glob(os.path.join(a.dir, "*.step"))):
        name = os.path.splitext(os.path.basename(step))[0]
        gt = json.load(open(step[:-5] + ".json"))["features"]
        shape = load_step(step)
        _, faces = get_faces(shape)
        g = canonical_axes(build_graph(shape))
        probs = predict_probs(model, g)
        feats = extract_features(faces, probs, g)
        x0, y0, z0, x1, y1, z1 = bbox_of(faces)
        stock = {"xmin": x0, "ymin": y0, "zmin": z0, "xmax": x1, "ymax": y1, "zmax": z1}
        ops, _ = plan_operations(feats, stock)
        if a.selftest:
            path = os.path.join(a.out_dir, f"{name}_D.nc")
            write_gcode(optimize_sequence(ops), stock, path, name)
            selftest(path, gt)
            return
        for tag, seq in (("D", optimize_sequence(ops)), ("A", ops)):
            path = os.path.join(a.out_dir, f"{name}_{tag}.nc")
            write_gcode(seq, stock, path, f"{name} strategy {tag}")
            t = check_file(path, gt)
            overall.merge(t)
            total += 1
            if t.msgs:
                print(f"{name} {tag}: FAIL ({len(t.msgs)} problems)")
                for msg in t.msgs[:5]:
                    print("    ", msg)
            else:
                passed += 1
                print(f"{name} {tag}: PASS ({sum(t.total.values())} checks)")
    print(f"\nPROGRAMS PASSED: {passed} of {total}   (D = ours, A = naive order)")
    print(f"\n  {'rule':62s} {'checks':>7s} {'failed':>7s}")
    for rule in sorted(overall.total):
        print(f"  {rule:62s} {overall.total[rule]:7d} {overall.bad.get(rule, 0):7d}")


if __name__ == "__main__":
    main()