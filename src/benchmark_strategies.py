# src/benchmark_strategies.py   (run from the cnc-ai folder)
import os, glob, json, csv, math, argparse
from m1_cad_reader import load_step, get_faces
from m2_graph_builder import build_graph
from m2c_canonical import canonical_axes
from m3_predict import load_model
from m4_feature_grouper import predict_probs, extract_features, bbox_of
from m5_process_planner import (plan_operations, optimize_sequence, sequence_metrics,
                                HOLE_CLASSES, POCKET_CLASSES)
from m6_gcode_writer import write_gcode
from run_pipeline import spatial_only, tool_grouped_found_order, time_at, TOOL_CHANGE_TESTS


def detections(feats, stock):
    holes, pockets = [], []
    for f in feats:
        if f["approach"] != "+Z":
            continue
        bx0, by0, _, bx1, by1, _ = f["bbox"]
        cx = (bx0 + bx1) / 2 - stock["xmin"]
        cy = (by0 + by1) / 2 - stock["ymin"]
        if f["class"] in HOLE_CLASSES and "diameter" in f:
            holes.append({"x": cx, "y": cy, "d": f["diameter"], "depth": f["depth"],
                          "through": HOLE_CLASSES[f["class"]] == "through"})
        elif f["class"] in POCKET_CLASSES and "size" in f and "depth" in f:
            pockets.append({"x": cx, "y": cy, "size": sorted(f["size"]), "depth": f["depth"]})
    return holes, pockets


def hole_ok(g, d):
    return (math.dist((g["x"], g["y"]), (d["x"], d["y"])) < 1.5 and abs(g["d"] - d["d"]) < 0.3
            and g["through"] == d["through"] and (g["through"] or abs(g["depth"] - d["depth"]) < 0.5))


def pocket_ok(g, d):
    gs = sorted([g["sx"], g["sy"]])
    return (math.dist((g["x"], g["y"]), (d["x"], d["y"])) < 1.5
            and abs(gs[0] - d["size"][0]) < 0.5 and abs(gs[1] - d["size"][1]) < 0.5
            and abs(g["depth"] - d["depth"]) < 0.5)


def match(gt_list, det_list, ok):
    used, hit = set(), 0
    for g in gt_list:
        for i, d in enumerate(det_list):
            if i not in used and ok(g, d):
                used.add(i)
                hit += 1
                break
    return hit, len(det_list) - len(used)       # (found correctly, extra wrong detections)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("data", "raw", "bench"))
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    ap.add_argument("--out", default=os.path.join("results", "benchmark_strategies.csv"))
    a = ap.parse_args()

    tags = [format(s, "g") for s in TOOL_CHANGE_TESTS]
    model = load_model(a.ckpt)
    rows = []
    for step in sorted(glob.glob(os.path.join(a.dir, "*.step"))):
        name = os.path.splitext(os.path.basename(step))[0]
        gt = json.load(open(step[:-5] + ".json"))["features"]
        gt_h = [f for f in gt if f["kind"] == "hole"]
        gt_p = [f for f in gt if f["kind"] == "pocket"]

        shape = load_step(step)
        _, faces = get_faces(shape)
        g = canonical_axes(build_graph(shape))
        probs = predict_probs(model, g)
        feats = extract_features(faces, probs, g)
        x0, y0, z0, x1, y1, z1 = bbox_of(faces)
        stock = {"xmin": x0, "ymin": y0, "zmin": z0, "xmax": x1, "ymax": y1, "zmax": z1}

        det_h, det_p = detections(feats, stock)
        hh, hx = match(gt_h, det_h, hole_ok)
        ph, px = match(gt_p, det_p, pocket_ok)

        ops, _ = plan_operations(feats, stock)
        if not ops:
            print(f"{name}: no operations planned, skipped")
            continue
        seqs = {"A": ops, "B": spatial_only(ops),
                "C": tool_grouped_found_order(ops), "D": optimize_sequence(ops)}
        row = {"part": name, "gt_features": len(gt), "correct": hh + ph, "extra_wrong": hx + px,
               "operations": len(ops)}
        for k, seq in seqs.items():
            m = sequence_metrics(seq)
            st = write_gcode(seq, stock, os.devnull, k)
            row[k + "_changes"] = m["tool_changes"]
            row[k + "_travel"] = m["travel_mm"]
            for s, t in zip(TOOL_CHANGE_TESTS, tags):
                row[k + "_t" + t] = round(time_at(st, s), 3)
        rows.append(row)
        print(f"{name}: truth {len(gt)}  correct {hh + ph}  extra {hx + px}  ops {len(ops)}  "
              f"changes A {row['A_changes']} -> D {row['D_changes']}  "
              f"t@8s A {row['A_t8']} -> D {row['D_t8']}")

    if not rows:
        print("no parts processed")
        return
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)

    def mean(key):
        return sum(r[key] for r in rows) / n

    gt_total = sum(r["gt_features"] for r in rows)
    print(f"\nRECOGNITION on {n} synthetic plates (truth = the cuts used to build them)")
    print(f"  features correct: {sum(r['correct'] for r in rows)} of {gt_total}"
          f"   extra wrong detections: {sum(r['extra_wrong'] for r in rows)}")
    print(f"  plates fully correct: {sum(1 for r in rows if r['correct'] == r['gt_features'] and r['extra_wrong'] == 0)} of {n}")

    print(f"\nSTRATEGIES, average over {n} plates")
    head = ""
    for t in tags:
        head += f"{'t@' + t + 's':>8s}"
    print(f"  {'strategy':8s} {'changes':>8s} {'travel mm':>10s}{head}")
    for k in "ABCD":
        cols = ""
        for t in tags:
            cols += f"{mean(k + '_t' + t):8.2f}"
        print(f"  {k:8s} {mean(k + '_changes'):8.1f} {mean(k + '_travel'):10.1f}{cols}")

    def saving(a_key, b_key):
        vals = [(r[a_key] - r[b_key]) / r[a_key] * 100 for r in rows if r[a_key] > 0]
        return sum(vals) / len(vals) if vals else float("nan")

    print("\nAVERAGE PERCENT SAVED (negative = worse)")
    print(f"  tool changes  A->D {saving('A_changes', 'D_changes'):6.1f}%")
    print(f"  XY travel     A->D {saving('A_travel', 'D_travel'):6.1f}%    C->D {saving('C_travel', 'D_travel'):6.1f}%")
    for t in tags:
        print(f"  time at {t:>4s} s   A->D {saving('A_t' + t, 'D_t' + t):6.1f}%    C->D {saving('C_t' + t, 'D_t' + t):6.1f}%")
    first = tags[0]
    wins = sum(1 for r in rows if r["D_t" + first] < r["A_t" + first])
    print(f"  plates where D is faster than A even at {first} s per change: {wins} of {n}")

    def time_at_zero(r, k):      # straight-line extrapolation of the 3 s and 8 s results back to 0 s
        return r[k + "_t3"] - 3.0 * (r[k + "_t8"] - r[k + "_t3"]) / 5.0

    wins0 = sum(1 for r in rows if time_at_zero(r, "D") < time_at_zero(r, "A"))
    print(f"  plates where D is faster than A even if a tool change took 0 s: {wins0} of {n}")
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()