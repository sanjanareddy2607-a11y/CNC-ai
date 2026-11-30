# src/run_pipeline.py
import os, argparse
from m1_cad_reader import face_info
from m0_preprocess import load_and_measure, build_model_graph
from m3_predict import load_model
from m4_feature_grouper import predict_probs, extract_features, bbox_of, find_approach
from m4b_mine_signatures import signature
from m4c_validate import load_allowed
from m5_process_planner import (plan_operations, optimize_sequence, sequence_metrics,
                                order_points, RAPID_MM_MIN)
from m6_gcode_writer import write_gcode

# Tool-change times (seconds) used for the time comparison:
# 1.2 = tool-to-tool time in the DN Solutions DNM 4500 brochure; 3 = about its chip-to-chip time (3.2 s);
# 8 and 15 = slow-changer sensitivity cases.
TOOL_CHANGE_TESTS = (1.2, 3.0, 8.0, 15.0)


def review_reasons(f, infos, allowed):
    reasons = []
    if f["confidence"] < 0.90:
        reasons.append(f"low AI confidence {f['confidence']:.2f}")
    if allowed is not None:
        gi = [infos[i] for i in f["faces"]]
        sig = signature(gi, find_approach(gi))
        if f["class"] not in allowed or sig not in allowed[f["class"]]:
            reasons.append("face pattern is unusual for this feature type")
    return reasons


def pct(a, b):
    if a <= 0:
        return "n/a"
    d = (a - b) / a * 100
    return f"{d:.0f}% less" if d >= 0 else f"{-d:.0f}% MORE"


def spatial_only(ops):
    """B: keep each feature's operations together, visit features along the shortest route."""
    feats = sorted({o["feature"] for o in ops})
    pos = [next((o["x"], o["y"]) for o in ops if o["feature"] == n) for n in feats]
    order = order_points(pos, (0.0, 0.0))
    seq = []
    for i in order:
        seq += [o for o in ops if o["feature"] == feats[i]]
    return seq


def tool_grouped_found_order(ops):
    """C: finish one tool at a time, but visit positions in the order they were found."""
    rank = {"center_drill": 0, "drill": 1, "end_mill": 2}
    keys = sorted({(rank[o["tool_type"]], o["diameter"], o["tool"]) for o in ops})
    seq = []
    for _, _, t in keys:
        seq += [o for o in ops if o["tool"] == t]
    return seq


def time_at(st, tool_change_s):
    return st["cut_min"] + st["rapid_mm"] / RAPID_MM_MIN + st["tool_changes"] * tool_change_s / 60.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    ap.add_argument("--sigs", default="results/signatures.json")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    name = os.path.splitext(os.path.basename(a.step))[0]
    out = a.out or os.path.join("data", "gcode_out", name + ".nc")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    model = load_model(a.ckpt)
    allowed = load_allowed(a.sigs, 0.005) if os.path.exists(a.sigs) else None
    measured = load_and_measure(a.step)
    shape, faces, infos = measured["shape"], measured["faces"], measured["infos"]
    # Same graph the web application builds: no untested axis flip.
    g = build_model_graph(shape, faces, infos)["graph"]
    probs = predict_probs(model, g)
    feats = extract_features(faces, probs, g, infos=infos)
    for f in feats:
        f["review"] = review_reasons(f, infos, allowed)

    x0, y0, z0, x1, y1, z1 = bbox_of(faces)
    stock = {"xmin": x0, "ymin": y0, "zmin": z0, "xmax": x1, "ymax": y1, "zmax": z1}
    ops, skipped = plan_operations(feats, stock)

    strategies = [
        ("A naive: feature by feature, found order", ops),
        ("B feature order optimized, no tool grouping", spatial_only(ops)),
        ("C tool-grouped, found order", tool_grouped_found_order(ops)),
        ("D tool-grouped + shortest route (ours)", optimize_sequence(ops)),
    ]
    results = []
    for label, seq in strategies:
        # This CLI has no approval gate: it measures and writes PROPOSED programs
        # (the writer marks them "PROPOSED ONLY - NOT APPROVED FOR CUTTING").
        st = write_gcode(seq, stock, os.devnull, label, require_approval=False)
        results.append((label, sequence_metrics(seq), st))

    opt = strategies[3][1]
    s_opt = write_gcode(opt, stock, out, name + " (optimized order)", require_approval=False)
    naive_path = out.replace(".nc", "_naive.nc")
    write_gcode(ops, stock, naive_path, name + " (naive order)", require_approval=False)

    machined = {o["feature"] for o in ops}
    print(f"\nPART: {name}   faces: {len(faces)}   features found: {len(feats)}")
    print(f"stock: X{x1 - x0:.1f} x Y{y1 - y0:.1f} x Z{z1 - z0:.1f} mm")
    print("\nFEATURES")
    for n, f in enumerate(feats):
        size = ""
        if "diameter" in f:
            size += f" D{f['diameter']:.2f}"
        if "size" in f:
            size += " %.1fx%.1f" % f["size"]
        if "depth" in f:
            size += f" depth {f['depth']:.1f}"
        status = "machined" if n in machined else "SKIPPED"
        print(f"  {n:2d} {f['name']:26s} approach {str(f['approach']):5s}{size:28s} conf {f['confidence']:.2f}  -> {status}")
    if skipped:
        print("\nSKIPPED (reasons)")
        for s in skipped:
            print("  -", s)
    review = [(n, f) for n, f in enumerate(feats) if f["review"]]
    if review:
        print("\nREVIEW BEFORE CUTTING")
        for n, f in review:
            print(f"  - feature {n} ({f['name']}): " + "; ".join(f["review"]))

    print("\nSTRATEGY COMPARISON (same operations; time in minutes, rough estimate)")
    head = ""
    for s in TOOL_CHANGE_TESTS:
        head += f"{'t@' + format(s, 'g') + 's':>8s}"
    print(f"  {'strategy':46s} {'changes':>7s} {'travel mm':>10s}{head}")
    for label, m, st in results:
        cols = ""
        for s in TOOL_CHANGE_TESTS:
            cols += f"{time_at(st, s):8.2f}"
        print(f"  {label:46s} {m['tool_changes']:7d} {m['travel_mm']:10.1f}{cols}")
    mA, mD = results[0][1], results[3][1]
    print(f"\n  ours (D) vs naive (A): tool changes {pct(mA['tool_changes'], mD['tool_changes'])}, "
          f"XY travel {pct(mA['travel_mm'], mD['travel_mm'])}")
    for s in TOOL_CHANGE_TESTS:
        print(f"    time at {s:g} s per tool change: {pct(time_at(results[0][2], s), time_at(results[3][2], s))}")
    print("  (t@Xs = estimated total minutes if one tool change takes X seconds)")

    setup = out.replace(".nc", "_camotics_setup.txt")
    with open(setup, "w") as fh:
        fh.write("CAMotics setup (metric, mm)\n")
        fh.write(f"Workpiece bounds: X 0 to {x1 - x0:.3f}, Y 0 to {y1 - y0:.3f}, Z {-(z1 - z0):.3f} to 0\n")
        fh.write("Tools (shape: cylindrical):\n")
        for t in s_opt["tools"]:
            fh.write(f"  T{t['number']}: {t['type']}, diameter {t['diameter']} mm\n")
    print(f"\nwrote {out}  ({s_opt['lines']} lines)")
    print(f"wrote {naive_path}")
    print(f"wrote {setup}")


if __name__ == "__main__":
    main()