# src/diag_groups.py   (READ-ONLY DIAGNOSTIC, UNTESTED. Changes no other file.)
import os, glob, json, argparse
from m1_cad_reader import load_step, get_faces, face_info
from m2_graph_builder import build_graph
from m2c_canonical import canonical_axes
from m3_predict import load_model, NAMES
from m4_feature_grouper import predict_probs, group_faces, cylinder_axis, make_feature, HOLE_CLASSES
from m4c_validate import load_allowed
from run_pipeline import review_reasons


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def axis_clusters(cyls):
    """cyls: list of (face index, (point, direction, radius)). Returns list of clusters (same axis line)."""
    clusters = []
    for idx, (p, d, r) in cyls:
        for c in clusters:
            v = (p[0] - c["p"][0], p[1] - c["p"][1], p[2] - c["p"][2])
            t = dot(v, c["d"])
            perp = (v[0] - t * c["d"][0], v[1] - t * c["d"][1], v[2] - t * c["d"][2])
            if abs(dot(d, c["d"])) > 0.99 and dot(perp, perp) ** 0.5 < 0.05:
                c["ids"].append(idx)
                break
        else:
            clusters.append({"p": p, "d": d, "r": r, "ids": [idx]})
    return clusters


def analyse_group(label, comp, faces, infos):
    cyls = []
    for i in comp:
        ax = cylinder_axis(faces[i])
        if ax is not None:
            cyls.append((i, ax))
    clusters = axis_clusters(cyls)
    n_axes = len(clusters)
    same_dir = bool(cyls) and all(dot(ax[1], cyls[0][1][1]) > 0.99 for _, ax in cyls)
    floors = 0
    if cyls:
        d0 = cyls[0][1][1]
        floors = sum(1 for i in comp if infos[i]["type"] == 0 and abs(dot(infos[i]["dir"], d0)) > 0.99)
    rule = bool(label not in HOLE_CLASSES and n_axes >= 2 and same_dir and floors >= 1)
    radii = sorted(round(c["r"], 1) for c in clusters)
    return {"n_cyl": len(cyls), "n_axes": n_axes, "same_dir": same_dir, "floors": floors,
            "rule": rule, "radii": radii}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    ap.add_argument("--sigs", default="results/signatures.json")
    ap.add_argument("--only", default="", help="only parts whose name starts with this text")
    a = ap.parse_args()

    model = load_model(a.ckpt)
    allowed = load_allowed(a.sigs, 0.005) if os.path.exists(a.sigs) else None
    summary = {}
    for step in sorted(glob.glob(os.path.join(a.dir, "*.step"))):
        name = os.path.splitext(os.path.basename(step))[0]
        if a.only and not name.startswith(a.only):
            continue
        cat = json.load(open(step[:-5] + ".json"))["category"]
        shape = load_step(step)
        _, faces = get_faces(shape)
        infos = [face_info(f) for f in faces]
        g = canonical_axes(build_graph(shape))
        probs = predict_probs(model, g)
        pred = probs.argmax(1)
        s = summary.setdefault(cat, {"parts": 0, "oring_groups": 0, "rule_hits": 0, "rule_hits_oring": 0})
        s["parts"] += 1
        for label, comp in group_faces(pred, g):
            an = analyse_group(label, comp, faces, infos)
            if label == 11:
                s["oring_groups"] += 1
            if an["rule"]:
                s["rule_hits"] += 1
                if label == 11:
                    s["rule_hits_oring"] += 1
            if label == 11 or an["rule"]:
                try:
                    f = make_feature(label, comp, False, faces, probs)
                    flagged = bool(review_reasons(f, infos, allowed))
                    conf = f["confidence"]
                except Exception as e:
                    flagged, conf = "n/a", float("nan")
                print(f"{name:17s} {NAMES[label]:16s} faces={len(comp):2d} cyl={an['n_cyl']} axes={an['n_axes']} "
                      f"same_dir={an['same_dir']} floors={an['floors']} radii={an['radii']} "
                      f"conf={conf:.2f} flagged={flagged} RULE={an['rule']}")

    print("\n==== SUMMARY BY CATEGORY (rule = >=2 axes, same direction, a floor, label not hole) ====")
    for cat, s in sorted(summary.items()):
        print(f"  {cat:15s} parts={s['parts']:3d}  O-ring groups={s['oring_groups']:3d}  "
              f"rule hits={s['rule_hits']:3d}  (of which labelled O-ring: {s['rule_hits_oring']})")


if __name__ == "__main__":
    main()