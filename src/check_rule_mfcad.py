# src/check_rule_mfcad.py   (READ-ONLY CHECK, UNTESTED. Changes no other file.)
import os, glob, argparse, time
from collections import defaultdict, Counter
import numpy as np
from m1_cad_reader import load_step, get_faces, face_info
from m2_graph_builder import build_graph
from m3_predict import load_model, NAMES
from m4_feature_grouper import predict_probs, group_faces, HOLE_CLASSES
from check_labels import labels_from_occ
from diag_groups import analyse_group


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\cnc-data\MFCAD_dataset\MFCAD++_dataset")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--offset", type=int, default=1)
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    a = ap.parse_args()
    if a.split != "val":
        raise SystemExit("This check is for the validation split only.")

    model = load_model(a.ckpt)
    files = sorted(glob.glob(os.path.join(a.root, "step", a.split, "*.st*p")))
    if a.limit:
        stride = max(1, len(files) // a.limit)
        files = files[a.offset % stride::stride][:a.limit]
    print(f"split={a.split} offset={a.offset} files={len(files)}", flush=True)

    stats = {"model": defaultdict(Counter), "truth": defaultdict(Counter)}
    examples = []
    total_faces = total_wrong = bad = 0
    t0 = time.time()
    for n, path in enumerate(files, 1):
        try:
            shape = load_step(path)
            _, faces = get_faces(shape)
            g = build_graph(shape)
            truth = np.array(labels_from_occ(path))
            probs = predict_probs(model, g)
            pred = probs.argmax(1)
            infos = [face_info(f) for f in faces]
            local = []
            for source, lab in (("model", pred), ("truth", truth)):
                for label, comp in group_faces(lab, g):
                    an = analyse_group(label, comp, faces, infos)
                    local.append((source, label, comp, an))
            nfaces, nwrong = len(truth), int((pred != truth).sum())
        except Exception:
            bad += 1
            continue
        total_faces += nfaces
        total_wrong += nwrong
        for source, label, comp, an in local:
            s = stats[source][label]
            s["groups"] += 1
            if an["n_axes"] >= 2:
                s["multi_axis"] += 1
            if an["rule"]:
                s["hits"] += 1
                if source == "model":
                    t = [int(x) for x in truth[comp]]
                    if all(x in HOLE_CLASSES for x in t):
                        s["hit_truth_all_hole"] += 1
                    elif any(x in HOLE_CLASSES for x in t):
                        s["hit_truth_some_hole"] += 1
                    if all(x == label for x in t):
                        s["hit_group_correct"] += 1
                    if len(examples) < 40:
                        examples.append(f"  {os.path.basename(path):28s} model says {NAMES[label]:20s} "
                                        f"faces={len(comp)} axes={an['n_axes']} true labels in group: "
                                        f"{dict(Counter(NAMES[x] for x in t))}")
        if n % 250 == 0:
            print(f"  {n}/{len(files)}  skipped={bad}  {(time.time() - t0) / 60:.1f} min", flush=True)

    print(f"\nCONSISTENCY: files used {len(files) - bad} (skipped {bad}), faces {total_faces}, "
          f"wrong faces {total_wrong}   (expected about 60403 faces and 734 wrong for the default sample)")
    for source in ("model", "truth"):
        print(f"\n---- groups built from the {source.upper()} labels ----")
        print(f"{'class':26s} {'groups':>7s} {'>=2 axes':>9s} {'RULE hits':>10s}")
        for label in sorted(stats[source]):
            s = stats[source][label]
            note = "   (hole class: rule does not apply)" if label in HOLE_CLASSES else ""
            print(f"{label:2d} {NAMES[label]:23s} {s['groups']:7d} {s['multi_axis']:9d} {s['hits']:10d}{note}")

    m = stats["model"]
    hits = sum(m[l]["hits"] for l in m)
    print(f"\nRULE HITS ON MODEL LABELS: {hits}")
    print(f"  all faces in the group truly hole classes (rule would help): {sum(m[l]['hit_truth_all_hole'] for l in m)}")
    print(f"  some faces truly hole classes:                               {sum(m[l]['hit_truth_some_hole'] for l in m)}")
    print(f"  group already correctly labelled (rule would BREAK it):      {sum(m[l]['hit_group_correct'] for l in m)}")
    print(f"RULE HITS ON TRUE-LABEL GROUPS (false alarms from geometry alone): "
          f"{sum(stats['truth'][l]['hits'] for l in stats['truth'])}")
    print("\nFIRST EXAMPLES OF HITS ON MODEL LABELS:")
    for e in examples:
        print(e)


if __name__ == "__main__":
    main()