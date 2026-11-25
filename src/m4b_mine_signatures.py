# src/m4b_mine_signatures.py
import os, glob, json, argparse, time
from collections import Counter, defaultdict
import numpy as np
from m1_cad_reader import load_step, get_faces, face_info
from m2_graph_builder import build_graph
from m4_feature_grouper import group_faces, find_approach, NAMES
from check_labels import labels_from_occ


def signature(infos, approach):
    n = len(infos)
    planes = sum(1 for i in infos if i["type"] == 0)
    cyls = sum(1 for i in infos if i["type"] == 1)
    return (n, planes, cyls, n - planes - cyls, approach or "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\cnc-data\MFCAD_dataset\MFCAD++_dataset")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=2000, help="number of files to use")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.root, "step", a.split, "*.st*p")))
    stride = max(1, len(files) // a.limit)
    files = files[::stride][:a.limit]
    print(f"using {len(files)} files from {a.split}", flush=True)

    sigs = defaultdict(Counter)
    t0, bad = time.time(), 0
    for n, path in enumerate(files, 1):
        try:
            shape = load_step(path)
            _, faces = get_faces(shape)
            g = build_graph(shape)
            labels = np.array(labels_from_occ(path))
            infos = [face_info(f) for f in faces]
            for label, comp in group_faces(labels, g):
                sig = signature([infos[i] for i in comp], find_approach([infos[i] for i in comp]))
                sigs[label][sig] += 1
        except Exception as e:
            bad += 1
        if n % 250 == 0:
            print(f"  {n}/{len(files)}  skipped={bad}  {(time.time()-t0)/60:.1f} min", flush=True)

    os.makedirs(a.out, exist_ok=True)
    lines, out = [], {}
    for c in sorted(sigs):
        total = sum(sigs[c].values())
        lines.append(f"class {c} {NAMES[c]}: {total} groups, {len(sigs[c])} different signatures")
        out[c] = {"name": NAMES[c], "total": total,
                  "signatures": [[list(s), k] for s, k in sigs[c].most_common()]}
        for s, k in sigs[c].most_common(6):
            lines.append(f"   {k/total*100:5.1f}%  faces={s[0]} planes={s[1]} cyl={s[2]} other={s[3]} approach={s[4]}")
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(a.out, "signatures.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(a.out, "signatures.json"), "w") as f:
        json.dump(out, f)
    print("\nsaved results\\signatures.txt and results\\signatures.json")


if __name__ == "__main__":
    main()