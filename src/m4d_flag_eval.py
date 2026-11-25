# src/m4d_flag_eval.py
import os, glob, argparse, time
import numpy as np
from m1_cad_reader import load_step, get_faces, face_info
from m2_graph_builder import build_graph
from m3_predict import load_model
from m4_feature_grouper import predict_probs, group_faces, find_approach
from m4b_mine_signatures import signature
from m4c_validate import load_allowed
from check_labels import labels_from_occ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\cnc-data\MFCAD_dataset\MFCAD++_dataset")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--offset", type=int, default=1)
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    ap.add_argument("--sigs", default="results/signatures.json")
    ap.add_argument("--min-frac", type=float, default=0.005)
    ap.add_argument("--final", action="store_true",
                    help="required for the test split (use once, at the very end)")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("Test split is reserved for the final run. Use --split val, or add --final.")

    model = load_model(a.ckpt)
    allowed = load_allowed(a.sigs, a.min_frac)
    files = sorted(glob.glob(os.path.join(a.root, "step", a.split, "*.st*p")))
    if a.limit:
        stride = max(1, len(files) // a.limit)
        files = files[a.offset % stride::stride][:a.limit]
    print(f"split={a.split} offset={a.offset} files={len(files)}", flush=True)

    recs, total_faces, total_wrong, bad, t0 = [], 0, 0, 0, time.time()
    for n, path in enumerate(files, 1):
        try:
            shape = load_step(path)
            _, faces = get_faces(shape)
            g = build_graph(shape)
            truth = np.array(labels_from_occ(path))
            probs = predict_probs(model, g)
            pred = probs.argmax(1)
            infos = [face_info(f) for f in faces]
            total_faces += len(truth)
            total_wrong += int((pred != truth).sum())
            for label, comp in group_faces(pred, g):
                gi = [infos[i] for i in comp]
                sig = signature(gi, find_approach(gi))
                fits = label in allowed and sig in allowed[label]
                recs.append((len(comp), int((pred[comp] != truth[comp]).sum()),
                             0 if fits else 1, float(probs[comp, label].mean())))
        except Exception:
            bad += 1
        if n % 250 == 0:
            print(f"  {n}/{len(files)}  skipped={bad}  {(time.time()-t0)/60:.1f} min", flush=True)

    R = np.array(recs, dtype=float)
    nf, nw, sf, conf = R[:, 0], R[:, 1], R[:, 2].astype(bool), R[:, 3]
    sig_faces = nf[sf].sum()
    order = np.argsort(conf)                       # least confident groups first
    k = int(np.searchsorted(np.cumsum(nf[order]), sig_faces)) + 1
    cmask = np.zeros(len(nf), bool)
    cmask[order[:k]] = True                        # same number of faces as the geometry flag

    def line(name, m):
        faces, wrong = nf[m].sum(), nw[m].sum()
        return (f"{name:46s} groups {int(m.sum()):5d}  faces {int(faces):5d} ({faces / total_faces * 100:.1f}% of all)  "
                f"wrong inside {int(wrong):4d} ({wrong / max(faces, 1) * 100:.1f}%)  "
                f"catches {wrong / max(total_wrong, 1) * 100:.1f}% of all errors")

    lines = [
        f"files used: {len(files) - bad}   faces: {total_faces}   wrong faces: {total_wrong} "
        f"({total_wrong / total_faces * 100:.2f}%)",
        f"wrong faces that sit inside predicted-feature groups: {int(nw.sum())} "
        f"({nw.sum() / max(total_wrong, 1) * 100:.1f}% of all errors; the rest were called Stock and cannot be flagged this way)",
        "",
        line("A. geometry check (signature mismatch)", sf),
        line("B. least confident groups (same #faces as A)", cmask),
        line("C. flagged by both A and B", sf & cmask),
        line("D. flagged by A or B (union)", sf | cmask),
        f"random flagging of the same number of faces as A would catch about {sig_faces / total_faces * 100:.1f}% of errors",
    ]
    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs("results", exist_ok=True)
    out = f"results/flag_eval_{a.split}_off{a.offset}.txt"
    open(out, "w").write(text)
    print("\nsaved", out)


if __name__ == "__main__":
    main()