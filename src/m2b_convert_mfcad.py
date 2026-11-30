# src/m2b_convert_mfcad.py
import os, glob, time, argparse
import numpy as np
import torch
from multiprocessing import Pool, cpu_count
from m1_cad_reader import load_step
from m2_graph_builder import build_graph, to_pyg
from check_labels import labels_from_text, labels_from_occ


def work(path):
    try:
        text_labels = labels_from_text(path)
        labels = labels_from_occ(path)   # read through each face itself: always the right order
        # normalize_units=True is required for train/inference parity: the web
        # pipeline measures every part in millimetres (m0_preprocess), so the
        # training graphs must be in millimetres too.  A re-read of an
        # incompatible export would otherwise produce a graph the deployed
        # model never saw during training.
        g = build_graph(load_step(path, normalize_units=True))
        if len(labels) != g["n_faces"]:
            return path, None, False, "label count %d != faces %d" % (len(labels), g["n_faces"])
        g["y"] = np.array(labels, dtype=np.int64)
        return path, g, labels != text_labels, ""
    except Exception as e:
        return path, None, False, repr(e)


def sort_key(p):
    stem = os.path.splitext(os.path.basename(p))[0]
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\cnc-data\MFCAD_dataset\MFCAD++_dataset")
    ap.add_argument("--out", default=r"C:\cnc-data\processed_v2")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--limit", type=int, default=0, help="max files per split (0 = all)")
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    ap.add_argument("--shard", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    for split in a.splits.split(","):
        files = sorted(glob.glob(os.path.join(a.root, "step", split, "*.st*p")), key=sort_key)
        if a.limit:
            files = files[:a.limit]
        print(f"[{split}] {len(files)} files, {a.workers} workers", flush=True)
        buf, shard_id, ok, bad, differ, t0 = [], 0, 0, 0, 0, time.time()
        errors = []
        with Pool(a.workers) as pool:
            for n, (path, g, differs, err) in enumerate(pool.imap(work, files, chunksize=4), 1):
                if g is None:
                    bad += 1
                    if len(errors) < 10:
                        errors.append((os.path.basename(path), err))
                else:
                    ok += 1
                    differ += int(differs)
                    buf.append(to_pyg(g, g["y"]))
                    if len(buf) >= a.shard:
                        torch.save(buf, os.path.join(a.out, f"{split}_{shard_id:03d}.pt"))
                        shard_id += 1
                        buf = []
                if n % 2000 == 0:
                    el = time.time() - t0
                    eta = el / n * (len(files) - n)
                    print(f"  {n}/{len(files)}  ok={ok} skipped={bad} order_differs={differ}  "
                          f"elapsed={el/60:.1f} min  ETA={eta/60:.1f} min", flush=True)
        if buf:
            torch.save(buf, os.path.join(a.out, f"{split}_{shard_id:03d}.pt"))
        print(f"[{split}] done: ok={ok} skipped={bad} time={(time.time()-t0)/60:.1f} min")
        print(f"[{split}] files whose label order differed from the file text order: {differ} "
              f"(these were handled correctly)")
        for name, err in errors:
            print("   skipped example:", name, err)


if __name__ == "__main__":
    main()