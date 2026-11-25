# src/m4c_validate.py
import os, glob, json, argparse, time
from collections import defaultdict
import numpy as np
from sklearn.metrics import f1_score
from m1_cad_reader import load_step, get_faces, face_info
from m2_graph_builder import build_graph
from m3_predict import load_model, NAMES
from m4_feature_grouper import predict_probs, group_faces, find_approach, STOCK
from m4b_mine_signatures import signature
from check_labels import labels_from_occ


def load_allowed(path, min_frac):
    data = json.load(open(path))
    allowed = {}
    for c, d in data.items():
        tot = d["total"]
        allowed[int(c)] = {tuple(s) for s, k in d["signatures"] if k / tot >= min_frac}
    return allowed


def revalidate(pred, probs, infos, g, allowed, min_alt_prob, max_orig_conf, allow_pairs):
    new = pred.copy()
    groups = group_faces(pred, g)
    flagged, records = [], []
    for label, comp in groups:
        gi = [infos[i] for i in comp]
        sig = signature(gi, find_approach(gi))
        if label in allowed and sig in allowed[label]:
            continue                                   # pattern fits its class: keep
        flagged.append(comp)
        scores = probs[comp].mean(0)                   # the AI's average belief over the group
        if scores[label] > max_orig_conf:
            continue                                   # the AI is confident: leave it alone
        for c in np.argsort(-scores):
            c = int(c)
            if c == label or c == STOCK or c not in allowed:
                continue
            if scores[c] < min_alt_prob:
                break
            if allow_pairs is not None and (label, c) not in allow_pairs:
                continue
            if sig in allowed[c]:
                new[comp] = c
                records.append((comp, label, c))
                break
    return new, len(groups), flagged, records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"C:\cnc-data\MFCAD_dataset\MFCAD++_dataset")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--offset", type=int, default=0, help="0..3 picks different, non-overlapping samples")
    ap.add_argument("--ckpt", default="results/best_gnn.pt")
    ap.add_argument("--sigs", default="results/signatures.json")
    ap.add_argument("--min-frac", type=float, default=0.005)
    ap.add_argument("--min-alt-prob", type=float, default=0.10)
    ap.add_argument("--max-orig-conf", type=float, default=1.01,
                    help="only relabel when the AI's belief in its own label is below this")
    ap.add_argument("--learn", default="", help="write the helpful class transitions to this json file")
    ap.add_argument("--min-net", type=int, default=3, help="a transition must fix at least this many more faces than it breaks")
    ap.add_argument("--allow", default="", help="only apply the transitions listed in this json file")
    ap.add_argument("--final", action="store_true",
                    help="required to run on the test split (do this only once, at the very end)")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("Test split is reserved for the final run. Use --split val while developing, "
                         "or add --final when you are completely done tuning.")
    if a.split == "test" and a.learn:
        raise SystemExit("Never learn rules from the test split.")

    model = load_model(a.ckpt)
    allowed = load_allowed(a.sigs, a.min_frac)
    allow_pairs = {tuple(x) for x in json.load(open(a.allow))} if a.allow else None

    files = sorted(glob.glob(os.path.join(a.root, "step", a.split, "*.st*p")))
    if a.limit:
        stride = max(1, len(files) // a.limit)
        if a.offset >= stride:
            print(f"note: offset {a.offset} is too large for stride {stride}; using {a.offset % stride}")
        files = files[a.offset % stride::stride][:a.limit]
    print(f"split={a.split} offset={a.offset} files={len(files)} min_frac={a.min_frac} "
          f"min_alt_prob={a.min_alt_prob} max_orig_conf={a.max_orig_conf} "
          f"allow={'yes (%d transitions)' % len(allow_pairs) if allow_pairs is not None else 'all'}", flush=True)

    yt, yb, ya = [], [], []
    trans = defaultdict(lambda: [0, 0, 0])             # (from, to) -> groups, fixed, broken
    n_groups = n_flag = n_rel = bad = flag_faces = flag_wrong = 0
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
            new, ng, flagged, records = revalidate(pred, probs, infos, g, allowed,
                                                   a.min_alt_prob, a.max_orig_conf, allow_pairs)
        except Exception:
            bad += 1
            continue
        yt.append(truth); yb.append(pred); ya.append(new)
        n_groups += ng; n_flag += len(flagged); n_rel += len(records)
        for comp in flagged:
            flag_faces += len(comp)
            flag_wrong += int((pred[comp] != truth[comp]).sum())
        for comp, fr, to in records:
            t = truth[comp]
            tr = trans[(fr, to)]
            tr[0] += 1
            tr[1] += int(((t != fr) & (t == to)).sum())
            tr[2] += int(((t == fr) & (t != to)).sum())
        if n % 250 == 0:
            print(f"  {n}/{len(files)}  skipped={bad}  {(time.time()-t0)/60:.1f} min", flush=True)

    yt, yb, ya = np.concatenate(yt), np.concatenate(yb), np.concatenate(ya)
    fixed = int(((yb != yt) & (ya == yt)).sum())
    broken = int(((yb == yt) & (ya != yt)).sum())
    wrong = int((yb != yt).sum())
    lines = [
        f"files used: {len(files) - bad}  (skipped {bad})   faces: {len(yt)}",
        f"groups: {n_groups}  flagged (pattern did not fit): {n_flag}  relabeled: {n_rel}",
        f"face accuracy   before: {(yb == yt).mean():.4f}   after: {(ya == yt).mean():.4f}",
        f"macro-F1        before: {f1_score(yt, yb, average='macro'):.4f}   after: {f1_score(yt, ya, average='macro'):.4f}",
        f"faces fixed (wrong -> right): {fixed}   faces broken (right -> wrong): {broken}   net: {fixed - broken}",
        "",
        "FLAGGING (using the step to warn a human instead of fixing):",
        f"  flagged groups: {n_flag} ({n_flag / max(n_groups, 1) * 100:.1f}% of groups), faces inside them: {flag_faces}",
        f"  wrong faces inside flagged groups: {flag_wrong} = {flag_wrong / max(flag_faces, 1) * 100:.1f}% "
        f"(overall error rate: {wrong / len(yt) * 100:.2f}%)",
        f"  flagged groups contain {flag_wrong / max(wrong, 1) * 100:.1f}% of all wrong faces",
        "",
        "relabeling transitions (from -> to): groups, fixed, broken, net",
    ]
    ranked = sorted(trans.items(), key=lambda kv: -(kv[1][1] - kv[1][2]))
    for (fr, to), (ng_, f_, b_) in ranked[:30]:
        lines.append(f"   {fr:2d} {NAMES[fr]:22s} -> {to:2d} {NAMES[to]:22s}  groups {ng_:3d}  fixed {f_:4d}  broken {b_:4d}  net {f_ - b_:4d}")
    text = "\n".join(lines)
    print("\n" + text)

    if a.learn:
        keep = [[fr, to] for (fr, to), (ng_, f_, b_) in trans.items() if f_ - b_ >= a.min_net]
        os.makedirs(os.path.dirname(a.learn) or ".", exist_ok=True)
        json.dump(keep, open(a.learn, "w"))
        print(f"\nkept {len(keep)} helpful transitions -> {a.learn}")

    os.makedirs("results", exist_ok=True)
    out = (f"results/validation_{a.split}_off{a.offset}_frac{a.min_frac}_prob{a.min_alt_prob}"
           f"_conf{a.max_orig_conf}{'_allow' if allow_pairs is not None else ''}.txt")
    with open(out, "w") as f:
        f.write(text)
    print("saved", out)


if __name__ == "__main__":
    main()