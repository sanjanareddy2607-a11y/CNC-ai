# src/check_axis_signs.py   (run in the cnc environment, from the cnc-ai folder)
import os, sys, glob
from collections import Counter
from m1_cad_reader import load_step, get_faces, face_info


def main():
    root = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    files = sorted(glob.glob(os.path.join(root, "*.step")))[:n]
    c, total, bad = Counter(), 0, 0
    for p in files:
        try:
            _, faces = get_faces(load_step(p))
        except Exception:
            bad += 1
            continue
        for f in faces:
            info = face_info(f)
            if info["type"] != 1:
                continue
            d = info["dir"]
            ax = max(range(3), key=lambda i: abs(d[i]))
            c["XYZ"[ax] + ("+" if d[ax] > 0 else "-")] += 1
            total += 1
    print(f"{root}: {len(files)} files ({bad} unreadable), {total} cylinder faces")
    for k in ["X+", "X-", "Y+", "Y-", "Z+", "Z-"]:
        print(f"  axis {k}: {c[k]:6d}  ({100.0 * c[k] / max(total, 1):5.1f}%)")


if __name__ == "__main__":
    main()