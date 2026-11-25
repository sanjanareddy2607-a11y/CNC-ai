# src/test_axis_flip.py   (run in the cnc environment, from the cnc-ai folder)
import sys, copy
import numpy as np
from m1_cad_reader import load_step, get_faces, face_info
from m2_graph_builder import build_graph
from m3_predict import load_model
from m4_feature_grouper import predict_probs


def as_np(p):
    return p.detach().cpu().numpy() if hasattr(p, "detach") else np.asarray(p)


def get_x(g):
    return g["x"] if isinstance(g, dict) else g.x


def with_x(g, x):
    g2 = copy.copy(g)
    if isinstance(g2, dict):
        g2["x"] = x
    else:
        g2.x = x
    return g2


def main():
    path = sys.argv[1]
    names = [line.strip() for line in open("tables/classes.txt")]
    model = load_model("results/best_gnn.pt")
    shape = load_step(path)
    _, faces = get_faces(shape)
    g = build_graph(shape)
    x0 = np.asarray(get_x(g))
    x = np.array(x0, dtype=float)
    infos = [face_info(f) for f in faces]
    cyl = [i for i, f in enumerate(infos) if f["type"] == 1]
    if not cyl:
        print("no cylinder faces")
        return
    d = np.array(infos[cyl[0]]["dir"], dtype=float)
    cols = [s for s in range(0, x.shape[1] - 2) if np.allclose(x[cyl[0], s:s + 3], d, atol=1e-3)]
    print("direction columns found at:", cols, "(expected [7])")
    s = cols[0] if cols else 7
    x2 = x.copy()
    x2[cyl, s:s + 3] *= -1.0
    p0 = as_np(predict_probs(model, g))
    p1 = as_np(predict_probs(model, with_x(g, x2.astype(x0.dtype))))
    print(f"{path}: {len(faces)} faces; flipped the axis sign of {len(cyl)} cylinder faces")
    for i in range(len(faces)):
        a, b = int(p0[i].argmax()), int(p1[i].argmax())
        flag = "" if (a == b and abs(p0[i][a] - p1[i][b]) < 0.05) else "   <-- changed"
        print(f"{i:3d} type {infos[i]['type']} orig {a:2d} {names[a]:26s} {p0[i][a]:.2f} | "
              f"flipped {b:2d} {names[b]:26s} {p1[i][b]:.2f}{flag}")


if __name__ == "__main__":
    main()