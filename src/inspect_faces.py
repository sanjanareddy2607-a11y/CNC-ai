# src/inspect_faces.py   (run in the cnc environment, from the cnc-ai folder)
import sys
import numpy as np
from m1_cad_reader import load_step, get_faces, face_info
from m2_graph_builder import build_graph
from m2c_canonical import canonical_axes
from m3_predict import load_model
from m4_feature_grouper import predict_probs


def main():
    path = sys.argv[1]
    names = [line.strip() for line in open("tables/classes.txt")]
    model = load_model("results/best_gnn.pt")
    shape = load_step(path)
    _, faces = get_faces(shape)
    g = canonical_axes(build_graph(shape))
    probs = predict_probs(model, g)
    p = probs.detach().cpu().numpy() if hasattr(probs, "detach") else np.asarray(probs)
    print(f"{path}: {len(faces)} faces")
    for i, f in enumerate(faces):
        k = int(p[i].argmax())
        print(f"{i:3d} pred {k:2d} {names[k]:30s} conf {p[i][k]:.2f} | {face_info(f)}")


if __name__ == "__main__":
    main()