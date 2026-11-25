# src/m3_predict.py
import sys
import torch
from m1_cad_reader import load_step, get_faces, face_info, SURFACE_NAMES
from m2_graph_builder import build_graph, to_pyg
from m3_gnn_model import FaceGNN

try:
    NAMES = [l.strip().split(" ", 1)[1] for l in open("tables/classes.txt") if l.strip()]
except Exception:
    NAMES = [str(i) for i in range(25)]


def load_model(ckpt):
    m = FaceGNN(n_classes=25)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m.eval()
    return m


def predict_faces(model, g):
    data = to_pyg(g)
    with torch.no_grad():
        prob = torch.softmax(model(data), 1)
    return prob.argmax(1).numpy(), prob.max(1).values.numpy()


if __name__ == "__main__":
    ckpt, paths = sys.argv[1], sys.argv[2:]
    model = load_model(ckpt)
    for path in paths:
        shape = load_step(path)
        _, faces = get_faces(shape)
        g = build_graph(shape)
        pred, conf = predict_faces(model, g)
        print("\nFILE:", path)
        for i, f in enumerate(faces):
            info = face_info(f)
            print(f"  face {i:2d}  {SURFACE_NAMES[info['type']]:9s} area={info['area']:8.1f}  "
                  f"-> class {pred[i]:2d} {NAMES[pred[i]]}  (confidence {conf[i]:.2f})")
        try:
            from check_labels import labels_from_occ
            truth = labels_from_occ(path)
            correct = sum(int(a == b) for a, b in zip(truth, pred))
            print(f"  accuracy on this file: {correct}/{len(truth)}")
        except Exception:
            pass