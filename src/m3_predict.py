# src/m3_predict.py
import sys

import torch

from m1_cad_reader import SURFACE_NAMES, face_info, get_faces, load_step
from m2_graph_builder import build_graph, to_pyg
from m2d_frame import ENCODING_STOCK, ENCODING_WORLD, encode_graph
from m3_gnn_model import FaceGNN

try:
    NAMES = [l.strip().split(" ", 1)[1] for l in open("tables/classes.txt") if l.strip()]
except Exception:
    NAMES = [str(i) for i in range(25)]


def load_model(ckpt):
    """Loads a checkpoint and the information needed to run it correctly.

    Two formats are accepted:
      * legacy: a plain state_dict (the checkpoint shipped as results/best_gnn.pt)
      * bundle: {"state_dict", "encoding", "hidden", "classes", "temperature", ...}

    The encoding travels with the weights, so a model trained on the
    frame-invariant face vector can never be fed the world-coordinate vector by
    accident.  Legacy checkpoints keep encoding="world" and temperature=1.0,
    which reproduces the old behaviour exactly.
    """
    obj = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj:
        meta, state = obj, obj["state_dict"]
    else:
        meta, state = {}, obj
    model = FaceGNN(hidden=int(meta.get("hidden", 128)),
                    n_classes=int(meta.get("classes", 25)))
    model.load_state_dict(state)
    model.eval()
    model.encoding = meta.get("encoding", ENCODING_WORLD)
    model.temperature = float(meta.get("temperature", 1.0) or 1.0)
    model.checkpoint_meta = meta
    return model


def model_inputs(model, g):
    """Graph dict -> PyG data with the encoding this checkpoint was trained on."""
    encoding = getattr(model, "encoding", ENCODING_WORLD)
    if encoding == ENCODING_WORLD:
        return to_pyg(g)
    return to_pyg(encode_graph(g, encoding=encoding))


def predict_probs(model, g, temperature=None):
    """Softmax probabilities, divided by the checkpoint's calibration temperature."""
    with torch.no_grad():
        logits = model(model_inputs(model, g))
    t = float(getattr(model, "temperature", 1.0) if temperature is None else temperature)
    return torch.softmax(logits / max(t, 1e-6), 1).numpy()


def predict_faces(model, g):
    probs = predict_probs(model, g)
    return probs.argmax(1), probs.max(1)


if __name__ == "__main__":
    ckpt, paths = sys.argv[1], sys.argv[2:]
    model = load_model(ckpt)
    print("checkpoint encoding:", getattr(model, "encoding", ENCODING_WORLD),
          " temperature:", getattr(model, "temperature", 1.0))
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
