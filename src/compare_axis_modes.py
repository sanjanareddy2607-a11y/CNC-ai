# src/compare_axis_modes.py   (run from the cnc-ai folder, in the cnc environment)
import sys
import numpy as np
from m1_cad_reader import load_step, get_faces, face_info
from m2_graph_builder import build_graph
from m2c_canonical import canonical_axes
from m3_predict import load_model
from m4_feature_grouper import predict_probs, extract_features


def as_np(p):
    return p.detach().cpu().numpy() if hasattr(p, "detach") else np.asarray(p)


def main():
    path = sys.argv[1]
    names = [line.strip() for line in open("tables/classes.txt")]
    model = load_model("results/best_gnn.pt")
    shape = load_step(path)
    _, faces = get_faces(shape)
    g_raw = build_graph(shape)
    g_fix = canonical_axes(g_raw)
    p_raw, p_fix = as_np(predict_probs(model, g_raw)), as_np(predict_probs(model, g_fix))
    infos = [face_info(f) for f in faces]
    print(f"{path}: {len(faces)} faces (stock faces hidden)")
    print(" face  type radius   area | raw prediction              | axis-fixed prediction")
    for i in range(len(faces)):
        a, b = int(p_raw[i].argmax()), int(p_fix[i].argmax())
        if a == 24 and b == 24:
            continue
        mark = "   <-- differs" if a != b else ""
        print(f"{i:5d}  {infos[i]['type']}   {infos[i]['radius']:5.1f} {infos[i]['area']:7.1f} | "
              f"{names[a]:22s}{p_raw[i][a]:.2f} | {names[b]:22s}{p_fix[i][b]:.2f}{mark}")
    for tag, g, p in (("RAW", g_raw, p_raw), ("AXIS-FIXED", g_fix, p_fix)):
        print(f"\nfeatures found ({tag}):")
        for f in extract_features(faces, p, g):
            cx, cy = f["centre"][0], f["centre"][1]
            dia = f"D{f['diameter']:.1f}" if "diameter" in f else "    "
            print(f"  {f['name']:22s} conf {f['confidence']:.2f}  {dia}  centre ({cx:.0f},{cy:.0f})  faces {f['faces']}")


if __name__ == "__main__":
    main()