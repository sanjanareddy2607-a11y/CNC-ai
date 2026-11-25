# src/make_graph_figure.py
import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

if sys.platform == "win32":
    dll_dir = r"C:\Users\sanja\anaconda3\envs\cnc\Library\bin"
    if os.path.isdir(dll_dir):
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(dll_dir)
        os.environ["PATH"] = dll_dir + ";" + os.environ.get("PATH", "")

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from m1_cad_reader import load_step, get_faces
from m2_graph_builder import build_graph
from m2c_canonical import canonical_axes
from m3_predict import load_model
from m4_feature_grouper import predict_probs


def main():
    step_path = os.path.join("data", "raw", "part6_plate.step")
    ckpt_path = os.path.join("results", "best_gnn.pt")
    classes_path = os.path.join("tables", "classes.txt")
    out_path = os.path.join("results", "figures", "graph_example.png")

    class_names = [line.strip().split(" ", 1)[1] if " " in line.strip() else line.strip()
                   for line in open(classes_path)]

    shape = load_step(step_path)
    _, faces = get_faces(shape)
    g_raw = build_graph(shape)
    g = canonical_axes(g_raw)

    model = load_model(ckpt_path)
    probs = predict_probs(model, g)
    preds = probs.argmax(axis=1)

    ei = np.asarray(g["edge_index"])
    ea = np.asarray(g["edge_attr"])

    G = nx.Graph()
    for i in range(len(faces)):
        c_idx = int(preds[i])
        G.add_node(i, pred=c_idx, name=class_names[c_idx])

    # Distinct edge categories: 0=convex, 1=concave, 2=smooth
    for k in range(ei.shape[1]):
        u, v = int(ei[0, k]), int(ei[1, k])
        if u < v:
            c_type = int(ea[k, :3].argmax())
            G.add_edge(u, v, conv=c_type)

    # Color palette for node classes
    palette = {
        24: "#d9d9d9",  # Stock (light gray)
        1:  "#1f77b4",  # Through hole (blue)
        12: "#ff7f0e",  # Blind hole (orange)
        14: "#2ca02c",  # Rectangular pocket (green)
        11: "#d62728",  # O-ring (red)
    }
    node_colors = [palette.get(G.nodes[n]["pred"], "#9467bd") for n in G.nodes()]

    # Edge colors: convex = steelblue, concave = crimson, smooth = seagreen
    edge_color_map = {0: "#4682b4", 1: "#dc143c", 2: "#2e8b57"}
    edge_style_map = {0: "-", 1: "-", 2: "--"}
    edge_colors = [edge_color_map.get(G.edges[e]["conv"], "#888888") for e in G.edges()]
    edge_styles = [edge_style_map.get(G.edges[e]["conv"], "-") for e in G.edges()]

    fig, ax = plt.subplots(figsize=(13, 9))
    pos = nx.spring_layout(G, seed=42, k=0.55)

    # Draw nodes and edges
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=650, edgecolors="black", linewidths=1.2, ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=2.0, alpha=0.85, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=9, font_family="sans-serif", font_weight="bold", ax=ax)

    # Build legend
    classes_present = sorted(list({G.nodes[n]["pred"] for n in G.nodes()}))
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", label=f"{class_names[c]} (Class {c})",
               markerfacecolor=palette.get(c, "#9467bd"), markeredgecolor="black", markersize=11)
        for c in classes_present
    ]
    legend_elements.append(Line2D([0], [0], color="none", label=""))
    legend_elements.append(Line2D([0], [0], color="#4682b4", lw=2.5, label="Convex Edge"))
    legend_elements.append(Line2D([0], [0], color="#dc143c", lw=2.5, label="Concave Edge"))
    legend_elements.append(Line2D([0], [0], color="#2e8b57", lw=2.5, linestyle="--", label="Smooth Edge"))

    ax.legend(handles=legend_elements, loc="upper right", framealpha=0.95, fontsize=9, title="Graph Legend", title_fontsize=10)
    ax.set_title("Face Adjacency Graph (AAG) with Predicted Class Nodes: data/raw/part6_plate.step", fontsize=12, pad=12, fontweight="bold")
    ax.axis("off")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved graph visualization to {out_path}")


if __name__ == "__main__":
    main()
