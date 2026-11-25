# src/plot_confusion_matrix.py
import os, sys
if sys.platform == "win32":
    dll_dir = r"C:\Users\sanja\anaconda3\envs\cnc\Library\bin"
    if os.path.isdir(dll_dir):
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(dll_dir)
        os.environ["PATH"] = dll_dir + ";" + os.environ.get("PATH", "")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    csv_path = "results/colab_full/GOOGLE DRIVE FULL/full/gnn_confusion.csv"
    classes_path = "tables/classes.txt"
    out_path = "results/figures/gnn_confusion_matrix.png"
    
    classes = [line.strip().split(" ", 1)[1] if " " in line.strip() else line.strip() 
               for line in open(classes_path)]
    cm = np.loadtxt(csv_path, delimiter=",")
    
    # Normalize by row (true class support)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_norm = cm / row_sums

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Normalized Recall per Class")

    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)

    ax.set_xlabel("Predicted Class", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Class", fontsize=10, fontweight="bold")
    ax.set_title("GNN Confusion Matrix on MFCAD++ Test Split (Normalized)", fontsize=12, pad=15)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix figure to {out_path}")

if __name__ == "__main__":
    main()
