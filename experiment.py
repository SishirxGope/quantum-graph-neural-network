"""
experiment.py — main experiment for Project 16 (Quantum Graph Neural Network)
==============================================================================

Train a QGNN to distinguish a 6-cycle (C6) from two triangles (2xK3) - identical degree
sequences, so only structure separates them - and compare
to a structure-blind baseline that sees only the node degrees.

Figures:
  fig1_graph_circuit.png  — an example graph and its corresponding circuit
  fig2_training.png       — training accuracy vs epoch (QGNN vs baseline)
  fig3_examples.png       — example graphs with QGNN predictions
  fig4_comparison.png     — test accuracy: QGNN vs degree-only baseline

Run:  python experiment.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from qgnn import random_graphs, QGNN

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0
N_NODES = 6
N_LAYERS = 4

graphs, labels = random_graphs(n_nodes=N_NODES, n_samples=120, seed=SEED)
n_tr = 84
g_tr, y_tr = graphs[:n_tr], labels[:n_tr]
g_te, y_te = graphs[n_tr:], labels[n_tr:]


def node_positions(n):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 4
    return np.c_[np.cos(ang), np.sin(ang)]


def draw_graph(ax, edges, degrees, title):
    pos = node_positions(N_NODES)
    for (i, j) in edges:
        ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]], "k-", lw=2, zorder=1)
    ax.scatter(pos[:, 0], pos[:, 1], s=600, c="#1f77b4", zorder=2, edgecolors="k")
    for i in range(N_NODES):
        ax.text(pos[i, 0], pos[i, 1], str(i), ha="center", va="center",
                color="white", fontweight="bold", zorder=3)
    ax.set_title(title, fontsize=10); ax.axis("equal"); ax.axis("off")


def main():
    print("Training QGNN (edges -> entangling gates)...")
    model = QGNN(g_tr, n_nodes=N_NODES, n_layers=N_LAYERS, seed=SEED)
    hist = model.train(y_tr, epochs=45, lr=0.1)
    train_acc = model.accuracy(y_tr)

    # test QGNN
    test_model = QGNN(g_te, n_nodes=N_NODES, n_layers=N_LAYERS, seed=SEED)
    test_model.theta, test_model.phi = model.theta, model.phi
    test_model.w, test_model.b = model.w, model.b
    qgnn_test_acc = test_model.accuracy(y_te)
    print(f"  QGNN  train {train_acc:.3f}  test {qgnn_test_acc:.3f}")

    # structure-blind baseline: logistic regression on the sorted degree sequence
    Xtr = np.array([sorted(d) for (_, d) in g_tr])
    Xte = np.array([sorted(d) for (_, d) in g_te])
    base = LogisticRegression(max_iter=1000).fit(Xtr, y_tr)
    base_acc = accuracy_score(y_te, base.predict(Xte))
    # richer blind baseline: total edge count too
    Xtr2 = np.c_[Xtr, Xtr.sum(1)]; Xte2 = np.c_[Xte, Xte.sum(1)]
    base2 = LogisticRegression(max_iter=1000).fit(Xtr2, y_tr)
    base2_acc = accuracy_score(y_te, base2.predict(Xte2))
    print(f"  degree-only baseline test {base_acc:.3f}  (+edge count {base2_acc:.3f})")

    # ---- Figure 1: the two graph classes (identical degrees, different structure) ----
    i_c6 = [i for i in range(len(y_tr)) if y_tr[i] == 0][0]
    i_2k3 = [i for i in range(len(y_tr)) if y_tr[i] == 1][0]
    fig1, (axa, axb) = plt.subplots(1, 2, figsize=(12, 6))
    draw_graph(axa, *g_tr[i_c6], "Class 0: C6 (6-cycle)\nconnected, no triangle")
    draw_graph(axb, *g_tr[i_2k3], "Class 1: 2 x K3 (two triangles)\ndisconnected, triangles")
    fig1.suptitle("Figure 1 — Both classes are 2-regular (every node has degree 2)\n"
                  "only connectivity distinguishes them. Nodes -> qubits, edges -> entangling gates.")
    fig1.savefig(os.path.join(HERE, "fig1_graph_circuit.png"), dpi=120, bbox_inches="tight")
    plt.close("all")

    # ---- Figure 2: training curve ----
    fig2, ax = plt.subplots(figsize=(9, 6))
    ax.plot(hist, color="#8e44ad", lw=2, label="QGNN (uses edges)")
    ax.axhline(base_acc, color="#7f7f7f", ls="--", label=f"degree-only baseline ({base_acc:.2f})")
    ax.axhline(0.5, color="gray", ls=":", alpha=0.6, label="chance")
    ax.set_xlabel("epoch"); ax.set_ylabel("training accuracy")
    ax.set_title("Figure 2 — QGNN separates C6 vs 2xK3 (same degrees) from structure alone")
    ax.legend(); ax.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(HERE, "fig2_training.png"), dpi=120)

    # ---- Figure 3: example predictions ----
    probs = np.asarray(test_model.probs(model.theta, model.phi, model.w, model.b))
    fig3, axes = plt.subplots(2, 4, figsize=(16, 8))
    for k, ax in enumerate(axes.ravel()):
        edges, degs = g_te[k]
        pred = int(probs[k] > 0.5)
        ok = "OK" if pred == y_te[k] else "X"
        draw_graph(ax, edges, degs,
                   f"true={'tri' if y_te[k] else 'none'}  pred={'tri' if pred else 'none'} [{ok}]")
    fig3.suptitle("Figure 3 — QGNN predictions: 2xK3 (tri) vs C6 (none), both 2-regular")
    fig3.tight_layout()
    fig3.savefig(os.path.join(HERE, "fig3_examples.png"), dpi=120)

    # ---- Figure 4: comparison ----
    fig4, ax = plt.subplots(figsize=(8, 6))
    names = ["degree-only", "degree+edges\n(blind)", "QGNN\n(uses structure)"]
    vals = [base_acc, base2_acc, qgnn_test_acc]
    ax.bar(names, vals, color=["#7f7f7f", "#aaaaaa", "#8e44ad"])
    ax.axhline(0.5, color="gray", ls=":", alpha=0.6)
    ax.set_ylim(0, 1.05); ax.set_ylabel("test accuracy")
    ax.set_title("Figure 4 — Structure-aware QGNN vs structure-blind baselines")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
    ax.grid(alpha=0.3, axis="y")
    fig4.tight_layout()
    fig4.savefig(os.path.join(HERE, "fig4_comparison.png"), dpi=120)

    with open(os.path.join(HERE, "results_summary.txt"), "w") as f:
        f.write(f"qgnn_test_acc={qgnn_test_acc:.4f}\n")
        f.write(f"degree_only_baseline={base_acc:.4f}\n")
        f.write(f"degree_plus_edges_baseline={base2_acc:.4f}\n")
    print(f"Saved 4 figures + results_summary.txt to {HERE}")


if __name__ == "__main__":
    main()
