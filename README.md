# Quantum Graph Neural Network: Learning Structure the Degrees Can't See

## Abstract
This project implements a **quantum graph neural network** in which a graph is mapped directly onto a quantum circuit — each node becomes a qubit and each edge becomes a two-qubit entangling gate — so the circuit's entangling pattern *is* the graph's adjacency structure. Trainable parameters are shared across all nodes and edges (like a classical GNN's weight sharing), and "message passing" happens through genuine multi-qubit entanglement. I test it on a deliberately hard discrimination: the 6-cycle $C_6$ versus two disjoint triangles $2K_3$. Both graphs are **2-regular** — every node has degree 2 and both have 6 edges — so any model that sees only node degrees or edge counts is stuck at chance. The QGNN, which acts on the connectivity itself, separates the two classes with **100% test accuracy**, while degree-based baselines score ~0.42.

---

## 1. Introduction
Graph neural networks learn from *structure*: the prediction for a graph should depend on how its nodes are connected, not just on isolated node features. The quantum analogue makes this literal. Assign one qubit to each node; then for every edge $(i,j)$, apply an entangling gate between qubits $i$ and $j$. The set of entangling gates is exactly the edge set, so the quantum circuit inherits the graph's topology.

A layer of the QGNN has two steps, with parameters shared across the whole graph:
- **Edge step:** for each edge $(i,j)$, apply $\mathrm{IsingZZ}(\theta_\ell)$ — connectivity becomes multi-qubit phase interactions (the quantum "message passing").
- **Node step:** apply $R_X(\phi_\ell)$ to every qubit (a per-node update).

Node features (here, degree) are angle-encoded at the start, and the class is read from a linear map of the final $\langle Z_i\rangle$ expectations. Because the entangling gates trace out the edges, the model has access to structural information — cycles, triangles, connected components — that node-local features do not encode.

---

## 2. Methodology
- **Task:** classify $C_6$ (a single 6-cycle) vs. $2K_3$ (two disjoint triangles). Data variety comes from random relabelings of the 6 nodes.
- **Why this task:** both graphs are 2-regular with 6 edges, so their degree sequences and edge counts are *identical*. Only the connectivity differs ($C_6$ is connected and triangle-free; $2K_3$ is disconnected and made of triangles). This isolates structure as the only usable signal.
- **QGNN:** 6 qubits, 4 layers, IsingZZ edge gates + RX node gates, trainable readout; trained by Adam on binary cross-entropy.
- **Baselines:** logistic regression on the (sorted) degree sequence, and on degrees + edge count.

![Graph classes](fig1_graph_circuit.png)
*Figure 1: The two classes. Both are 2-regular, so a degree histogram cannot tell them apart — but $C_6$ (left) is one connected loop with no triangle, while $2K_3$ (right) splits into two triangles. Each node maps to a qubit and each drawn edge to an entangling gate.*

---

## 3. Results

*Table 1: Test accuracy.*
| Model | Sees | Test accuracy |
| :--- | :--- | :---: |
| **QGNN** | full connectivity | **1.00** |
| Logistic (degrees + edge count) | degree histogram | 0.42 |
| Logistic (degrees) | degree histogram | 0.42 |

![Training](fig2_training.png)
*Figure 2: The QGNN reaches perfect training accuracy within a few dozen epochs, far above the structure-blind baseline (dashed), which cannot exceed chance because its inputs are identical for both classes.*

![Predictions](fig3_examples.png)
*Figure 3: QGNN predictions on held-out graphs (shown with random node relabelings). It correctly labels each as $2K_3$ ("tri") or $C_6$ ("none") from the connectivity alone.*

![Comparison](fig4_comparison.png)
*Figure 4: The structure-aware QGNN vs. the structure-blind baselines. The gap is the entire point — the classes are constructed to be invisible to degree-based features.*

---

## 4. Discussion
The task is chosen to make the result unambiguous. $C_6$ and $2K_3$ are the textbook example of *cospectral-like* graphs that share simple invariants (degree sequence, edge count) yet differ in higher structure. A model that only aggregates node features — many classical GNNs included, in their weakest form — provably cannot separate them; the baselines here are not weak by accident but by construction, and their ~0.42 accuracy (below chance, from a small imbalanced split) confirms they have literally no signal to learn from. The QGNN reaches 100% because its entangling gates encode *which* nodes are connected, producing different global entanglement for a single 6-loop than for two 3-loops.

The architectural point is that the circuit is **data-structured**: unlike every other model in this series, the gate layout changes from one input to the next, following each graph's edges. This is what makes it a graph network rather than a fixed ansatz, and it is why the same shared parameters generalize across graphs of different shapes — the model learns *how to weight an edge interaction*, not a fixed circuit. The cost is that each distinct graph needs its own circuit evaluation, so batching is over graphs rather than within a single circuit.

Honestly scoped, this is a demonstration of *structural expressivity*, not of a quantum speedup: a classical GNN with edge-aware message passing would also solve $C_6$ vs $2K_3$. The value is showing that entanglement is a natural medium for graph structure — edges literally become the entangling links — and that a compact quantum circuit can capture topological invariants that first-order features miss. Scaling this to large graphs, where the $2^n$ state space might encode structure more efficiently, is the open research direction.

---

## 5. How to Run
```bash
pip install pennylane scikit-learn matplotlib numpy
python experiment.py
```
Trains the QGNN and baselines in a few minutes and writes all four figures + `results_summary.txt`.

### File layout
| File | Contents |
| :--- | :--- |
| `qgnn.py` | Graph dataset ($C_6$ vs $2K_3$), per-graph circuits, QGNN training |
| `experiment.py` | Training, baselines, graph drawings, comparison figures |

---

## References
* Verdon, G., McCourt, T., Luzhnica, E., Singh, V., Leichenauer, S., & Hidary, J. (2019). Quantum graph neural networks. *arXiv:1909.12264*.
* Mernyei, P., Meichanetzidis, K., & Ceylan, İ. İ. (2022). Equivariant quantum graph circuits. *ICML*.
* Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). How powerful are graph neural networks? *ICLR*. *(structural expressivity of GNNs)*
