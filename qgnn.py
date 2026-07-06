"""
qgnn.py — Quantum Graph Neural Network
=======================================

A graph is mapped directly onto a quantum circuit: each node becomes a qubit,
and each edge becomes a two-qubit entangling interaction. The circuit's
entangling pattern therefore *is* the graph's adjacency structure — so the model
is permutation-equivariant and its "message passing" happens through genuine
multi-qubit entanglement.

Per layer l (parameters shared across all nodes/edges, like a GNN's weight
sharing):
  - EDGE step: for every edge (i,j), apply IsingZZ(theta_l) on qubits i, j.
    Connectivity -> multi-qubit phase interactions.
  - NODE step: apply RX(phi_l) on every qubit.

Node features (here, node degree) are angle-encoded at the start, and the class
is read from a linear map of the final <Z_i> expectations. Because the entangling
gates follow the edges, the model can detect structural properties (e.g.
triangles) that a model seeing only node features cannot.
"""

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from itertools import combinations


# ---------------------------------------------------------------------------
# Graph dataset: 6-cycle (C6) vs two triangles (2*K3).
# Both are 2-regular (identical degree sequence [2,2,2,2,2,2]), so no model that
# sees only node degrees can tell them apart — only the connectivity distinguishes
# them (C6 has no triangle and is connected; 2*K3 has triangles and is split in two).
# Data variety comes from random relabelings of the nodes.
# ---------------------------------------------------------------------------
N_NODES = 6
_C6 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]
_2K3 = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]


def random_graphs(n_nodes=N_NODES, n_samples=120, seed=0):
    rng = np.random.default_rng(seed)
    graphs, labels = [], []
    for _ in range(n_samples):
        cls = int(rng.integers(2))                     # 0 = C6, 1 = 2*K3
        base = _C6 if cls == 0 else _2K3
        perm = rng.permutation(n_nodes)
        edges = [tuple(sorted((int(perm[i]), int(perm[j])))) for (i, j) in base]
        degrees = np.full(n_nodes, 2)                  # both graphs are 2-regular
        graphs.append((edges, degrees))
        labels.append(cls)
    return graphs, np.array(labels)


# ---------------------------------------------------------------------------
# Per-graph quantum circuit
# ---------------------------------------------------------------------------
def make_graph_qnode(edges, degrees, n_nodes, n_layers):
    dev = qml.device("default.qubit", wires=n_nodes)

    @qml.qnode(dev)
    def circuit(theta, phi):
        for i in range(n_nodes):
            qml.RY(0.5 * degrees[i], wires=i)          # encode node degree
        for l in range(n_layers):
            for (i, j) in edges:
                qml.IsingZZ(theta[l], wires=[i, j])     # edge -> entangling interaction
            for i in range(n_nodes):
                qml.RX(phi[l], wires=i)                  # node update
        return [qml.expval(qml.PauliZ(i)) for i in range(n_nodes)]

    return circuit


class QGNN:
    def __init__(self, graphs, n_nodes=4, n_layers=3, seed=0):
        self.n_nodes = n_nodes
        self.n_layers = n_layers
        self.qnodes = [make_graph_qnode(e, d, n_nodes, n_layers) for (e, d) in graphs]
        rng = pnp.random.default_rng(seed)
        self.theta = pnp.array(rng.uniform(0, np.pi, n_layers), requires_grad=True)
        self.phi = pnp.array(rng.uniform(0, np.pi, n_layers), requires_grad=True)
        self.w = pnp.array(0.1 * rng.standard_normal(n_nodes), requires_grad=True)
        self.b = pnp.array(0.0, requires_grad=True)

    def _logit(self, qnode, theta, phi, w, b):
        z = pnp.stack(qnode(theta, phi))               # (n_nodes,)
        return pnp.dot(w, z) + b

    def probs(self, theta, phi, w, b):
        logits = pnp.stack([self._logit(q, theta, phi, w, b) for q in self.qnodes])
        return 1 / (1 + pnp.exp(-logits))

    def loss(self, theta, phi, w, b, y):
        p = pnp.clip(self.probs(theta, phi, w, b), 1e-7, 1 - 1e-7)
        yy = pnp.array(y, requires_grad=False)
        return -pnp.mean(yy * pnp.log(p) + (1 - yy) * pnp.log(1 - p))

    def accuracy(self, y):
        p = np.asarray(self.probs(self.theta, self.phi, self.w, self.b))
        return float(np.mean((p > 0.5) == np.asarray(y)))

    def train(self, y, epochs=40, lr=0.1):
        opt = qml.AdamOptimizer(stepsize=lr)
        hist = []
        for _ in range(epochs):
            self.theta, self.phi, self.w, self.b = opt.step(
                lambda t, p, w, b: self.loss(t, p, w, b, y),
                self.theta, self.phi, self.w, self.b)
            hist.append(self.accuracy(y))
        return hist
