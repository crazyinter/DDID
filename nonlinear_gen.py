"""Independent nonlinear interventional data generator (seeded, no DCDI training stack).

Three strictly nonlinear mechanisms are supported:
  - nn_add      : each node is a small tanh MLP of its parents plus additive noise
  - sigmoid_add : additive weighted sum of sigmoid(parent) plus noise
  - sigmoid_mix : nodes alternate between the MLP and the sigmoid mechanism

A perfect intervention on node j cuts every incoming edge and redraws j from an
independent, non-degenerate intervention distribution, so its value no longer depends
on its parents. Data are generated forward in a fixed topological order.
"""
import numpy as np
import torch
import torch.nn as nn


def sample_dag(d, n_edges, rng):
    """Random DAG with exactly n_edges edges under a random topological order."""
    perm = rng.permutation(d)
    forward = [(int(perm[i]), int(perm[j]))
               for i in range(d) for j in range(i + 1, d)]
    rng.shuffle(forward)
    adj = np.zeros((d, d))
    for a, b in forward[:n_edges]:
        adj[a, b] = 1.0
    return adj, list(perm)


def _mlp(n_in, rng, hidden=8):
    """Fixed-initialized two-layer tanh MLP with a dummy input when n_in == 0."""
    net = nn.Sequential(nn.Linear(max(n_in, 1), hidden), nn.Tanh(),
                        nn.Linear(hidden, 1))
    sd = net.state_dict()
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.as_tensor(rng.normal(0, 0.9, size=p.shape),
                                    dtype=p.dtype))
    return net


def build_mechanisms(adj, kind, topo, rng):
    """Return a mechanism callable per node and the parent list per node."""
    d = adj.shape[0]
    parents = {j: [a for a in range(d) if adj[a, j] > 0] for j in range(d)}
    mech = {}
    for j in range(d):
        pa = parents[j]
        k = kind if kind != "sigmoid_mix" else ("nn_add" if j % 2 else "sigmoid_add")
        if k == "nn_add":
            mech[j] = ("nn", _mlp(len(pa), rng))
        else:
            w = rng.normal(0, 1.2, size=max(len(pa), 1))
            mech[j] = ("sig", torch.as_tensor(w, dtype=torch.float32))
    return mech, parents


@torch.no_grad()
def _apply(kind_spec, x_pa):
    kind, par = kind_spec
    if kind == "nn":
        if x_pa.shape[1] == 0:
            x_pa = torch.zeros(x_pa.shape[0], 1)
        return par(x_pa).squeeze(-1)
    if x_pa.shape[1] == 0:
        return torch.zeros(x_pa.shape[0])
    return (torch.sigmoid(x_pa) * par[:x_pa.shape[1]]).sum(1)


def generate(d, n_edges, n_cells, targets, kind, seed, cells_per_regime=None):
    """Generate one nonlinear interventional dataset.

    targets: list of intervened node indices (a control regime is always added).
    Returns X [n,d], D [n] (-1 for controls), adj [d,d].
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    adj, topo = sample_dag(d, n_edges, rng)
    mech, parents = build_mechanisms(adj, kind, topo, rng)

    regimes = [-1] + list(targets)
    if cells_per_regime is None:
        base = n_cells // len(regimes)
        sizes = [n_cells - base * (len(regimes) - 1)] + [base] * (len(regimes) - 1)
    else:
        sizes = cells_per_regime

    X_blocks, D_blocks = [], []
    for r, m in zip(regimes, sizes):
        block = torch.zeros(m, d)
        # independent, non-degenerate intervention shift for every node
        shift = torch.as_tensor(rng.normal(0, 1.4, size=d), dtype=torch.float32)
        for j in topo:
            if r == j:  # perfect intervention: exogenous, no parents
                block[:, j] = shift[j] + torch.as_tensor(
                    rng.normal(0, 0.5, size=m), dtype=torch.float32)
                continue
            x_pa = block[:, parents[j]] if parents[j] else torch.empty(m, 0)
            eps = torch.as_tensor(rng.normal(0, 0.5, size=m), dtype=torch.float32)
            block[:, j] = _apply(mech[j], x_pa) + eps
        X_blocks.append(block.numpy())
        D_blocks.append(np.full(m, r))

    X = np.vstack(X_blocks).astype(np.float32)
    D = np.concatenate(D_blocks).astype(np.int64)
    return X, D, adj
