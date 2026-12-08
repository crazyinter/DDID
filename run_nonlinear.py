"""Run the linear equal-variance Gram solver on the independent nonlinear generator and
record per-seed AUPRC on the raw continuous weights, top-K structural metrics, and a
convergence diagnostic. All randomness is seed controlled. This is the linear-model
boundary, not the profiled DDID."""
import os
import csv
import numpy as np

from nonlinear_gen import generate
from fast_gram_lowmem import notears_gram_lowmem
from profiled_solver import h_and_grad
from repro.metrics import continuous_metrics, structure_metrics

OUT = os.path.join(os.path.dirname(__file__), "results", "nonlinear")
os.makedirs(OUT, exist_ok=True)

SEEDS = list(range(10))
# (tag, d, n_edges, n_cells, full_coverage)
SETTINGS = [
    ("d10", 10, 15, 1000, True),
    ("d20", 20, 40, 2000, False),
]
KINDS = ["nn_add", "sigmoid_add", "sigmoid_mix"]
LAMBDAS = [0.01, 0.05, 0.1, 0.2]
H_TOL = 1e-8


def targets_for(d, full, seed):
    rng = np.random.default_rng(1000 + seed)
    if full:
        return list(range(d))
    return list(rng.choice(d, size=10, replace=False))


def run_one(setting, kind, seed, lambda1=0.1):
    tag, d, n_edges, n_cells, full = setting
    targets = targets_for(d, full, seed)
    X, D, adj = generate(d, n_edges, n_cells, targets, kind, seed)
    W_thr, w = notears_gram_lowmem(X, D, lambda1=lambda1, w_threshold=0.05)
    raw = (w[:d * d] - w[d * d:]).reshape(d, d)
    h, _ = h_and_grad(raw, d)
    auprc, _ = continuous_metrics(adj, raw)
    f1, shd, orient = structure_metrics(adj, raw)
    converged = int(h <= H_TOL)
    return auprc, shd, f1, orient, float(h), converged


def main():
    rows = []
    for setting in SETTINGS:
        tag = setting[0]
        for kind in KINDS:
            for seed in SEEDS:
                auprc, shd, f1, orient, h, conv = run_one(
                    setting, kind, seed)
                rows.append([tag, kind, seed, round(auprc, 4), shd,
                             round(f1, 4), round(orient, 4),
                             f"{h:.2e}", conv])
        if tag == "d20":
            for lam in LAMBDAS:
                for seed in SEEDS:
                    auprc, shd, f1, orient, h, conv = run_one(
                        setting, "nn_add", seed, lambda1=lam)
                    rows.append(["d20_lam", f"nn_add_l{lam}", seed,
                                 round(auprc, 4), shd, round(f1, 4),
                                 round(orient, 4), f"{h:.2e}", conv])

    path = os.path.join(OUT, "nonlinear_perseed.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "mechanism", "seed", "AUPRC", "SHD", "F1",
                    "orientation", "final_h", "converged"])
        w.writerows(rows)
    print("wrote", path, len(rows), "rows; all converged:",
          all(r[-1] == 1 for r in rows))


if __name__ == "__main__":
    main()
