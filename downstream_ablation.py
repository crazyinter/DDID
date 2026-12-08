"""Downstream ablation for the imputed do(j) cells.

Three treatments of the dropout entries in the do(j) cells are compared over 10 seeds:
  keep  : default global EM fill, all cells retained
  drop  : remove cells whose do(j) target entry was dropout (sample size changes)
  gmean : fill those entries with the within-group observed mean instead of global EM
Data stay on the raw (unstandardized) scale and the downstream solver is the
equal-variance backend of the formal solver (variance="equal"), so this is a component
ablation rather than the profiled DDID. Scoring uses the continuous weights, the same
basis as the main table; the thresholded graph is used only to count support changes.
"""
import os
import csv
import numpy as np

from synth_data import make_synth
from em_impute import em_impute
from profiled_solver import profiled_notears
from repro.metrics import continuous_metrics, structure_metrics

OUT = os.path.join(os.path.dirname(__file__), "results", "nonlinear")
os.makedirs(OUT, exist_ok=True)
W_THRESHOLD = 0.3
SEEDS = list(range(10))


def coef_diff_cont(Wa, Wb):
    """Mean / max absolute off-diagonal difference of the continuous coefficients."""
    off = ~np.eye(Wa.shape[0], dtype=bool)
    dmat = np.abs(Wa - Wb)
    return dmat[off].mean(), dmat[off].max()


def edges_changed(Wa, Wb):
    """Number of thresholded support differences between two graphs."""
    return int(((np.abs(Wa) > W_THRESHOLD)
                != (np.abs(Wb) > W_THRESHOLD)).sum())


def run_seed(seed):
    Xobs, M, D, labels, W_true = make_synth(seed=seed, standardize=False)
    obs = M.astype(bool)
    X_keep = em_impute(Xobs, M, group=D, n_it=40)

    # do(j) cells whose own target entry j was dropout
    flagged = set(i for i in range(len(D)) if D[i] >= 0 and not obs[i, D[i]])
    keep_idx = np.array([i for i in range(len(D)) if i not in flagged])

    X_gmean = X_keep.copy()
    for i in flagged:
        j = D[i]
        same = np.where((D == j) & obs[:, j])[0]
        X_gmean[i, j] = Xobs[same, j].mean() if len(same) else 0.0

    def solve(X, Dd):
        W, W_raw, _ = profiled_notears(X, Dd, variance="equal", backend="lowmem")
        return W, W_raw

    arms = {
        "keep": (*solve(X_keep, D), len(D)),
        "drop": (*solve(X_keep[keep_idx], D[keep_idx]), len(keep_idx)),
        "gmean": (*solve(X_gmean, D), len(D)),
    }

    Wk, Wk_raw = arms["keep"][0], arms["keep"][1]
    out = {}
    for name, (W, W_raw, nn) in arms.items():
        auprc, _ = continuous_metrics(W_true, W_raw)
        f1, shd, orient = structure_metrics(W_true, W_raw)
        if name != "keep":
            md, mx = coef_diff_cont(Wk_raw, W_raw)
            changed = edges_changed(Wk, W)
        else:
            md, mx, changed = 0.0, 0.0, 0
        out[name] = (auprc, shd, f1, md, mx, changed, nn)
    return out, len(flagged)


def main():
    rows = []
    for seed in SEEDS:
        out, nflag = run_seed(seed)
        for name, v in out.items():
            rows.append([seed, name, nflag] + [round(x, 4) for x in v])
    path = os.path.join(OUT, "downstream_ablation.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "arm", "n_flagged", "AUPRC", "SHD", "F1",
                    "coef_mean_diff", "coef_max_diff", "edges_changed", "n_cells"])
        w.writerows(rows)
    print("wrote", path)

    import collections
    agg = collections.defaultdict(list)
    for r in rows:
        agg[r[1]].append(r)
    for arm in ["keep", "drop", "gmean"]:
        a = np.array([r[3] for r in agg[arm]])
        s = np.array([r[4] for r in agg[arm]])
        cmd = np.array([r[6] for r in agg[arm]])
        nch = np.array([r[8] for r in agg[arm]])
        nc = np.array([r[9] for r in agg[arm]])
        print("%-6s AUPRC %.3f+-%.3f SHD %.1f F1 %.3f coefdiff %.4f changed %.1f cells %.0f"
              % (arm, a.mean(), a.std(ddof=1), s.mean(),
                 np.array([r[5] for r in agg[arm]]).mean(),
                 cmd.mean(), nch.mean(), nc.mean()))


if __name__ == "__main__":
    main()
