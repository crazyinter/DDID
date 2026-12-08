"""Mask-only component ablation on the same soft imputation.

The original component table removed the intervention mask by switching to the
observational fit on control rows, which changes the mask, the sample count
(6000 -> 2000) and the row composition at once. This script separates the
factors by running three fits on each seed:

  full      all cells, correct intervention mask (the main equal DDID)
  all-one   same all-cell imputation, mask switched to all ones (D = -1);
            only the mask changes, input and sample count are held fixed
  ctrl      control rows only, observational fit (the original 0.641 row)

Outputs results/mask_ablation.csv with per-seed continuous AUPRC.
"""
import os
import csv
import argparse
import numpy as np

from synth_data import make_synth
from em_impute import em_impute
from profiled_solver import profiled_notears
from repro.metrics import continuous_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS = os.path.join(HERE, "results")


def run(seeds, results_dir=DEFAULT_RESULTS):
    out = os.path.join(results_dir, "mask_ablation.csv")
    os.makedirs(results_dir, exist_ok=True)
    common = dict(lambda1=0.1, max_iter=60, inner_max=100, w_threshold=0.3)
    with open(out, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["seed", "full_mask", "all_one_mask", "control_only"])
        for seed in seeds:
            Xobs, M, D, labels, W_true = make_synth(seed=seed, standardize=False)
            ctrl = np.array([l == "non-targeting" for l in labels])
            group = np.where(D >= 0, D + 1, 0)
            Xf = em_impute(Xobs, M, group, n_it=60, full=False)

            _, w_full, _ = profiled_notears(
                Xf, D, backend="lowmem", variance="equal", **common)
            _, w_allone, _ = profiled_notears(
                Xf, np.full(len(Xf), -1), backend="lowmem",
                variance="equal", **common)
            _, w_ctrl, _ = profiled_notears(
                Xf[ctrl], np.full(ctrl.sum(), -1), backend="lowmem",
                variance="equal", **common)

            a_full = continuous_metrics(W_true, w_full)[0]
            a_all = continuous_metrics(W_true, w_allone)[0]
            a_ctrl = continuous_metrics(W_true, w_ctrl)[0]
            writer.writerow([seed, round(a_full, 6), round(a_all, 6),
                             round(a_ctrl, 6)])
            print("seed %2d done" % seed, flush=True)
    print("wrote", os.path.abspath(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS)
    a = ap.parse_args()
    run(list(range(a.seeds)), os.path.abspath(a.results_dir))
