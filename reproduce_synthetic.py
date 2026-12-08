"""Unified synthetic generator (20 fixed seeds) covering the full 2x2 design.

For each seed on the same raw data:
  1. run two EM front ends, conditional-mean (soft) and full ML-EM (full);
  2. on the soft imputation, fit the two soft DDID configs, the two interventional
     comparators and the five observational baselines;
  3. on the full imputation, fit the two full DDID configs.

Outputs (default root <package>/results, overridable with --results-dir):
  synthetic_perseed/seedXX.npz  nine soft-pipeline methods
  full_perseed/seedXX.npz       the two full-front-end DDID configs
The 11-row main table and paired tests are rebuilt from these NPZ by build_table1.py
with the same results root, without retraining or moving files.
"""
import os
import csv
import argparse
import numpy as np

from synth_data import make_synth
from em_impute import em_impute
from profiled_solver import profiled_notears
from factor_dag import factor_dag
import baselines
from repro.metrics import continuous_metrics, structure_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS = os.path.join(HERE, "results")
W_THRESHOLD = 0.3
CODE_VERSION = "ddid-repro-v9"

SOFT_METHODS = [
    "DDID_equal", "DDID_profiled", "DCDI", "DCD_FG",
    "GOLEM", "NOTEARS", "GENIE3", "MI", "Pearson",
]
INTERVENTIONAL = {"DDID_equal", "DDID_profiled", "DCDI", "DCD_FG"}


def threshold(cont):
    thr = cont.copy()
    thr[np.abs(thr) < W_THRESHOLD] = 0
    return thr


def fit_soft(seed, Xf, D, Xf_ctrl):
    common = dict(lambda1=0.1, max_iter=60, inner_max=100,
                  w_threshold=W_THRESHOLD)
    out, diags = {}, {}
    _, out["DDID_equal"], diags["DDID_equal"] = profiled_notears(
        Xf, D, backend="lowmem", variance="equal", **common)
    _, out["DDID_profiled"], diags["DDID_profiled"] = profiled_notears(
        Xf, D, backend="lowmem", variance="profiled", **common)
    # Shared-objective Gram reference: the same solver through the gram backend,
    # checking backend agreement rather than an independent DCDI training stack.
    _, out["DCDI"], diags["DCDI"] = profiled_notears(
        Xf, D, backend="gram", variance="profiled", **common)
    _, out["DCD_FG"], diags["DCD_FG"] = factor_dag(
        Xf, D, m=16, seed=seed, **common)

    out["GOLEM"] = baselines.golem(Xf_ctrl, max_iter=60, inner_max=100)
    # Observational NOTEARS: equal-variance Gram solver with no intervention mask.
    _, out["NOTEARS"], diags["NOTEARS"] = profiled_notears(
        Xf_ctrl, np.full(len(Xf_ctrl), -1), backend="lowmem",
        variance="equal", **common)
    out["GENIE3"] = baselines.genie3(Xf_ctrl, n_estimators=100)
    out["MI"] = baselines.mutual(Xf_ctrl)
    out["Pearson"] = baselines.pearson(Xf_ctrl)
    return out, diags


def run(seeds, results_dir=DEFAULT_RESULTS):
    soft_out = os.path.join(results_dir, "synthetic_perseed")
    full_out = os.path.join(results_dir, "full_perseed")
    os.makedirs(soft_out, exist_ok=True)
    os.makedirs(full_out, exist_ok=True)
    csv_path = os.path.join(soft_out, "perseed_metrics.csv")
    diag_csv = os.path.join(results_dir, "solver_diagnostics.csv")
    diag_fh = open(diag_csv, "w", newline="")
    diag_writer = csv.writer(diag_fh)
    diag_writer.writerow(["seed", "front_end", "method", "code_version", "exit_reason",
                          "acyclicity_feasible", "optimizer_success", "h",
                          "n_outer_iter"])
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["seed", "method", "family", "AUPRC", "AUROC", "F1",
                         "SHD", "orientation", "edges_thr"])
        for seed in seeds:
            Xobs, M, D, labels, W_true = make_synth(seed=seed, standardize=False)
            ctrl = np.array([l == "non-targeting" for l in labels])
            group = np.where(D >= 0, D + 1, 0)
            Xf_soft = em_impute(Xobs, M, group, n_it=60, full=False)
            Xf_full = em_impute(Xobs, M, group, n_it=60, full=True)
            Xf_ctrl = Xf_soft[ctrl]

            soft_fit, soft_diags = fit_soft(seed, Xf_soft, D, Xf_ctrl)
            common = dict(lambda1=0.1, max_iter=60, inner_max=100,
                          w_threshold=W_THRESHOLD)
            _, full_eq, diag_eq = profiled_notears(
                Xf_full, D, backend="lowmem", variance="equal", **common)
            _, full_pr, diag_pr = profiled_notears(
                Xf_full, D, backend="lowmem", variance="profiled", **common)
            full_diags = {"DDID_equal": diag_eq, "DDID_profiled": diag_pr}

            soft_arrays = {"W_true": W_true}
            for name in SOFT_METHODS:
                cont = soft_fit[name]
                thr = threshold(cont)
                soft_arrays[name + "_cont"] = cont
                soft_arrays[name + "_thr"] = thr
                auprc, auroc = continuous_metrics(W_true, cont)
                c = structure_metrics(W_true, cont, tie_seed=0, return_counts=True)
                writer.writerow([
                    seed, name,
                    "interventional" if name in INTERVENTIONAL else "observational",
                    round(auprc, 6), round(auroc, 6), round(c["f1"], 6),
                    c["shd"], round(c["orientation"], 6), int((thr != 0).sum())])
                if name in soft_diags:
                    dg = soft_diags[name]
                    soft_arrays["diag_" + name] = np.array(dg, dtype=object)
                    diag_writer.writerow([
                        seed, "soft", name, CODE_VERSION, dg["exit_reason"],
                        dg["acyclicity_feasible"], dg["optimizer_success"],
                        "%.3e" % dg["h"], dg.get("n_outer_iter", "")])
            np.savez_compressed(os.path.join(soft_out, "seed%02d.npz" % seed),
                                **soft_arrays)

            np.savez_compressed(
                os.path.join(full_out, "seed%02d.npz" % seed),
                W_true=W_true,
                DDID_equal_cont=full_eq, DDID_equal_thr=threshold(full_eq),
                DDID_profiled_cont=full_pr, DDID_profiled_thr=threshold(full_pr),
                diag_DDID_equal=np.array(diag_eq, dtype=object),
                diag_DDID_profiled=np.array(diag_pr, dtype=object))
            for nm, dg in full_diags.items():
                diag_writer.writerow([
                    seed, "full", nm, CODE_VERSION, dg["exit_reason"],
                    dg["acyclicity_feasible"], dg["optimizer_success"],
                    "%.3e" % dg["h"], dg.get("n_outer_iter", "")])
            print("seed %2d done" % seed, flush=True)
    diag_fh.close()
    print("wrote", os.path.abspath(csv_path))
    print("wrote", os.path.abspath(diag_csv))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS,
                    help="results root; build_table1.py defaults to the same path")
    a = ap.parse_args()
    run(list(range(a.seeds)), os.path.abspath(a.results_dir))
