# DDID: Intervention-Aware Causal Discovery for Perturb-seq

DDID learns a sparse directed gene network from single-cell perturbation data with
dropout, latent confounders and a small number of observed cells. It combines a
Gaussian EM imputation front end with an intervention-aware continuous NOTEARS
solver, and runs on CPU.

## Method

The pipeline has two stages.

1. **Gaussian EM imputation.** A multivariate Gaussian model fills the random
   dropout entries, borrowing strength across genes. Two front ends are supported:
   conditional-mean imputation (`soft`) and full-likelihood EM that also accumulates
   the conditional covariance of the missing blocks (`full`).
2. **Intervention-aware structural solver.** A single-gene intervention `do(j)` cuts
   the incoming edges of node `j`, so the intervened node is exogenous and acts like
   an instrument for its downstream effects. The solver integrates every intervention
   into one sparse directed graph under the continuous acyclicity constraint
   `h(W) = tr((I + W∘W/d)^d) − d = 0`.

Two variance modes share the same Gram precomputation and are reported as a full
2×2 design rather than a single default:

- `equal` — homoscedastic squared loss, `0.5/n · Σ sse_k`;
- `profiled` — per-node heteroscedastic profiled likelihood,
  `0.5 · Σ [1 + log(sse_k/n_k)]`.

A low-rank factor-DAG variant (`factor_dag.py`, the DCD-FG linear special case) is
included as a comparator.

## Repository layout

```
.
├── ddid.py                 # DDID estimator class (main entry point)
├── profiled_solver.py      # intervention-aware NOTEARS, equal/profiled, 3 backends
├── factor_dag.py           # rank-m factor DAG comparator
├── em_impute.py            # EM imputation wrapper (soft / full)
├── baselines.py            # GOLEM, GENIE3, mutual information, Pearson
├── fast_gram_lowmem.py     # low-memory Gram solver used by the nonlinear experiment
├── synth_data.py           # synthetic Perturb-seq generator (DAG + latent + dropout)
├── nonlinear_gen.py        # independent nonlinear interventional generator
├── load_real.py            # adapter for real CausalBench-style npz data
├── reproduce_synthetic.py  # 20-seed main experiment (Table 1)
├── build_table1.py         # rebuild Table 1 and paired tests from per-seed npz
├── run_nonlinear.py        # linear-model boundary on nonlinear generators
├── downstream_ablation.py  # imputation ablation on the do(j) cells
├── run_real.py             # real-data entry point (K562 / RPE1)
├── build_npz.py            # build core-gene npz from Replogle h5ad
├── build_full_npz.py       # build 5,000-gene full-graph npz
└── repro/
    ├── metrics.py          # directed AUPRC/AUROC and top-K structural metrics
    └── em_core.py          # Gaussian EM core (conditional-mean and full ML-EM)
```

## Installation

```bash
python -m pip install -r requirements.txt
```

The pinned environment is Python 3.12 on CPU. Only NumPy, SciPy, scikit-learn,
pandas, statsmodels, NetworkX, psutil, matplotlib, PyTorch and AnnData are needed.

## Quick start

```python
from synth_data import make_synth
from ddid import DDID

Xobs, M, D, labels, W_true = make_synth(seed=0, standardize=False)

# soft front end (conditional mean), equal variance
model = DDID(front_end="soft", variance="equal", backend="lowmem")
model.fit(Xobs, M, D)

# full front end (full EM, adds the conditional covariance V_mm), profiled variance
model_full = DDID(front_end="full", variance="profiled", backend="lowmem")
model_full.fit(Xobs, M, D)
```

`Xobs` is the expression matrix with dropout zeros, `M` is the observation mask
(1 = observed, 0 = missing), and `D` gives the intervention target of each cell
(-1 for controls, otherwise the intervened gene index). An entry `W[j, k]` is the
directed edge `j -> k`.

## Reproducing the experiments

Outputs are written under `results/` and external data is read from `data/`; both
directories are git-ignored. The generator and the table builder default to the same
`results/` root and both accept `--results-dir`, so generate -> aggregate needs no
manual file move.

Main synthetic comparison (Table 1, 20 fixed seeds): the generator fits nine methods
on the soft imputation and the two full-front-end DDID configs, giving the 11-row table
(four DDID cells plus seven comparators):

```bash
python reproduce_synthetic.py --seeds 20
python build_table1.py
# or with an explicit shared root:
python reproduce_synthetic.py --seeds 20 --results-dir ./results
python build_table1.py --results-dir ./results
```

Nonlinear generator and the imputation ablation:

```bash
python run_nonlinear.py
python downstream_ablation.py
```

Real Perturb-seq data. Place the generated npz files under `data/`, then:

```bash
python run_real.py --data k562 --method ddid --variance profiled
python run_real.py --data k562 --method dcdfg --variance profiled
python run_real.py --data k562 --method ddid --max-cells 4000   # small-memory check
```

`run_real.py` records the peak RSS reached during the structural solve with a background
sampler; the sampler starts after the data are loaded, so the loading transient is not
included. It stores the method name in every output, which keeps the shared-solver
references distinguishable. The historical 5,000-gene full graph ran on a large-memory
machine at about 43 GB peak RSS in 80–95 minutes and is not runnable on a laptop; that
figure is the recorded resource usage of the large run, not a measurement of this
package's small checks. To build the npz files from the GEARS Replogle h5ad archives,
put them under `data/` and run `build_npz.py` or `build_full_npz.py`.

The generator keeps the solver-based diagnostics — exit reason, acyclicity feasibility,
optimizer success, final `h` and outer-iteration count — inside the per-seed NPZ and in a
single `solver_diagnostics.csv`, so a budget stop or a failed solve is recorded rather
than hidden. The CSV carries a `front_end` column (soft/full) and the code version
(`ddid-repro-v9`), which makes every row unique even though both loops fit a
`DDID_equal` and `DDID_profiled` configuration. Coverage is bounded: GOLEM, GENIE3,
mutual information and Pearson return a weight matrix only, and the factor branch records
its status without an outer-iteration count. For a formal run, summarise with `--strict`
to require identical seed sets, the expected count and matching `W_true` first:

```bash
python reproduce_synthetic.py --seeds 20
python build_table1.py --strict
```

The equal-variance loss treats a clearly negative residual sum of squares as an error
instead of clamping it away; only roundoff-level negative values are treated as zero.

The per-seed NPZ/CSV outputs and the Python 3.9 requirements for the official-code
verification are shipped with the manuscript submission package and the release assets
rather than tracked in this slim repository; this repository contains the source code
only.

## Metric conventions

Directed AUPRC/AUROC use only off-diagonal entries of the continuous weights; the
diagonal is not an edge candidate. Structural metrics take the dominant direction of
each undirected pair, rank undirected pairs, and select exactly K distinct pairs. All
ties are resolved by a seeded random draw, so results are reproducible and do not
silently favor low-indexed nodes.

## Citation

Citation details will be added once the manuscript is published.

## License

Released under the MIT License. See [LICENSE](LICENSE).
