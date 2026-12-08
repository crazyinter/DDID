"""Real-data entry point for the DDID solver and its two self-built comparators on
K562 and RPE1.

All structural backends use the low-memory Gram path (O(d^2) memory), so this script
does not allocate the explicit per-node Gram tensor. Variance mode, threshold and
subsample size are explicit command-line arguments. The background psutil sampler is
started after the data are loaded and records the maximum RSS reached during the
structural solve, not the data-loading transient and not just the value at exit;
psutil works on both Linux and Windows (the standard-library ``resource`` module is
Unix-only).

The ``dcdi`` and ``dcdfg`` choices are self-built reference implementations that
share DDID's objective; they are not the official DCDI/DCD-FG training stacks (see
README). The method name is stored in every output so the shared-solver references
stay distinguishable. Use --max-cells for a small-memory check.

Examples
  python run_real.py --data k562 --method ddid --variance equal --w-threshold 0.05
  python run_real.py --data k562 --method dcdfg --variance profiled
  python run_real.py --data k562 --method ddid --max-cells 4000
"""
import os
import time
import argparse
import threading
import numpy as np
import pandas as pd

try:
    import psutil

    class PeakMemorySampler:
        """Background sampler that keeps the maximum RSS seen during the run."""

        def __init__(self, interval=0.2):
            self.interval = interval
            self.proc = psutil.Process()
            self.peak = self.proc.memory_info().rss
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._loop, daemon=True)

        def _loop(self):
            while not self._stop.wait(self.interval):
                self.peak = max(self.peak, self.proc.memory_info().rss)

        def start(self):
            self._thread.start()

        def stop(self):
            self._stop.set()
            self._thread.join(timeout=1.0)
            self.peak = max(self.peak, self.proc.memory_info().rss)
            return self.peak / 1.0e9
except ImportError:  # psutil is in requirements.txt; keep a fallback anyway
    class PeakMemorySampler:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def stop(self):
            return float("nan")

from load_real import load_real
from profiled_solver import profiled_notears
from factor_dag import factor_dag

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "real")
DATA = {
    "k562": "dataset_k562.npz",
    "rpe1": "dataset_rpe1.npz",
    "k562_full": "full_k562.npz",
    "rpe1_full": "full_rpe1.npz",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=list(DATA), default="k562")
    ap.add_argument("--method", choices=["ddid", "dcdi", "dcdfg"], default="ddid")
    ap.add_argument("--variance", choices=["equal", "profiled"], default="profiled",
                    help="variance mode for the shared solver and the factor branch")
    ap.add_argument("--w-threshold", type=float, default=0.3,
                    help="hard threshold applied to the continuous weights")
    ap.add_argument("--lambda1", type=float, default=0.1)
    ap.add_argument("--max-cells", type=int, default=0,
                    help="subsample to this many cells (0 = all)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    X, M, D, ctrl, vn = load_real(os.path.join(HERE, "data", DATA[args.data]))
    if args.max_cells and len(X) > args.max_cells:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(X), args.max_cells, replace=False)
        X, M, D = X[idx], M[idx], D[idx]

    print(f"{args.data} {X.shape} -> {args.method} ({args.variance})", flush=True)
    sampler = PeakMemorySampler()
    sampler.start()
    t0 = time.time()
    common = dict(lambda1=args.lambda1, w_threshold=args.w_threshold)
    if args.method == "dcdfg":
        W, W_raw, diag = factor_dag(
            X, D, m=16, variance=args.variance, seed=0, **common)
    else:
        # Both ddid and the dcdi reference use the low-memory shared solver; the
        # method name is recorded in the output and diag to keep them apart.
        W, W_raw, diag = profiled_notears(
            X, D, backend="lowmem", variance=args.variance, **common)
        diag["method"] = args.method
    elapsed = time.time() - t0
    solver_peak_gb = sampler.stop()
    n_undirected = len({tuple(sorted(p)) for p in map(tuple, np.argwhere(W != 0))})

    tag = f"{args.data}_{args.method}_{args.variance}"
    np.savez_compressed(os.path.join(OUT, tag + ".npz"),
                        W=W, W_raw=W_raw, var_names=vn, method=args.method,
                        solver_peak_rss_gb=solver_peak_gb, diag=diag)
    edges = [(vn[a], vn[b], W[a, b]) for a, b in np.argwhere(W != 0)]
    pd.DataFrame(edges, columns=["source", "target", "weight"]).to_csv(
        os.path.join(OUT, tag + "_edges.csv"), index=False)
    print(f"edges directed={(W != 0).sum()} undirected={n_undirected} "
          f"h={diag['h']:.2e} exit={diag['exit_reason']} time={elapsed:.1f}s "
          f"solver_peak_rss={solver_peak_gb:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
