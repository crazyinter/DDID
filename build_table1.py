"""Unified rebuild of the 11-row main table and paired tests from per-seed NPZ.

No model is retrained. The four DDID configurations (soft/full front end crossed with
equal/profiled variance) come from the two NPZ directories; the seven comparators
(DCDI, DCD-FG, GOLEM, NOTEARS, GENIE3, MI, Pearson) come from the soft directory.

Both the generator (reproduce_synthetic.py) and this script default to the same
results root, ``<package>/results``, and both accept --results-dir, so a clean run of
generate -> aggregate needs no manual file move.

Outputs under <results-dir>/:
  table1_summary.csv   11 rows, mean +- sd AUPRC and the other metrics
  table1_paired.csv    pre-specified 2x2 contrasts, the front-end x variance
                       interaction (difference in differences), and the
                       DDID-vs-comparator family with raw Wilcoxon p, Holm-adjusted
                       p, 95% CI and Cohen d_z
  table1.tex           LaTeX fragment for the main table
"""
import os
import csv
import argparse
import numpy as np
from scipy import stats

from repro.metrics import continuous_metrics, structure_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.join(HERE, "results")

# (row label, subdirectory, key inside the NPZ)
DDID_ROWS = [
    ("DDID_soft_equal", "synthetic_perseed", "DDID_equal"),
    ("DDID_soft_profiled", "synthetic_perseed", "DDID_profiled"),
    ("DDID_full_equal", "full_perseed", "DDID_equal"),
    ("DDID_full_profiled", "full_perseed", "DDID_profiled"),
]
COMPARATORS = ["DCDI", "DCD-FG", "GOLEM", "NOTEARS", "GENIE3", "MI", "Pearson"]
ALL_ROWS = [r[0] for r in DDID_ROWS] + COMPARATORS
N_SEEDS = 20
SYMMETRIC = {"Pearson"}  # no meaningful orientation score
# Display names use a hyphen; the per-seed NPZ stores an underscore key.
NPZ_KEY = {"DCD-FG": "DCD_FG"}


def npz_key(name):
    return NPZ_KEY.get(name, name)


def holm_adjust(pvals):
    """Standard step-down Holm: monotone cumulative maximum, capped at 1."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def discover_seeds(soft_dir, full_dir):
    """Seed numbers present in both directories, in order (no hard-coded count)."""
    def seeds(d):
        out = []
        for fn in os.listdir(d):
            if fn.startswith("seed") and fn.endswith(".npz"):
                out.append(int(fn[4:-4]))
        return set(out)
    s_soft, s_full = seeds(soft_dir), seeds(full_dir)
    only_soft, only_full = sorted(s_soft - s_full), sorted(s_full - s_soft)
    if only_soft or only_full:
        print("WARNING: seed sets differ; only the intersection is used. "
              "soft-only=%s full-only=%s" % (only_soft, only_full))
    common = sorted(s_soft & s_full)
    if not common:
        raise SystemExit("no common per-seed NPZ found in the two directories")
    return common


def validate_run(soft_dir, full_dir, expected=20):
    """Strict check for a formal run: identical seed sets, the expected count, and the
    same W_true for every seed. Raises instead of silently mixing partial runs."""
    def seeds(d):
        return {int(fn[4:-4]) for fn in os.listdir(d)
                if fn.startswith("seed") and fn.endswith(".npz")}
    s_soft, s_full = seeds(soft_dir), seeds(full_dir)
    if s_soft != s_full:
        raise SystemExit(
            "strict validation failed: seed sets differ (soft-only=%s, full-only=%s)"
            % (sorted(s_soft - s_full), sorted(s_full - s_soft)))
    if len(s_soft) != expected:
        raise SystemExit(
            "strict validation failed: found %d seeds, expected %d"
            % (len(s_soft), expected))
    for seed in sorted(s_soft):
        fn = "seed%02d.npz" % seed
        w_soft = np.load(os.path.join(soft_dir, fn))["W_true"]
        w_full = np.load(os.path.join(full_dir, fn))["W_true"]
        if not np.array_equal(w_soft, w_full):
            raise SystemExit(
                "strict validation failed: W_true mismatch for seed %d" % seed)
    print("strict validation passed: %d seeds, identical sets and W_true" % expected)


def collect(soft_dir, full_dir, seed_list):
    series = {row: [] for row in ALL_ROWS}
    extra = {row: {} for row in ALL_ROWS}
    for seed in seed_list:
        fn = "seed%02d.npz" % seed
        ds = np.load(os.path.join(soft_dir, fn))
        df = np.load(os.path.join(full_dir, fn))
        W_true = ds["W_true"]
        K = int((W_true != 0).sum())
        for label, sub, key in DDID_ROWS:
            d = ds if sub == "synthetic_perseed" else df
            cont, thr = d[key + "_cont"], d[key + "_thr"]
            auprc, auroc = continuous_metrics(W_true, cont)
            c = structure_metrics(W_true, cont, K=K, tie_seed=0, return_counts=True)
            series[label].append(auprc)
            extra[label].setdefault("auroc", []).append(auroc)
            extra[label].setdefault("f1", []).append(c["f1"])
            extra[label].setdefault("shd", []).append(c["shd"])
            extra[label].setdefault("orient", []).append(c["orientation"])
            extra[label].setdefault("edges", []).append(int((thr != 0).sum()))
        for name in COMPARATORS:
            base = npz_key(name)
            cont, thr = ds[base + "_cont"], ds[base + "_thr"]
            auprc, auroc = continuous_metrics(W_true, cont)
            c = structure_metrics(W_true, cont, K=K, tie_seed=0, return_counts=True)
            series[name].append(auprc)
            extra[name].setdefault("auroc", []).append(auroc)
            extra[name].setdefault("f1", []).append(c["f1"])
            extra[name].setdefault("shd", []).append(c["shd"])
            extra[name].setdefault("orient", []).append(c["orientation"])
            extra[name].setdefault("edges", []).append(int((thr != 0).sum()))
    return {k: np.array(v) for k, v in series.items()}, extra


def write_summary(series, extra, root):
    rows = []
    for row in ALL_ROWS:
        a = series[row]
        orient = "N/A" if row in SYMMETRIC else "%.3f" % np.mean(extra[row]["orient"])
        sd = a.std(ddof=1) if len(a) > 1 else 0.0
        rows.append([
            row, "%.4f" % a.mean(), "%.4f" % sd,
            "%.3f" % np.mean(extra[row]["auroc"]),
            "%.3f" % np.mean(extra[row]["f1"]),
            "%.2f" % np.mean(extra[row]["shd"]),
            orient, "%.1f" % np.mean(extra[row]["edges"])])
    with open(os.path.join(root, "table1_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "AUPRC_mean", "AUPRC_sd", "AUROC", "F1", "SHD",
                    "orientation", "edges"])
        w.writerows(rows)
    return rows


def contrast(label, a, b):
    """Paired contrast of two per-seed series: raw p, CI, Cohen d_z."""
    d = a - b
    se = d.std(ddof=1) / np.sqrt(len(d))
    tcrit = stats.t.ppf(0.975, len(d) - 1)
    try:
        wp = stats.wilcoxon(a, b).pvalue
    except ValueError:
        wp = 1.0
    dz = d.mean() / d.std(ddof=1)
    return {"comparison": label, "mean_diff": "%.4f" % d.mean(),
            "wilcoxon_p": float(wp), "CI_low": "%.4f" % (d.mean() - tcrit * se),
            "CI_high": "%.4f" % (d.mean() + tcrit * se), "cohen_dz": "%.3f" % dz}


def write_paired(series, root):
    rows = []
    s = series
    # Pre-specified 2x2 contrasts: raw p (no multiplicity correction in this set).
    prespec = [
        contrast("full minus soft (equal)",
                 s["DDID_full_equal"], s["DDID_soft_equal"]),
        contrast("full minus soft (profiled)",
                 s["DDID_full_profiled"], s["DDID_soft_profiled"]),
        contrast("equal minus profiled (soft)",
                 s["DDID_soft_equal"], s["DDID_soft_profiled"]),
        contrast("equal minus profiled (full)",
                 s["DDID_full_equal"], s["DDID_full_profiled"]),
    ]
    for r in prespec:
        r["family"] = "2x2"
    rows.extend(prespec)

    # Front-end x variance interaction: does the front-end effect differ between
    # the two variance modes? One per-seed difference in differences.
    did = (s["DDID_full_profiled"] - s["DDID_soft_profiled"]) - \
          (s["DDID_full_equal"] - s["DDID_soft_equal"])
    r = contrast("interaction (front-end effect: profiled minus equal)",
                 did, np.zeros_like(did))
    r["family"] = "interaction"
    rows.append(r)

    # One family: every DDID configuration against every comparator.
    base = []
    for label, _, _ in DDID_ROWS:
        for comp in COMPARATORS:
            r = contrast("%s minus %s" % (label, comp), series[label], series[comp])
            r["family"] = "baseline"
            base.append(r)
    adj = holm_adjust([r["wilcoxon_p"] for r in base])
    for r, ap in zip(base, adj):
        r["holm_p"] = "%.6f" % ap
        r["holm_result"] = "sig" if ap <= 0.05 else "ns"
    rows.extend(base)

    with open(os.path.join(root, "table1_paired.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "comparison", "mean_diff", "wilcoxon_p", "CI_low",
                    "CI_high", "cohen_dz", "holm_p", "holm_result"])
        for r in rows:
            w.writerow([r["family"], r["comparison"], r["mean_diff"],
                        "%.6f" % r["wilcoxon_p"], r["CI_low"], r["CI_high"],
                        r["cohen_dz"], r.get("holm_p", ""), r.get("holm_result", "")])
    return rows


def write_tex(summary_rows, root):
    labels = {
        "DDID_soft_equal": "DDID (soft, equal)",
        "DDID_soft_profiled": "DDID (soft, profiled)",
        "DDID_full_equal": "DDID (full, equal)",
        "DDID_full_profiled": "DDID (full, profiled)",
        "DCDI": "DCDI (Gram reference)", "DCD-FG": "DCD-FG (self-built)",
        "GOLEM": "GOLEM", "NOTEARS": "NOTEARS", "GENIE3": "GENIE3",
        "MI": "MI", "Pearson": "Pearson",
    }
    lines = [
        "\\begin{table}[H]", "\\centering\\footnotesize",
        "\\begin{tabular}{lcccccc}", "\\toprule",
        "Method & AUPRC & AUROC & F1 & SHD & Orient. & Edges\\\\", "\\midrule",
    ]
    for r in summary_rows:
        lines.append(f"{labels[r[0]]} & {r[1]}$\\pm${r[2]} & {r[3]} & {r[4]} & "
                     f"{r[5]} & {r[6]} & {r[7]}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(root, "table1.tex"), "w") as fh:
        fh.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=DEFAULT_ROOT,
                    help="results root containing synthetic_perseed/ and full_perseed/")
    ap.add_argument("--strict", action="store_true",
                    help="formal run: assert identical seed sets, the expected count "
                         "and matching W_true before summarising")
    ap.add_argument("--expected-seeds", type=int, default=20,
                    help="seed count required under --strict (default 20)")
    args = ap.parse_args()
    root = os.path.abspath(args.results_dir)
    soft_dir = os.path.join(root, "synthetic_perseed")
    full_dir = os.path.join(root, "full_perseed")
    for d in (soft_dir, full_dir):
        if not os.path.isdir(d):
            raise SystemExit(
                "missing %s — run reproduce_synthetic.py first (same --results-dir)" % d)

    if args.strict:
        validate_run(soft_dir, full_dir, args.expected_seeds)
    seed_list = discover_seeds(soft_dir, full_dir)
    print("seeds:", len(seed_list), seed_list)
    series, extra = collect(soft_dir, full_dir, seed_list)
    summary_rows = write_summary(series, extra, root)
    paired = write_paired(series, root)
    write_tex(summary_rows, root)
    print("results root:", root)
    print("=== Table 1 (11 rows) ===")
    for r in summary_rows:
        print(r)
    print("\n=== 2x2 and interaction contrasts ===")
    for r in paired:
        if r["family"] in ("2x2", "interaction"):
            print(r["family"], "|", r["comparison"], r["mean_diff"],
                  "p=%.6f" % r["wilcoxon_p"], "dz=", r["cohen_dz"],
                  "CI", r["CI_low"], r["CI_high"])
    print("\n=== baseline family (Holm) significant count ===")
    sig = [r for r in paired if r["family"] == "baseline"
           and r["holm_result"] == "sig"]
    nbase = sum(r["family"] == "baseline" for r in paired)
    print("%d / %d significant" % (len(sig), nbase))


if __name__ == "__main__":
    main()
