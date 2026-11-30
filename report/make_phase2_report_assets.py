"""Figures and tables for the Phase 2 section of the report.

Reads results/classifier/*.csv (train_classifier.py), results/guidance_eval/guidance_agreement.csv
(eval/guidance_agreement.py) and the per-run results/eval/<run>/eval.csv, and writes into report/.

    uv run python report/make_phase2_report_assets.py
"""

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from protgen.metrics import identity

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report"
FAMILIES = ("AcyP", "HPr", "HU")
LAMBDAS = (0.5, 1, 2, 4)
REAL_CONTROL_IDENTITY = 0.699
DIVERSITY_SAMPLES = 100


def run_name(family, lam, seed):
    suffix = "" if seed == 42 else f"_seed{seed}"
    return "gru_unguided" + suffix if lam == 0 else f"gru_{family}_lambda{lam:g}{suffix}"


def within_set_identity(name):
    sequences = pd.read_csv(ROOT / f"results/eval/{name}/eval.csv")["sequence"].tolist()
    sequences = sequences[:DIVERSITY_SAMPLES]
    return float(np.mean([identity(a, b) for a, b in itertools.combinations(sequences, 2)]))


def prefix_figure():
    curve = pd.read_csv(ROOT / "results/classifier/accuracy_by_prefix_length.csv")
    report = pd.read_csv(ROOT / "results/classifier/prefix_accuracy.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    for split, color in (("val", "tab:blue"), ("test", "tab:orange")):
        sub = curve[(curve.split == split) & (curve.prefixes >= 500)]
        left.plot(sub.prefix_length, 100 * sub.accuracy, color=color, label=split)
    left.axhline(100 / 3, color="0.5", ls="--", lw=1, label="chance (1/3)")
    left.set_xlabel("residues seen by the classifier")
    left.set_ylabel("family accuracy (%)")
    left.set_ylim(0, 101)
    left.grid(alpha=0.3)
    left.legend(fontsize=8, loc="lower right")
    left.set_title("(a) accuracy by prefix length")

    bins = report[report.group.str.startswith("partial ") & report.group.str.contains("%")]
    width = 0.4
    for offset, (split, color) in zip((-width / 2, width / 2), (("val", "tab:blue"), ("test", "tab:orange"))):
        sub = bins[bins.split == split]
        right.bar(np.arange(len(sub)) + offset, 100 * sub.accuracy, width, color=color, label=split)
    right.set_xticks(range(10))
    right.set_xticklabels([f"{10 * i}-{10 * i + 10}" for i in range(10)], fontsize=7)
    right.set_xlabel("fraction of the sequence seen (%)")
    right.set_ylabel("family accuracy (%)")
    right.set_ylim(0, 101)
    right.grid(alpha=0.3, axis="y")
    right.set_title("(b) accuracy by fraction of sequence")
    fig.tight_layout()
    fig.savefig(OUT / "figures/phase2_classifier_prefix_accuracy.png", dpi=200)


def near_copy_fraction(family, lam):
    """Fraction of samples with identity >= 0.90 to a training sequence, averaged over seeds."""
    values = []
    for seed in (42, 43, 44):
        identity_column = pd.read_csv(ROOT / f"results/eval/{run_name(family, lam, seed)}/eval.csv")
        values.append((identity_column.nearest_identity >= 0.9).mean())
    return 100 * float(np.mean(values))


def guidance_tables():
    table = pd.read_csv(ROOT / "results/guidance_eval/guidance_agreement.csv")
    table = table[table.status.isin(["baseline", "matched"])]
    rows = []
    for family in FAMILIES:
        for lam in (0, *LAMBDAS):
            sub = table[(table.target_family == family) & (table["lambda"] == lam)]
            rows.append({
                "target": family, "lambda": lam,
                "target_count": int(sub.target_count.sum()), "n": int(sub.n_total.sum()),
                "pct_mean": 100 * sub.target_count.sum() / sub.n_total.sum(),
                "pct_min": 100 * sub.target_frac.min(), "pct_max": 100 * sub.target_frac.max(),
                "delta_pp_mean": sub.delta_target_pp.mean() if lam else np.nan,
                "delta_pp_min": sub.delta_target_pp.min() if lam else np.nan,
                "delta_pp_max": sub.delta_target_pp.max() if lam else np.nan,
                "frac_valid": sub.frac_valid.min(), "frac_unique": sub.frac_unique.min(),
                "identity_median_mean": sub.nearest_identity_median.mean(),
                "identity_median_min": sub.nearest_identity_median.min(),
                "identity_median_max": sub.nearest_identity_median.max(),
                "pct_identity_ge_0.90": near_copy_fraction(family, lam),
                "within_set_identity_seed42": within_set_identity(run_name(family, lam, 42)),
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "phase2_guidance_summary.csv", index=False)
    return table, summary


def guidance_figure(table, summary):
    colors = {"AcyP": "tab:blue", "HPr": "tab:orange", "HU": "tab:green"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for family in FAMILIES:
        sub = table[table.target_family == family]
        for seed, marker in zip((42, 43, 44), ("o", "s", "^")):
            pts = sub[sub.seed == seed].sort_values("lambda")
            axes[0].plot(pts["lambda"], 100 * pts.target_frac, marker=marker, ms=3, lw=0.6,
                         alpha=0.45, color=colors[family])
        mean = summary[summary.target == family]
        axes[0].plot(mean["lambda"], mean.pct_mean, lw=2, color=colors[family], label=family)
        axes[1].errorbar(mean["lambda"], mean.identity_median_mean,
                         yerr=[mean.identity_median_mean - mean.identity_median_min,
                               mean.identity_median_max - mean.identity_median_mean],
                         color=colors[family], lw=2, capsize=3, label=family)
        axes[2].plot(mean["lambda"], mean.within_set_identity_seed42, lw=2, marker="o",
                     color=colors[family], label=family)
    axes[1].axhline(REAL_CONTROL_IDENTITY, color="0.4", ls="--", lw=1)
    axes[1].text(0.6, REAL_CONTROL_IDENTITY - 0.012, "real held-out control", fontsize=7, color="0.4")
    axes[1].set_ylim(0.47, 0.72)
    titles = ("(a) target-family agreement", "(b) median identity to nearest training sequence",
              "(c) mean pairwise identity within a set")
    labels = ("samples assigned to target by the classifier (%)", "median nearest identity",
              "mean pairwise identity")
    for ax, title, label in zip(axes, titles, labels):
        ax.set_xscale("symlog", linthresh=0.5)
        ax.set_xticks([0, *LAMBDAS])
        ax.set_xticklabels(["0", *[f"{lam:g}" for lam in LAMBDAS]])
        ax.set_xlabel("guidance strength $\\lambda$")
        ax.set_ylabel(label)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylim(0, 102)
    fig.tight_layout()
    fig.savefig(OUT / "figures/phase2_guidance_vs_lambda.png", dpi=200)


def main():
    OUT.joinpath("figures").mkdir(parents=True, exist_ok=True)
    prefix_figure()
    table, summary = guidance_tables()
    guidance_figure(table, summary)
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
