import argparse
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from protgen.data import FAMILIES
from protgen.guidance import load_prefix_classifier
from protgen.metrics.guidance_sweep import evaluate_sequences, read_samples, summarize_setting

CLASSIFIER_CKPT = ROOT / "results/checkpoints/family_classifier.pt"
WEEK3_CKPT = ROOT / "results/checkpoints/gru_h256_l2.pt"
WEEK3_MANIFEST = ROOT / "eval/guidance_runs.csv"
TRAIN_DATA = ROOT / "data/train.csv"

LAMBDAS = [0, 0.5, 1, 2, 4]
THREADS = 4
BATCH_SIZE = 128


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target-family", choices=FAMILIES, default="HU")
    p.add_argument("--weights", nargs="+", type=float, default=[0, 1, 3, 5])
    p.add_argument("--num-samples", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "results/checkpoints/cgru_h256_l2.pt")
    p.add_argument("--week3", choices=("existing", "generate", "both", "none"), default="existing")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results/cfg_sweep/HU_seed42")
    p.add_argument("--reuse", action="store_true")
    return p.parse_args()


def plot_results(df, out, family):
    cfg = df[df["method"] == "CFG"].sort_values("strength")

    fig, ax = plt.subplots(figsize=(6, 4))
    rates = cfg["classifier_estimated_target_family_rate"]
    yerr = [(rates - cfg["rate_ci_low"]).clip(lower=0), (cfg["rate_ci_high"] - rates).clip(lower=0)]
    ax.errorbar(cfg["strength"], rates, yerr=yerr, fmt="o-", capsize=4)
    ax.set(xlabel="w", ylabel=f"{family} rate", ylim=(-0.03, 1.08))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "rate_vs_w.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, (col, ylabel) in zip(axes, [
        ("unique_sequence_fraction", "Unique fraction"),
        ("mean_pairwise_3mer_jaccard", "3-mer Jaccard distance"),
    ]):
        ax.plot(cfg["strength"], cfg[col], "o-")
        ax.set(xlabel="w", ylabel=ylabel, ylim=(-0.03, 1.08))
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "diversity_vs_w.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, grp in df.groupby("method", sort=False):
        ax.scatter(grp["mean_pairwise_3mer_jaccard"], grp["classifier_estimated_target_family_rate"], label=method)
    ax.set(xlabel="3-mer Jaccard distance", ylabel=f"{family} rate", ylim=(-0.04, 1.08))
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "rate_vs_diversity.png", dpi=160)
    plt.close(fig)


def run_generate(setting, method, strength, args, out, device):
    is_cfg = method == "CFG"
    run_dir = out / setting
    run_dir.mkdir(exist_ok=True)
    samples_path = run_dir / "sequences.csv"

    if args.reuse and samples_path.is_file():
        return samples_path

    ckpt = args.checkpoint if is_cfg else WEEK3_CKPT
    cmd = [
        sys.executable, str(ROOT / "generate.py"),
        "--checkpoint", str(ckpt.resolve()),
        "--out", str(samples_path),
        "--num-samples", str(args.num_samples),
        "--seed", str(args.seed),
        "--temperature", "1.0",
        "--device", device,
        "--train-data", str(TRAIN_DATA.resolve()),
        "--max-length", "127",
        "--target-family", args.target_family,
        "--cfg-scale" if is_cfg else "--guidance-strength", str(strength),
    ]
    if not is_cfg and strength > 0:
        cmd += ["--classifier-checkpoint", str(CLASSIFIER_CKPT.resolve())]

    env = {**os.environ, "OMP_NUM_THREADS": str(THREADS), "MKL_NUM_THREADS": str(THREADS)}
    with (run_dir / "generation.log").open("w") as log:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)

    df = pd.read_csv(samples_path, keep_default_na=False, skip_blank_lines=False)
    df["id"] = [f"{setting}_{i:04d}" for i in range(len(df))]
    df.to_csv(samples_path, index=False)
    return samples_path


def run_eval(setting, method, strength, samples_path, n_req, classifier, args, out, device):
    frame = read_samples(samples_path) if samples_path.is_file() else pd.DataFrame(columns=["id", "sequence"])
    frame = frame.copy()
    frame["setting"] = setting

    table = evaluate_sequences(frame, classifier, args.target_family, device, BATCH_SIZE)
    table.to_csv(out / f"{setting}.evaluated.csv", index=False)

    summary = summarize_setting(table, n_req, args.target_family)
    return {"setting": setting, "method": method, "strength": strength, **summary}


def main():
    args = parse_args()
    torch.set_num_threads(THREADS)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classifier = load_prefix_classifier(CLASSIFIER_CKPT, torch.device(device))

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for w in args.weights:
        setting = f"cfg_{args.target_family}_w{w:g}_seed{args.seed}_n{args.num_samples}"
        path = run_generate(setting, "CFG", w, args, out, device)
        rows.append(run_eval(setting, "CFG", w, path, args.num_samples, classifier, args, out, device))

    if args.week3 in ("generate", "both"):
        for lam in LAMBDAS:
            setting = f"cg_{args.target_family}_lambda{lam:g}_seed{args.seed}_n{args.num_samples}"
            path = run_generate(setting, "CG", lam, args, out, device)
            rows.append(run_eval(setting, "CG", lam, path, args.num_samples, classifier, args, out, device))

    if args.week3 in ("existing", "both"):
        manifest = pd.read_csv(WEEK3_MANIFEST, keep_default_na=False)
        for lam in LAMBDAS:
            m = manifest[(manifest["seed"] == args.seed) & (manifest["lambda"] == lam)]
            m = m[(m["target_family"] == args.target_family) | ((lam == 0) & (m["target_family"] == ""))]
            rec = m.iloc[0]
            rows.append(run_eval(
                f"existing_{rec['run_id']}", "CG (existing)", lam,
                ROOT / rec["csv"], int(rec["num_samples"]), classifier, args, out, device,
            ))

    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    plot_results(df, out, args.target_family)

    cols = ["setting", "evaluated_count", "classifier_estimated_target_family_rate",
            "unique_sequence_fraction", "mean_pairwise_3mer_jaccard"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()