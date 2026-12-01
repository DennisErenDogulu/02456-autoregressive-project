import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.models import GRU, FamilyClassifier

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone",
        type=Path,
        default=ROOT / "results/checkpoints/gru_h256_l2.pt",
    )
    parser.add_argument("--train-data", type=Path, default=ROOT / "data/train.csv")
    parser.add_argument("--val-data", type=Path, default=ROOT / "data/val.csv")
    parser.add_argument("--test-data", type=Path, default=ROOT / "data/test.csv")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--head-hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--min-prefix", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def load_backbone(path: Path, device: torch.device) -> tuple[GRU, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    assert ckpt.get("model_type") == "gru", f"Expected a GRU checkpoint, got {ckpt.get('model_type')}"

    config = ckpt["model_config"]
    backbone = GRU(**config)
    backbone.load_state_dict(ckpt["model_state_dict"])
    backbone.to(device).eval().requires_grad_(False)
    return backbone, config


def prefix_mask(lengths: torch.Tensor, num_positions: int, min_prefix: int) -> torch.Tensor:
    pos = torch.arange(num_positions, device=lengths.device)
    return (pos.unsqueeze(0) >= min_prefix) & (pos.unsqueeze(0) <= lengths.unsqueeze(1))


def run_epoch(
    backbone: GRU,
    head: FamilyClassifier,
    loader: DataLoader,
    device: torch.device,
    min_prefix: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    head.train(training)

    total_loss = 0.0
    total_prefixes = 0
    correct = 0

    for tokens, _, labels, lengths in loader:
        lengths = lengths.to(device, non_blocking=True)
        num_pos = lengths.max().item() + 1
        tokens = tokens[:, :num_pos].to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        mask = prefix_mask(lengths, num_pos, min_prefix)
        n_prefixes = mask.sum().item()
        if n_prefixes == 0:
            continue

        with torch.no_grad():
            states = backbone.hidden_states(tokens)

        with torch.set_grad_enabled(training):
            logits = head(states)[mask]
            targets = labels.unsqueeze(1).expand(-1, num_pos)[mask]
            loss_sum = F.cross_entropy(logits, targets, reduction="sum")

            if training:
                optimizer.zero_grad(set_to_none=True)
                (loss_sum / n_prefixes).backward()
                optimizer.step()

        total_loss += loss_sum.item()
        total_prefixes += n_prefixes
        correct += (logits.argmax(dim=-1) == targets).sum().item()

    return total_loss / total_prefixes, correct / total_prefixes


@torch.inference_mode()
def collect_predictions(
    backbone: GRU,
    head: FamilyClassifier,
    loader: DataLoader,
    device: torch.device,
    min_prefix: int,
) -> pd.DataFrame:
    head.eval()
    records = []

    for tokens, _, labels, lengths in loader:
        lengths = lengths.to(device)
        num_pos = lengths.max().item() + 1
        tokens = tokens[:, :num_pos].to(device)
        labels = labels.to(device)

        mask = prefix_mask(lengths, num_pos, min_prefix)
        if not mask.any():
            continue

        logits = head(backbone.hidden_states(tokens))
        targets = labels.unsqueeze(1).expand(-1, num_pos)
        positions = torch.arange(num_pos, device=device).expand(tokens.size(0), -1)
        seq_lengths = lengths.unsqueeze(1).expand(-1, num_pos)

        flat_logits = logits[mask]
        flat_targets = targets[mask]
        nll = F.cross_entropy(flat_logits, flat_targets, reduction="none")
        records.append(
            pd.DataFrame(
                {
                    "prefix_length": positions[mask].cpu().numpy(),
                    "sequence_length": seq_lengths[mask].cpu().numpy(),
                    "label": flat_targets.cpu().numpy(),
                    "prediction": flat_logits.argmax(dim=-1).cpu().numpy(),
                    "nll": nll.cpu().numpy(),
                }
            )
        )

    return pd.concat(records, ignore_index=True)


def accuracy_by_length(predictions: pd.DataFrame) -> pd.DataFrame:
    df = predictions.assign(correct=predictions["prediction"] == predictions["label"])
    return (
        df.groupby("prefix_length")
        .agg(
            prefixes=("correct", "size"),
            accuracy=("correct", "mean"),
            mean_nll=("nll", "mean"),
        )
        .reset_index()
        .sort_values("prefix_length")
    )


def prefix_report(predictions: pd.DataFrame, families: tuple[str, ...]) -> pd.DataFrame:
    df = predictions.assign(correct=predictions["prediction"] == predictions["label"])
    clean = df["prefix_length"] == df["sequence_length"]
    pct = 100 * df["prefix_length"] / df["sequence_length"].clip(lower=1)
    rows = []

    def add_row(name: str, subset: pd.DataFrame):
        if subset.empty:
            return
        rows.append(
            {
                "group": name,
                "prefixes": len(subset),
                "accuracy": subset["correct"].mean(),
                "mean_nll": subset["nll"].mean(),
            }
        )

    add_row("clean (full sequence)", df[clean])
    add_row("partial (every prefix)", df[~clean])
    for low in range(0, 100, 10):
        add_row(f"partial {low:>2}-{low + 10:>3}%", df[(pct >= low) & (pct < low + 10) & ~clean])
    for length in (5, 10, 20, 30, 50):
        add_row(f"first {length} residues", df[df["prefix_length"] == length])
    for idx, fam in enumerate(families):
        add_row(f"clean, family {fam}", df[clean & (df["label"] == idx)])
    add_row("all prefixes", df)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    train_data = ProteinDataset(args.train_data)
    val_data = ProteinDataset(args.val_data)
    assert train_data.fam_to_idx == val_data.fam_to_idx, "Train/val family mapping mismatch"

    g = torch.Generator().manual_seed(args.seed)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, generator=g, pin_memory=pin
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False, pin_memory=pin
    )

    backbone, backbone_config = load_backbone(args.backbone, device)
    head_config = {
        "hidden_dim": backbone_config["hidden_dim"],
        "num_classes": len(train_data.fam_to_idx),
        "head_hidden_dim": args.head_hidden_dim,
        "dropout": args.dropout,
    }
    head = FamilyClassifier(**head_config).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    checkpoint_path = args.checkpoint or ROOT / "results/checkpoints/family_classifier.pt"
    n_frozen = sum(p.numel() for p in backbone.parameters())
    n_trainable = sum(p.numel() for p in head.parameters())
    print(f"device={device} | backbone={args.backbone} ({n_frozen:,} frozen) | head={n_trainable:,} trainable")
    print(f"families={train_data.fam_to_idx} | train={len(train_data)} | val={len(val_data)}")

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = run_epoch(
            backbone, head, train_loader, device, args.min_prefix, optimizer
        )
        val_loss, val_acc = run_epoch(
            backbone, head, val_loader, device, args.min_prefix
        )
        dt = time.perf_counter() - t0
        print(
            f"epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.1%} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.1%} ({dt:.1f}s)"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            no_improve = 0
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "head_state_dict": head.state_dict(),
                    "head_config": head_config,
                    "backbone_state_dict": backbone.state_dict(),
                    "backbone_config": backbone_config,
                    "backbone_checkpoint": str(args.backbone),
                    "fam_to_idx": train_data.fam_to_idx,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "training_config": {
                        "batch_size": args.batch_size,
                        "learning_rate": args.learning_rate,
                        "weight_decay": args.weight_decay,
                        "dropout": args.dropout,
                        "min_prefix": args.min_prefix,
                        "seed": args.seed,
                    },
                },
                checkpoint_path,
            )
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    print(f"best val_loss={best_val_loss:.4f} (acc={best_val_acc:.1%}, epoch {best_epoch}) -> {checkpoint_path}")

    best = torch.load(checkpoint_path, map_location=device, weights_only=True)
    head.load_state_dict(best["head_state_dict"])

    families = tuple(train_data.fam_to_idx)
    report_path = args.report or ROOT / "results/classifier/prefix_accuracy.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    reports, curves = [], []
    for split_name, split_path in (("val", args.val_data), ("test", args.test_data)):
        if not split_path.is_file():
            print(f"skipping {split_name}: {split_path} not found")
            continue
        split_data = ProteinDataset(split_path)
        split_loader = DataLoader(split_data, batch_size=args.batch_size, shuffle=False)
        preds = collect_predictions(backbone, head, split_loader, device, args.min_prefix)

        report = prefix_report(preds, families).assign(split=split_name)
        reports.append(report)
        curves.append(accuracy_by_length(preds).assign(split=split_name))

        print(f"\n{split_name}: {len(split_data)} sequences, {len(preds):,} prefixes")
        print(
            report[["group", "prefixes", "accuracy", "mean_nll"]].to_string(
                index=False,
                formatters={"accuracy": "{:.1%}".format, "mean_nll": "{:.4f}".format},
            )
        )

    if reports:
        cols = ["split", "group", "prefixes", "accuracy", "mean_nll"]
        pd.concat(reports, ignore_index=True)[cols].to_csv(report_path, index=False)
        print(f"\nsaved {report_path}")

    if curves:
        curve_path = report_path.with_name("accuracy_by_prefix_length.csv")
        cols = ["split", "prefix_length", "prefixes", "accuracy", "mean_nll"]
        pd.concat(curves, ignore_index=True)[cols].to_csv(curve_path, index=False)
        print(f"saved {curve_path}")


if __name__ == "__main__":
    main()