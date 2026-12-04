import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.models import GRU, MLP, ConditionalGRU

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("mlp", "gru", "cgru"), default="mlp")
    parser.add_argument("--train-data", type=Path, default=ROOT / "data/train.csv")
    parser.add_argument("--val-data", type=Path, default=ROOT / "data/val.csv")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-dropout", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def run_epoch(
    model: MLP | GRU | ConditionalGRU,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    label_dropout: float = 0.0,
    force_null: bool = False,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    conditional = isinstance(model, ConditionalGRU)

    total_loss = 0.0
    total_tokens = 0
    correct = 0

    with torch.set_grad_enabled(training):
        for tokens, targets, labels, lengths in loader:
            max_len = lengths.max().item() + 1
            tokens = tokens[:, :max_len].to(device, non_blocking=True)
            targets = targets[:, :max_len].to(device, non_blocking=True)

            valid = targets != IGNORE_INDEX
            n_tokens = valid.sum().item()

            if training:
                optimizer.zero_grad(set_to_none=True)

            if conditional:
                labels = labels.to(device, non_blocking=True)
                if force_null:
                    labels = model.null_labels(labels.size(0), device)
                else:
                    labels = model.drop_labels(labels, label_dropout)
                logits = model(tokens, labels)
            else:
                logits = model(tokens)

            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )

            if training:
                (loss_sum / n_tokens).backward()
                optimizer.step()

            total_loss += loss_sum.item()
            total_tokens += n_tokens
            correct += ((logits.argmax(dim=-1) == targets) & valid).sum().item()

    return total_loss / total_tokens, correct / total_tokens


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
    assert train_data.vocab == val_data.vocab, "Train/val vocab mismatch"

    g = torch.Generator().manual_seed(args.seed)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, generator=g, pin_memory=pin
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False, pin_memory=pin
    )

    model_config = {
        "vocab_size": train_data.vocab_size,
        "pad_token_id": train_data.vocab["<PAD>"],
        "embedding_dim": args.embedding_dim,
        "hidden_dim": args.hidden_dim or (256 if args.model == "mlp" else 128),
        "dropout": args.dropout,
    }
    if args.model == "mlp":
        model = MLP(**model_config)
    elif args.model == "gru":
        model_config["num_layers"] = args.num_layers
        model = GRU(**model_config)
    else:
        model_config["num_layers"] = args.num_layers
        model_config["num_classes"] = len(train_data.fam_to_idx)
        model = ConditionalGRU(**model_config)

    conditional = isinstance(model, ConditionalGRU)
    model = model.to(device)
    checkpoint = args.checkpoint or ROOT / f"results/checkpoints/{args.model}.pt"
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    print(f"device={device} | train={len(train_data)} | val={len(val_data)}")
    if conditional:
        print(f"families={train_data.fam_to_idx} | null={model.null_label} | p_drop={args.label_dropout}")

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = run_epoch(
            model, train_loader, device, optimizer, label_dropout=args.label_dropout
        )
        val_loss, val_acc = run_epoch(model, val_loader, device)
        null_val_loss = (
            run_epoch(model, val_loader, device, force_null=True)[0]
            if conditional
            else None
        )
        dt = time.perf_counter() - t0

        msg = (
            f"epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.1%} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.1%} "
        )
        if conditional:
            msg += f"null_val_loss={null_val_loss:.4f} "
        print(f"{msg}({dt:.1f}s)")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            state = {
                "model_type": args.model,
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "epoch": epoch,
                "val_loss": val_loss,
                "training_config": {
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "seed": args.seed,
                    "dropout": args.dropout,
                },
            }
            if conditional:
                state["null_label"] = model.null_label
                state["fam_to_idx"] = train_data.fam_to_idx
                state["null_val_loss"] = null_val_loss
                state["training_config"]["label_dropout"] = args.label_dropout
            torch.save(state, checkpoint)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    print(f"best val_loss={best_val_loss:.4f} (epoch {best_epoch}) -> {checkpoint}")


if __name__ == "__main__":
    main()