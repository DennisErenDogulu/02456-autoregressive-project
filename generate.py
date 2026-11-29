"""Sample protein sequences from a trained autoregressive model.

Run from the repository root with `uv run python generate.py`.
"""

import argparse
import math
from pathlib import Path

import pandas as pd
import torch

from protgen.cfg import cfg_logits, family_label, validate_cfg
from protgen.data import FAMILIES, total_tokens
from protgen.guidance import guide_logits, load_prefix_classifier, validate_guidance
from protgen.models import GRU, MLP, ConditionalGRU


ROOT = Path(__file__).resolve().parent
TOKEN_TO_ID = {token: index for index, token in enumerate(total_tokens)}


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be a finite nonnegative number")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "results/checkpoints/mlp.pt"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--train-data", type=Path, default=ROOT / "data/train.csv")
    parser.add_argument("--num-samples", type=positive_int, default=256)
    parser.add_argument(
        "--free-length",
        action="store_true",
        help="let the model end sequences with its own EOS instead of drawing each "
        "length from the training set",
    )
    parser.add_argument(
        "--max-length",
        type=positive_int,
        default=127,
        help="cap on sequence length with --free-length",
    )
    parser.add_argument("--temperature", type=positive_float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--target-family", choices=FAMILIES,
        help="family to favor when guidance strength or cfg scale is positive; with a "
        "conditional (cgru) checkpoint it is also the label sampled from",
    )
    parser.add_argument(
        "--guidance-strength", "--lambda", dest="guidance_strength",
        type=nonnegative_float, default=0.0,
        help="classifier guidance strength (default: 0, no classifier needed)",
    )
    parser.add_argument(
        "--classifier-checkpoint", type=Path,
        help="family-classifier checkpoint written by train_classifier.py",
    )
    parser.add_argument(
        "--cfg-scale", "--w", dest="cfg_scale", type=nonnegative_float, default=0.0,
        help="classifier-free guidance weight w for a cgru checkpoint: "
        "logit_cond + w * (logit_cond - logit_uncond). 0 is plain conditional sampling",
    )
    args = parser.parse_args()
    if args.cfg_scale > 0 and not args.target_family:
        parser.error("a positive --cfg-scale requires --target-family")
    if args.cfg_scale > 0 and args.guidance_strength > 0:
        parser.error("--cfg-scale and --guidance-strength are separate methods; use one")
    if args.guidance_strength > 0 and (
        not args.target_family or not args.classifier_checkpoint
    ):
        parser.error("positive guidance requires --target-family and --classifier-checkpoint")
    return args


@torch.inference_mode()
def sample_sequences(
    model: MLP | GRU | ConditionalGRU,
    num_samples: int,
    max_length: int,
    temperature: float,
    device: torch.device,
    target_lengths: list[int] | None = None,
    *,
    target_family: str | None = None,
    guidance_strength: float = 0.0,
    classifier: torch.nn.Module | None = None,
    label: int | None = None,
    cfg_scale: float = 0.0,
) -> list[str]:
    """Sample with optional prefix-plus-candidate family guidance.

    The classifier consumes full BOS-prefixed token sequences and returns raw
    family logits, with columns identified by its ``fam_to_idx`` attribute.
    Zero strength uses the original generator probabilities and needs no head.

    For a ConditionalGRU, ``label`` is the family class id to condition on (None
    samples with the null label) and ``cfg_scale`` is the classifier-free weight w.
    At w = 0 the null branch is never run, so the result is plain conditional sampling.
    """
    conditional = isinstance(model, ConditionalGRU)
    if conditional:
        validate_cfg(cfg_scale, label, model)
        if guidance_strength > 0:
            raise ValueError("classifier guidance is not combined with cfg")
    elif cfg_scale != 0 or label is not None:
        raise ValueError("label and cfg_scale need a conditional (cgru) model")
    validate_guidance(guidance_strength, target_family, classifier)
    if guidance_strength > 0:
        classifier.eval()
        prefixes = torch.full(
            (num_samples, 1), TOKEN_TO_ID["<BOS>"], dtype=torch.long, device=device
        )
    if target_lengths is not None:
        if len(target_lengths) != num_samples:
            raise ValueError("target_lengths must have one entry per sample")
        max_length = max(target_lengths)
    pad_id = TOKEN_TO_ID["<PAD>"]
    bos_id = TOKEN_TO_ID["<BOS>"]
    eos_id = TOKEN_TO_ID["<EOS>"]
    hidden = None
    if conditional:
        labels = torch.full(
            (num_samples,),
            model.null_label if label is None else label,
            dtype=torch.long, device=device,
        )
        null_labels = model.null_labels(num_samples, device)
        null_hidden = None
    if isinstance(model, (GRU, ConditionalGRU)):
        next_input = torch.full(
            (num_samples,), bos_id, dtype=torch.long, device=device
        )
    else:
        context = torch.full(
            (num_samples, model.context_length),
            pad_id,
            dtype=torch.long,
            device=device,
        )
        context[:, -1] = bos_id
    active = [True] * num_samples
    sequences = [[] for _ in range(num_samples)]

    model.eval()
    for _ in range(max_length):
        if conditional:
            logits, hidden = model.step(next_input, labels, hidden)
            if cfg_scale > 0:
                uncond, null_hidden = model.step(next_input, null_labels, null_hidden)
                logits = cfg_logits(logits, uncond, cfg_scale)
        elif isinstance(model, GRU):
            logits, hidden = model.step(next_input, hidden)
        else:
            logits = model(context)[:, -1, :]
        logits = logits / temperature
        logits[:, pad_id] = -torch.inf
        logits[:, bos_id] = -torch.inf
        if target_lengths is not None:
            logits[:, eos_id] = -torch.inf
        if guidance_strength > 0:
            # Apply the classifier term after generator temperature and masking;
            # the original softmax below normalizes over the eligible tokens.
            logits = guide_logits(
                logits, prefixes, classifier, target_family, guidance_strength,
                torch.tensor(active, dtype=torch.bool, device=device),
            )
        next_tokens = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
        if guidance_strength > 0:
            prefixes = torch.cat((prefixes, next_tokens), dim=1)
        next_token_ids = next_tokens.squeeze(1).cpu().tolist()

        for index, token_id in enumerate(next_token_ids):
            if not active[index]:
                continue
            if token_id == eos_id:
                active[index] = False
            else:
                sequences[index].append(total_tokens[token_id])
                if target_lengths is not None and len(sequences[index]) == target_lengths[index]:
                    active[index] = False

        if isinstance(model, (GRU, ConditionalGRU)):
            next_input = next_tokens.squeeze(1)
        else:
            context = torch.cat((context[:, 1:], next_tokens), dim=1)
        if not any(active):
            break

    return ["".join(sequence) for sequence in sequences]

def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but CUDA is unavailable")
    if not args.checkpoint.is_file():
        raise SystemExit(
            f"No checkpoint found at {args.checkpoint}; train the model first with "
            "`uv run python train.py --model mlp` or `--model gru`"
        )

    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or not {
        "model_config",
        "model_state_dict",
    }.issubset(checkpoint):
        raise ValueError(f"{args.checkpoint} is not a compatible model checkpoint")

    model_type = checkpoint.get("model_type", "mlp")
    model_config = checkpoint["model_config"]
    if model_type not in ("mlp", "gru", "cgru"):
        raise ValueError(f"Unsupported model type in checkpoint: {model_type!r}")
    if not isinstance(model_config, dict):
        raise ValueError(f"Invalid model configuration in {args.checkpoint}")
    if model_config.get("vocab_size") != len(total_tokens):
        raise ValueError("Checkpoint vocabulary size does not match the project vocabulary")
    if model_config.get("pad_token_id") != TOKEN_TO_ID["<PAD>"]:
        raise ValueError("Checkpoint padding token does not match the project vocabulary")

    if model_type == "mlp":
        model = MLP(**model_config)
    elif model_type == "cgru":
        model = ConditionalGRU(**model_config)
    else:
        model = GRU(**model_config)
    model = model.to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    label = None
    if model_type == "cgru":
        label = family_label(checkpoint, model, args.target_family)
    elif args.cfg_scale > 0:
        raise SystemExit("--cfg-scale needs a cgru checkpoint (see train.py --model cgru)")
    classifier = None
    if args.guidance_strength > 0:
        classifier = load_prefix_classifier(args.classifier_checkpoint, device)

    target_lengths = None
    if not args.free_length:
        train_lengths = torch.tensor(
            pd.read_csv(args.train_data)["sequence"].str.len().to_numpy()
        )
        picks = torch.randint(len(train_lengths), (args.num_samples,))
        target_lengths = train_lengths[picks].tolist()

    sequences = sample_sequences(
        model,
        num_samples=args.num_samples,
        max_length=args.max_length,
        temperature=args.temperature,
        device=device,
        target_lengths=target_lengths,
        target_family=args.target_family,
        guidance_strength=args.guidance_strength,
        classifier=classifier,
        label=label,
        cfg_scale=args.cfg_scale,
    )

    out = args.out or ROOT / f"results/sequences/{model_type}_samples.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "id": [f"{model_type}_{index:04d}" for index in range(len(sequences))],
            "sequence": sequences,
        }
    ).to_csv(out, index=False)
    lengths = [len(sequence) for sequence in sequences]
    if args.free_length:
        ended_early = sum(length < args.max_length for length in lengths)
        length_note = f"{ended_early} ended with EOS before max length"
    else:
        length_note = f"lengths drawn from {args.train_data.name}"
    print(
        f"Wrote {len(sequences)} sequences to {out}; {length_note}, "
        f"length min/mean/max {min(lengths)}/{sum(lengths) / len(lengths):.1f}/{max(lengths)}"
    )


if __name__ == "__main__":
    main()
