import itertools
import math

import torch

from protgen.data import FAMILIES, total_tokens
from protgen.metrics.sequences import is_valid, read_sequences

TOKEN_ID = {token: index for index, token in enumerate(total_tokens)}
Z = 1.959964


def read_samples(path):
    return read_sequences(path)[["id", "sequence"]]


def wilson(k, n):
    if n == 0:
        return math.nan, math.nan
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return centre - half, centre + half


def diversity(sequences):
    valid = [s for s in sequences if is_valid(s)]
    kmers = [{s[i:i + 3] for i in range(len(s) - 2)} for s in valid]
    distances = []
    for a, b in itertools.combinations(kmers, 2):
        union = a | b
        distances.append(1 - len(a & b) / len(union) if union else 0.0)
    return {
        "unique_sequence_fraction": len(set(sequences)) / len(sequences) if sequences else math.nan,
        "mean_pairwise_3mer_jaccard": sum(distances) / len(distances) if distances else math.nan,
    }


@torch.inference_mode()
def evaluate_sequences(frame, classifier, target_family, device="cpu", batch_size=128):
    table = frame.copy().reset_index(drop=True)
    table["sequence"] = table["sequence"].fillna("").astype(str).str.strip().str.upper()
    table["length"] = table["sequence"].str.len()
    table["valid"] = table["sequence"].map(is_valid).astype(bool)
    table["status"] = ["evaluated" if v else "invalid" for v in table["valid"]]
    table["predicted_family"] = ""
    for family in FAMILIES:
        table[f"p_{family}"] = math.nan

    idx_to_fam = {i: f for f, i in classifier.fam_to_idx.items()}
    classifier.eval()
    for _, group in table[table["valid"]].groupby("length"):
        indices = group.index.tolist()
        for start in range(0, len(indices), batch_size):
            chunk = indices[start:start + batch_size]
            tokens = torch.tensor(
                [[TOKEN_ID["<BOS>"]] + [TOKEN_ID[r] for r in s] for s in table.loc[chunk, "sequence"]],
                dtype=torch.long, device=device,
            )
            probs = classifier(tokens).softmax(-1).cpu()
            table.loc[chunk, "predicted_family"] = [idx_to_fam[i] for i in probs.argmax(-1).tolist()]
            for family in FAMILIES:
                table.loc[chunk, f"p_{family}"] = probs[:, classifier.fam_to_idx[family]].tolist()

    table["target_probability"] = table[f"p_{target_family}"]
    return table


def summarize_setting(table, requested_count, target_family):
    evaluated = table[table["status"] == "evaluated"]
    n = len(evaluated)
    k = int((evaluated["predicted_family"] == target_family).sum())
    low, high = wilson(k, n)
    result = {
        "requested_count": requested_count,
        "generated_count": len(table),
        "evaluated_count": n,
        "target_count": k,
        "classifier_estimated_target_family_rate": k / n if n else math.nan,
        "rate_ci_low": low,
        "rate_ci_high": high,
        "mean_target_probability": evaluated["target_probability"].mean(),
        "length_mean": evaluated["length"].mean(),
    }
    for family in FAMILIES:
        result[f"count_{family}"] = int((evaluated["predicted_family"] == family).sum())
    result.update(diversity(table["sequence"].tolist()))
    return result
