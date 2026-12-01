from pathlib import Path

import torch
from torch import nn

from protgen.data import FAMILIES
from protgen.models import GRU, FamilyClassifier, load_family_classifier


class PrefixFamilyClassifier(nn.Module):
    def __init__(self, backbone: GRU, head: FamilyClassifier, fam_to_idx: dict[str, int]):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.fam_to_idx = dict(fam_to_idx)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone.hidden_states(tokens)[:, -1, :])


def load_prefix_classifier(path: Path, device: torch.device) -> PrefixFamilyClassifier:
    backbone, head, mapping = load_family_classifier(path, device)
    return PrefixFamilyClassifier(backbone, head, mapping).eval()


def validate_guidance(strength: float, target_family: str | None, classifier):
    assert strength >= 0, "guidance strength must be non-negative"
    if strength > 0:
        assert target_family in FAMILIES, f"unknown target_family: {target_family}"
        assert classifier is not None, "positive guidance requires a classifier"


@torch.inference_mode()
def guide_logits(
    logits: torch.Tensor,
    prefixes: torch.Tensor,
    classifier: nn.Module,
    target_family: str,
    strength: float,
    active: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    validate_guidance(strength, target_family, classifier)
    if strength == 0:
        return logits

    fam_idx = classifier.fam_to_idx[target_family]
    rows, candidates = (torch.isfinite(logits) & active[:, None]).nonzero(as_tuple=True)
    guided = logits.clone()

    # chunk to keep inference memory bounded
    for start in range(0, rows.numel(), chunk_size):
        b_rows = rows[start : start + chunk_size]
        b_cands = candidates[start : start + chunk_size]
        inputs = torch.cat((prefixes[b_rows], b_cands[:, None]), dim=1)
        fam_logits = classifier(inputs)
        guided[b_rows, b_cands] += strength * fam_logits.log_softmax(-1)[:, fam_idx]

    return guided