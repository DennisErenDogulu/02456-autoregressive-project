from pathlib import Path

import torch
from torch import nn

from .gru import GRU


class FamilyClassifier(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        head_hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        if head_hidden_dim > 0:
            self.network = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, head_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(head_hidden_dim, num_classes),
            )
        else:
            self.network = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.network(states)


def load_family_classifier(path: str | Path, device: str | torch.device = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)

    backbone = GRU(**ckpt["backbone_config"])
    backbone.load_state_dict(ckpt["backbone_state_dict"])
    backbone.to(device).eval().requires_grad_(False)

    head = FamilyClassifier(**ckpt["head_config"])
    head.load_state_dict(ckpt["head_state_dict"])
    head.to(device).eval().requires_grad_(False)

    return backbone, head, ckpt["fam_to_idx"]