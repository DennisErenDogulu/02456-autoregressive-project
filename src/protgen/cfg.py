"""Classifier-free guidance for the label-conditional GRU."""

import math

import torch

from protgen.data import FAMILIES
from protgen.guidance import validate_family_mapping


def validate_cfg(scale: float, label: int | None, model) -> None:
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("cfg scale must be finite and nonnegative")
    if label is not None and not 0 <= label < model.num_classes:
        raise ValueError(f"label must be a family index in [0, {model.num_classes})")
    if scale > 0 and label is None:
        raise ValueError("a positive cfg scale needs a target family")


def cfg_logits(cond: torch.Tensor, uncond: torch.Tensor, scale: float) -> torch.Tensor:
    """logit_cond + w * (logit_cond - logit_uncond).

    Both inputs are raw model logits for the same prefix. ``w = 0`` returns the
    conditional logits themselves, so plain conditional sampling is the special case.
    """
    if scale == 0:
        return cond
    return cond + scale * (cond - uncond)


def family_label(checkpoint: dict, model, target_family: str | None) -> int | None:
    """The class id for ``target_family`` from the checkpoint's own label map.

    Returns None when no family is requested, which the sampler turns into the null
    label (unconditional sampling). Training and sampling must agree on which index
    is which family and which index means "no label", so both are read from the
    checkpoint and checked rather than assumed.
    """
    mapping = checkpoint.get("fam_to_idx")
    validate_family_mapping(mapping)
    if checkpoint.get("null_label") != model.null_label:
        raise ValueError("checkpoint null_label does not match the model's null label")
    if target_family is None:
        return None
    if target_family not in FAMILIES:
        raise ValueError(f"target_family must be one of {FAMILIES}")
    return mapping[target_family]
