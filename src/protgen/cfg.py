import torch


def validate_cfg(scale: float, label: int | None, model):
    assert scale >= 0, "cfg scale must be non-negative"
    if label is not None:
        assert 0 <= label < model.num_classes, f"invalid family label: {label}"
    if scale > 0:
        assert label is not None, "positive cfg scale requires a target family"


def cfg_logits(cond: torch.Tensor, uncond: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 0:
        return cond
    return cond + scale * (cond - uncond)


def family_label(ckpt: dict, model, target_family: str | None) -> int | None:
    assert ckpt["null_label"] == model.null_label, "checkpoint null_label mismatch"
    if target_family is None:
        return None
    return ckpt["fam_to_idx"][target_family]