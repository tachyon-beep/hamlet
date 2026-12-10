"""Declared variable bounds: the one masked clamp every writer holds a bounded variable to."""

from __future__ import annotations

import torch


def clamp_where(value: torch.Tensor, where: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """``value`` with the elements ``where`` selects clamped to ``[low, high]``; every other element unchanged.

    ``where`` aligns with ``value``'s leading axes: a ``[worlds]`` mask selects whole world rows
    of a ``[worlds, ...]`` value (per-world isolation: a world's write clamps that world only), and
    a mask of the value's own shape selects exactly the cells written. ``low`` and ``high`` broadcast
    over the trailing axes, so a stacked state of several variables takes one bound per column.
    """
    mask = where.to(device=value.device, dtype=torch.bool)
    if mask.dim() > value.dim() or tuple(mask.shape) != tuple(value.shape[: mask.dim()]):
        raise ValueError(f"clamp mask of shape {tuple(mask.shape)} does not lead the value's shape {tuple(value.shape)}")
    while mask.dim() < value.dim():
        mask = mask.unsqueeze(-1)
    return torch.where(mask, torch.clamp(value, min=low, max=high), value)
