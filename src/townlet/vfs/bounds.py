"""Declared variable bounds: the one masked clamp every writer holds a bounded variable to."""

from __future__ import annotations

import torch


def world_cells(worlds: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """A ``[worlds]`` mask spread over every cell of those worlds' rows of ``value``, in ``value``'s shape.

    ``value`` leads with the world axis by declaration of its caller; the mask must have exactly
    that many worlds. Spreading is explicit here so that ``clamp_where`` can require a mask of the
    value's own shape: a mask whose shape merely leads the value's would pass silently wherever
    worlds, affordances and item rows happen to be equal in number.
    """
    mask = worlds.to(device=value.device, dtype=torch.bool)
    if mask.dim() != 1 or value.dim() < 1 or mask.shape[0] != value.shape[0]:
        raise ValueError(f"world mask of shape {tuple(mask.shape)} does not match the world axis of a value of shape {tuple(value.shape)}")
    return mask.reshape(-1, *(1,) * (value.dim() - 1)).expand_as(value)


def clamp_where(value: torch.Tensor, where: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """``value`` with the elements ``where`` selects clamped to ``[low, high]``; every other element unchanged.

    ``where`` has ``value``'s exact shape (``world_cells`` spreads a world mask). ``low`` and
    ``high`` broadcast over the trailing axes, so a stacked state of several variables takes one
    bound per column. The result keeps ``value``'s dtype: a clamp bounds a value, it never
    retypes it.
    """
    mask = where.to(device=value.device, dtype=torch.bool)
    if tuple(mask.shape) != tuple(value.shape):
        raise ValueError(f"clamp mask of shape {tuple(mask.shape)} is not the value's shape {tuple(value.shape)}")
    return torch.where(mask, torch.clamp(value, min=low, max=high).to(dtype=value.dtype), value)
