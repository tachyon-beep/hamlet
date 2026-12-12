"""Eager tensor kernels for generated VTC transition rules."""

from __future__ import annotations

import torch


def apply_masked_candidate(phase_value: torch.Tensor, candidate: torch.Tensor, write_mask: torch.Tensor) -> torch.Tensor:
    """Apply an already-computed candidate under a boolean write mask."""
    return torch.where(write_mask, candidate, phase_value)
