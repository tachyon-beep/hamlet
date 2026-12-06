"""Execution context for expression evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from townlet.world.expression.frame import Frame

if TYPE_CHECKING:
    from townlet.vfs.namespace import Symbol
    from townlet.vfs.random_draws import DrawStream
    from townlet.world.affordance_layout import AffordanceLayout
    from townlet.world.expression.history import TemporalHistory


@dataclass
class ExecutionContext:
    """Values bound to their declared symbols and placed in one explicit frame."""

    frame: Frame
    reads: dict[str, tuple[Symbol, torch.Tensor]]
    device: torch.device
    agent_positions: torch.Tensor | None
    affordance_layout: AffordanceLayout | None
    history: TemporalHistory | None
    rng: torch.Generator | None
    draws: DrawStream | None

    def __post_init__(self) -> None:
        for symbol, value in self.reads.values():
            self.frame.validate(value, symbol.element_rank)
        if self.agent_positions is not None:
            self.frame.validate(self.agent_positions, 1)
        if self.affordance_layout is not None and (self.frame.rows or self.affordance_layout.positions.shape[0] != self.frame.worlds):
            raise ValueError("Affordance positions require a matching frame with no row axes")

    def get(self, path: str) -> torch.Tensor:
        return self.reads[path][1]
