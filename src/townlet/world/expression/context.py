"""Execution context for expression evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from townlet.world.expression.frame import Frame

if TYPE_CHECKING:
    from townlet.substrate.base import SpatialSubstrate
    from townlet.vfs.namespace import Symbol
    from townlet.vfs.random_draws import DrawStream
    from townlet.world.affordance_layout import AffordanceLayout
    from townlet.world.expression.history import TemporalHistory


MeterBounds = Mapping[str, tuple[torch.Tensor, torch.Tensor]]
"""Each meter's declared ``(min, max)`` as float32 scalar tensors, by meter name."""


@dataclass(frozen=True)
class InteractionSlots:
    """This step's interactions, one row per world (S1).

    ``completed`` and ``interacted`` hold the deployed affordance slot each world's
    interaction completed / succeeded at this step, or -1; ``slots`` maps a deployed
    affordance name to its slot.
    """

    completed: torch.Tensor
    interacted: torch.Tensor
    slots: Mapping[str, int]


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
    substrate: SpatialSubstrate | None = field(kw_only=True)
    meter_bounds: MeterBounds | None = field(kw_only=True)
    interactions: InteractionSlots | None = field(kw_only=True)

    def __post_init__(self) -> None:
        for symbol, value in self.reads.values():
            self.frame.validate(value, symbol.element_rank)
        if self.agent_positions is not None:
            self.frame.validate(self.agent_positions, 1)
        if self.affordance_layout is not None and (self.frame.rows or self.affordance_layout.positions.shape[0] != self.frame.worlds):
            raise ValueError("Affordance positions require a matching frame with no row axes")
        if self.interactions is not None:
            if self.frame.rows:
                raise ValueError("Interaction slots require a frame with no row axes")
            self.frame.validate(self.interactions.completed, 0)
            self.frame.validate(self.interactions.interacted, 0)

    def get(self, path: str) -> torch.Tensor:
        return self.reads[path][1]
