"""Execution context for expression evaluation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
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


VariableBounds = Mapping[str, tuple[torch.Tensor, torch.Tensor]]
"""Each bounded variable's declared ``(low, high)`` as float32 scalar tensors, by variable id."""

CollectionRead = Callable[[str, str, str | int | None], torch.Tensor]
"""Read (operation, collection path, literal argument) in exactly the worlds of this frame."""


@dataclass(frozen=True)
class ActionsTaken:
    """This step's actions, one row per world (S1).

    ``acted`` holds the action id each world acted with this step: chosen, live on entry
    and legal at entry; -1 otherwise. ``ids`` maps every action name of the level's action
    space to its id. ``moved`` is true in each world that acted (as ``acted``) with one of the
    substrate's movement actions, whether or not the move changed its position.
    """

    acted: torch.Tensor
    ids: Mapping[str, int]
    moved: torch.Tensor


@dataclass(frozen=True)
class InteractionSlots:
    """This step's interactions, one row per world (S1).

    ``completed`` and ``interacted`` hold the deployed affordance slot each world's
    interaction completed / succeeded at this step, or -1; ``slots`` maps a deployed
    affordance name to its slot. ``actions`` is this step's actions where the read context
    carries them (a transition rule), else None. ``ticks`` is the progress program's
    unfinished tick count per world. ``interrupted`` identifies a displaced unfinished
    slot even when the same action starts a different offer. ``durations`` holds the multi-tick lengths.
    """

    completed: torch.Tensor
    interacted: torch.Tensor
    slots: Mapping[str, int]
    actions: ActionsTaken | None
    interrupted: torch.Tensor = field(kw_only=True)
    ticks: torch.Tensor = field(kw_only=True)
    durations: Mapping[str, int] = field(kw_only=True)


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
    variable_bounds: VariableBounds | None = field(kw_only=True)
    interactions: InteractionSlots | None = field(kw_only=True)
    #: Resolved day length in ticks. A context without a level clock cannot evaluate a window.
    day_length: int | None = field(kw_only=True)
    collection_read: CollectionRead | None = field(kw_only=True)
    # A context has one position snapshot. Measurements in a later phase use a fresh context.
    displacements: dict[str, torch.Tensor] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.displacements = {}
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
            self.frame.validate(self.interactions.ticks, 0)
            if self.interactions.actions is not None:
                self.frame.validate(self.interactions.actions.acted, 0)

    def get(self, path: str) -> torch.Tensor:
        return self.reads[path][1]
