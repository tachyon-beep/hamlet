"""The facts produced by interaction resolution, before the engine advances time."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import torch

if TYPE_CHECKING:
    from townlet.recording.data_structures import RecordedInteraction


class InteractionBatch(TypedDict):
    """One decision per active world, with actor zero under S1. Absent slots use -1."""

    world_ids: tuple[str, ...]
    actor: int
    entry_tick: int
    active: torch.Tensor
    attempted_action: torch.Tensor
    slot_names: tuple[str, ...]
    resolved_slot: torch.Tensor
    completed_slot: torch.Tensor
    interrupted_slot: torch.Tensor
    elapsed_ticks: torch.Tensor


def interaction_record(batch: InteractionBatch, lane: int) -> RecordedInteraction:
    """Project the resolved facts onto one authorised recording lane."""
    if not 0 <= lane < len(batch["world_ids"]) or not bool(batch["active"][lane]):
        raise ValueError("Interaction record requires an active decision in this world")
    slot = int(batch["resolved_slot"][lane])
    interrupted = int(batch["interrupted_slot"][lane])
    return {
        "resolved": batch["slot_names"][slot] if slot >= 0 else None,
        "completed": int(batch["completed_slot"][lane]) >= 0,
        "interrupted": batch["slot_names"][interrupted] if interrupted >= 0 else None,
        "elapsed_ticks": int(batch["elapsed_ticks"][lane]),
    }
