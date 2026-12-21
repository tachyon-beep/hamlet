"""Entry values for compiled parallel commands, including synchronous lifecycle calls."""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from townlet.effects.context import ExecutionContext

# A command runs in one world. A hook may switch to another item within it.
# Include the generation so a later occupant never inherits a departed row.
type _Cell = tuple[str, int, int | None]


def _cell(context: ExecutionContext, path: str) -> _Cell:
    if path.startswith("item."):
        row = context.bound_item()
        if row is None:
            raise ValueError(f"Cannot bind parallel read of {path!r} without an item")
        generation = next((instance for index, instance in context.item_bindings() if index == row), None)
        return path, row, generation
    return path, context.world_row(), None


@dataclass(frozen=True)
class BranchReads:
    """Siblings share saved cells. Only readers of another branch's writes use them."""

    watched: frozenset[str]
    reads: Sequence[str]
    saved: dict[_Cell, torch.Tensor]


# Immediate hooks build fresh execution contexts, including duration evaluation.
# Their dynamic scope ends before delayed delivery. A nested parallel group
# enters another frame and the token restores the parent even on refusal.
active_branches: ContextVar[tuple[BranchReads, ...]] = ContextVar("active_branches")


def remember_before_write(context: ExecutionContext, path: str, original: torch.Tensor) -> None:
    """Keep just the first prior value of each touched cell needed by a sibling."""
    for branch in active_branches.get(()):
        if path in branch.watched:
            key = _cell(context, path)
            if key not in branch.saved:
                branch.saved[key] = original.unsqueeze(0).clone()


def bind_branch_reads(context: ExecutionContext, values: dict[str, torch.Tensor]) -> None:
    """Substitute entry values only after the usual scoped, authorised read."""
    for branch in reversed(active_branches.get(())):
        for path in branch.reads:
            if path in values:
                saved = branch.saved.get(_cell(context, path))
                if saved is not None:
                    values[path] = saved
