"""Named access to the deployed slots of a compiled affordance layout."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class AffordanceLayout:
    """Positions `[worlds, slots, rank]` and the deployed name-to-slot lookup."""

    positions: torch.Tensor
    slots: Mapping[str, int]

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.positions[:, self.slots[name], :]

    def get(self, name: str) -> torch.Tensor | None:
        slot = self.slots.get(name)
        return None if slot is None else self.positions[:, slot, :]

    def items(self) -> Iterator[tuple[str, torch.Tensor]]:
        for name, slot in self.slots.items():
            yield name, self.positions[:, slot, :]
