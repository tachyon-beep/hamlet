"""Leading expression axes, independent of the payload's element axes."""

from dataclasses import dataclass
from typing import Literal

import torch


@dataclass(frozen=True)
class Frame:
    worlds: int
    rows: tuple[int, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.worlds, *self.rows)

    @property
    def lead(self) -> int:
        return 1 + len(self.rows)

    def validate(self, value: torch.Tensor, rank: int) -> None:
        if value.ndim != self.lead + rank or any(v not in (1, e) for v, e in zip(value.shape, self.shape)):
            raise ValueError(f"Expression value shape {tuple(value.shape)} does not fit frame {self.shape} and element rank {rank}")

    def place(self, value: torch.Tensor, axes: Literal["world", "rows"], element_rank: int) -> torch.Tensor:
        leading = self.shape
        if axes == "world":
            leading = (self.worlds,)
        if value.ndim != len(leading) + element_rank or value.shape[: len(leading)] != leading:
            raise ValueError(f"Expression read shape {tuple(value.shape)} does not fit declared axes {leading} and rank {element_rank}")
        if axes == "rows":
            return value
        return value.reshape(self.worlds, *(1,) * len(self.rows), *value.shape[1:])

    def settle(self, value: torch.Tensor, rank: int) -> torch.Tensor:
        self.validate(value, rank)
        return value.expand(*self.shape, *value.shape[self.lead :])
