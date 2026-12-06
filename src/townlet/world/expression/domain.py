"""Lane-local expression domain violations and eager-selection semantics."""

from collections.abc import Iterable
from typing import NamedTuple

import torch


class ExpressionDomainError(ValueError):
    """A run-time domain violation in a site's live worlds."""

    def __init__(self, site: str, worlds: tuple[int, ...]) -> None:
        self.site = site
        self.worlds = worlds
        super().__init__(f"Expression at {site} is outside its domain in worlds {worlds}")


class Typed(NamedTuple):
    value: torch.Tensor | str
    kind: str
    rank: int
    poison: torch.Tensor | None


class KernelResult(NamedTuple):
    """A kernel whose poison is not simply the union of its operands' poison."""

    value: torch.Tensor
    poison: torch.Tensor | None


def union_poison(masks: Iterable[torch.Tensor | None]) -> torch.Tensor | None:
    result = None
    for mask in masks:
        if mask is not None:
            if result is None:
                result = mask
            else:
                result = result | mask
    return result


def select_poison(condition: Typed, yes: torch.Tensor | None, no: torch.Tensor | None) -> torch.Tensor | None:
    if yes is None and no is None:
        return condition.poison
    assert isinstance(condition.value, torch.Tensor)
    if yes is None:
        assert no is not None
        selected = ~condition.value & no
    elif no is None:
        selected = condition.value & yes
    else:
        selected = torch.where(condition.value, yes, no)
    return union_poison((condition.poison, selected))
