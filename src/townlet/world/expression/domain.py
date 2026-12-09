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


def nonfinite_rows(value: torch.Tensor, rank: int) -> torch.Tensor | None:
    """The rows of a computed float value holding an infinity or a NaN, or None for an exact type.

    Arithmetic that overflows (``1e30 * 1e30``), divides by zero, or cancels infinities is
    outside the domain on that row, like an invalid index: the row is marked, and raises only
    when the value is used in a live world.
    """
    if not value.is_floating_point():
        return None
    bad = ~value.isfinite()
    if rank:
        bad = bad.flatten(start_dim=bad.ndim - rank).any(dim=-1)
    return bad


def require_written_in_domain(value: torch.Tensor, overflow: torch.Tensor | None, written: torch.Tensor, *, site: str) -> None:
    """Raise when a composed write leaves a value outside the domain in a written row.

    A write that composes into current state (``current + value``, ``current * value``,
    ``min``/``max``) computes outside the checked expression, so it follows the operator
    rule here: a float result that is infinite or NaN, or an integer result beyond int64
    (``overflow``, from the checked integer kernel), is outside the domain. Only the rows
    the write commits count (``written``, already in the target's shape, as both writers
    build it); the error names the writing site and the worlds.
    """
    bad = written.bool().expand_as(value)
    if value.is_floating_point():
        bad = bad & ~value.isfinite()
    elif overflow is not None:
        bad = bad & overflow
    else:
        return
    worlds = bad.reshape(bad.shape[0], -1).any(dim=1).nonzero().flatten().tolist()
    if worlds:
        raise ExpressionDomainError(site, tuple(worlds))
