"""What the ``sample`` command can draw from.

``DISTRIBUTIONS`` is the only list of distributions, their parameters, the values each
parameter takes and the types a draw can be stored as. The command schema, the command
compiler and the executor all read it. A literal and a calculated parameter pass the same
check (``Distribution.fault``), the first at compile and the second in the world that draws.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

__all__ = ["DISTRIBUTIONS", "Distribution", "Domain", "describe", "float32_reading", "named_distribution", "uniform_between"]

_FLOAT32_MAX = torch.finfo(torch.float32).max


def float32_reading(literal: int | float) -> float:
    """``literal`` as the float32 a draw reads. A tiny one can round to 0, which not every parameter takes."""
    return ctypes.c_float(literal).value


@dataclass(frozen=True)
class Domain[Value]:
    """The values one parameter takes, or a joint rule over all of them, and how to say so."""

    text: str
    admits: Callable[[Value], bool]


@dataclass(frozen=True)
class Distribution:
    """One distribution. ``parameters`` also gives the order in which the parameters are evaluated.

    ``joint`` is a rule over every value together, reported at the first parameter. ``listed``
    marks one parameter that is a list of values. ``bounded`` says that a draw from valid
    parameters is always finite, so only an unbounded draw needs its result checked.
    """

    name: str
    parameters: Mapping[str, Domain[float]]
    joint: Domain[Sequence[float]] | None
    listed: bool
    targets: tuple[str, ...]
    bounded: bool
    draw: Callable[[Sequence[torch.Tensor], torch.Generator], torch.Tensor]

    def refusals(self, params: Mapping[str, Any], store_in: str) -> list[tuple[tuple[str, ...], str]]:
        """Each authored name or shape that this distribution does not read, with its path in the command."""
        reads = f"'{self.name}' reads {' and '.join(self.parameters)}"
        found: list[tuple[tuple[str, ...], str]] = []
        for name in params:
            if name in self.parameters:
                continue
            message = f"sample {reads}. Remove {name!r}"
            if name in ("min", "max") and not self.bounded:
                message += (
                    f'. To limit the result, clamp it in a following command: modify: {store_in}, value: "clamp({store_in}, low, high)"'
                )
            found.append((("params", name), message))
        if missing := [name for name in self.parameters if name not in params]:
            found.append((("params",), f"sample {reads}. Add {' and '.join(missing)}"))
        if self.listed:
            for name in self.parameters.keys() & params.keys():
                if not isinstance(params[name], (list, tuple)) or not params[name]:
                    found.append((("params", name), f"sample {reads}, and {name} must be a list of at least one weight"))
        return found

    def operands(self, params: Mapping[str, Any]) -> list[tuple[str, Any]]:
        """Every value to evaluate, in evaluation order. A list gives one operand per entry (``probs[0]``)."""
        if not self.listed:
            return [(name, params[name]) for name in self.parameters if name in params]
        return [(f"{name}[{index}]", value) for name in self.parameters if name in params for index, value in enumerate(params[name])]

    def fault(self, values: Mapping[str, float | None]) -> tuple[str, str] | None:
        """The first parameter outside its domain and why, or None. ``None`` stands for a value not known yet."""
        for name, value in values.items():
            if value is None:
                continue
            domain = self.parameters[name.partition("[")[0]]
            if not math.isfinite(value):
                return name, f"{name} is {value:.9g} in float32, but '{self.name}' needs a finite number"
            if not domain.admits(value):
                return name, f"{name} is {value:.9g}, but '{self.name}' needs it to be {domain.text}"
        known = [value for value in values.values() if value is not None]
        if self.joint is None or len(known) < len(values) or self.joint.admits(known):
            return None
        first = next(iter(self.parameters))
        return first, f"{describe(values)}, but '{self.name}' needs {first} to {self.joint.text}"


def describe(values: Mapping[str, float | None]) -> str:
    return ", ".join(f"{name} is {value:.9g}" for name, value in values.items() if value is not None)


def uniform_between(low: torch.Tensor, high: torch.Tensor, draw: torch.Tensor) -> torch.Tensor:
    """Place a draw from [0, 1) in [low, high), all float32."""
    # Float32 endpoints can span more than float32 can represent as a difference.
    sample = torch.lerp(low.double(), high.double(), draw.double()).float()
    # Narrowing can round an interior sample onto the exclusive endpoint.
    return torch.where(sample == high, torch.nextafter(high, low), sample)


def _rand(params: Sequence[torch.Tensor], generator: torch.Generator) -> torch.Tensor:
    return torch.rand((), device=params[0].device, generator=generator)


def _normal(params: Sequence[torch.Tensor], generator: torch.Generator) -> torch.Tensor:
    mean, std = params
    return mean + std * torch.randn((), device=mean.device, generator=generator)


def _exponential(params: Sequence[torch.Tensor], generator: torch.Generator) -> torch.Tensor:
    # A random number of exactly 0 has no logarithm. The rate is used as given.
    return -torch.log(torch.clamp(_rand(params, generator), min=1e-8)) / params[0]


def _categorical(params: Sequence[torch.Tensor], generator: torch.Generator) -> torch.Tensor:
    weights = torch.stack(list(params))
    return torch.multinomial(weights / weights.sum(), num_samples=1, replacement=True, generator=generator)[0]


_ANY: Domain[float] = Domain("any finite number", lambda value: True)
_NOT_NEGATIVE: Domain[float] = Domain("0 or more", lambda value: value >= 0)
_POSITIVE: Domain[float] = Domain("above 0", lambda value: value > 0)
_PROBABILITY: Domain[float] = Domain("from 0 to 1", lambda value: 0 <= value <= 1)
_ORDERED: Domain[Sequence[float]] = Domain("be no more than max", lambda values: values[0] <= values[1])
_TOTAL: Domain[Sequence[float]] = Domain("have a finite sum above 0", lambda values: 0 < math.fsum(values) <= _FLOAT32_MAX)

DISTRIBUTIONS: Mapping[str, Distribution] = {
    distribution.name: distribution
    for distribution in (
        Distribution(
            name="uniform",
            parameters={"min": _ANY, "max": _ANY},
            joint=_ORDERED,
            listed=False,
            targets=("float",),
            bounded=True,
            draw=lambda params, generator: uniform_between(params[0], params[1], _rand(params, generator)),
        ),
        Distribution(
            name="normal",
            parameters={"mean": _ANY, "std": _NOT_NEGATIVE},
            joint=None,
            listed=False,
            targets=("float",),
            bounded=False,
            draw=_normal,
        ),
        Distribution(
            name="lognormal",
            parameters={"mean": _ANY, "std": _NOT_NEGATIVE},
            joint=None,
            listed=False,
            targets=("float",),
            bounded=False,
            draw=lambda params, generator: torch.exp(_normal(params, generator)),
        ),
        Distribution(
            name="exponential",
            parameters={"rate": _POSITIVE},
            joint=None,
            listed=False,
            targets=("float",),
            bounded=False,
            draw=_exponential,
        ),
        Distribution(
            name="bernoulli",
            parameters={"p": _PROBABILITY},
            joint=None,
            listed=False,
            targets=("bool", "float"),
            bounded=True,
            draw=lambda params, generator: _rand(params, generator) < params[0],
        ),
        Distribution(
            name="categorical",
            parameters={"probs": _NOT_NEGATIVE},
            joint=_TOTAL,
            listed=True,
            targets=("int", "float"),
            bounded=True,
            draw=_categorical,
        ),
    )
}


def named_distribution(name: str) -> Distribution:
    """The distribution an author names, in any letter case."""
    distribution = DISTRIBUTIONS.get(name.lower())
    if distribution is None:
        raise ValueError(f"Unsupported sample distribution '{name}'. Use {', '.join(DISTRIBUTIONS)}")
    return distribution
