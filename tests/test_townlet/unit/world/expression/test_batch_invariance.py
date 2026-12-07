"""A row's expression result is a function of that row alone (owner ruling S1).

The batch is N independent worlds, so one world's value may not change with how many
worlds share its batch or which slot it sits in. A world-0 differential cannot see a
batch-size dependence (both runs share a batch shape); a roster change can. On CPU,
``torch.sigmoid`` and ``torch.pow`` round differently in their vectorised and scalar-tail
paths, so ``sigmoid(x)`` and every float ``**`` used to give a row a value that depended on
its batch. ``batch_variant_rows`` (``tests/test_townlet/helpers/expression.py``) is the
reusable check: apply it to every new maths function.
"""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet.helpers.expression import batch_variant_rows, evaluate_rows

DEVICES = [
    pytest.param(torch.device("cpu"), id="cpu"),
    pytest.param(torch.device("cuda"), id="cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")),
]
PROBES = 1024
SPECIAL = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -3.0, 88.0, -88.0, 1e-30, float("inf"), float("-inf"), float("nan")]


def _column(low: float, high: float, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    values = torch.rand(PROBES, generator=generator) * (high - low) + low
    values[: len(SPECIAL)] = torch.tensor(SPECIAL)
    return values[torch.randperm(PROBES, generator=generator)]


def _integral_exponents(seed: int) -> torch.Tensor:
    """Half the exponents are whole numbers, so a negative base takes its signed branch."""
    column = _column(-6.0, 6.0, seed)
    whole = torch.arange(PROBES) % 2 == 0
    return torch.where(whole & column.isfinite(), column.round(), column)


CASES = {
    "sigmoid(x)": lambda: {"x": _column(-20.0, 20.0, 1)},
    "2.718281828 ** x": lambda: {"x": _column(-20.0, 20.0, 2)},
    "x ** 2.0": lambda: {"x": _column(-50.0, 50.0, 3)},
    "x ** y": lambda: {"x": _column(-10.0, 10.0, 4), "y": _integral_exponents(5)},
    "n ** 3": lambda: {"n": torch.randint(-200, 200, (PROBES,), generator=torch.Generator().manual_seed(6))},
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("expression", list(CASES))
def test_a_rows_result_does_not_depend_on_its_batch(expression: str, device: torch.device) -> None:
    failures = batch_variant_rows(expression, CASES[expression](), device=device)
    assert not failures, f"{len(failures)} batch-variant rows, first: {failures[:3]}"


def _pow_reference(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``torch.pow`` on the float32 operands, computed in float64 and rounded once to float32."""
    return torch.pow(x.double(), y.double()).float()


def _disagreements(x: torch.Tensor, y: torch.Tensor, result: torch.Tensor, expected: torch.Tensor) -> list[tuple[float, ...]]:
    """Rows whose bits differ (sign of zero included), unless both are NaN."""
    result, expected = result.cpu(), expected.cpu()
    same = (result.view(torch.int32) == expected.view(torch.int32)) | (result.isnan() & expected.isnan())
    return [(float(x[i]), float(y[i]), float(result[i]), float(expected[i])) for i in (~same).nonzero().flatten().tolist()]


INF, NAN = float("inf"), float("nan")
SPECIAL_BASES = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.5, -0.5, 1e-20, -1e-20, 1e20, -1e20, INF, -INF, NAN]
# Odd and even whole exponents (16777215 is the largest odd float32 integer below 2**24),
# fractional ones (a negative base gives NaN), zero of both signs, infinities and NaN.
SPECIAL_EXPONENTS = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.5, -0.5, 2.5, -2.5, 16777215.0, -16777215.0, 1e20, 1e-20, INF, -INF, NAN]


@pytest.mark.parametrize("device", DEVICES)
def test_float_power_agrees_with_pow_on_every_special_value(device: torch.device) -> None:
    """Negative bases with odd, even and fractional exponents; a zero base (both signs) with
    positive, zero and negative exponents; infinite bases and exponents; NaN in either
    operand; ``x ** 0`` and ``1 ** y``. Bit for bit against ``torch.pow`` in float64 and in
    float32 on the device, or NaN where it is NaN."""
    x, y = torch.meshgrid(torch.tensor(SPECIAL_BASES), torch.tensor(SPECIAL_EXPONENTS), indexing="ij")
    x, y = x.flatten(), y.flatten()
    result = evaluate_rows("x ** y", {"x": x, "y": y}, device=device)
    assert result.dtype == torch.float32
    assert not _disagreements(x, y, result, _pow_reference(x, y))
    assert not _disagreements(x, y, result, torch.pow(x.to(device), y.to(device)))


def test_float_power_rounds_correctly_on_ordinary_values() -> None:
    """Finite non-zero bases of both signs across 2e-9..5e8, half with whole exponents and
    half fractional, in -10..10; no case excluded. Whole exponents up to 64 multiply exactly
    in float64, so float32 ties (``4097.0 ** 2.0``) round to even as ``pow`` does."""
    generator = torch.Generator().manual_seed(11)
    count = 200_000
    magnitude = torch.exp(torch.rand(count, generator=generator) * 40 - 20)
    x = torch.where(torch.rand(count, generator=generator) < 0.5, -magnitude, magnitude).float()
    fractional = (torch.rand(count, generator=generator) * 20 - 10).float()
    y = torch.where(torch.rand(count, generator=generator) < 0.5, fractional.round(), fractional)
    assert not _disagreements(x, y, evaluate_rows("x ** y", {"x": x, "y": y}, device=torch.device("cpu")), _pow_reference(x, y))
    whole = torch.arange(4097, 20480, dtype=torch.float32)  # squares past 2**24: many are float32 ties
    two = torch.full_like(whole, 2.0)
    assert not _disagreements(
        whole, two, evaluate_rows("x ** y", {"x": whole, "y": two}, device=torch.device("cpu")), _pow_reference(whole, two)
    )


def test_integer_power_stays_integer() -> None:
    result = evaluate_rows("n ** 3", {"n": torch.tensor([-2, 0, 5])}, device=torch.device("cpu"))
    assert result.dtype == torch.int64
    assert result.tolist() == [-8, 0, 125]


def test_sigmoid_is_the_logistic_function() -> None:
    x = torch.tensor([0.0, 1.0, -1.0, 20.0, -20.0, 100.0, -100.0, float("inf"), float("-inf")])
    result = evaluate_rows("sigmoid(x)", {"x": x}, device=torch.device("cpu"))
    assert result.dtype == torch.float32
    assert torch.allclose(result, torch.sigmoid(x.double()).float(), rtol=1e-6, atol=1e-30)
    assert result[0].item() == 0.5 and result[-2].item() == 1.0 and result[-1].item() == 0.0
