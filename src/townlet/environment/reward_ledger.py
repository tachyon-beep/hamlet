"""Shared arithmetic for delivered rewards and their published components."""

import math
from collections.abc import Iterable, Sequence

RewardRow = tuple[float, float, float, float]

# Allow four float32 epsilons at the scale of the terms for delivery rounding,
# with an absolute allowance near zero.
REWARD_RTOL = 2**-21
REWARD_ATOL = 1e-6


class NonFiniteRewardError(ValueError):
    """A non-finite reward invalidates the entire open episode."""


def accumulate(values: Iterable[float]) -> float:
    """Sum eligible rewards without rounding an intermediate running total."""
    try:
        total = math.fsum(values)
    except (OverflowError, ValueError) as error:
        raise NonFiniteRewardError("Non-finite reward ledger sum") from error
    if not math.isfinite(total):
        raise NonFiniteRewardError("Non-finite reward ledger sum")
    return total


def accumulate_rows(rows: Sequence[RewardRow]) -> RewardRow:
    """Sum the delivered, extrinsic, intrinsic and shaping columns independently."""
    if not rows:
        return 0.0, 0.0, 0.0, 0.0
    delivered, extrinsic, intrinsic, shaping = zip(*rows, strict=True)
    return accumulate(delivered), accumulate(extrinsic), accumulate(intrinsic), accumulate(shaping)


def _require_finite(terms: tuple[float, ...]) -> None:
    if not all(type(term) in (float, int) for term in terms):
        raise ValueError("Reward ledger terms must be finite numbers")
    try:
        if all(map(math.isfinite, terms)):
            return
    except OverflowError as error:
        raise NonFiniteRewardError("Non-finite reward ledger input") from error
    raise NonFiniteRewardError("Reward ledger terms must be finite numbers")


def derive_composition(delivered: float, extrinsic: float, intrinsic: float, shaping: float) -> float:
    """Derive the residual from one step or from the four accumulated episode totals."""
    terms = (delivered, -extrinsic, -intrinsic, -shaping)
    _require_finite(terms)
    return accumulate(terms)


def require_composition(delivered: float, extrinsic: float, intrinsic: float, shaping: float, composition: float) -> None:
    """Validate a stored residual derived from these same published totals."""
    _require_finite((delivered, extrinsic, intrinsic, shaping, composition))
    expected = derive_composition(delivered, extrinsic, intrinsic, shaping)
    if composition != expected:
        raise ValueError(f"Reward ledger composition_reward {composition!r} differs from derived residual {expected!r}")


def reconcile(delivered: float, extrinsic: float, intrinsic: float, shaping: float, composition: float) -> None:
    """Refuse a published ledger that disagrees beyond term-scaled roundoff."""
    components = (extrinsic, intrinsic, shaping, composition)
    terms = (delivered, *components)
    _require_finite(terms)
    accounted = accumulate(components)
    tolerance = REWARD_RTOL * max(map(abs, terms)) + REWARD_ATOL
    if abs(accounted - delivered) > tolerance:
        raise ValueError(f"Reward ledger mismatch: component sum {accounted!r} differs from delivered reward {delivered!r}")
