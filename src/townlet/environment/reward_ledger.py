"""Shared arithmetic for delivered rewards and their published components."""

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from townlet.universe.compilers.rewards import CompiledRewards

RewardRow = tuple[float, float, float, float, float]


class NonFiniteRewardError(ValueError):
    """A non-finite reward invalidates the entire open episode."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.site: str | None = None
        self.lane: int | None = None
        self.operands: dict[str, object] | None = None
        self.source_fields: tuple[str, ...] = ()

    @classmethod
    def at_site(cls, message: str, *, site: str, lane: int, operands: dict[str, object]) -> NonFiniteRewardError:
        """A specific calculation failed before an episode aggregate was formed."""
        error = cls(message)
        error.site, error.lane, error.operands = site, lane, operands
        return error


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
    """Sum the delivered, extrinsic, intrinsic, shaping and adjustment columns independently."""
    if not rows:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    delivered, extrinsic, intrinsic, shaping, adjustment = zip(*rows, strict=True)
    return accumulate(delivered), accumulate(extrinsic), accumulate(intrinsic), accumulate(shaping), accumulate(adjustment)


def _require_finite(terms: tuple[float, ...]) -> None:
    if not all(type(term) in (float, int) for term in terms):
        raise ValueError("Reward ledger terms must be finite numbers")
    try:
        if all(map(math.isfinite, terms)):
            return
    except OverflowError as error:
        raise NonFiniteRewardError("Non-finite reward ledger input") from error
    raise NonFiniteRewardError("Reward ledger terms must be finite numbers")


def _addition_error(left: torch.Tensor, right: torch.Tensor, result: torch.Tensor) -> torch.Tensor:
    """Recover the signed rounding of a sum, including addends below a double ulp.

    Subtract the larger operand first (FastTwoSum). All inputs are already in
    binary64, including the sum as it was rounded for the actual payment.
    """
    return torch.where(left.abs() >= right.abs(), (result - left) - right, (result - right) - left)


def composition_tensor(
    delivered: torch.Tensor,
    extrinsic: torch.Tensor,
    intrinsic: torch.Tensor,
    shaping: torch.Tensor,
    adjustment: torch.Tensor,
    *,
    ordinary: torch.Tensor,
    subtotal: torch.Tensor,
    active_ledgers: frozenset[str],
    identity_delivery: bool,
) -> torch.Tensor:
    """Rounding from the realised binary32 sums and the binary64 adjustment.

    Use the same ordered intermediates for both runtime and replay. An absent
    component contributes exactly zero and cannot introduce rounding.
    """
    residual = torch.zeros_like(adjustment, dtype=torch.float64)
    if "extrinsic" in active_ledgers and "intrinsic" in active_ledgers:
        residual = _addition_error(extrinsic.double(), intrinsic.double(), ordinary.double())
    if "shaping" in active_ledgers and len(active_ledgers) > 1:
        residual = residual + _addition_error(ordinary.double(), shaping.double(), subtotal.double())
    if not identity_delivery:
        residual = residual - _addition_error(delivered.double(), -subtotal.double(), adjustment)
    return residual


def derive_composition(delivered: float, extrinsic: float, intrinsic: float, shaping: float, adjustment: float) -> float:
    """Derive the residual from one step or from the five accumulated episode totals."""
    terms = (delivered, -extrinsic, -intrinsic, -shaping, -adjustment)
    _require_finite(terms)
    return accumulate(terms)


def require_composition(
    delivered: float, extrinsic: float, intrinsic: float, shaping: float, adjustment: float, composition: float
) -> None:
    """Validate a stored residual derived from these same published totals."""
    _require_finite((delivered, extrinsic, intrinsic, shaping, adjustment, composition))
    expected = derive_composition(delivered, extrinsic, intrinsic, shaping, adjustment)
    if composition != expected:
        raise ValueError(f"Reward ledger composition_reward {composition!r} differs from derived residual {expected!r}")


def reward_inputs_for_lane(info: dict, program: CompiledRewards, lane: int) -> dict:
    """Materialise exactly the readings used for delivery at an authorised recording boundary."""
    terms, ledger = info["reward_terms"], info["reward_components"]
    # Copy one compact slice to the host. Reading individual scalars would
    # synchronise CUDA four times per term, in addition to the novelty inputs.
    columns = [terms[key][:, lane] for key in ("fired", "values", "weights", "terms")]
    size = len(program.terms)
    if any(column.numel() != size for column in columns):
        raise ValueError("Recorded term names disagree with the realised reward program")
    components = [
        ledger[key] for key in ("subtotal", "intrinsic_fired", "provider_intrinsic_raw", "intrinsic_raw", "runtime_intrinsic_scale")
    ]
    components.append(info["intrinsic_weight"])
    values = torch.cat([*columns, *(column[lane : lane + 1] for column in components)]).tolist()
    subtotal, novelty_fired, raw, weighted, scale, weight = values[4 * size :]
    return {
        "terms": [
            {
                "id": term.id,
                "ledger": term.ledger,
                "fired": bool(values[i]),
                "value": values[size + i],
                "weight": values[2 * size + i],
                "contribution": values[3 * size + i],
            }
            for i, term in enumerate(program.terms)
        ],
        "subtotal": subtotal,
        "novelty": {
            "fired": bool(novelty_fired),
            "base_weight": program.base_weight,
            "raw": raw,
            "base_weighted": weighted,
            "scale": scale,
            "weight": weight,
        },
    }
