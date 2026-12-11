"""Test oracle for the published reward ledger identity: delivered = Σ components, to float32 roundoff.

Production derives composition as delivered − Σ and checks it exactly (``require_composition``),
so this tolerance check lives with the tests that compare independently produced ledgers.
"""

import math

from townlet.environment.reward_ledger import accumulate

# Allow four float32 epsilons at the scale of the terms for delivery rounding,
# with an absolute allowance near zero.
REWARD_RTOL = 2**-21
REWARD_ATOL = 1e-6


def reconcile(delivered: float, extrinsic: float, intrinsic: float, shaping: float, composition: float) -> None:
    """Refuse a published ledger that disagrees beyond term-scaled roundoff."""
    components = (extrinsic, intrinsic, shaping, composition)
    terms = (delivered, *components)
    if not all(type(term) in (float, int) and math.isfinite(term) for term in terms):
        raise ValueError("Reward ledger terms must be finite numbers")
    accounted = accumulate(components)
    tolerance = REWARD_RTOL * max(map(abs, terms)) + REWARD_ATOL
    if abs(accounted - delivered) > tolerance:
        raise ValueError(f"Reward ledger mismatch: component sum {accounted!r} differs from delivered reward {delivered!r}")
