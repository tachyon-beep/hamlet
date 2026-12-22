"""Test oracle for the published reward ledger identity: delivered = Σ components, to float32 roundoff.

Production derives composition as delivered − Σ and checks it exactly (``require_composition``),
so this tolerance check lives with the tests that compare independently produced ledgers.
"""

import math

import torch

from townlet.environment.reward_ledger import accumulate
from townlet.training.reward_evidence import RewardLayout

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


def synthetic_evidence(layout: RewardLayout, rewards: torch.Tensor) -> torch.Tensor:
    """One synthetic extrinsic payment per row for isolated learner fixtures."""
    n = len(layout.term_ids)
    terms = rewards.new_zeros(n, len(rewards))
    fired = torch.zeros_like(terms, dtype=torch.bool)
    index = layout.ledgers.index("extrinsic")
    terms[index] = rewards
    fired[index] = True
    zero, one = torch.zeros_like(rewards), torch.ones_like(rewards)
    return layout.pack(
        {
            "reward_terms": {
                "fired": fired,
                "values": terms,
                "weights": torch.ones_like(terms),
                "terms": terms,
                "potentials": rewards.new_zeros(len(layout.potential_ids), len(rewards)),
            },
            "intrinsic_weight": one,
            "reward_components": {
                "provider_intrinsic_raw": zero,
                "runtime_intrinsic_scale": one,
                "intrinsic_raw": zero,
                "intrinsic_fired": zero.bool(),
                "intrinsic": zero,
                "extrinsic": rewards,
                "shaping": zero,
            },
        },
        rewards,
    )
