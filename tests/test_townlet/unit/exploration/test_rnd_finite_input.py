"""RND refuses non-finite predictor input loudly, wherever it sits, with one finiteness read per call."""

from __future__ import annotations

import math

import pytest
import torch

from tests.test_townlet._fixtures.curiosity import rnd_provider
from townlet.exploration.rnd import NonFiniteRewardError, RNDExploration

OBS = 6
MESSAGE = "must be finite floating rows"


def _rnd(batch: int = 4) -> RNDExploration:
    torch.manual_seed(0)
    return rnd_provider(
        obs_dim=OBS, training_batch_size=batch, cardinality=8, rng=None, service_clock_unit="vector_tick", device=torch.device("cpu")
    )


def _rows(count: int, *, poison: int | None = None) -> torch.Tensor:
    rows = torch.rand(count, OBS)
    if poison is not None:
        rows[poison, OBS - 1] = math.nan
    return rows


@pytest.mark.parametrize("poison", [0, 6, 11], ids=["first", "middle", "last"])
def test_one_nan_anywhere_in_an_admitted_batch_refuses_before_any_service(poison):
    rnd = _rnd()
    with pytest.raises(ValueError, match=MESSAGE):
        rnd.admit_and_service(_rows(12, poison=poison), vector_tick=0)
    assert len(rnd.obs_buffer) == 0 and rnd.predictor_service_counters().optimizer_updates == 0


def test_a_nan_appended_directly_to_the_pending_buffer_refuses_the_next_service():
    rnd = _rnd(batch=8)
    rnd.admit_and_service(_rows(3), vector_tick=0)
    rnd.obs_buffer.append(_rows(1, poison=0)[0])
    with pytest.raises(ValueError, match=MESSAGE):
        rnd.admit_and_service(_rows(1), vector_tick=1)
    with pytest.raises(ValueError, match=MESSAGE):
        rnd.update_predictor()


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_reward_computation_refuses_a_non_finite_input_as_input(value):
    rnd = _rnd()
    rows = _rows(5)
    rows[3, 2] = value
    forwards: list[str] = []
    handles = [net.register_forward_hook(lambda *_: forwards.append("forward")) for net in (rnd.fixed_network, rnd.predictor_network)]
    try:
        with pytest.raises(ValueError, match=MESSAGE):
            rnd.compute_intrinsic_rewards(rows, update_stats=True)
    finally:
        for handle in handles:
            handle.remove()
    # Refused before any network forward, not after one.
    assert forwards == [] and rnd.reward_rms.count == 0


def test_a_non_finite_novelty_from_finite_input_is_a_reward_error():
    rnd = _rnd()
    with torch.no_grad():
        next(rnd.predictor_network.parameters()).fill_(math.inf)
    with pytest.raises(NonFiniteRewardError, match="nonfinite novelty"):
        rnd.compute_intrinsic_rewards(_rows(3), update_stats=False)


def test_finite_input_is_served_unchanged():
    rnd = _rnd()
    receipt = rnd.admit_and_service(_rows(9), vector_tick=0)
    assert receipt.optimizer_updates >= 1 and math.isfinite(receipt.loss_sum)
    assert torch.isfinite(rnd.compute_intrinsic_rewards(_rows(3), update_stats=True)).all()
