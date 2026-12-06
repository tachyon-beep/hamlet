"""Cold recurrent construction refuses foreign data before registering a participant."""

import numpy as np
import pytest
import torch
from test_replay_rng_custody import _priority_options

from townlet.exploration.rng_custody import process_rng_domain
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer


@pytest.mark.parametrize("case", ["device", "alpha", "generator", "origin"])
def test_invalid_factory_arguments_leave_membership_unchanged_and_never_call_payload(case):
    called = []

    class ForeignFloat(float):
        def __float__(self):
            called.append("float")
            return 0.6

    class ForeignGenerator(np.random.Generator):
        @property
        def bit_generator(self):
            called.append("generator")
            return super().bit_generator

    class ForeignDevice:
        type = "cpu"

        @property
        def __class__(self):
            called.append("device")
            return torch.device

    domain = process_rng_domain()
    before = domain.status()
    with pytest.raises(ValueError):
        if case == "device":
            SequentialReplayBuffer(8, ForeignDevice())
        else:
            SequentialReplayBuffer.for_prioritized_replay(
                8,
                torch.device("cpu"),
                options=_priority_options("successive_without_replacement"),
                action_dim=2,
                legality_mode="captured",
                alpha=ForeignFloat(0.6) if case == "alpha" else np.float32(0.6),
                beta=np.float64(0.4),
                beta_annealing=False,
                beta_episode_horizon=100,
                completed_episodes=0,
                rng=ForeignGenerator(np.random.PCG64(911)) if case == "generator" else np.random.default_rng(911),
                origin="" if case == "origin" else "authored",
            )
    assert not called and domain.status() == before


@pytest.mark.parametrize("field", ["alpha", "beta"])
@pytest.mark.parametrize(
    "scalar_type",
    sorted(
        {scalar for scalar in np.sctypeDict.values() if np.dtype(scalar).kind in "iuf"},
        key=lambda scalar: scalar.__name__,
    ),
    ids=lambda scalar: scalar.__name__,
)
def test_priority_factory_accepts_native_integer_and_floating_aliases(field, scalar_type):
    probabilities = {"alpha": 0.6, "beta": 0.4}
    probabilities[field] = scalar_type(1)
    owner = SequentialReplayBuffer.for_prioritized_replay(
        8,
        torch.device("cpu"),
        options=_priority_options("successive_without_replacement"),
        action_dim=2,
        legality_mode="captured",
        **probabilities,
        beta_annealing=False,
        beta_episode_horizon=100,
        completed_episodes=0,
        rng=np.random.default_rng(911),
        origin="authored",
    )
    state = owner.serialize()["priority_state"]
    assert state["alpha" if field == "alpha" else "beta_initial"] == 1.0
