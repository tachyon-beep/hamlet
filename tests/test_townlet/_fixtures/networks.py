"""Network fixtures for Townlet tests."""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet._fixtures.brain_configs import flat_brain
from townlet.agent.network_factory import NetworkFactory
from townlet.agent.networks import QNetwork
from townlet.environment.vectorized_env import VectorizedHamletEnv

# `recurrent_qnetwork` was removed here: it had zero users and passed `num_meters=`,
# which is not part of the token-native recurrent network, so any use would
# have raised TypeError at binding. Dead test surface — deleted, not repaired.
__all__ = ["simple_qnetwork"]


@pytest.fixture
def simple_qnetwork(basic_env: VectorizedHamletEnv, device: torch.device) -> QNetwork:
    """Create a QNetwork for full-observability tests."""

    obs_dim = basic_env.observation_dim
    return NetworkFactory.build(
        flat_brain(hidden=[128, 128], activation="relu", dropout=0.0, layer_norm=True),
        obs_dim=obs_dim,
        action_dim=basic_env.action_dim,
        token_spec=None,
    ).to(device)
