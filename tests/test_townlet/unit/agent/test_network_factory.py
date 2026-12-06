"""Tests for network factory."""

import torch

from tests.test_townlet._fixtures.brain_configs import flat_brain
from townlet.agent.network_factory import NetworkFactory


def test_build_feedforward_basic():
    """NetworkFactory builds QNetwork from a flat encoder."""
    config = flat_brain(
        hidden=[128, 64],
        activation="relu",
        dropout=0.0,
        layer_norm=True,
    )

    network = NetworkFactory.build(
        config=config,
        obs_dim=29,
        action_dim=8,
        token_spec=None,
    )

    # Check output shape
    obs = torch.randn(4, 29)
    q_values = network(obs)
    assert q_values.shape == (4, 8)


def test_build_feedforward_multiple_layers():
    """NetworkFactory handles multiple hidden layers."""
    config = flat_brain(
        hidden=[256, 128, 64],
        activation="gelu",
        dropout=0.1,
        layer_norm=False,
    )

    network = NetworkFactory.build(
        config=config,
        obs_dim=54,
        action_dim=10,
        token_spec=None,
    )

    obs = torch.randn(2, 54)
    q_values = network(obs)
    assert q_values.shape == (2, 10)


def test_build_feedforward_parameter_count():
    """NetworkFactory creates network with expected parameter count."""
    config = flat_brain(
        hidden=[128],
        activation="relu",
        dropout=0.0,
        layer_norm=True,
    )

    network = NetworkFactory.build(
        config=config,
        obs_dim=29,
        action_dim=8,
        token_spec=None,
    )

    total_params = sum(p.numel() for p in network.parameters())
    # Rough sanity check (not exact)
    assert 1000 < total_params < 20000


def test_dueling_streams_center_advantages_on_the_action_axis():
    head = {
        "type": "dueling_q",
        "value_stream": {"hidden": [16], "activation": "relu"},
        "advantage_stream": {"hidden": [16], "activation": "gelu"},
        "layer_norm": False,
    }
    config = flat_brain(hidden=[32], activation="relu", dropout=0.1, layer_norm=True, head=head)
    network = NetworkFactory.build(config, obs_dim=29, action_dim=8, token_spec=None).eval()
    observations = torch.randn(4, 29)
    values = network.value_stream(network.shared(observations))
    torch.testing.assert_close(network(observations).mean(dim=-1, keepdim=True), values)
