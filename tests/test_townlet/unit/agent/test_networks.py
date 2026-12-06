"""Non-token Q-network unit contracts.

Token-set and recurrent networks have dedicated contract suites.
"""

import torch
import torch.nn as nn

from tests.test_townlet._fixtures.brain_configs import flat_brain
from townlet.agent.network_factory import NetworkFactory


def test_simple_q_network_shape_and_gradient() -> None:
    network = NetworkFactory.build(
        flat_brain(hidden=[128, 128], activation="relu", dropout=0.0, layer_norm=True), obs_dim=29, action_dim=8, token_spec=None
    )
    observations = torch.randn(4, 29, requires_grad=True)
    q_values = network(observations)
    assert q_values.shape == (4, 8)
    q_values.mean().backward()
    assert all(parameter.grad is not None for parameter in network.parameters())


def test_dueling_q_network_shape_and_identifiability() -> None:
    network = NetworkFactory.build(
        flat_brain(
            hidden=[64],
            activation="relu",
            dropout=0.0,
            layer_norm=True,
            head={
                "type": "dueling_q",
                "value_stream": {"hidden": [32], "activation": "relu"},
                "advantage_stream": {"hidden": [32], "activation": "relu"},
                "layer_norm": True,
            },
        ),
        obs_dim=29,
        action_dim=8,
        token_spec=None,
    )
    observations = torch.randn(4, 29)
    q_values = network(observations)
    assert q_values.shape == (4, 8)
    assert not any(isinstance(module, nn.LSTM) for module in network.modules())
