"""Non-token Q-network unit contracts.

Token-set and recurrent networks have dedicated contract suites.
"""

import torch
import torch.nn as nn

from tests.test_townlet._fixtures.brain_configs import flat_brain
from townlet.agent.network_factory import NetworkFactory
from townlet.config.brain_config import BrainConfig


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


def test_an_empty_encoder_draws_nothing_and_gives_the_head_the_observation() -> None:
    data = flat_brain(hidden=[4], activation="relu", dropout=0.0, layer_norm=False).model_dump()
    config = BrainConfig.model_validate({**data, "encoder": {"type": "flat_mlp", "hidden": []}})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        network = NetworkFactory.build(config, obs_dim=3, action_dim=2, token_spec=None)
        after = torch.get_rng_state()
        torch.manual_seed(5)
        linear = nn.Linear(3, 2)
        assert torch.equal(after, torch.get_rng_state())
    observations = torch.randn(4, 3)
    assert [value.shape for value in network.state_dict().values()] == [(2, 3), (2,)]
    assert torch.equal(network(observations), linear(observations))


def test_empty_q_head_leaves_the_output_projection_linear() -> None:
    network = NetworkFactory.build(
        flat_brain(hidden=[4], activation="relu", dropout=0.0, layer_norm=False, head={"type": "q", "hidden": []}),
        obs_dim=3,
        action_dim=2,
        token_spec=None,
    )
    with torch.no_grad():
        output = [layer for layer in network.modules() if isinstance(layer, nn.Linear)][-1]
        output.weight.zero_()
        output.bias.copy_(torch.tensor([-2.0, 3.0]))
        torch.testing.assert_close(network(torch.ones(1, 3)), torch.tensor([[-2.0, 3.0]]))
