"""BrainConfig test fixtures.

Provides standardized brain.yaml fixtures for all test scenarios:
- minimal_brain_config: QNetwork for unit tests
- recurrent_brain_config: QNetwork for POMDP tests

Usage:
    def test_something(minimal_brain_config):
        population = VectorizedPopulation(..., brain_config=minimal_brain_config)
"""

import pytest

from tests.test_townlet._fixtures.declaration_docs import yaml_document
from townlet.config.brain_config import BrainConfig


@pytest.fixture
def minimal_brain_config(tmp_path):
    """Minimal brain.yaml for QNetwork testing.

    Use for: Unit tests requiring minimal network configuration.
    Architecture: QNetwork (MLP: obs_dim → 128 → 64 → action_dim)
    """
    brain_yaml = tmp_path / "brain.yaml"
    brain_yaml.write_text("""
brain:
  reward: reward
  description: "Minimal brain config for testing"

  encoder:
    type: flat_mlp
    hidden:
    - 128
    - 64
    activation: relu
    dropout: 0.0
    layer_norm: false
  memory:
    type: none
  head:
    type: q
    activation: relu
    layer_norm: true
    dropout: 0.0
    hidden: []



""")
    return BrainConfig.model_validate(yaml_document(tmp_path / "brain.yaml")["brain"])


@pytest.fixture
def recurrent_brain_config(tmp_path):
    """Recurrent brain.yaml for LSTM testing.

    Use for: POMDP tests requiring QNetwork.
    Architecture: token-set encoder + LSTM
    """
    brain_yaml = tmp_path / "brain.yaml"
    brain_yaml.write_text("""
brain:
  reward: reward
  description: "Recurrent brain config for POMDP tests"

  encoder:
    type: token_set
    row_encoder:
      mode: linear
    token_embed_dim: 64
    aggregator:
      type: mean
    slot_identity: none
    item_join: coordinates
  memory:
    type: lstm
    hidden_size: 256
    num_layers: 1
    dropout: 0.0
  head:
    type: q
    activation: relu
    layer_norm: true
    dropout: 0.0
    hidden:
    - 128



""")
    return BrainConfig.model_validate(yaml_document(tmp_path / "brain.yaml")["brain"])


def flat_brain(*, hidden, activation, dropout, layer_norm, head=None):
    return BrainConfig.model_validate(
        {
            "reward": "reward",
            "description": "Flat Q-network fixture",
            "encoder": {"type": "flat_mlp", "hidden": hidden, "activation": activation, "dropout": dropout, "layer_norm": layer_norm},
            "memory": {"type": "none"},
            "head": {"type": "q", "hidden": [], "activation": "relu", "layer_norm": True, "dropout": 0.0} if head is None else head,
        }
    )


def token_brain(*, embed_dim, head_width, aggregator, memory=None, row_encoder=None, slot_identity="none"):
    return BrainConfig.model_validate(
        {
            "reward": "reward",
            "description": "Token Q-network fixture",
            "encoder": {
                "type": "token_set",
                "row_encoder": {"mode": "linear"} if row_encoder is None else row_encoder,
                "token_embed_dim": embed_dim,
                "aggregator": aggregator,
                "slot_identity": slot_identity,
                "item_join": "coordinates",
            },
            "memory": {"type": "none"} if memory is None else memory,
            "head": {"type": "q", "hidden": [head_width], "activation": "relu", "layer_norm": True, "dropout": 0.0},
        }
    )
