"""Training component fixtures."""

from __future__ import annotations

import shutil

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.curiosity import adaptive_provider
from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent
from townlet.curriculum.static import StaticCurriculum
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.exploration.adaptive_intrinsic import AdaptiveIntrinsicExploration
from townlet.exploration.epsilon_greedy import EpsilonGreedyExploration
from townlet.training.replay_buffer import ReplayBuffer

__all__ = [
    "replay_buffer",
    "static_curriculum",
    "epsilon_greedy_exploration",
    "adaptive_intrinsic_exploration",
    "rnd_training_parent",
]


@pytest.fixture
def replay_buffer(device: torch.device) -> ReplayBuffer:
    """Create a basic replay buffer."""

    return ReplayBuffer(capacity=1000, device=device)


@pytest.fixture
def static_curriculum() -> StaticCurriculum:
    """An independent completion clock for the test population."""
    return StaticCurriculum()


@pytest.fixture
def epsilon_greedy_exploration(device: torch.device) -> EpsilonGreedyExploration:
    """Baseline epsilon-greedy exploration strategy."""

    return EpsilonGreedyExploration(
        epsilon=1.0,
        epsilon_min=0.1,
        epsilon_decay=0.99,
    )


@pytest.fixture
def adaptive_intrinsic_exploration(basic_env: VectorizedHamletEnv, device: torch.device) -> AdaptiveIntrinsicExploration:
    """Adaptive intrinsic exploration strategy with RND."""

    obs_dim = basic_env.observation_dim
    return adaptive_provider(
        cardinality=1,
        rng=None,
        service_clock_unit="vector_tick",
        obs_dim=obs_dim,
        embed_dim=128,
        initial_intrinsic_weight=1.0,
        variance_threshold=100.0,
        measure_window=50,
        device=device,
    )


@pytest.fixture
def rnd_training_parent(tmp_path, test_config_pack_path):
    """Construct the authored CPU population with a fixed RND reward provider."""

    def build(num_agents: int, feature_dim: int, batch_size: int):
        pack = tmp_path / "rnd-pack"
        shutil.copytree(test_config_pack_path, pack, ignore=shutil.ignore_patterns(".compiled"))
        level = pack / "levels/L0_test"
        learner_path = level / "learner.yaml"
        learner_doc = yaml.safe_load(learner_path.read_text())
        intrinsic = learner_doc["learner"]["intrinsic"]
        intrinsic["strategy"] = "rnd"
        del intrinsic["adaptive_config"]
        intrinsic["rnd_config"].update(feature_dim=feature_dim, learning_rate=1e-4, predictor_batch_size=batch_size)
        learner_path.write_text(yaml.safe_dump(learner_doc, sort_keys=False))
        documents = read_level_documents(level)
        documents["run"]["identity"]["worlds"] = num_agents
        documents["learner"]["replay"]["batch_size"] = batch_size
        write_level_documents(level, documents)
        parent = build_authored_parent(pack, tuple(f"rnd-world-{i}" for i in range(num_agents)))
        assert parent.bank.policy.strategy == "rnd"
        parent.enter()
        return parent

    return build
