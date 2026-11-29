"""Training component fixtures."""

from __future__ import annotations

import shutil

import pytest
import torch
import yaml

from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent
from townlet.curriculum.adversarial import AdversarialCurriculum
from townlet.curriculum.static import StaticCurriculum
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.exploration.adaptive_intrinsic import AdaptiveIntrinsicExploration
from townlet.exploration.epsilon_greedy import EpsilonGreedyExploration
from townlet.training.replay_buffer import ReplayBuffer

__all__ = [
    "replay_buffer",
    "adversarial_curriculum",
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
def adversarial_curriculum(device: torch.device) -> AdversarialCurriculum:
    """Adversarial curriculum with short test-friendly parameters."""

    return AdversarialCurriculum(
        commit_mode="completion",
        difficulty_mode="stage_band",
        min_difficulty=0.2,
        max_difficulty=1.0,
        adaptation_rate=0.1,
        survival_advance_threshold=0.7,
        survival_retreat_threshold=0.3,
        entropy_gate=0.5,
        min_steps_at_stage=50,
        device=device,
    )


@pytest.fixture
def static_curriculum(basic_env: VectorizedHamletEnv) -> StaticCurriculum:
    """Static curriculum with fixed difficulty."""

    effective = basic_env.universe.effective_run
    policy = effective.static_policy
    return StaticCurriculum(
        commit_mode=effective.options.curriculum.commit_mode,
        difficulty_level=policy.difficulty_level,
        reward_mode=policy.reward_mode,
        active_meters=list(policy.active_meters),
        depletion_multiplier=policy.depletion_multiplier,
    )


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
    return AdaptiveIntrinsicExploration(
        rng=None,
        service_clock_unit="vector_tick",
        obs_dim=obs_dim,
        embed_dim=128,
        initial_intrinsic_weight=1.0,
        variance_threshold=100.0,
        survival_window=50,
        device=device,
    )


@pytest.fixture
def rnd_training_parent(tmp_path, test_config_pack_path):
    """Construct the authored CPU population with a fixed RND reward provider."""

    def build(num_agents: int, feature_dim: int, batch_size: int):
        pack = tmp_path / "rnd-pack"
        shutil.copytree(test_config_pack_path, pack, ignore=shutil.ignore_patterns(".compiled"))
        level = pack / "levels/L0_test"
        drive_path = level / "drive.yaml"
        drive = yaml.safe_load(drive_path.read_text())
        intrinsic = drive["drive"]["intrinsic"]
        intrinsic["strategy"] = "rnd"
        del intrinsic["adaptive_config"]
        drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
        path = level / "training.yaml"
        document = yaml.safe_load(path.read_text())
        training = document["training"]
        training["population"]["size"] = num_agents
        training["replay_buffer"]["batch_size"] = batch_size
        training["intrinsic"]["rnd"].update(feature_dim=feature_dim, learning_rate=1e-4)
        path.write_text(yaml.safe_dump(document, sort_keys=False))
        parent = build_authored_parent(pack, tuple(f"rnd-world-{i}" for i in range(num_agents)))
        assert parent.bank.policy.strategy == "rnd"
        parent.enter()
        return parent

    return build
