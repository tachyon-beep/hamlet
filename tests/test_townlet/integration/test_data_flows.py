"""Trace compiled observations, rewards and masked decisions through real learner steps."""

import shutil
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.integration.test_recurrent_bptt_runtime import RECURRENT_SLOTS
from tests.test_townlet.regressions.fixtures.episode_lanes import (
    LEVEL_NAME,
    build_authored_parent,
    copy_authored_config,
    step_named_actions,
)
from tests.test_townlet.regressions.fixtures.replay_config import author_recurrent_pack
from townlet.training.replay_contract import FlatReplayRequest, UniformReplayPolicy


def _parent(tmp_path, *, partial=False):
    pack = copy_authored_config(tmp_path / "lanes", lifespan=20, num_agents=2)
    if partial:
        path = pack / "levels" / LEVEL_NAME / "level.yaml"
        config = yaml.safe_load(path.read_text())
        config["level"].update(active_vision="partial", vision_range=0.5)
        path.write_text(yaml.safe_dump(config))
        brain = pack / "brain.yaml"
        config = yaml.safe_load(brain.read_text())["brain"]
        config.update(RECURRENT_SLOTS)
        brain.write_text(yaml.safe_dump({"brain": config}))
        author_recurrent_pack(pack, length=8, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")
    parent = build_authored_parent(pack, ("data-left", "data-right"))
    parent.enter()
    return parent


class TestObservationPipeline:
    def test_environment_builds_observation_correct_dims(self, tmp_path):
        parent = _parent(tmp_path)
        received = parent.population.current_obs
        assert received.shape == (2, parent.env.observation_dim) and torch.isfinite(received).all()
        assert torch.equal(received, parent.record.observation)
        assert torch.equal(parent.env._get_observations(), received)

    def test_partial_observability_5x5_window_correct(self, tmp_path):
        parent = _parent(tmp_path, partial=True)
        assert parent.population.is_recurrent and parent.env.vision_range == 0.5
        for _ in range(5):
            state = step_named_actions(parent, ("WAIT", "WAIT"))
            assert state.observations.shape == (2, parent.env.observation_dim)
            assert torch.isfinite(state.observations).all()
            assert torch.equal(state.observations, parent.env._get_observations())


@pytest.fixture
def adaptive_reward_parent(tmp_path, test_config_pack_path):
    pack = tmp_path / "pack"
    shutil.copytree(test_config_pack_path, pack, ignore=shutil.ignore_patterns(".compiled"))
    level_dir = pack / "levels" / LEVEL_NAME
    document = read_level_documents(level_dir)
    document["run"]["identity"]["worlds"] = 1
    document["learner"]["replay"].update(capacity=100, batch_size=16, min_size=16)
    write_level_documents(level_dir, document)
    learner_path = level_dir / "learner.yaml"
    learner_doc = yaml.safe_load(learner_path.read_text())
    intrinsic = learner_doc["learner"]["intrinsic"]
    intrinsic["initial_weight"] = 0.5
    intrinsic["adaptive_config"]["measure_window"] = 50
    intrinsic["rnd_config"].update(feature_dim=64, predictor_batch_size=16)
    learner_path.write_text(yaml.safe_dump(learner_doc, sort_keys=False))
    rig = build_authored_parent(pack, ("reward-world",))
    assert rig.bank.policy.strategy == "adaptive_rnd"
    rig.enter()
    return rig


class TestRewardPipeline:
    """Test reward computation and combination pipeline.

    Verifies that extrinsic rewards flow from environment, intrinsic rewards
    are computed by RND, rewards are combined correctly, and stored in replay buffer.
    """

    def test_environment_extrinsic_reward_to_population(self, adaptive_reward_parent):
        rig = adaptive_reward_parent
        state = step_named_actions(rig, ("WAIT",))
        replay = rig.population.replay_buffer
        batch = replay.sample_batch(FlatReplayRequest(1, 1, UniformReplayPolicy(type="uniform")), lineage=None)
        torch.testing.assert_close(batch.rewards, state.rewards)

    def test_exploration_intrinsic_reward_combined(self, adaptive_reward_parent):
        """RND novelty reaches the combined reward through the selected scale."""
        rig = adaptive_reward_parent
        novelty = []
        for _ in range(11):
            state = rig.population.step_population(rig.env)
            components = state.info["reward_components"]
            torch.testing.assert_close(state.intrinsic_rewards, components["provider_intrinsic_raw"])
            torch.testing.assert_close(components["runtime_intrinsic_scale"], torch.full_like(state.rewards, 0.5))
            assert torch.isfinite(state.rewards).all() and (state.intrinsic_rewards >= 0).all()
            torch.testing.assert_close(
                state.rewards.double(), sum(components[key] for key in ("extrinsic", "intrinsic", "shaping", "composition"))
            )
            novelty.append(state.intrinsic_rewards.item())
        assert sum(novelty[1:]) > 0

    def test_combined_reward_stored_in_replay_buffer(self, adaptive_reward_parent):
        """Every sampled scalar target equals the combined reward emitted at its step."""
        rig = adaptive_reward_parent
        totals = []
        for _ in range(20):
            state = rig.population.step_population(rig.env)
            totals.append(state.rewards.item())
            if state.dones.item():
                break

        replay = rig.population.replay_buffer
        assert replay.retained_transitions == len(totals) >= 10
        batch = replay.sample_batch(FlatReplayRequest(10, 10, UniformReplayPolicy(type="uniform")), lineage=None)
        assert batch.rewards.shape == (10,) and torch.isfinite(batch.rewards).all()
        torch.testing.assert_close(batch.rewards, torch.tensor(totals)[batch.unit_ids])


class TestActionPipeline:
    def test_qnetwork_qvalues_to_exploration(self, tmp_path):
        parent = _parent(tmp_path)
        with patch.object(parent.runtime, "select_actions", wraps=parent.runtime.select_actions) as select:
            state = parent.population.step_population(parent.env)
        values = select.call_args.args[0]
        assert values.shape == (2, parent.env.action_dim) and torch.isfinite(values).all()
        torch.testing.assert_close(values, parent.population.last_selected_q_values)
        assert state.actions.shape == (2,)

    def test_exploration_epsilon_greedy_with_masking(self, tmp_path):
        parent = _parent(tmp_path)
        chosen = set()
        for _ in range(10):
            env, pop = parent.env, parent.population
            active = ~env.dones.clone()
            if not active.any():
                break
            masks = env.get_action_masks().clone()
            state = pop.step_population(env)
            assert masks[active].gather(1, state.actions[active, None]).all()
            chosen.update(state.actions[active].tolist())
        assert len(chosen) > 1

    def test_actions_to_environment_execution(self, tmp_path):
        parent = _parent(tmp_path)
        env = parent.env
        initial = env.positions.clone()
        masks = env.get_action_masks()
        moves = [next(a for a in env.action_space.actions if a.type == "movement" and masks[lane, a.id]) for lane in range(2)]
        state = step_named_actions(parent, tuple(a.name for a in moves))
        assert state.actions.tolist() == [a.id for a in moves]
        torch.testing.assert_close(env.positions, initial + torch.tensor([a.delta for a in moves], dtype=initial.dtype))
        assert state.info["step_counts"].tolist() == [1, 1]
        torch.testing.assert_close(state.observations, env._get_observations())
