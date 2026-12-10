"""Unit tests for the recurrent learner through its configured training parent."""

import torch

from tests.test_townlet.integration.test_intrinsic_exploration import wait_steps
from tests.test_townlet.regressions.fixtures.episode_lanes import step_named_actions
from tests.test_townlet.regressions.test_episode_lane_population import make_lane_population, survival_history
from townlet.agent.networks import QNetwork, TokenSetEncoder
from townlet.population.vectorized import TELEMETRY_SCHEMA_VERSION
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer


def _last_update_loss(population) -> float:
    """The loss of the population's last optimizer update in this batch episode (episode telemetry)."""
    learner = population.episode_telemetry.learner
    assert learner.last is not None, "the batch episode made no optimizer update"
    return float(learner.last[learner.fields.index("loss")])


def _parent(tmp_path, *, worlds=2, sequence=4):
    return make_lane_population(
        tmp_path / "pack",
        mode="recurrent",
        num_agents=worlds,
        lifespan=20,
        batch_size=4,
        sequence_length=sequence,
        rnd_batch_size=16,
        double_dqn=False,
    )


def _advance(parent, ticks):
    for _ in range(ticks):
        step_named_actions(parent, ("WAIT",) * parent.env.num_agents)


class TestRecurrentNetworkInitialization:
    def test_recurrent_network_creates_sequential_buffer(self, tmp_path):
        pop = _parent(tmp_path, sequence=10).population
        assert pop.is_recurrent and pop.learner_config.update.sequence_length == 10
        assert isinstance(pop.replay_buffer, SequentialReplayBuffer)
        assert len(pop.current_episodes) == 2

    def test_recurrent_network_initializes_hidden_states(self, tmp_path):
        pop = _parent(tmp_path).population
        h, c = pop.rollout_hidden
        assert h.shape == c.shape == (1, 2, pop.q_network.lstm.hidden_size)
        assert not h.any() and not c.any()


class TestLSTMHiddenStateManagement:
    def test_reset_hidden_state_zeros_specific_agent(self, tmp_path):
        parent = _parent(tmp_path, worlds=3)
        _advance(parent, 2)
        pop = parent.population
        before = [value.clone() for value in pop.rollout_hidden]
        pop._reset_hidden_state(agent_idx=1)
        for old, current in zip(before, pop.rollout_hidden, strict=True):
            assert old[:, 1].any() and not current[:, 1].any()
            assert torch.equal(current[:, [0, 2]], old[:, [0, 2]])


class TestEpisodeBuffering:
    def test_store_episode_and_reset_adds_to_buffer(self, tmp_path):
        parent = _parent(tmp_path)
        _advance(parent, 5)
        pop = parent.population
        episode = pop.current_episodes[0]
        masks = torch.stack(episode["next_action_masks"])
        assert masks.shape == (5, parent.env.action_dim)
        assert torch.stack(episode["legality_recorded"]).all()
        assert pop._store_episode_and_reset(0)
        assert all(not pop.current_episodes[0][key] for key in ("observations", "next_action_masks", "legality_recorded"))
        assert len(pop.replay_buffer) == 1
        assert torch.equal(pop.replay_buffer.episodes[0]["next_action_masks"], masks)

    def test_store_episode_skips_empty_episodes(self, tmp_path):
        pop = _parent(tmp_path).population
        assert not pop._store_episode_and_reset(0)
        assert len(pop.replay_buffer) == 0

    def test_flush_episode_stores_and_finalizes(self, tmp_path):
        parent = _parent(tmp_path)
        _advance(parent, 3)
        pop = parent.population
        completion = pop.flush_episode(0, reason="cap")
        assert completion.reason == "cap" and completion.survival_time == 3
        assert len(pop.replay_buffer) == 1 and not pop.current_episodes[0]["observations"]
        assert pop.episode_step_counts[0] == 3
        assert pop.flush_episode(0, reason="checkpoint") is None


class TestRecurrentTraining:
    def test_recurrent_training_path_via_step_population(self, tmp_path):
        parent = _parent(tmp_path)
        pop = parent.population
        for batch in range(8):
            if batch:
                parent.enter(batch)
            _advance(parent, 5)
            parent.complete()
        assert isinstance(pop.replay_buffer, SequentialReplayBuffer)
        assert len(pop.replay_buffer) == 16 and pop.training_step_counter > 0
        assert pop.last_training_step > 0 and torch.isfinite(torch.tensor(_last_update_loss(pop)))


class TestAdaptiveIntrinsicExplorationIntegration:
    """Test AdaptiveIntrinsicExploration integration."""

    def test_adaptive_exploration_updates_on_episode_end(self, tmp_path):
        parent = make_lane_population(
            tmp_path / "pack",
            mode="recurrent",
            num_agents=1,
            lifespan=20,
            batch_size=16,
            sequence_length=1,
            rnd_batch_size=16,
            double_dqn=False,
        )
        population = parent.population
        assert population.is_recurrent
        for state in wait_steps(parent, 2):
            assert not state.dones.item()
        completion = population.flush_episode(0, reason="cap")
        assert completion.survival_time == 2
        assert population.runtime_registry.get_survival_time(0) == 2
        assert population.flush_episode(0, reason="checkpoint") is None
        assert survival_history(parent) == []
        outcomes = parent.complete()
        assert survival_history(parent) == [2]
        population.commit_episode_outcomes(outcomes)
        parent.enter(1)
        assert survival_history(parent) == [2]


class TestSnapshotAndMetrics:
    def test_build_telemetry_snapshot_generates_runtime_data(self, tmp_path):
        parent = _parent(tmp_path)
        _advance(parent, 2)
        snapshot = parent.population.build_telemetry_snapshot(episode_index=5)
        assert snapshot["schema_version"] == TELEMETRY_SCHEMA_VERSION and snapshot["episode_index"] == 5
        assert len(snapshot["agents"]) == 2
        assert all("agent_id" in agent and "survival_time" in agent for agent in snapshot["agents"])

    def test_curriculum_records_each_completed_lanes_survival(self, tmp_path):
        parent = _parent(tmp_path)
        curriculum = parent.population.curriculum
        step_named_actions(parent, ("END_LANE", "WAIT"))
        step_named_actions(parent, ("WAIT", "WAIT"))
        assert all(curriculum.get_stage_info(lane)["completion_reason"] is None for lane in range(2))
        parent.complete(at_horizon=True)
        for lane, survived in enumerate((1, 2)):
            info = curriculum.get_stage_info(lane)
            assert info["episodes_at_stage"] == 1 and info["steps_at_stage"] == survived
            assert info["survival_rate"] == survived / 20

    def test_recurrent_network_uses_the_compiled_token_schema(self, tmp_path):
        parent = _parent(tmp_path)
        net, spec = parent.population.q_network, parent.env.token_spec
        assert isinstance(net, QNetwork) and isinstance(net.encoder, TokenSetEncoder)
        assert net.encoder.obs_dim == spec.total_dims
        assert net.token_type_names == tuple(t.type_name for t in spec.types if t.capacity > 0)

    def test_get_training_metrics_returns_dict(self, tmp_path):
        parent = _parent(tmp_path)
        for batch in range(3):
            if batch:
                parent.enter(batch)
            _advance(parent, 5)
            parent.complete()
        metrics = parent.population.get_training_metrics()
        assert metrics.keys() == {"td_error", "training_step"}
        assert parent.population.training_step_counter > 0
