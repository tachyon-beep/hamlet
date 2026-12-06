"""Run complete independent world lanes through the configured learner."""

import torch

from tests.test_townlet.regressions.fixtures.episode_lanes import step_named_actions
from tests.test_townlet.regressions.test_episode_lane_population import make_lane_population
from townlet.training.state import BatchedAgentState


def _parent(tmp_path, *, architecture, worlds, horizon):
    return make_lane_population(
        tmp_path / "pack",
        mode=architecture,
        num_agents=worlds,
        lifespan=horizon,
        batch_size=4,
        sequence_length=2,
        rnd_batch_size=16,
        double_dqn=False,
    )


class TestEpisodeLifecycle:
    def test_single_episode_feedforward_network(self, tmp_path):
        parent = _parent(tmp_path, architecture="feedforward", worlds=1, horizon=6)
        assert not parent.population.is_recurrent
        for tick in range(1, 7):
            state = step_named_actions(parent, ("WAIT",))
            assert isinstance(state, BatchedAgentState)
            assert state.batch_size == 1 and state.observations.shape == (1, parent.env.observation_dim)
            assert state.actions.shape == state.rewards.shape == state.dones.shape == (1,)
            # Reaching the horizon is the caller's truncation, never an ENV terminal.
            assert not state.dones.item()
        (event,) = parent.complete()
        assert event.outcome.survival_time == 6

    def test_single_episode_recurrent_network_with_lstm(self, tmp_path):
        parent = _parent(tmp_path, architecture="recurrent", worlds=1, horizon=10)
        pop = parent.population
        h, c = [value.clone() for value in pop.rollout_hidden]
        for _ in range(4):
            state = step_named_actions(parent, ("WAIT",))
            assert state.batch_size == 1 and not state.dones.item()
        assert not torch.equal(h, pop.rollout_hidden[0]) and not torch.equal(c, pop.rollout_hidden[1])
        assert step_named_actions(parent, ("END_LANE",)).dones.item()
        (event,) = parent.complete()
        assert event.outcome.survival_time == 5
        assert len(pop.replay_buffer) == 1

    def test_multi_agent_episode_with_partial_dones(self, tmp_path):
        parent = _parent(tmp_path, architecture="feedforward", worlds=4, horizon=8)
        for tick in range(4):
            state = step_named_actions(parent, tuple("END_LANE" if lane == tick else "WAIT" for lane in range(4)))
            assert state.dones.tolist() == [lane <= tick for lane in range(4)]
        outcomes = parent.complete()
        assert [event.outcome.survival_time for event in outcomes] == [1, 2, 3, 4]
        assert parent.population.replay_buffer.retained_transitions == 10

    def test_episode_observation_action_reward_cycle(self, tmp_path):
        parent = _parent(tmp_path, architecture="feedforward", worlds=1, horizon=5)
        env, pop = parent.env, parent.population
        before = parent.record.observation.clone()
        for tick in range(1, 6):
            assert torch.equal(before, pop.current_obs)
            state = step_named_actions(parent, ("WAIT",))
            assert state.actions.tolist() == [env.action_ids["WAIT"]]
            assert state.observations.shape == (1, env.observation_dim) and torch.isfinite(state.observations).all()
            assert state.rewards.shape == (1,) and torch.isfinite(state.rewards).all()
            assert state.info["step_counts"].tolist() == [tick]
            before = state.observations.clone()
        assert not state.dones.item()
