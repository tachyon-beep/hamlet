"""Curriculum records survival at completion and keeps the reward channels independent."""

import pytest

from tests.test_townlet.integration.test_intrinsic_exploration import make_intrinsic_parent, wait_steps
from tests.test_townlet.regressions.bac.test_curriculum_events import outcome
from tests.test_townlet.regressions.fixtures.episode_lanes import controlled_action_schedule


@pytest.fixture
def parent(tmp_path):
    return make_intrinsic_parent(tmp_path, weight=1.0, horizon=100, feature_dim=64, predictor_batch=16, adversarial=True)


def stored_survival(parent):
    metrics = parent.population.curriculum.checkpoint_state()["completion"]["metrics"]
    return metrics[0]["event"]["outcome"]["survival_time"]


def commit_signal(parent, steps, *, batch=1, intrinsic=3.0, reason="cap"):
    """Submit an explicitly identified completed outcome to the real curriculum owner."""
    curriculum = parent.population.curriculum
    event = outcome(batch=batch, horizon=500, steps=steps, intrinsic=intrinsic, reason=reason)
    prepared = curriculum.prepare_episode_outcomes((event,))
    curriculum.commit_prepared_episode_outcomes(prepared)
    return curriculum.get_stage_info(0)


class TestCurriculumUpdateFrequency:
    def test_update_curriculum_tracker_exists(self, parent):
        curriculum = parent.population.curriculum
        assert callable(curriculum.prepare_episode_outcomes)
        assert callable(curriculum.commit_prepared_episode_outcomes)
        assert callable(parent.population.commit_episode_outcomes)

    def test_curriculum_tracker_accepts_rewards_and_dones(self, parent):
        reading = commit_signal(parent, 150, reason="authored_terminal")
        assert reading["completion_reason"] == "authored_terminal"
        assert stored_survival(parent) == 150
        assert reading["reward_intrinsic"] == 3.0

    def test_curriculum_tracker_state_updated_after_single_call(self, parent):
        first = commit_signal(parent, 150)
        assert first["episodes_at_stage"] == 1
        assert first["steps_at_stage"] == 150
        assert commit_signal(parent, 150) == first


class TestCurriculumSignalPurity:
    def test_survival_signal_is_integer_steps(self, parent):
        commit_signal(parent, 100)
        assert type(stored_survival(parent)) is int and stored_survival(parent) == 100

    def test_survival_signal_not_contaminated_by_intrinsic_rewards(self, parent):
        first = commit_signal(parent, 200, intrinsic=1)
        second = commit_signal(parent, 200, batch=2, intrinsic=10000)
        assert first["survival_rate"] == second["survival_rate"] == 0.4
        assert first["reward_total"] != second["reward_total"]
        assert stored_survival(parent) == 200

    def test_max_steps_survival_sends_done_signal(self, parent):
        reading = commit_signal(parent, 500, reason="retirement")
        assert reading["survival_rate"] == 1.0
        assert reading["completion_reason"] == "retirement"


class TestCurriculumUpdateTiming:
    def test_no_update_during_episode_steps(self, parent):
        curriculum = parent.population.curriculum
        initial = curriculum.get_stage_info(0)
        for _ in wait_steps(parent, 10):
            assert curriculum.get_stage_info(0) == initial
        assert parent.population.clock_ledger.completed_batch_episodes == 0

    def test_single_update_per_episode_on_death(self, parent):
        schedule = (("WAIT",),) * 9 + (("END_LANE",),)
        with controlled_action_schedule(parent.runtime, parent.env, schedule):
            for _ in schedule:
                state = parent.population.step_population(parent.env)
        assert state.dones.item()
        (event,) = parent.complete()
        assert event.outcome.reason == "authored_terminal"
        curriculum = parent.population.curriculum
        reading = curriculum.get_stage_info(0)
        assert stored_survival(parent) == 10 and reading["episodes_at_stage"] == 1
        curriculum.commit_episode_outcomes((event,))
        assert curriculum.get_stage_info(0) == reading


class TestCurriculumSignalInterpretability:
    def test_short_episode_has_low_signal(self, parent):
        reading = commit_signal(parent, 10)
        assert stored_survival(parent) == 10 and reading["survival_rate"] == 0.02

    def test_long_episode_has_high_signal(self, parent):
        reading = commit_signal(parent, 400)
        assert stored_survival(parent) == 400 and reading["survival_rate"] == 0.8

    def test_signal_is_monotonic_with_survival_time(self, parent):
        first = commit_signal(parent, 50)
        second = commit_signal(parent, 150, batch=2)
        assert first["survival_rate"] == 0.1 < second["survival_rate"] == 0.3

    def test_signal_purity_across_multiple_episodes_with_active_rnd(self, parent):
        for episode in range(10):
            if episode:
                parent.enter(episode)
            schedule = (("WAIT",),) * (episode + 1) + (("END_LANE",),)
            expected_steps = 0
            with controlled_action_schedule(parent.runtime, parent.env, schedule):
                for _ in schedule:
                    state = parent.population.step_population(parent.env)
                    expected_steps += 1
            assert state.dones.item()
            (event,) = parent.complete()
            reading = parent.population.curriculum.get_stage_info(0)
            assert event.reward_intrinsic > 0
            assert stored_survival(parent) == expected_steps
            assert reading["survival_rate"] == expected_steps / 100
            assert reading["reward_intrinsic"] == event.reward_intrinsic
        assert parent.population.clock_ledger.predictor_consumed_minibatches > 0
        assert parent.population.clock_ledger.completed_batch_episodes == 10

    def test_curriculum_stage_advancement_uses_survival_rate_not_rewards(self, parent):
        stages = []
        for batch, steps in enumerate([90] * 5 + [30] * 5):
            if batch:
                parent.enter(batch)
            for state in wait_steps(parent, steps):
                assert not state.dones.item()
            parent.population.flush_episode(0, "cap")
            (event,) = parent.complete()
            reading = parent.population.curriculum.get_stage_info(0)
            assert stored_survival(parent) == steps
            assert reading["survival_rate"] == steps / 100
            assert reading["reward_intrinsic"] == event.reward_intrinsic > 0
            stages.append(reading["current_stage"])
        assert stages[0] > 1
        assert stages[-1] < stages[4]
