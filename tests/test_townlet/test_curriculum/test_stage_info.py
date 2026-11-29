"""Stage information consumed by recording criteria after completed lane outcomes."""

import pytest

from tests.test_townlet.regressions.bac.test_curriculum_events import advance_to_stages, commit, curriculum, outcome


class TestCurriculumStageInfo:
    def test_get_stage_info_returns_current_stage(self):
        manager = curriculum(lanes=3)
        assert manager.get_stage_info(agent_idx=0)["current_stage"] == 1

    def test_get_stage_info_returns_episodes_at_stage(self):
        manager = curriculum(dwell=1000)
        for batch in range(1, 6):
            commit(manager, outcome(batch=batch, steps=80, horizon=100))
        assert manager.get_stage_info(agent_idx=0)["episodes_at_stage"] == 5

    def test_get_stage_info_returns_survival_rate(self):
        manager = curriculum()
        commit(manager, outcome(steps=70, horizon=100))
        assert manager.get_stage_info(agent_idx=0)["survival_rate"] == pytest.approx(0.7)

    def test_get_stage_info_predicts_likely_transition(self):
        manager = curriculum(dwell=100)
        # A plateau accumulates enough dwell without triggering an actual advance.
        for batch in (1, 2):
            commit(manager, outcome(batch=batch, steps=75, horizon=100))
        info = manager.get_stage_info(agent_idx=0)
        assert info["current_stage"] == 1
        assert info["steps_at_stage"] == 150
        assert info["likely_transition_soon"] is True

    def test_get_stage_info_no_transition_when_below_threshold(self):
        manager = curriculum(dwell=10)
        commit(manager, outcome(steps=50, horizon=100))
        assert manager.get_stage_info(agent_idx=0)["likely_transition_soon"] is False

    def test_get_stage_info_no_transition_when_insufficient_dwell(self):
        manager = curriculum(dwell=100)
        commit(manager, outcome(steps=80, horizon=100))
        assert manager.get_stage_info(agent_idx=0)["likely_transition_soon"] is False

    def test_get_stage_info_multi_agent(self):
        manager = curriculum(lanes=3)
        for lane, steps in enumerate((90, 50, 70)):
            commit(manager, outcome(lane=lane, steps=steps, horizon=100))
        rates = [manager.get_stage_info(agent_idx=lane)["survival_rate"] for lane in range(3)]
        assert rates == pytest.approx([0.9, 0.5, 0.7])

    def test_get_stage_info_at_max_stage(self):
        manager = curriculum(dwell=100)
        advance_to_stages(manager, [5])
        commit(manager, outcome(batch=5, steps=4000, horizon=4000))
        info = manager.get_stage_info(agent_idx=0)
        assert info["current_stage"] == 5
        assert info["steps_at_stage"] == 4000
        assert info["likely_transition_soon"] is False
