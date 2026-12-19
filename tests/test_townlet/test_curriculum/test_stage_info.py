"""Stage information consumed by recording criteria after completed lane outcomes."""

import pytest

from tests.test_townlet.regressions.bac.test_curriculum_events import commit, curriculum, outcome


class TestCurriculumStageInfo:
    def test_get_stage_info_returns_current_stage(self):
        manager = curriculum(lanes=3)
        assert manager.get_stage_info(agent_idx=0)["current_stage"] == 0

    def test_get_stage_info_returns_episodes_at_stage(self):
        manager = curriculum()
        for batch in range(1, 6):
            commit(manager, outcome(batch=batch, steps=80, horizon=100))
        assert manager.get_stage_info(agent_idx=0)["episodes_at_stage"] == 5

    def test_get_stage_info_returns_measure_value(self):
        manager = curriculum()
        commit(manager, outcome(steps=70, horizon=100))
        assert manager.get_stage_info(agent_idx=0)["measure_value"] == pytest.approx(70.0)

    def test_get_stage_info_multi_agent(self):
        manager = curriculum(lanes=3)
        for lane, steps in enumerate((90, 50, 70)):
            commit(manager, outcome(lane=lane, steps=steps, horizon=100))
        rates = [manager.get_stage_info(agent_idx=lane)["measure_value"] for lane in range(3)]
        assert rates == pytest.approx([90.0, 50.0, 70.0])
