"""DemoRunner contracts for the summed-live-agent transition budget."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner, decide_live_agent_budget


def test_budget_advances_only_when_whole_vector_step_fits() -> None:
    assert decide_live_agent_budget(completed=0, live_agents=8, budget=16) == (True, 0)
    assert decide_live_agent_budget(completed=8, live_agents=8, budget=16) == (True, 0)
    assert decide_live_agent_budget(completed=16, live_agents=8, budget=16) == (False, 0)


def test_unreachable_remainder_stops_before_overshoot() -> None:
    assert decide_live_agent_budget(completed=15, live_agents=2, budget=16) == (False, 1)


@pytest.mark.parametrize(
    ("completed", "live_agents", "budget"),
    [(-1, 1, 1), (0, 0, 1), (0, 1, 0), (2, 1, 1), (False, 1, 1), (0, True, 1), (0, 1, True)],
)
def test_invalid_budget_state_refuses(completed: int | bool, live_agents: int | bool, budget: int | bool) -> None:
    with pytest.raises(ValueError):
        decide_live_agent_budget(completed=completed, live_agents=live_agents, budget=budget)


def test_runner_stops_before_partial_vector_step(tmp_path: Path) -> None:
    """An eight-agent environment must not take a partial step for budget one."""
    runner = DemoRunner(
        config_dir=Path("configs/test/model_config"),
        world_roster=WorldRosterDeclaration(tuple(f"world-{i}" for i in range(8))),
        db_path=tmp_path / "demo.db",
        checkpoint_dir=tmp_path / "checkpoints",
        max_episodes=1,
        level_name="L0_test",
        max_environment_steps=1,
    )

    runner.run()

    assert runner.completed_live_agent_steps == 0
    assert runner.environment_step_budget_shortfall == 1
    assert runner.environment_step_budget_reached is True
    assert runner.current_episode == 0
    with closing(sqlite3.connect(runner.db_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM episode_recordings").fetchone()[0] == 0
    assert runner.population is not None
    assert all(outcome is None for outcome in runner.population.episode_completions)


def test_budget_counter_round_trips_and_prevents_resume_overshoot(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    first = DemoRunner(
        config_dir=Path("configs/test/model_config"),
        world_roster=WorldRosterDeclaration(tuple(f"world-{i}" for i in range(8))),
        db_path=tmp_path / "first.db",
        checkpoint_dir=checkpoint_dir,
        max_episodes=1,
        level_name="L0_test",
        max_environment_steps=8,
    )
    first.run()
    assert first.completed_live_agent_steps == 8
    with closing(sqlite3.connect(first.db_path)) as connection:
        assert connection.execute(
            "SELECT survival_time,batch_episode_steps,live_agent_transitions,completion_reason FROM episodes"
        ).fetchall() == [(1, 1, 8, "budget")]
    assert first.population is not None
    assert [(outcome.survival_time, outcome.reason) for outcome in first.population.episode_completions] == [(1, "budget")] * 8

    resumed = DemoRunner(
        config_dir=Path("configs/test/model_config"),
        world_roster=WorldRosterDeclaration(tuple(f"world-{i}" for i in range(8))),
        db_path=first.db_path,
        checkpoint_dir=checkpoint_dir,
        max_episodes=2,
        level_name="L0_test",
        max_environment_steps=8,
    )
    resumed.run()
    assert resumed.training_run.run_id == first.training_run.run_id

    assert resumed.completed_live_agent_steps == 8
    assert resumed.environment_step_budget_shortfall == 0
    assert resumed.environment_step_budget_reached is True
    with closing(sqlite3.connect(resumed.db_path)) as connection:
        assert connection.execute(
            "SELECT survival_time,batch_episode_steps,live_agent_transitions,completion_reason FROM episodes"
        ).fetchall() == [(1, 1, 8, "budget")]
