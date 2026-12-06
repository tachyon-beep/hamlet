"""Runtime tick: zeroed on reset, advanced once per step, engine-only."""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet.helpers.config_builder import PRIMARY_LEVEL_NAME, prepare_config_dir
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, step_named_actions


def _start(tmp_path):
    parent = build_authored_parent(prepare_config_dir(tmp_path), tuple(f"tick-{i}" for i in range(8)), level_name=PRIMARY_LEVEL_NAME)
    parent.enter()
    return parent


def _tick_value(env) -> float:
    return float(env.vfs_registry.get("tick", reader="engine").reshape(-1)[0])


def test_tick_counts_steps_and_resets(tmp_path):
    parent = _start(tmp_path)
    env = parent.env
    assert _tick_value(env) == 0.0
    for _ in range(3):
        step_named_actions(parent, ("WAIT",) * env.num_agents)
    # The registry tick advances with global_tick at one point in step(), after the
    # transition phases: the observation step() returns describes the instant the next
    # action is taken in, so the two agree whenever step() is not running.
    assert _tick_value(env) == float(env.global_tick) == 3.0
    parent.complete()
    parent.enter(batch=1)
    assert _tick_value(env) == 0.0


def test_tick_matches_value_seen_within_step(tmp_path, monkeypatch):
    """Every consumer of THIS step's action sees the same tick value.

    Capturing on the SECOND step discriminates: after one step the clock has advanced to
    1, so the action executor must see registry tick 1 alongside current_step
    (global_tick) 1. A clock advance that skipped the registry write, or wrote it before
    the transitions of the previous step committed, would leave the two apart.
    """
    parent = _start(tmp_path)
    env = parent.env
    step_named_actions(parent, ("WAIT",) * env.num_agents)

    seen: dict[str, float] = {}
    original_execute = env._action_executor._execute_actions

    def _record_and_execute(actions):
        seen["tick"] = _tick_value(env)
        seen["current_step"] = float(env.global_tick)
        return original_execute(actions)

    monkeypatch.setattr(env._action_executor, "_execute_actions", _record_and_execute)
    step_named_actions(parent, ("WAIT",) * env.num_agents)
    assert seen["tick"] == seen["current_step"] == 1.0


def test_tick_is_engine_writable_only(tmp_path):
    parent = _start(tmp_path)
    env = parent.env
    with pytest.raises(PermissionError):
        env.vfs_registry.set("tick", torch.tensor(99.0), writer="agent")
