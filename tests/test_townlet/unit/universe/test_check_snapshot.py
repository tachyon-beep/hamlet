"""Work bounds and independent verification for sampled legal branches."""

from pathlib import Path

import pytest
import torch

from townlet.environment.viewer_world import ViewerWorld
from townlet.universe import behavior_check
from townlet.universe.compiler import UniverseCompiler


def test_two_choices_cost_at_most_three_transitions_per_sample_across_resets(monkeypatch):
    universe = UniverseCompiler().compile(Path("configs/test/check_wait"), use_cache=False)
    calls = 0
    step = ViewerWorld.step_viewer_episode

    def count(world, actions):
        nonlocal calls
        calls += 1
        return step(world, actions)

    monkeypatch.setattr(ViewerWorld, "step_viewer_episode", count)
    result = behavior_check.check(universe, level_name="L0_check", ticks=23, seed=7)
    assert result.sampled_ticks == 23
    assert result.indistinguishable == (("WAIT", "PAUSE"),)
    assert 2 * result.sampled_ticks <= calls <= 3 * result.sampled_ticks


def test_check_refuses_corrupted_snapshot_before_applying_the_alternative(monkeypatch):
    universe = UniverseCompiler().compile(Path("configs/test/check_wait"), use_cache=False)
    restore = behavior_check._restore_branch

    def corrupt(source, target):
        restore(source, target)
        if source.global_tick == 3:
            target.step_counts += 1

    monkeypatch.setattr(behavior_check, "_restore_branch", corrupt)
    with pytest.raises(ValueError, match="disagrees bitwise at sampled tick 3: tensors"):
        behavior_check.check(universe, level_name="L0_check", ticks=6, seed=7)


@pytest.mark.parametrize("field", ["revision", "reward_components", "terminals_fired"])
def test_independent_replay_detects_a_changed_selected_trajectory(monkeypatch, field):
    universe = UniverseCompiler().compile(Path("configs/test/check_wait"), use_cache=False)
    step = ViewerWorld.step_viewer_episode
    begin = ViewerWorld.begin_viewer_episode
    worlds = []

    def remember_first(world):
        if not worlds:
            worlds.append(world)
        return begin(world)

    def diverge(world, actions):
        result = step(world, actions)
        if world is worlds[0] and world.global_tick == 2:
            if field == "revision":
                world._world_revision += 1
            elif field == "terminals_fired":
                result[3]["terminals_fired"] = ~result[3]["terminals_fired"]
            else:
                value = world._last_reward_components["intrinsic"]
                assert value.item() == 0.0 and not torch.signbit(value).item()
                value.fill_(-0.0)
        return result

    monkeypatch.setattr(ViewerWorld, "begin_viewer_episode", remember_first)
    monkeypatch.setattr(ViewerWorld, "step_viewer_episode", diverge)
    with pytest.raises(ValueError, match=f"disagrees bitwise at sampled tick 1: {field}"):
        behavior_check.check(universe, level_name="L0_check", ticks=5, seed=7)
