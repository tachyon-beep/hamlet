"""Work bounds and independent verification for sampled legal branches."""

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from townlet.effects.manager import SpawnRefusal
from townlet.environment.viewer_world import ViewerWorld
from townlet.universe import behavior_check
from townlet.universe.compiler import UniverseCompiler


def _refusal_universe(tmp_path, *, pause_attempts=3):
    """One slot stays occupied. Further attempts differ only in refusal telemetry."""
    pack = shutil.copytree("configs/test/check_wait", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    (pack / "effects.yaml").write_text("""effects:
  version: '1.0'
  traits: {}
  max_active_effects: {global: 0, agent: 1, item: 0, affordance: 0}
  execution_limits: {max_work_per_world_tick: 100000, max_pending_per_world: 10000, max_delay_ticks: 1000, max_cascade_depth: 10}
  effect_definitions:
  - id: pulse
    scope: agent
    duration: 20
    reapply_policy: stack
    observable: true
    subject_disclosure: null
    on_spawn: []
    on_tick: []
    on_despawn: []
    on_interrupt: []
""")
    actions = pack / "actions.yaml"
    data = yaml.safe_load(actions.read_text())
    for action in data["actions"]["custom_actions"]:
        attempts = pause_attempts if action["name"] == "PAUSE" else 3
        action["commands"] = [{"spawn_effect": "pulse", "target": "target", "intensity": 1.0} for _ in range(attempts)]
    actions.write_text(yaml.safe_dump(data))
    return UniverseCompiler().compile(pack, use_cache=False)


def test_check_only_compares_new_spawn_refusals_across_steps_and_resets(tmp_path, monkeypatch):
    universe = _refusal_universe(tmp_path)
    visits = 0
    bitwise = behavior_check._bitwise

    def count(value):
        nonlocal visits
        if isinstance(value, SpawnRefusal):
            visits += 1
        return bitwise(value)

    monkeypatch.setattr(behavior_check, "_bitwise", count)
    result = behavior_check.check(universe, level_name="L0_check", ticks=23, seed=7)
    assert result.indistinguishable == (("WAIT", "PAUSE"),)
    # Two actions plus one replay. Each has three attempts and admits one on
    # the first tick of each episode (sampled ticks 0, 10 and 20).
    assert visits == 3 * (3 * 23 - 3)


def test_check_distinguishes_actions_by_spawn_refusals_alone(tmp_path):
    universe = _refusal_universe(tmp_path, pause_attempts=2)
    result = behavior_check.check(universe, level_name="L0_check", ticks=5, seed=7)
    assert result.indistinguishable == ()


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


@pytest.mark.parametrize("field", ["revision", "reward_components", "terminals_fired", "effects", "command_streams"])
def test_independent_replay_detects_a_changed_selected_trajectory(tmp_path, monkeypatch, field):
    if field == "effects":
        universe = _refusal_universe(tmp_path)
    else:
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
            elif field == "effects":
                refusals = world.effect_manager.spawn_refusals
                refusals[-1] = replace(refusals[-1], effect_id="changed")
            elif field == "command_streams":
                world.command_streams.next_ordinal(0, world.global_tick, "unrecorded", ())
            else:
                value = world._last_reward_components["intrinsic"]
                assert value.item() == 0.0 and not torch.signbit(value).item()
                value.fill_(-0.0)
        return result

    monkeypatch.setattr(ViewerWorld, "begin_viewer_episode", remember_first)
    monkeypatch.setattr(ViewerWorld, "step_viewer_episode", diverge)
    with pytest.raises(ValueError, match=f"disagrees bitwise at sampled tick 1: {field}"):
        behavior_check.check(universe, level_name="L0_check", ticks=5, seed=7)
