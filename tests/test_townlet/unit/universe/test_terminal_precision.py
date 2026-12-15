"""Threshold diagnostics must observe the same float32 decisions the runtime makes."""

import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.__main__ import main
from townlet.universe.behavior_check import check
from townlet.universe.compiler import UniverseCompiler

LEVEL = "L0_goal"


def _pack(tmp_path, *, start, delta, predicate):
    root = shutil.copytree("configs/test/terminal_goal", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    level = root / "levels" / LEVEL
    variables = root / "variables.yaml"
    data = yaml.safe_load(variables.read_text())
    fuel = next(v for v in data["variables"]["declarations"] if v["id"] == "fuel")
    fuel["initial_value"] = start
    variables.write_text(yaml.safe_dump(data))
    rules = level / "rules.yaml"
    data = yaml.safe_load(rules.read_text())
    data["rules"]["rules"][0]["writes"][0]["expression"] = str(delta)
    rules.write_text(yaml.safe_dump(data))
    terminals = level / "terminals.yaml"
    data = yaml.safe_load(terminals.read_text())
    goal, empty = data["terminals"]["conditions"]
    goal["when"] = "progress >= 100.0"
    empty["when"] = predicate
    terminals.write_text(yaml.safe_dump(data))
    return root


def test_sampled_float32_warning_never_changes_terminal_tick(tmp_path, capsys):
    pack = _pack(tmp_path, start=0.3, delta=-0.1, predicate="fuel <= 0.0")
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, step = start_named_action_episode(universe, level=LEVEL, worlds=("one",))
    for _ in range(3):
        assert not step("WAIT").dones.item()
    residual = env.vfs_registry.get("fuel", reader="engine").item()
    assert 0 < residual < 2e-8
    assert step("WAIT").dones.item()
    assert env.terminal_for_lane(0) == ("out_of_fuel", "failure")

    findings = check(universe, level_name=LEVEL, ticks=3, seed=7)
    assert "out_of_fuel" in findings.never_fired
    (warning,) = findings.terminal_rounding
    assert (warning.terminal_id, warning.variable, warning.value, warning.threshold) == ("out_of_fuel", "fuel", residual, 0.0)
    assert warning.world_tick == 3
    # Replays, alternate actions and a second episode must not duplicate the advisory.
    assert main(["check", str(pack), "--level", LEVEL, "--ticks", "8", "--seed", "7"]) == 0
    out = capsys.readouterr().out
    assert out.count("Float32 rounding") == 1
    assert "out_of_fuel" in out and "fuel=" in out and "tick=3" in out
    assert "Terminal never fired: out_of_fuel" not in out


def test_rounding_check_handles_reversed_threshold_in_a_combined_predicate(tmp_path):
    pack = _pack(tmp_path, start=0.3, delta=-0.1, predicate="(0.0 >= fuel) and (progress < 100.0)")
    universe = UniverseCompiler().compile(pack, use_cache=False)
    (warning,) = check(universe, level_name=LEVEL, ticks=3, seed=7).terminal_rounding
    assert warning.variable == "fuel" and warning.world_tick == 3


def test_alternate_actions_and_episode_restarts_do_not_inflate_the_margin(tmp_path):
    # At tick 3 the residual exceeds the estimate for one trajectory. Summing across
    # both actions or across successive episodes would spuriously flag this threshold.
    pack = _pack(tmp_path, start=0.3000001, delta=-0.1, predicate="fuel <= 0.0")
    universe = UniverseCompiler().compile(pack, use_cache=False)
    assert check(universe, level_name=LEVEL, ticks=12, seed=7).terminal_rounding == ()


@pytest.mark.parametrize("start, delta", [(0.375, -0.125), (0.301, -0.1), (3e-8, -1e-9)])
def test_exact_hits_clear_misses_and_small_units_are_quiet(tmp_path: Path, start: float, delta: float):
    pack = _pack(tmp_path, start=start, delta=delta, predicate="fuel <= 0.0")
    universe = UniverseCompiler().compile(pack, use_cache=False)
    assert check(universe, level_name=LEVEL, ticks=3, seed=7).terminal_rounding == ()
