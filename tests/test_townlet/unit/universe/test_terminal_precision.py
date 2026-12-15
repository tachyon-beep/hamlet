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


def _pack(tmp_path, *, start, delta, predicate, lifetime="episode"):
    root = shutil.copytree("configs/test/terminal_goal", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    level = root / "levels" / LEVEL
    variables = root / "variables.yaml"
    data = yaml.safe_load(variables.read_text())
    fuel = next(v for v in data["variables"]["declarations"] if v["id"] == "fuel")
    fuel["initial_value"] = start
    fuel["lifetime"] = lifetime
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


def test_persistent_readings_carry_error_across_the_episode_cap(tmp_path, capsys):
    # The first ten drains happen before truncation. The residual after the
    # eleventh drain exceeds the error estimate for that last drain alone.
    pack = _pack(tmp_path, start=0.11, delta=-0.01, predicate="fuel <= 0.0", lifetime="persistent")
    assert main(["check", str(pack), "--level", LEVEL, "--ticks", "12", "--seed", "7"]) == 0
    out = capsys.readouterr().out
    assert "Float32 rounding" in out and "tick=1, sample=10, seed=7" in out
    assert "Terminal never fired: out_of_fuel" not in out


def test_tick_lifetime_does_not_accumulate_previous_tick_error(tmp_path):
    # Both steps start at 1.0. The second residual exceeds one step of error.
    pack = _pack(
        tmp_path,
        start=1.0,
        delta="if tick == 0 then -0.5 else -0.9999998211860657",
        predicate="fuel <= 0.0",
        lifetime="tick",
    )
    universe = UniverseCompiler().compile(pack, use_cache=False)
    assert check(universe, level_name=LEVEL, ticks=2, seed=7).terminal_rounding == ()


def test_dead_end_after_a_threshold_miss_reports_both_findings(tmp_path, capsys):
    pack = _pack(tmp_path, start=0.3, delta=-0.1, predicate="fuel <= 0.0")
    actions = pack / "actions.yaml"
    data = yaml.safe_load(actions.read_text())
    for action in data["actions"]["custom_actions"]:
        action["when"] = "fuel >= 0.05"
    actions.write_text(yaml.safe_dump(data))
    assert main(["check", str(pack), "--level", LEVEL, "--ticks", "4", "--seed", "7"]) == 1
    out = capsys.readouterr().out
    assert out.count("Float32 rounding") == 1 and "tick=3, sample=2" in out
    assert out.count("No legal action after") == 2
    assert "Terminal never fired: out_of_fuel" in out


@pytest.mark.parametrize("start, delta", [(0.375, -0.125), (0.301, -0.1), (3e-8, -1e-9)])
def test_exact_hits_clear_misses_and_small_units_are_quiet(tmp_path: Path, start: float, delta: float):
    pack = _pack(tmp_path, start=start, delta=delta, predicate="fuel <= 0.0")
    universe = UniverseCompiler().compile(pack, use_cache=False)
    assert check(universe, level_name=LEVEL, ticks=3, seed=7).terminal_rounding == ()
