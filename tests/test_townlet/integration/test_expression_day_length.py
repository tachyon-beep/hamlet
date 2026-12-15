"""A shared expression reads the executing level's resolved clock, including after cache load."""

import shutil
from pathlib import Path

import pytest

from tests.test_townlet.helpers import agent_reductions as ar
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

SHORT = ar.LEVEL
LONG = "L1_long"
OPEN = "time_in_window(tick, 0, 1)"


def _clocks(tmp_path: Path) -> Path:
    pack = ar.build(tmp_path / "clock", reductions=False)
    ar.edit(pack / "stratum.yaml", lambda d: d["stratum"].update(temporal_support="enabled"))
    ar.edit(pack / "levels" / SHORT / "level.yaml", lambda d: d["level"].update(active_temporal=True, day_length=4))
    shutil.copytree(pack / "levels" / SHORT, pack / "levels" / LONG)
    ar.edit(pack / "levels" / LONG / "level.yaml", lambda d: d["level"].update(day_length=6))
    ar.edit(pack / "levels" / LONG / "run.yaml", lambda d: d["run"]["envelope"].update(output_subdir=LONG))
    return pack


def _shared_window(pack: Path) -> None:
    variables = [
        ar.var("open_now", "global", "bool", False, expression=OPEN),
        ar.var("awake", "agent", "bool", False, expression=f"energy > 0.0 and {OPEN}"),
        ar.var("gated", "global", "scalar", 0.0, expression=f"sum_over(energy, where: {OPEN}, empty: -1.0)"),
        ar.var("rule_window", "global", "bool", False),
        ar.var("action_window", "agent", "bool", False),
        ar.var("command_window", "agent", "bool", False),
    ]
    ar.edit(pack / "variables.yaml", lambda d: d["variables"]["declarations"].extend(variables))
    ar.edit(pack / "rules.yaml", lambda d: d["rules"]["rules"].append(ar.rule("clock", "rule_window", OPEN)))

    def actions(d: dict) -> None:
        named = {a["name"]: a for a in d["actions"]["custom_actions"]}
        named["CHARGE"]["when"] = OPEN
        named["DRAIN"]["when"] = "time_in_window(4, 0, 1)"
        named["WAIT"]["commands"] = [{"modify": "command_window", "value": OPEN}]
        template = named["SET_FLAG"]["writes"][0]
        named["WAIT"]["writes"] = [{**template, "variable_id": "action_window", "expression": OPEN, "telemetry_label": "opened"}]

    ar.edit(pack / "actions.yaml", actions)
    for level in (SHORT, LONG):
        directory = pack / "levels" / level
        ar.edit(directory / "drive.yaml", lambda d: d["drive"]["extrinsic"][0].update(when=OPEN, value=f"where({OPEN}, 7.0, 0.0)"))
        ar.edit(
            directory / "terminals.yaml",
            lambda d: d["terminals"]["conditions"][0].update(when="ended or (tick > 4 and time_in_window(tick, 1, 2))"),
        )


def test_windows_use_the_running_level_across_profiles_rules_legality_commands_and_rewards(tmp_path: Path) -> None:
    pack = _clocks(tmp_path)
    _shared_window(pack)
    compiled = UniverseCompiler().compile(pack, use_cache=False)
    artifact = tmp_path / "clocks.msgpack"
    compiled.save_to_cache(artifact)
    for universe in (compiled, CompiledUniverse.load_from_cache(artifact)):
        for level, open_at_four in ((LONG, False), (SHORT, True)):
            env, step = start_named_action_episode(universe, level=level, worlds=("a", "b"))

            def read(name: str) -> list:
                return env.vfs_registry.get(name, reader="engine").tolist()

            assert read("open_now") == [True, True]
            assert env.get_action_masks()[:, env.action_ids["DRAIN"]].tolist() == [open_at_four] * 2
            for _ in range(4):
                result = step("WAIT")
            assert read("open_now") == read("awake") == [open_at_four] * 2
            assert read("gated") == [0.5 if open_at_four else -1.0] * 2
            assert env.get_action_masks()[:, env.action_ids["CHARGE"]].tolist() == [open_at_four] * 2
            assert result.rewards.tolist() == [7.0 if open_at_four else 0.0] * 2
            # A step's writes and commands read the entry tick. The terminal reads its successor.
            assert read("rule_window") == read("action_window") == read("command_window") == [False] * 2
            result = step("WAIT")
            assert read("rule_window") == read("action_window") == read("command_window") == [open_at_four] * 2
            assert result.dones.tolist() == [open_at_four] * 2


def test_day_length_resolves_the_declared_clock_before_folding_windows(tmp_path: Path) -> None:
    pack = _clocks(tmp_path)
    clock = ar.var("phase", "global", "scalar", 0.0, expression="tick")
    clock.update(semantic_type="temporal", exposed_to=["agent"], normalization={"kind": "cyclical_sin_cos", "period": 4})
    ar.edit(pack / "variables.yaml", lambda d: d["variables"]["declarations"].append(clock))
    for level in (SHORT, LONG):
        ar.edit(pack / "levels" / level / "level.yaml", lambda d: d["level"].update(day_length={"period_of": "phase"}))
    ar.edit(pack / "affordances.yaml", lambda d: d["affordances"]["affordances"][0].update(available_when="time_in_window(phase, 0, 1)"))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, step = start_named_action_episode(universe, level=LONG, worlds=("w",))
    assert env._affordance_open_mask("station").tolist() == [True]
    for expected in [False, False, False, True]:
        step("WAIT")
        assert env._affordance_open_mask("station").tolist() == [expected]


def test_shared_operand_requires_a_clock_in_every_level_that_reads_it(tmp_path: Path) -> None:
    pack = _clocks(tmp_path)
    ar.edit(pack / "levels" / LONG / "level.yaml", lambda d: d["level"].update(active_temporal=False, day_length=None))
    ar.edit(pack / "levels" / SHORT / "drive.yaml", lambda d: d["drive"]["extrinsic"][0].update(when=OPEN))
    UniverseCompiler().compile(pack, use_cache=False)  # A level-local gate needs only that level's clock.
    ar.edit(
        pack / "variables.yaml",
        lambda d: d["variables"]["declarations"].append(ar.var("open_now", "global", "bool", False, expression=OPEN)),
    )
    with pytest.raises(CompilationError) as exc:
        UniverseCompiler().compile(pack, use_cache=False)
    assert "day_length" in str(exc.value) and LONG in str(exc.value)
    assert "variables.yaml:" in str(exc.value)


def test_missing_clock_in_a_disabled_stratum_refuses_a_window(tmp_path: Path) -> None:
    pack = _clocks(tmp_path)
    ar.edit(pack / "stratum.yaml", lambda d: d["stratum"].update(temporal_support="disabled"))
    ar.edit(pack / "levels" / SHORT / "drive.yaml", lambda d: d["drive"]["extrinsic"][0].update(when=OPEN))
    with pytest.raises(CompilationError) as exc:
        UniverseCompiler().compile(pack, use_cache=False)
    assert "day_length" in str(exc.value) and SHORT in str(exc.value)


def test_read_free_drive_gate_folds_against_its_own_level_clock(tmp_path: Path) -> None:
    pack = _clocks(tmp_path)
    for level in (SHORT, LONG):
        ar.edit(pack / "levels" / level / "drive.yaml", lambda d: d["drive"]["extrinsic"][0].update(when="time_in_window(4, 0, 1)"))
    with pytest.raises(CompilationError) as exc:
        UniverseCompiler().compile(pack, use_cache=False)
    assert "always false" in str(exc.value)
    assert LONG in str(exc.value)


def _add_clock_write(pack: Path, kind: str, initial: object, expr: str, *, action: bool) -> None:
    variable = ar.var("clock_result", "agent" if action else "global", kind, initial)
    ar.edit(pack / "variables.yaml", lambda d: d["variables"]["declarations"].append(variable))
    if action:

        def write(d: dict) -> None:
            named = {a["name"]: a for a in d["actions"]["custom_actions"]}
            template = named["SET_FLAG"]["writes"][0]
            named["WAIT"]["writes"] = [{**template, "variable_id": "clock_result", "expression": expr, "telemetry_label": "clock_write"}]

        ar.edit(pack / "actions.yaml", write)
    else:
        ar.edit(pack / "rules.yaml", lambda d: d["rules"]["rules"].append(ar.rule("clock_write", "clock_result", expr)))


@pytest.mark.parametrize("action", [True, False])
def test_read_free_window_is_constant_within_a_level_but_can_vary_between_levels(tmp_path: Path, action: bool) -> None:
    pack = _clocks(tmp_path)
    _add_clock_write(pack, "vec2f", [0.0, 0.0], "where(time_in_window(4, 0, 1), 1.0, 2.0)", action=action)
    compiled = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    for universe in (compiled, CompiledUniverse.from_dict(compiled.to_dict())):
        for level, value in ((SHORT, 1.0), (LONG, 2.0)):
            env, step = start_named_action_episode(universe, level=level, worlds=("a", "b", "c"))
            step("WAIT")
            assert env.vfs_registry.get("clock_result", reader="engine").tolist() == [[value, value]] * 3


@pytest.mark.parametrize("action", [True, False])
def test_read_free_window_reference_must_be_null_on_each_using_level(tmp_path: Path, action: bool) -> None:
    pack = _clocks(tmp_path)
    _add_clock_write(pack, "agent_ref", None, "where(time_in_window(4, 0, 1), -1, 0)", action=action)
    with pytest.raises(CompilationError, match="assigns the constant 0 to agent_ref"):
        UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    ar.edit(pack / "levels" / LONG / "level.yaml", lambda d: d["level"].update(day_length=4))
    compiled = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    env, step = start_named_action_episode(CompiledUniverse.from_dict(compiled.to_dict()), level=LONG, worlds=("a", "b"))
    step("WAIT")
    assert env.vfs_registry.get("clock_result", reader="engine").tolist() == [-1, -1]


def test_mixed_reference_choice_proves_its_integer_branch_on_each_level(tmp_path: Path) -> None:
    pack = _clocks(tmp_path)
    expr = "where(true, clock_result, where(time_in_window(4, 0, 1), -1, 0))"
    _add_clock_write(pack, "agent_ref", None, expr, action=True)
    with pytest.raises(CompilationError, match="not provably an entity"):
        UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    ar.edit(pack / "levels" / LONG / "level.yaml", lambda d: d["level"].update(day_length=4))
    compiled = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    env, step = start_named_action_episode(CompiledUniverse.from_dict(compiled.to_dict()), level=LONG, worlds=("a", "b"))
    step("WAIT")
    assert env.vfs_registry.get("clock_result", reader="engine").tolist() == [-1, -1]


def test_command_preserves_a_clock_proven_null_when_its_gate_is_inlined(tmp_path: Path) -> None:
    pack = _clocks(tmp_path)
    owner = ar.var("owner", "agent", "agent_ref", None)
    gate = ar.var("gate", "global", "bool", False, expression="tick > 4")
    ar.edit(pack / "variables.yaml", lambda d: d["variables"]["declarations"].extend([owner, gate]))

    def commands(document: dict) -> None:
        wait = next(action for action in document["actions"]["custom_actions"] if action["name"] == "WAIT")
        wait["commands"] = [{"modify": "owner", "value": "where(gate, owner, where(time_in_window(4, 0, 1), -1, 0))"}]

    ar.edit(pack / "actions.yaml", commands)
    with pytest.raises(CompilationError, match="not provably an entity"):
        UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    ar.edit(pack / "levels" / LONG / "level.yaml", lambda d: d["level"].update(day_length=4))
    fresh = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    for universe in (fresh, CompiledUniverse.from_dict(fresh.to_dict())):
        env, step = start_named_action_episode(universe, level=SHORT, worlds=("left", "right"))
        step("WAIT")
        assert env.vfs_registry.get("owner", reader="engine").tolist() == [-1, -1]


def test_current_tick_is_still_a_runtime_read_in_a_window(tmp_path: Path) -> None:
    pack = _clocks(tmp_path)
    _add_clock_write(pack, "vec2f", [0.0, 0.0], "where(time_in_window(tick, 0, 1), 1.0, 2.0)", action=False)
    with pytest.raises(CompilationError, match="reads tick"):
        UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


def test_non_clock_normalization_can_exceed_the_integer_tick_range(tmp_path: Path) -> None:
    pack = _clocks(tmp_path)
    period = 2**64 + 1
    angle = ar.var("angle", "global", "scalar", 0.0)
    angle.update(semantic_type="custom", exposed_to=["agent"], normalization={"kind": "cyclical_sin_cos", "period": period})
    ar.edit(pack / "variables.yaml", lambda d: d["variables"]["declarations"].append(angle))
    fresh = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    artifact = tmp_path / "angle.msgpack"
    fresh.save_to_cache(artifact)
    restored = CompiledUniverse.load_from_cache(artifact)
    assert restored.to_dict() == fresh.to_dict()
    for level, expected in ((SHORT, 4), (LONG, 6)):
        metadata = restored.get_level(level)
        assert metadata.settings.day_length == expected
        value = next(variable for variable in metadata.vfs_variables if variable.id == "angle")
        assert value.normalization.period == float(period)


@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize("period", [2**63, 2**64 + 1])
def test_clock_period_must_fit_the_tick_dtype(tmp_path: Path, linked: bool, period: int) -> None:
    pack = _clocks(tmp_path)
    if linked:
        clock = ar.var("phase", "global", "scalar", 0.0, expression="tick")
        clock.update(semantic_type="temporal", exposed_to=["agent"], normalization={"kind": "cyclical_sin_cos", "period": period})
        ar.edit(pack / "variables.yaml", lambda d: d["variables"]["declarations"].append(clock))
    for level in (SHORT, LONG):
        ar.edit(
            pack / "levels" / level / "level.yaml", lambda d: d["level"].update(day_length={"period_of": "phase"} if linked else period)
        )
    with pytest.raises(CompilationError, match="9223372036854775807|int64"):
        UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


@pytest.mark.parametrize("period", [2**53 + 1, 2**63 - 1])
def test_linked_integer_clock_survives_cache_and_changes_identity(tmp_path: Path, period: int) -> None:
    pack = _clocks(tmp_path)
    clock = ar.var("phase", "global", "scalar", 0.0, expression="tick")
    clock.update(semantic_type="temporal", exposed_to=["agent"], normalization={"kind": "cyclical_sin_cos", "period": period})
    result = ar.var(
        "gated", "global", "scalar", 0.0, expression=f"mean_over(energy, where: time_in_window({period - 1}, 0, 1), empty: -7.0)"
    )
    ar.edit(pack / "variables.yaml", lambda d: d["variables"]["declarations"].extend([result, clock]))
    for level in (SHORT, LONG):
        ar.edit(pack / "levels" / level / "level.yaml", lambda d: d["level"].update(day_length={"period_of": "phase"}))
    compiler = UniverseCompiler()
    fresh = compiler.compile(pack, use_cache=False)
    artifact = tmp_path / "long-day.msgpack"
    fresh.save_to_cache(artifact)
    for universe in (fresh, CompiledUniverse.load_from_cache(artifact)):
        env, step = start_named_action_episode(universe, level=SHORT, worlds=("a", "b"))
        assert env.vfs_registry.day_length == period
        step("WAIT")
        assert env.vfs_registry.get("gated", reader="engine").tolist() == [-7.0, -7.0]

    ar.edit(pack / "variables.yaml", lambda d: d["variables"]["declarations"][-1]["normalization"].update(period=period - 1))
    shorter = compiler.compile(pack, use_cache=False)
    assert shorter.get_level(SHORT).variable_schema_hash != fresh.get_level(SHORT).variable_schema_hash
    env, step = start_named_action_episode(shorter, level=SHORT, worlds=("a", "b"))
    step("WAIT")
    assert env.vfs_registry.get("gated", reader="engine").tolist() == [0.5, 0.5]


def test_inlined_clock_bounds_remain_scalar_reads(tmp_path: Path) -> None:
    pack = _clocks(tmp_path)
    for level in (SHORT, LONG):
        ar.edit(pack / "levels" / level / "level.yaml", lambda d: d["level"].update(day_length=24))
    test = "time_in_window(1, lo, hi)"
    declarations = [
        ar.var("lo", "global", "scalar", 0.0, expression="0.1"),
        ar.var("hi", "global", "scalar", 0.0, expression="24.1"),
        ar.var("profile_hit", "global", "bool", False, expression=test),
        ar.var("rule_hit", "global", "bool", False),
        ar.var("whole_day", "global", "bool", False, expression="time_in_window(1, 0.1234567890123456, 24.1234567890123456)"),
    ]
    ar.edit(pack / "variables.yaml", lambda d: d["variables"]["declarations"].extend(declarations))
    ar.edit(pack / "rules.yaml", lambda d: d["rules"]["rules"].append(ar.rule("observe", "rule_hit", test)))
    fresh = UniverseCompiler().compile(pack, use_cache=False)
    artifact = tmp_path / "decimals.msgpack"
    fresh.save_to_cache(artifact)
    for universe in (fresh, CompiledUniverse.load_from_cache(artifact)):
        env, step = start_named_action_episode(universe, level=SHORT, worlds=("a", "b"))
        step("WAIT")
        for name in ("profile_hit", "rule_hit"):
            assert env.vfs_registry.get(name, reader="engine").tolist() == [False, False]
        assert env.vfs_registry.get("whole_day", reader="engine").tolist() == [True, True]


def test_tick_lifetime_window_can_still_expand_into_a_rule(tmp_path: Path) -> None:
    pack = _clocks(tmp_path)
    gate = {**ar.var("moment", "global", "bool", False, expression=OPEN), "lifetime": "tick"}
    seen = ar.var("seen", "global", "bool", False)
    ar.edit(pack / "variables.yaml", lambda d: d["variables"]["declarations"].extend([gate, seen]))
    ar.edit(pack / "rules.yaml", lambda d: d["rules"]["rules"].append(ar.rule("reads_window", "seen", "moment")))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, step = start_named_action_episode(universe, level=SHORT, worlds=("w",))
    for expected in [True, False, False, False, True]:
        step("WAIT")
        assert env.vfs_registry.get("seen", reader="engine").tolist() == [expected]


def test_periodic_item_spawn_uses_the_running_level_clock(tmp_path: Path) -> None:
    pack = _clocks(tmp_path)
    ar.add_items(pack, when=OPEN)
    shutil.copyfile(pack / "levels" / SHORT / "items.yaml", pack / "levels" / LONG / "items.yaml")
    universe = UniverseCompiler().compile(pack, use_cache=False)
    for level, period in ((SHORT, 4), (LONG, 6)):
        env, step = start_named_action_episode(universe, level=level, worlds=("w",))
        world = env.item_manager.worlds[0]
        before = sum(world.rule_spawn_counts.values())
        for _ in range(period - 1):
            step("WAIT")
            assert sum(world.rule_spawn_counts.values()) == before
        step("WAIT")
        assert sum(world.rule_spawn_counts.values()) == before + 1
