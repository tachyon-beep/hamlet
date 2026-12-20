"""Authored measures have their own level-scoped identity and checked references."""

from pathlib import Path
from shutil import copy, copytree, ignore_patterns

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members, group
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.measures import WorldEnding, measure_episode
from townlet.universe.__main__ import main
from townlet.universe.behavior_check import check
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

ROOT = Path(__file__).resolve().parents[4]
EXAMPLE = ROOT / "docs/config-schemas/examples/terminal_goal/measures.yaml"
LEVEL = "L0_goal"


@pytest.fixture
def pack(tmp_path):
    return copytree(ROOT / "configs/test/terminal_goal", tmp_path / "pack", ignore=ignore_patterns(".compiled"))


def compile_pack(pack):
    return UniverseCompiler().compile(pack, use_cache=False)


def test_measures_follow_scope_round_trip_and_change_no_training_identity(pack):
    bare = compile_pack(pack)
    assert bare.get_level(LEVEL).measures is bare.get_level(LEVEL).measures_hash is None
    source = copy(EXAMPLE, pack)
    scored = compile_pack(pack)
    level = scored.get_level(LEVEL)
    assert level.measures.model_dump() == yaml.safe_load(EXAMPLE.read_text())
    assert len(level.measures_hash) == 64
    assert scored.resume_hash_for_level(LEVEL) == bare.resume_hash_for_level(LEVEL)
    assert level.vfs_hash == bare.get_level(LEVEL).vfs_hash
    assert level.drive_hash == bare.get_level(LEVEL).drive_hash
    assert level.evaluation_hash == bare.get_level(LEVEL).evaluation_hash
    assert scored.metadata.config_hash != bare.metadata.config_hash
    assert CompiledUniverse.from_dict(scored.to_dict()).get_level(LEVEL).measures_hash == level.measures_hash

    local = Path(copy(source, pack / "levels" / LEVEL))
    assert compile_pack(pack).get_level(LEVEL).measures_hash == level.measures_hash
    changed = yaml.safe_load(local.read_text())
    del changed["measures"]["fuel_left"]
    local.write_text(yaml.safe_dump(changed))
    replaced = compile_pack(pack)
    assert replaced.get_level(LEVEL).measures.model_dump() == changed
    assert replaced.get_level(LEVEL).measures_hash != level.measures_hash
    assert replaced.resume_hash_for_level(LEVEL) == scored.resume_hash_for_level(LEVEL)
    local.write_text("measures: {}\n")
    disabled = compile_pack(pack).get_level(LEVEL)
    assert not disabled.measures.measures
    assert disabled.measures_hash and disabled.measures_hash != level.measures_hash


def test_cache_rechecks_source_and_stamp(pack):
    copy(EXAMPLE, pack)
    compiled = compile_pack(pack)
    damaged = compiled.to_dict()
    damaged["all_levels"][LEVEL]["measures_hash"] = "0" * 64
    with pytest.raises(ValueError, match="measures_hash"):
        CompiledUniverse.from_dict(damaged)
    damaged = compiled.to_dict()
    damaged["all_levels"][LEVEL]["measures"]["measures"]["goal_rate"]["source"]["terminal"] = "missing"
    with pytest.raises(ValueError, match="missing"):
        CompiledUniverse.from_dict(damaged)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("source: {terminal: goal, stat: rate}", "source: {terminal: goal}"),
        ("stat: rate", "stat: final"),
        ("stat: final", "stat: rate"),
        ("stat: rate", "stat: rate, bonus: 2"),
        ("aggregate: {over: worlds, by: mean}", ""),
        ("over: worlds, ", ""),
        ("over: worlds", "over: episodes"),
        ("by: mean", "by: max"),
        ('select: "true"', ""),
        ('select: "true"', 'select: "fuel + 1.0"'),
        ("perspective: actor", ""),
        ("perspective: actor", "perspective: ''"),
        ("empty: null", ""),
        ("empty: null", "empty: .inf"),
        ("empty: null", "empty: .nan"),
        ("empty: null", "empty: true"),
        ("empty: null", "empty: '0'"),
        ("better: higher", ""),
        ("better: higher", "better: high"),
        ("goal_rate:", "goal rate:"),
        ("goal_rate:", "fuel_left:"),
    ],
)
def test_invalid_declarations_are_refused_at_source(pack, old, new):
    path = pack / "scores.yaml"
    path.write_text(EXAMPLE.read_text().replace(old, new, 1))
    with pytest.raises(CompilationError, match=r"scores.yaml:\d+"):
        compile_pack(pack)


@pytest.mark.parametrize(
    ("old", "new"),
    [("terminal: goal", "terminal: missing"), ("variable: fuel", "variable: missing")],
)
def test_check_resolves_inherited_sources_to_the_real_line(pack, capsys, old, new):
    path = pack / "scores.yaml"
    path.write_text(EXAMPLE.read_text().replace(old, new))
    target = next(i for i, line in enumerate(path.read_text().splitlines(), 1) if new in line)
    assert main(["check", str(pack), "--level", LEVEL, "--ticks", "1", "--seed", "7"]) == 1
    output = capsys.readouterr().err
    assert f"{path}:{target}" in output and "missing" in output and LEVEL in output, output


def test_a_mistyped_stat_has_one_error_on_the_authored_key(pack):
    path = pack / "scores.yaml"
    path.write_text(EXAMPLE.read_text().replace("{terminal: goal, stat: rate}", "\n      terminal: goal\n      stat: ratio"))
    with pytest.raises(CompilationError) as error:
        compile_pack(pack)
    assert len(error.value.issues) == 1
    assert error.value.issues[0].location == f"{path}:5"
    assert "source.stat" in error.value.issues[0].message


def test_binary_outcome_source_is_rejected(pack):
    (pack / "scores.yaml").write_text(EXAMPLE.read_text().replace("terminal: goal", "outcome: success"))
    with pytest.raises(CompilationError, match=r"scores.yaml:3.+Retired outcome"):
        compile_pack(pack)


def test_every_level_must_supply_the_selected_terminal(pack):
    copy(EXAMPLE, pack)
    duplicate = copytree(pack / "levels" / LEVEL, pack / "levels" / "other")
    path = duplicate / "terminals.yaml"
    path.write_text(path.read_text().replace("goal", "victory"))
    drive = duplicate / "drive.yaml"
    drive.write_text(drive.read_text().replace("goal", "victory"))
    with pytest.raises(CompilationError, match=r"other.+goal"):
        compile_pack(pack)
    (duplicate / "opt_out.yaml").write_text("measures: {}\n")
    assert compile_pack(pack).get_level("other").measures.model_dump() == {"measures": {}}


@pytest.mark.parametrize(
    ("scope", "kind", "initial"),
    [("agent", "bool", False), ("global", "vec2f", [0.0, 1.0]), ("affordance", "scalar", 0.0)],
)
def test_only_per_world_scalar_variables_are_admitted(pack, scope, kind, initial):
    path = pack / ("variables.yaml" if scope == "global" else "groups.yaml")
    doc = yaml.safe_load(path.read_text())
    variable = dict(
        id="invalid_target",
        type=kind,
        lifetime="episode",
        expression=None,
        initial_value=initial,
        readable_by=["engine"],
        writable_by=["engine"],
        exposed_to=[],
        bounds=None,
    )
    if scope == "global":
        doc["variables"]["declarations"].append(variable)
    elif scope == "agent":
        agent_members(doc).append(variable)
    else:
        doc["groups"]["groups"].append(group("probe", "affordance", [variable]))
        affordances = pack / "levels" / LEVEL / "affordances.yaml"
        data = yaml.safe_load(affordances.read_text())
        data["affordances"]["affordances"].append(
            {
                "name": "probe",
                "interaction_type": "instant",
                "available_when": "true",
                "requires": "true",
                "interactions": {"on_start": [], "per_tick": [], "on_completion": []},
            }
        )
        affordances.write_text(yaml.safe_dump(data))
    path.write_text(yaml.safe_dump(doc))
    (pack / "scores.yaml").write_text(EXAMPLE.read_text().replace("variable: fuel", "variable: invalid_target"))
    with pytest.raises(CompilationError, match=r"invalid_target.+scalar"):
        compile_pack(pack)


@pytest.mark.parametrize(
    "corrupt",
    [torch.tensor([float("nan")]), torch.tensor([True]), torch.tensor([[1.0]])],
)
def test_measurement_refuses_a_damaged_final_scalar(pack, monkeypatch, corrupt):
    copy(EXAMPLE, pack)
    compiled = compile_pack(pack)
    env, step = start_named_action_episode(compiled, level=LEVEL, worlds=("test",))
    step("WAIT")
    monkeypatch.setitem(env.vfs_registry._storage, "fuel", corrupt)
    with pytest.raises(ValueError, match="fuel_left"):
        measure_episode(compiled.get_level(LEVEL), env, (WorldEnding("test", "cap", None, 1),))


def test_measurement_refuses_a_different_declaration_under_the_same_stamp(pack):
    copy(EXAMPLE, pack)
    compiled = compile_pack(pack)
    env, step = start_named_action_episode(compiled, level=LEVEL, worlds=("test",))
    step("WAIT")
    level = compiled.get_level(LEVEL)
    del level.measures.measures["goal_rate"]
    with pytest.raises(ValueError, match="measures_hash"):
        measure_episode(level, env, (WorldEnding("test", "cap", None, 1),))


@pytest.mark.parametrize("worlds", [("b", "a"), ("a",)])
def test_scores_require_the_original_world_order_and_membership(pack, worlds):
    copy(EXAMPLE, pack)
    compiled = compile_pack(pack)
    env, step = start_named_action_episode(compiled, level=LEVEL, worlds=("a", "b"))
    step("WAIT")
    endings = tuple(WorldEnding(name, "cap", None, 1) for name in worlds)
    with pytest.raises(ValueError, match="world order"):
        measure_episode(compiled.get_level(LEVEL), env, endings)


def test_check_rejects_a_missing_stamped_declaration_before_an_episode_finishes(pack):
    copy(EXAMPLE, pack)
    compiled = compile_pack(pack)
    # Public level views are detached. Simulate an internal stamp mismatch.
    compiled._all_levels[LEVEL].family_values["measures"] = None
    with pytest.raises(ValueError, match="measures_hash"):
        check(compiled, level_name=LEVEL, ticks=1, seed=7)


def test_check_keeps_the_final_float32_reading_below_one(pack, capsys):
    variables = pack / "groups.yaml"
    doc = yaml.safe_load(variables.read_text())
    near_one = torch.nextafter(torch.tensor(1.0), torch.tensor(0.0)).item()
    threshold = dict(agent_members(doc)[0], id="threshold", initial_value=near_one, exposed_to=[])
    del threshold["normalization"], threshold["semantic_type"]
    agent_members(doc).append(threshold)
    variables.write_text(yaml.safe_dump(doc))
    (pack / "scores.yaml").write_text(EXAMPLE.read_text().replace("variable: fuel", "variable: threshold"))
    assert main(["check", str(pack), "--level", LEVEL, "--seed", "7", "--ticks", "5"]) == 0
    assert f"Measure fuel_left={near_one} " in capsys.readouterr().out


def test_check_scores_only_complete_sampled_episodes(pack, capsys):
    copy(EXAMPLE, pack)
    check = ["check", str(pack), "--level", LEVEL, "--seed", "7", "--ticks"]
    assert main([*check, "1"]) == 0
    assert "goal_rate" in capsys.readouterr().out
    assert main([*check, "5"]) == 0
    report = capsys.readouterr().out
    assert "goal_rate=" in report and "fuel_left=" in report


def test_neutral_readings_and_independent_perspectives_require_direction_only_for_progress(pack):
    path = pack / "measures.yaml"
    path.write_text("""measures:
  health:
    source: {variable: fuel, stat: final}
    select: "true"
    perspective: observer
    aggregate: {over: worlds, by: mean}
    empty: null
    better: null
  earned:
    source: {expression: "if selected.goal then 1 else 0", stat: final}
    select: "true"
    perspective: worker
    aggregate: {over: worlds, by: mean}
    empty: null
    better: higher
  cost:
    source: {expression: "if selected.goal then -1 else 0", stat: final}
    select: "true"
    perspective: employer
    aggregate: {over: worlds, by: mean}
    empty: null
    better: higher
""")
    level_path = pack / "levels" / LEVEL / "level.yaml"
    settings = yaml.safe_load(level_path.read_text())
    settings["level"]["progress_measure"] = "health"
    level_path.write_text(yaml.safe_dump(settings))
    with pytest.raises(CompilationError, match="health.+direction"):
        compile_pack(pack)
    settings["level"]["progress_measure"] = "earned"
    level_path.write_text(yaml.safe_dump(settings))
    compiled = compile_pack(pack)
    level = CompiledUniverse.from_dict(compiled.to_dict()).get_level(LEVEL)
    env, step = start_named_action_episode(compiled, level=LEVEL, worlds=("worker",))
    for _ in range(3):
        result = step("ADVANCE")
    assert result.dones.item() and result.rewards.item() == 1.25
    reading = measure_episode(level, env, [WorldEnding("worker", "authored_terminal", "goal", 3)])
    assert {row.name: (row.declaration.perspective, row.value, row.declaration.better) for row in reading.readings} == {
        "health": ("observer", 1.0, None),
        "earned": ("worker", 1.0, "higher"),
        "cost": ("employer", -1.0, "higher"),
    }
    assert level.progress_declaration == level.measures.measures["earned"]
