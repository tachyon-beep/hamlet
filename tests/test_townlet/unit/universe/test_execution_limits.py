"""A pack that runs commands declares its execution limits, and they are part of what was run."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.helpers.execution_limits import STARTING_LIMITS, declare_no_effects, remove_affordance_programs
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.helpers.relay_pack import agent_effect, edit_yaml, line_of, relay_pack, spawn
from tests.test_townlet.regressions.fixtures.episode_lanes import LEVEL_NAME, copy_authored_config
from townlet.demo.trial_inputs import comparison_contract
from townlet.training.checkpoint_utils import CHECKPOINT_FORMAT_VERSION, assert_checkpoint_identity, attach_universe_metadata
from townlet.universe.__main__ import main
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.universe.inspection import execution_lines, execution_summary

ROOT = Path(__file__).resolve().parents[4]
REFERENCE = "docs/config-schemas/effects.md#execution-limits"
MAXIMUM = 2**64 - 1


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _refusal(pack: Path) -> str:
    with pytest.raises(CompilationError) as caught:
        _compile(pack)
    return str(caught.value)


def _copy(source: str, destination: Path) -> Path:
    shutil.copytree(ROOT / source, destination, ignore=shutil.ignore_patterns(".compiled"))
    return destination


def _limit(pack: Path, name: str, value: object) -> None:
    edit_yaml(pack / "effects.yaml", lambda document: document["effects"]["execution_limits"].update({name: value}))


@pytest.fixture
def lanes(tmp_path: Path) -> Path:
    """A pack whose affordances run commands and whose effect catalog is empty."""
    return copy_authored_config(tmp_path / "pack", lifespan=5, num_agents=2)


# --- what the declaration accepts ------------------------------------------------------------


@pytest.mark.parametrize("name", STARTING_LIMITS)
def test_each_missing_limit_is_refused_by_name_at_the_declaration(lanes: Path, name: str) -> None:
    edit_yaml(lanes / "effects.yaml", lambda document: document["effects"]["execution_limits"].pop(name))
    message = _refusal(lanes)
    assert f"execution_limits is missing {name}. The engine supplies no value." in message
    assert REFERENCE in message
    assert line_of(lanes / "effects.yaml", "execution_limits:") in message


@pytest.mark.parametrize("name", STARTING_LIMITS)
@pytest.mark.parametrize("value", [0, -1, 1.5, 10.0, True, "10", None, MAXIMUM + 1])
def test_a_value_that_is_not_a_supported_whole_number_is_refused_at_its_line(lanes: Path, name: str, value: object) -> None:
    _limit(lanes, name, value)
    message = _refusal(lanes)
    assert f"{name} must be a whole number from 1 to {MAXIMUM}, got {value!r}" in message
    assert "stores integers in at most 64 bits" in message and REFERENCE in message
    assert line_of(lanes / "effects.yaml", f"{name}:") in message


@pytest.mark.parametrize("value", [1, MAXIMUM])
def test_both_ends_of_the_supported_range_survive_the_artifact(lanes: Path, tmp_path: Path, value: int) -> None:
    for name in STARTING_LIMITS:
        _limit(lanes, name, value)
    _compile(lanes).save_to_cache(tmp_path / "artifact.msgpack")
    limits = CompiledUniverse.load_from_cache(tmp_path / "artifact.msgpack").get_level(LEVEL_NAME).execution_limits
    assert limits is not None and [limit.value for limit in limits] == [value] * 4


# --- which packs need it ---------------------------------------------------------------------

MARK = [{"modify": "energy", "value": "energy"}]


def _program_in_an_action(pack: Path) -> str:
    edit_yaml(pack / "actions.yaml", lambda document: document["actions"]["custom_actions"][0].update(commands=MARK))
    return "actions.yaml"


def _program_in_an_affordance(pack: Path) -> str:
    path = pack / "levels" / LEVEL_NAME / "affordances.yaml"
    edit_yaml(path, lambda document: document["affordances"]["affordances"][0]["interactions"].update(on_start=MARK))
    return "affordances.yaml"


def _program_in_an_effect(pack: Path) -> str:
    def declare(document: dict) -> None:
        document["effects"]["effect_definitions"] = [agent_effect("marked", "stack", on_tick=MARK)]
        document["effects"]["max_active_effects"] = {"global": 0, "agent": 1, "item": 0, "affordance": 0}

    edit_yaml(pack / "effects.yaml", declare)
    return "effects.yaml"


@pytest.mark.parametrize(
    ("author", "declares_effects"),
    [
        (_program_in_an_action, True),
        (_program_in_an_action, False),
        (_program_in_an_affordance, True),
        (_program_in_an_affordance, False),
        (_program_in_an_effect, True),
    ],
)
def test_a_program_anywhere_requires_the_declaration(lanes: Path, author, declares_effects: bool) -> None:
    remove_affordance_programs(lanes)
    edit_yaml(lanes / "effects.yaml", lambda document: document["effects"].pop("execution_limits"))
    if not declares_effects:
        (lanes / "effects.yaml").unlink()
    assert _compile(lanes).get_level(LEVEL_NAME).execution_limits is None

    authored_in = author(lanes)
    message = _refusal(lanes)
    assert "[EXECUTION-LIMITS]" in message and "declares no `execution_limits`" in message
    assert "The engine supplies no value" in message and REFERENCE in message
    assert re.search(rf"The pack runs commands \(\S+ at \S+{authored_in}:\d+\)", message)


def test_an_item_program_requires_the_declaration(tmp_path: Path) -> None:
    pack = _copy("configs/test/items_smoke", tmp_path / "pack")
    declare_no_effects(pack)
    remove_affordance_programs(pack)
    edit_yaml(pack / "actions.yaml", lambda document: [action.update(commands=[]) for action in document["actions"]["custom_actions"]])
    _compile(pack)
    edit_yaml(pack / "effects.yaml", lambda document: document["effects"].pop("execution_limits"))
    assert re.search(r"The pack runs commands \(\S+ at \S+items\.yaml:\d+\)", _refusal(pack))


def test_a_pack_without_a_program_may_still_declare_its_limits(lanes: Path) -> None:
    """A starter carries them before its author writes the first command."""
    remove_affordance_programs(lanes)
    limits = _compile(lanes).get_level(LEVEL_NAME).execution_limits
    assert limits is not None and {limit.name: limit.value for limit in limits} == STARTING_LIMITS


def test_an_artifact_built_without_its_limits_does_not_load(lanes: Path, tmp_path: Path) -> None:
    edit_yaml(lanes / "effects.yaml", lambda document: document["effects"].pop("execution_limits"))
    artifact = tmp_path / "artifact.msgpack"
    with patch("townlet.universe.compilers.expressions.resolve_execution_limits", return_value=None):
        _compile(lanes).save_to_cache(artifact)
        CompiledUniverse.load_from_cache(artifact)
    with pytest.raises(ValueError, match="declares no `execution_limits`"):
        CompiledUniverse.load_from_cache(artifact)


# --- the ceiling Python puts on cascade depth ------------------------------------------------

BLOCKS = {
    "bare": (lambda command: command, 100),
    "if": (lambda command: {"if": "energy >= 0.0", "then": [command], "else": []}, 61),
    "for_each": (lambda command: {"for_each": "all_agents", "do": [command]}, 61),
    "switch": (lambda command: {"switch": "energy >= 0.0", "cases": [{"when": "true", "do": [command]}], "default": []}, 61),
    "two ifs": (
        lambda command: {"if": "energy >= 0.0", "then": [{"if": "energy >= 0.0", "then": [command], "else": []}], "else": []},
        44,
    ),
}


def _cascade_pack(destination: Path, wrap, depth: int) -> Path:
    """A replace effect that spawns itself for as long as a condition the compiler cannot decide holds."""
    pack = relay_pack(destination, links=0, max_cascade_depth=depth)
    guarded = {"if": "links >= 0.0", "then": [spawn("relay")], "else": []}
    program = guarded if wrap is None else wrap(spawn("relay"))
    edit_yaml(
        pack / "effects.yaml",
        lambda document: document["effects"].update(effect_definitions=[agent_effect("relay", "replace", on_spawn=[program])]),
    )
    return pack


@pytest.mark.parametrize("shape", [name for name in BLOCKS if name != "bare"])
def test_the_deepest_admitted_cascade_reaches_its_limit_and_not_pythons(tmp_path: Path, shape: str) -> None:
    wrap, ceiling = BLOCKS[shape]
    universe = _compile(_cascade_pack(tmp_path / "deepest", wrap, ceiling))
    env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=("quiet", "deep"))
    with pytest.raises(RuntimeError, match=rf"in world 1 at tick 0.*`execution_limits.max_cascade_depth` {ceiling} declared at") as caught:
        step(torch.tensor([env.action_ids["WAIT"], env.action_ids["RELAY"]]))
    assert not isinstance(caught.value, RecursionError)

    pack = _cascade_pack(tmp_path / "beyond", wrap, ceiling + 1)
    message = _refusal(pack)
    assert f"max_cascade_depth must be from 1 to {ceiling} for this pack, got {ceiling + 1}" in message
    assert "Python cannot nest more calls" in message and line_of(pack / "effects.yaml", "max_cascade_depth") in message


def test_a_direct_spawn_has_the_highest_ceiling_and_a_delayed_one_none(tmp_path: Path) -> None:
    def chain(command: dict) -> list[dict]:
        return [agent_effect("first", "stack", on_spawn=[command]), agent_effect("relay", "stack")]

    pack = relay_pack(tmp_path / "pack", links=0, max_cascade_depth=BLOCKS["bare"][1] + 1)
    edit_yaml(pack / "effects.yaml", lambda document: document["effects"].update(effect_definitions=chain(spawn("relay"))))
    assert "from 1 to 100 for this pack, got 101" in _refusal(pack)
    delayed = {"delay": "0", "do": [spawn("relay")]}
    edit_yaml(pack / "effects.yaml", lambda document: document["effects"].update(effect_definitions=chain(delayed)))
    _compile(pack)


# --- what shows the limits, and what they identify --------------------------------------------


def test_the_level_validate_inspect_and_preflight_name_each_value_and_its_line(lanes: Path, tmp_path: Path, capsys) -> None:
    for number, name in enumerate(STARTING_LIMITS, start=21):
        _limit(lanes, name, number)
    compiled = _compile(lanes)
    compiled.save_to_cache(tmp_path / "artifact.msgpack")
    expected = {
        name: {"value": number, "origin": f"{lanes}/{line_of(lanes / 'effects.yaml', f'{name}:')}"}
        for number, name in enumerate(STARTING_LIMITS, start=21)
    }
    for universe in (compiled, CompiledUniverse.load_from_cache(tmp_path / "artifact.msgpack")):
        limits = universe.get_level(LEVEL_NAME).execution_limits
        assert limits is not None
        assert {limit.name: {"value": limit.value, "origin": limit.declared_at} for limit in limits} == expected
        # The trainer logs these lines before it runs.
        summary = execution_summary(universe, LEVEL_NAME)
        assert summary["execution_limits"] == expected
        lines = "\n".join(execution_lines(summary))
        assert all(f"{name} {limit['value']} at {limit['origin']}" in lines for name, limit in expected.items())
    capsys.readouterr()
    assert main(["validate", str(lanes)]) == 0
    printed = capsys.readouterr().out
    assert all(f"{name} {limit['value']} at {limit['origin']}" in printed for name, limit in expected.items())


@pytest.mark.parametrize("name", STARTING_LIMITS)
def test_one_changed_limit_is_another_experiment(tmp_path: Path, name: str) -> None:
    packs = [copy_authored_config(tmp_path / side, lifespan=5, num_agents=2) for side in ("a", "b")]
    _limit(packs[1], name, 7)
    a, b = (_compile(pack) for pack in packs)
    assert a.effects_hash != b.effects_hash
    assert a.resume_hash_for_level(LEVEL_NAME) != b.resume_hash_for_level(LEVEL_NAME)

    checkpoint: dict[str, object] = {"version": CHECKPOINT_FORMAT_VERSION}
    attach_universe_metadata(checkpoint, a, LEVEL_NAME)
    assert assert_checkpoint_identity(checkpoint, a, LEVEL_NAME) is True
    with pytest.raises(ValueError, match="effects_hash mismatch"):
        assert_checkpoint_identity(checkpoint, b, LEVEL_NAME)

    inputs = [comparison_contract(universe, universe.get_level(LEVEL_NAME), [], [])["execution_limits"] for universe in (a, b)]
    assert inputs == [STARTING_LIMITS, STARTING_LIMITS | {name: 7}]


# --- starters ----------------------------------------------------------------------------------

STARTERS = [
    "configs/default_curriculum",
    *sorted(f"configs/reference/{path.name}" for path in (ROOT / "configs/reference").iterdir() if path.is_dir()),
    "openspec/recovery/examples/schoolyard",
    "openspec/recovery/examples/transaction-alerts",
    "examples/collections/base",
    "examples/collections/inventory",
    "examples/collections/watchlist",
    "examples/collections/ageing",
]


def _starter(name: str, destination: Path) -> Path:
    if not name.startswith("examples/collections/"):
        return _copy(name, destination)
    # The library is laid over the lunchbox as its README says.
    pack = _copy("configs/reference/lunchbox", destination)
    overlays = ["examples/collections/base"]
    if name.endswith("ageing"):
        overlays.append("examples/collections/inventory")
    for overlay in dict.fromkeys((*overlays, name)):
        shutil.copytree(ROOT / overlay, pack, dirs_exist_ok=True)
    return pack


def _documented_snippet() -> dict:
    reference = (ROOT / REFERENCE.partition("#")[0]).read_text()
    assert '<a id="execution-limits"></a>' in reference
    section = reference.split('<a id="execution-limits"></a>')[1]
    return yaml.safe_load(re.search(r"```yaml\n(.*?)```", section, re.DOTALL)[1])


def test_the_linked_reference_carries_a_copyable_snippet(lanes: Path) -> None:
    snippet = _documented_snippet()
    assert snippet["effects"]["execution_limits"] == STARTING_LIMITS
    (lanes / "effects.yaml").unlink()
    assert REFERENCE in _refusal(lanes)
    (lanes / "effects.yaml").write_text(yaml.safe_dump(snippet))
    _compile(lanes)


@pytest.mark.parametrize("name", STARTERS)
def test_every_starter_declares_the_documented_starting_values(tmp_path: Path, name: str) -> None:
    pack = _starter(name, tmp_path / "pack")
    universe = _compile(pack)
    for level in universe.available_levels:
        limits = universe.get_level(level).execution_limits
        assert limits is not None
        assert {limit.name: limit.value for limit in limits} == STARTING_LIMITS
        for limit in limits:
            path, _, line = limit.declared_at.rpartition(":")
            lines = Path(path).read_text().splitlines()
            assert Path(path).is_relative_to(pack) and limit.name in lines[int(line) - 1]
            above = "\n".join(lines[: int(line) - 1])
            assert "# Starting values for what one world may run before the step fails. Change them to suit your pack." in above
