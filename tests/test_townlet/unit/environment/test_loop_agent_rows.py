"""An agent row expression as a ``for_each`` source, authored in a pack and run beside another world.

A loop element that is not a named collection's is an agent row of the whole batch, so the
compiler accepts only a source that provably names the loop's own world's agent or null.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import msgpack
import pytest

from tests.test_townlet.helpers.command_pack import (
    LEVEL,
    CommandRun,
    compile_pack,
    edit_yaml,
    effect,
    member,
    modify,
    run_all,
    spawn,
    write_command_pack,
)
from tests.test_townlet.helpers.source_bound_pack import reloaded
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError

VISIT = modify("visits", "visits + 1.0")
MEMBERS = [
    member("visits"),
    member("after"),
    member("row"),
    member("index", 0, type="int"),
    member("who", None, type="agent_ref"),
    member("other", None, type="agent_ref"),
    member("held", None, type="item_ref"),
]
HOLDER = member("holder", None, type="agent_ref")


def _loop(source: str) -> dict[str, Any]:
    return {"for_each": source, "do": [VISIT]}


def _pack(
    root: Path, commands: Sequence[dict[str, Any]], *, enabled: bool = True, effects: Sequence[dict[str, Any]] = (), clock: bool = False
) -> Path:
    """The action VISIT runs ``commands``. BIND and BIND_OTHER point a reference at the acting agent."""
    pack = write_command_pack(
        root, {"VISIT": commands, "BIND": [], "BIND_OTHER": []}, members=MEMBERS, item_members=[HOLDER], effects=effects
    )

    def bind(document: Any) -> None:
        rows = {row["name"]: row for row in document["actions"]["custom_actions"]}
        for name, target in (("BIND", "who"), ("BIND_OTHER", "other")):
            rows[name]["writes"] = [
                {
                    "variable_id": target,
                    "expression": "agent_id",
                    "condition": None,
                    "composition": "overwrite",
                    "phase": "before_movement",
                    "priority": 0,
                    "clamp": None,
                    "telemetry_label": f"bind_{target}",
                }
            ]

    def level(document: Any) -> None:
        if clock:
            document["level"].update(active_temporal=True, day_length=24)
        if not enabled:
            document["level"]["enabled_actions"]["custom"].remove("VISIT")

    edit_yaml(pack / "actions.yaml", bind)
    edit_yaml(pack / "levels" / LEVEL / "level.yaml", level)
    return pack


def _only_loop(path: Path) -> str:
    """Where the one loop of ``path`` is authored."""
    [line] = [number for number, text in enumerate(path.read_text().splitlines(), start=1) if "for_each:" in text]
    return f"{path}:{line}"


def _assert_refused_at(pack: Path, location: str, source: str) -> None:
    with pytest.raises(CompilationError) as refusal:
        compile_pack(pack)
    assert {(issue.code, issue.location) for issue in refusal.value.issues} == {(ErrorCode.EFFECT_COMPILE, location)}
    [message] = [issue.message for issue in refusal.value.issues if "not provably an agent of this world" in issue.message]
    for needle in (f"for_each '{source}'", "agent_ref", "all_agents"):
        assert needle in message


UNPROVEN = {
    "literal": "0",
    "fraction": "0.7",
    # A fraction whose integer part is the null row.
    "fraction near null": "-1.5",
    "numeric member": "row",
    "integer member": "index",
    "arithmetic on a reference": "who + 1",
    "draw": "uniform(0.0, 2.0)",
    "item reference": "held",
    "choice of a member": "where(row > 0.0, who, index)",
    "choice of a literal": "if row > 0.0 then 0 else who",
    "choice of two numbers": "where(row > 0.0, 0, -1)",
}


@pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "enabled by no level"])
@pytest.mark.parametrize("source", UNPROVEN.values(), ids=UNPROVEN)
def test_a_source_that_can_name_another_worlds_agent_is_refused_at_the_loop(tmp_path: Path, source: str, enabled: bool) -> None:
    pack = _pack(tmp_path, [_loop(source)], enabled=enabled)
    _assert_refused_at(pack, _only_loop(pack / "actions.yaml"), source)


COMPUTED = {
    "let": [{"let": "chosen", "value": "0"}, _loop("chosen")],
    "sample": [
        {"sample": "categorical", "params": {"probs": [0.5, 0.5]}, "store_in": "index"},
        _loop("index"),
    ],
}


@pytest.mark.parametrize(("commands", "source"), [(COMPUTED["let"], "chosen"), (COMPUTED["sample"], "index")], ids=COMPUTED)
def test_a_number_an_earlier_command_computed_is_refused(tmp_path: Path, commands: list[dict[str, Any]], source: str) -> None:
    pack = _pack(tmp_path, commands)
    _assert_refused_at(pack, _only_loop(pack / "actions.yaml"), source)


NESTED = {
    "then": lambda loop: run_all(loop),
    "else": lambda loop: {"if": "row > 0.0", "then": [], "else": [loop]},
    "case": lambda loop: {"switch": "index", "cases": [{"when": "1", "do": [loop]}], "default": []},
    "default": lambda loop: {"switch": "index", "cases": [{"when": "1", "do": []}], "default": [loop]},
    "parallel": lambda loop: {"parallel": [modify("row", "1.0"), loop]},
    "delay": lambda loop: {"delay": "1", "do": [loop]},
    "loop": lambda loop: {"for_each": "all_agents", "do": [loop]},
    "spawn_item": lambda loop: {"spawn_item": "apple", "position": "target", "quantity": 1, "do": [loop]},
}
HOOKS = ("on_spawn", "on_tick", "on_despawn", "on_interrupt")
HOMES = (*NESTED, *HOOKS, "affordance", "item program")


def _pack_with_loop_at(root: Path, home: str, source: str) -> tuple[Path, Path]:
    """A pack whose one authored agent row loop is at ``home``, and the file that declares it."""
    loop = _loop(source)
    if home in NESTED:
        pack = _pack(root, [NESTED[home](loop)])
        return pack, pack / "actions.yaml"
    if home in HOOKS:
        pack = _pack(root, [spawn("visitor")], effects=[{**effect("visitor"), home: [loop]}])
        return pack, pack / "effects.yaml"
    pack = _pack(root, [])
    if home == "affordance":
        path = pack / "levels" / LEVEL / "affordances.yaml"
        edit_yaml(path, lambda document: document["affordances"]["affordances"][0]["interactions"].update(on_start=[loop]))
        return pack, path
    path = pack / "items.yaml"
    edit_yaml(path, lambda document: document["items"]["item_types"][0]["programs"].update(use=[loop]))
    return pack, path


@pytest.mark.parametrize("home", HOMES)
def test_every_command_list_holds_its_loops_to_the_rule(tmp_path: Path, home: str) -> None:
    pack, path = _pack_with_loop_at(tmp_path / "number", home, "index")
    [line] = [number for number, text in enumerate(path.read_text().splitlines(), start=1) if "for_each: index" in text]
    _assert_refused_at(pack, f"{path}:{line}", "index")
    compile_pack(_pack_with_loop_at(tmp_path / "reference", home, "who")[0])


def test_a_loop_over_a_reference_visits_only_each_worlds_own_agent(tmp_path: Path) -> None:
    """Each world does the same alone and beside the other, before and after a reload."""
    compiled = compile_pack(_pack(tmp_path, [_loop("who")]))
    lanes = [("BIND", "VISIT", "WAIT", "VISIT"), ("BIND", "WAIT", "VISIT", "WAIT")]
    for universe in (compiled, reloaded(compiled, tmp_path / "universe.msgpack")):
        beside = CommandRun(universe, 2)
        for names in zip(*lanes, strict=True):
            beside.step(*names)
        assert beside.read("visits") == [(2.0,), (1.0,)]
        for lane, expected in zip(lanes, beside.read("visits"), strict=True):
            alone = CommandRun(universe, 1)
            for name in lane:
                alone.step(name)
            assert alone.read("visits") == [expected]


@pytest.mark.parametrize(
    ("source", "first"),
    [("where(row > 0.0, who, other)", 1.0), ("if row > 0.0 then who else other", 1.0), ("where(row > 0.0, who, -1)", 0.0)],
)
def test_a_choice_between_references_visits_the_chosen_agent(tmp_path: Path, source: str, first: float) -> None:
    """World 0 binds only ``other`` and world 1 only ``who``. The first loop chooses the last operand, the second ``who``."""
    run = CommandRun(compile_pack(_pack(tmp_path, [_loop(source), modify("row", "1.0")])), 2).step("BIND_OTHER", "BIND")
    assert run.step("VISIT", "VISIT").read("visits") == [(first,), (0.0,)]
    assert run.step("VISIT", "VISIT").read("visits") == [(first,), (1.0,)]


def test_a_reference_held_by_the_bound_item_is_a_source(tmp_path: Path) -> None:
    held = {
        "spawn_item": "apple",
        "position": "target",
        "quantity": 1,
        "do": [_loop("item.holder"), modify("item.holder", "who"), _loop("item.holder"), modify("after", "after + 1.0")],
    }
    run = CommandRun(compile_pack(_pack(tmp_path, [held])), 2).step("WAIT", "BIND").step("VISIT", "VISIT")
    assert run.read("visits", "after") == [(0.0, 1.0), (1.0, 1.0)]


def test_a_null_reference_visits_nobody_and_the_program_continues(tmp_path: Path) -> None:
    """World 0 leaves ``who`` unset. It is charged for the loop but for none of its body."""
    after = modify("after", "after + 1.0")
    for name, commands in {"list": [_loop("who"), after], "parallel": [{"parallel": [_loop("who"), after]}]}.items():
        compiled = compile_pack(_pack(tmp_path / name, commands))
        for universe in (compiled, reloaded(compiled, tmp_path / f"{name}.msgpack")):
            run = CommandRun(universe, 2).step("WAIT", "BIND").step("VISIT", "VISIT")
            assert run.read("visits", "after") == [(0.0, 1.0), (1.0, 1.0)]
            group = int(name == "parallel")
            assert [run.charged(world) for world in range(2)] == [group + 2, group + 3]


def test_a_source_proved_null_by_the_levels_clock_visits_nobody(tmp_path: Path) -> None:
    """The proof folds a constant with the day length of every level that runs the loop."""
    source = "if time_in_window(1, 0, 2) then -1 else 0"
    run = CommandRun(compile_pack(_pack(tmp_path, [_loop(source), modify("after", "1.0")], clock=True)), 2)
    assert run.step("VISIT", "VISIT").read("visits", "after") == [(0.0, 1.0)] * 2


def _set_loop_sources(node: Any, source: str) -> int:
    """Edit every stored copy of the loop, so only the proof itself can refuse the artifact."""
    if isinstance(node, dict):
        found = sum(_set_loop_sources(value, source) for value in node.values())
        for key in ("for_each", "collection_expr"):
            if node.get(key) == "who":
                node[key] = source
                found += 1
        return found
    if isinstance(node, list):
        return sum(_set_loop_sources(value, source) for value in node)
    return 0


@pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "enabled by no level"])
def test_loading_repeats_the_compilers_refusal_of_an_edited_source(tmp_path: Path, enabled: bool) -> None:
    pack = _pack(tmp_path, [_loop("who")], enabled=enabled)
    artifact = msgpack.unpackb(msgpack.packb(compile_pack(pack).to_dict(), use_bin_type=True), raw=False, strict_map_key=False)
    assert _set_loop_sources(artifact, "index") >= 1
    path = tmp_path / "edited.msgpack"
    path.write_bytes(msgpack.packb(artifact, use_bin_type=True))
    with pytest.raises(ValueError) as loading:
        CompiledUniverse.load_from_cache(path)

    actions = pack / "actions.yaml"
    actions.write_text(actions.read_text().replace("for_each: who", "for_each: index"))
    with pytest.raises(CompilationError) as compiling:
        compile_pack(pack)
    [issue] = compiling.value.issues
    assert issue.location == _only_loop(actions)
    assert issue.format() in str(loading.value)
