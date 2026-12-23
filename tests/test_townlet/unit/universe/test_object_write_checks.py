"""A write to ``item.<member>`` is checked at compile against every group the item can be.

``condition`` belongs to the apple, the medkit and the coin, and only the coin seals it. ``bag`` can
hold all three, and ``fruit`` holds apples only.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import msgpack
import pytest

from tests.test_townlet.helpers.command_pack import (
    LEVEL,
    compile_pack,
    edit_yaml,
    effect,
    interrupt,
    member,
    modify,
    spawn,
    write_command_pack,
)
from tests.test_townlet.helpers.group_declarations import agent_members
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage

WRITE = modify("item.condition", "0.0")
DRAW = {"sample": "uniform", "params": {"min": 0.0, "max": 1.0}, "store_in": "item.condition"}
IDLE = modify("energy", "energy")


def _each(source: str, *body: dict[str, Any]) -> dict[str, Any]:
    return {"for_each": source, "do": list(body)}


def _created(group: str, *body: dict[str, Any]) -> dict[str, Any]:
    return {"spawn_item": group, "position": "target", "quantity": 1, "do": list(body)}


def _when(condition: str, *then: dict[str, Any], otherwise: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
    return {"if": condition, "then": list(then), "else": list(otherwise)}


def _pack(
    root: Path,
    *action: dict[str, Any],
    effects: Sequence[dict[str, Any]] = (),
    programs: dict[str, list[dict[str, Any]]] | None = None,
    sealed: bool = True,
) -> Path:
    """The smoke pack with one custom action, more effects and more commands at the end of each group's ``use`` program."""
    pack = write_command_pack(
        root,
        {"ACT": action},
        members=[member("chosen_row", 0, type="int"), member("chosen_item", None, type="item_ref")],
        effects=effects,
    )

    def groups(document: Any) -> None:
        agent_members(document).append({"id": "fruit", "type": "collection", "holds": ["apple"], "capacity": 1})
        rows = {row["name"]: row for row in document["groups"]["groups"]}
        rows["medkit"]["members"].append({"id": "pocket", "type": "collection", "holds": ["coin"], "capacity": 1})
        if sealed:
            _seal(rows["coin"]["members"])

    def items(document: Any) -> None:
        for item in document["items"]["item_types"]:
            item["programs"]["use"].extend((programs or {}).get(item["id"], []))

    edit_yaml(pack / "groups.yaml", groups)
    edit_yaml(pack / "items.yaml", items)
    return pack


def _seal(members: list[dict[str, Any]]) -> None:
    (condition,) = [row for row in members if row["id"] == "condition"]
    condition["writable_by"] = []


def _refusals(pack: Path) -> list[CompilationMessage]:
    with pytest.raises(CompilationError) as refusal:
        compile_pack(pack)
    issues = refusal.value.issues
    assert all(issue.code == ErrorCode.UAC_STATIC_WRITE for issue in issues), issues
    return issues


def _line(pack: Path, name: str, text: str) -> str:
    """Where the one line holding ``text`` was authored."""
    path = pack / name
    (line,) = [number for number, row in enumerate(path.read_text().splitlines(), start=1) if text in row]
    return f"{path}:{line}"


LOOP_WRITES = {
    "modify": [_each("bag", WRITE)],
    "sample": [_each("bag", DRAW)],
    "a_condition_that_is_false": [_each("bag", _when("false", WRITE))],
    "else": [_each("bag", _when("true", IDLE, otherwise=[WRITE]))],
    "a_case": [_each("bag", {"switch": "0", "cases": [{"when": "1", "do": [WRITE]}], "default": []})],
    "a_default": [_each("bag", {"switch": "0", "cases": [{"when": "0", "do": [IDLE]}], "default": [WRITE]})],
    "parallel": [_each("bag", {"parallel": [WRITE, IDLE]})],
    "a_delay_in_the_loop": [_each("bag", {"delay": "1", "do": [WRITE]})],
    "a_loop_in_a_delay": [{"delay": "1", "do": [_each("bag", WRITE)]}],
    # An agent loop rebinds target and leaves item alone.
    "an_agent_loop_inside": [_each("bag", _each("all_agents", WRITE))],
    "an_inner_loop": [_each("fruit", _each("bag", WRITE))],
    "after_an_inner_loop": [_each("bag", _each("fruit", WRITE), DRAW)],
    "a_created_item": [_created("coin", WRITE)],
    "a_loop_in_a_created_item": [_created("apple", _each("bag", WRITE))],
}


@pytest.mark.parametrize("commands", LOOP_WRITES.values(), ids=LOOP_WRITES)
def test_a_loop_cannot_write_a_member_that_one_held_group_seals(tmp_path: Path, commands: list[dict[str, Any]]) -> None:
    pack = _pack(tmp_path, *commands)
    (issue,) = _refusals(pack)
    assert "'coin:condition' denies engine write" in issue.message
    assert issue.location is not None and issue.location.startswith(f"{pack / 'actions.yaml'}:")


LOOPS_THAT_STAY_LEGAL = {
    "a_narrower_collection": [_each("fruit", WRITE)],
    "a_narrower_inner_loop": [_each("bag", _each("fruit", WRITE))],
    "a_created_item_in_a_loop": [_each("bag", _created("apple", WRITE))],
    "a_read": [_each("bag", modify("energy", "item.condition * 0.01"))],
    "the_worker_from_a_loop": [_each("bag", IDLE)],
}


@pytest.mark.parametrize("commands", LOOPS_THAT_STAY_LEGAL.values(), ids=LOOPS_THAT_STAY_LEGAL)
def test_a_loop_that_cannot_reach_the_sealed_group_compiles(tmp_path: Path, commands: list[dict[str, Any]]) -> None:
    compile_pack(_pack(tmp_path, *commands))


def test_the_refusal_names_the_group_and_the_ways_out(tmp_path: Path) -> None:
    pack = _pack(tmp_path, _each("bag", WRITE))
    (issue,) = _refusals(pack)
    assert issue.location == _line(pack, "actions.yaml", "modify: item.condition")
    for needle in (
        "item can be from group 'coin'",
        "loop over 'bag'",
        "Take 'coin' out of its holds",
        "a second collection without 'coin'",
    ):
        assert needle in issue.message
    assert "apple" not in issue.message and "medkit" not in issue.message


def test_each_group_that_denies_the_write_is_named(tmp_path: Path) -> None:
    pack = _pack(tmp_path, _each("bag", WRITE))
    edit_yaml(
        pack / "groups.yaml", lambda document: _seal(next(g for g in document["groups"]["groups"] if g["name"] == "apple")["members"])
    )
    messages = [issue.message for issue in _refusals(pack)]
    assert [name for message in messages for name in ("apple", "medkit", "coin") if f"'{name}:condition' denies" in message] == [
        "apple",
        "coin",
    ]


def test_a_program_that_loops_over_another_objects_list_is_checked(tmp_path: Path) -> None:
    """``item.pocket`` is the medkit's list, which holds coins."""
    for source in ("item.pocket", "self.pocket"):
        (issue,) = _refusals(_pack(tmp_path / source, programs={"medkit": [_each(source, WRITE)]}))
        assert "'coin:condition' denies engine write" in issue.message and source in issue.message


WEAR = effect("wear", scope="item", on_tick=[WRITE])
CARRY = [spawn("wear", "self")]

#: The custom action, the other effects and the item programs that put ``wear`` on a coin.
EFFECT_ROUTES: dict[str, dict[str, Any]] = {
    "the_coins_own_program": {"programs": {"coin": [spawn("wear", "self")]}},
    "a_conditional_program": {"programs": {"coin": [_when("false", spawn("wear", "self"))]}},
    # self stays the coin inside a loop over apples.
    "self_in_another_loop": {"programs": {"coin": [_each("fruit", spawn("wear", "self"))]}},
    "self_in_an_agent_loop": {"programs": {"coin": [_each("all_agents", spawn("wear", "self"))]}},
    "a_loop": {"action": [_each("bag", spawn("wear"))]},
    "a_delay_in_a_loop": {"action": [_each("bag", {"delay": "1", "do": [spawn("wear")]})]},
    "a_parallel_branch": {"action": [_each("bag", {"parallel": [spawn("wear"), IDLE]})]},
    "a_case": {"action": [_each("bag", {"switch": "0", "cases": [{"when": "1", "do": [spawn("wear")]}], "default": []})]},
    "a_program_loop": {"programs": {"apple": [_each("bag", spawn("wear"))]}},
    "a_created_item": {"action": [_created("coin", spawn("wear"))]},
    "a_row_number": {"action": [spawn("wear", "chosen_row")]},
    "an_item_reference": {"action": [spawn("wear", "chosen_item")]},
    "an_agent_effect": {"effects": [effect("walk", on_tick=[_each("bag", spawn("wear"))])], "action": [spawn("walk")]},
    "a_global_effect": {
        "effects": [effect("weather", scope="global", on_tick=[_each("bag", spawn("wear"))])],
        "action": [spawn("weather")],
    },
    "one_effect_on": {"effects": [effect("first", scope="item", on_tick=CARRY)], "programs": {"coin": [spawn("first", "self")]}},
    "two_effects_on": {
        "effects": [
            effect("second", scope="item", on_interrupt=[spawn("wear", "target")]),
            effect("first", scope="item", on_spawn=[{"delay": "1", "do": [spawn("second", "self")]}]),
        ],
        "action": [_each("bag", spawn("first"))],
    },
    "a_cycle": {
        "effects": [
            effect("second", scope="item", on_tick=[spawn("first", "self"), *CARRY]),
            effect("first", scope="item", on_tick=[{"delay": "1", "do": [spawn("second", "self")]}]),
        ],
        "programs": {"coin": [spawn("first", "self")]},
    },
    "an_effect_that_loops": {
        "effects": [effect("spread", scope="item", on_tick=[_each("bag", spawn("wear"))])],
        "programs": {"apple": [spawn("spread", "self")]},
    },
    "an_effect_on_self_in_a_loop": {
        "effects": [effect("spread", scope="item", on_tick=[_each("fruit", spawn("wear", "self"))])],
        "programs": {"coin": [spawn("spread", "self")]},
    },
}


@pytest.mark.parametrize("route", EFFECT_ROUTES.values(), ids=EFFECT_ROUTES)
def test_an_item_effect_cannot_write_a_member_that_a_group_it_reaches_seals(tmp_path: Path, route: dict[str, Any]) -> None:
    pack = _pack(tmp_path, *route.get("action", []), effects=[*route.get("effects", []), WEAR], programs=route.get("programs"))
    (issue,) = _refusals(pack)
    assert "'coin:condition' denies engine write" in issue.message
    assert "Effect 'wear' can be on an item from group 'coin'" in issue.message
    assert issue.location is not None and issue.location.startswith(f"{pack / 'effects.yaml'}:")


EFFECTS_THAT_STAY_LEGAL: dict[str, dict[str, Any]] = {
    # The shipped smoke pack declares four effects of this kind.
    "nothing_spawns_it": {},
    "only_itself_spawns_it": {"effects": [effect("loner", scope="item", on_tick=[WRITE, {"delay": "1", "do": [spawn("loner", "self")]}])]},
    "a_permitted_program": {"programs": {"apple": [spawn("wear", "self")], "medkit": [spawn("wear", "self")]}},
    "a_narrower_loop": {"action": [_each("fruit", spawn("wear"))]},
    "a_created_item": {"action": [_created("apple", spawn("wear"))]},
    "a_narrower_loop_in_the_coins_program": {"programs": {"coin": [_each("fruit", spawn("wear"))]}},
    "a_permitted_chain": {"effects": [effect("first", scope="item", on_tick=CARRY)], "programs": {"apple": [spawn("first", "self")]}},
    # Ending an effect puts it on nothing.
    "an_interruption": {"programs": {"coin": [interrupt("wear", "self")], "apple": [spawn("wear", "self")]}},
    "a_loop_inside_it": {
        "effects": [effect("spread", scope="item", on_tick=[_each("fruit", WRITE)])],
        "programs": {"coin": [spawn("spread", "self")]},
    },
}


@pytest.mark.parametrize("route", EFFECTS_THAT_STAY_LEGAL.values(), ids=EFFECTS_THAT_STAY_LEGAL)
def test_an_item_effect_that_cannot_reach_the_sealed_group_compiles(tmp_path: Path, route: dict[str, Any]) -> None:
    compile_pack(_pack(tmp_path, *route.get("action", []), effects=[*route.get("effects", []), WEAR], programs=route.get("programs")))


@pytest.mark.parametrize("hook", ["on_spawn", "on_tick", "on_despawn", "on_interrupt"])
def test_every_hook_of_an_item_effect_is_checked(tmp_path: Path, hook: str) -> None:
    wear = effect("wear", scope="item") | {hook: [_when("false", DRAW)]}
    (issue,) = _refusals(_pack(tmp_path, effects=[wear], programs={"coin": [spawn("wear", "self")]}))
    assert "'coin:condition' denies engine write" in issue.message and hook in issue.message


def test_a_loop_in_an_item_effect_is_checked_even_if_nothing_spawns_it(tmp_path: Path) -> None:
    """The collection alone says what the loop visits."""
    (issue,) = _refusals(_pack(tmp_path, effects=[effect("sweep", scope="item", on_tick=[_each("bag", WRITE)])]))
    assert "loop over 'bag'" in issue.message


def test_the_refusal_points_at_the_spawn_that_reaches_the_group(tmp_path: Path) -> None:
    named = _pack(tmp_path / "named", effects=[WEAR], programs={"coin": [spawn("wear", "self")]})
    (issue,) = _refusals(named)
    assert _line(named, "items.yaml", "spawn_effect: wear") in issue.message
    assert "a collection that does not hold 'coin'" in issue.message and "Its target is an expression" not in issue.message

    calculated = _pack(tmp_path / "calculated", spawn("wear", "chosen_item"), effects=[WEAR])
    (issue,) = _refusals(calculated)
    assert _line(calculated, "actions.yaml", "spawn_effect: wear") in issue.message
    assert "Its target is an expression, which can name an item from any group" in issue.message


def _seal_stored(artifact: dict[str, Any]) -> None:
    """Edit every stored copy of the coin's member, so only the write check itself can refuse the artifact."""
    (declared,) = [row for row in artifact["groups"]["groups"] if row["name"] == "coin"]
    (roster,) = [row for row in artifact["all_levels"][LEVEL]["group_table"]["rosters"] if row["name"] == "coin"]
    profile = artifact["compiled_vfs_profiles"]["item_profiles"]["coin"]
    for members in (declared["members"], roster["members"], profile["variables"]):
        (condition,) = [row for row in members if "condition" in (row.get("id"), row.get("name"))]
        condition["writable_by"] = []


@pytest.mark.parametrize(
    "pack",
    [{"action": [_each("bag", WRITE)]}, {"effects": [WEAR], "programs": {"coin": [spawn("wear", "self")]}}],
    ids=["loop", "effect"],
)
def test_loading_repeats_the_compilers_refusal(tmp_path: Path, pack: dict[str, Any]) -> None:
    parts = deepcopy(pack)
    action = parts.pop("action", [])
    artifact = compile_pack(_pack(tmp_path, *action, **parts, sealed=False)).to_dict()
    CompiledUniverse.from_dict(deepcopy(artifact))
    _seal_stored(artifact)
    path = tmp_path / "edited.msgpack"
    path.write_bytes(msgpack.packb(artifact, use_bin_type=True))
    with pytest.raises(ValueError, match=r"UAC-STATIC-WRITE.*'coin:condition' denies engine write"):
        CompiledUniverse.load_from_cache(path)
