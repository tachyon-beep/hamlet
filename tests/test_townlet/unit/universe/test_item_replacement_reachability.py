"""An empty appearance rule is held to the arena's walls once a command can give it something to replace."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.test_townlet.helpers.command_pack import LEVEL, compile_pack, edit_yaml, effect, spawn, write_command_pack
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError

PERIODIC = {"type": "periodic", "period": 5}
REMOVE = {"remove_item": "item"}
POCKET = r"Free cell \[4, 4\] is unreachable from spawn cell \[0, 0\]"


def _make(*then: dict[str, Any], item: str = "coin") -> dict[str, Any]:
    return {"spawn_item": item, "position": "target", "quantity": 1, "do": list(then)}


def _pack(
    root: Path,
    commands: Sequence[dict[str, Any]] = (),
    *,
    effects: Sequence[dict[str, Any]] = (),
    enabled: bool = True,
    duration: int | None = None,
    schedule: dict[str, Any] | None = PERIODIC,
    placement: dict[str, Any] | None = None,
) -> Path:
    """The smoke pack around a walled-off corner, with an empty coin rule and one custom action."""
    pack = write_command_pack(root, {"ACT": list(commands)}, effects=effects)
    folder = pack / "levels" / LEVEL
    coin = {"item_type": "coin", "spawn_count": 0, "placement": placement or {"mode": "random"}, "max_total": None, "when": None}
    edit_yaml(folder / "items.yaml", lambda document: document["items_appearance"].update(items=[coin | {"schedule": schedule}]))
    walls = {"blocked": [[3, 3], [3, 4], [4, 3]], "max_structure_regions": 3, "spawn": {"type": "fixed", "at": [0, 0]}}
    edit_yaml(folder / "arena.yaml", lambda document: document["arena"].update(walls))
    if not enabled:
        edit_yaml(folder / "level.yaml", lambda document: document["level"].update(enabled_actions={"custom": ["WAIT"]}))

    def lifetime(document):
        next(item for item in document["items"]["item_types"] if item["id"] == "coin")["duration"] = duration

    edit_yaml(pack / "items.yaml", lifetime)
    return pack


def _refused(pack: Path) -> str:
    with pytest.raises(CompilationError, match=POCKET) as caught:
        compile_pack(pack)
    (issue,) = caught.value.issues
    assert issue.code == ErrorCode.ARENA_INVALID and str(pack / "levels" / LEVEL / "arena.yaml") in issue.location
    return issue.message


@pytest.mark.parametrize("placement", [{"mode": "random"}, {"mode": "grid", "grid_spacing": 2}], ids=["random", "grid"])
def test_a_possible_replacement_cannot_reach_a_pocket(tmp_path: Path, placement: dict[str, Any]) -> None:
    pack = _pack(tmp_path, [_make(REMOVE)], placement=placement)
    message = _refused(pack)
    assert f"{placement['mode']} placement of item 'coin'" in message and "periodic schedule" in message
    line = next(n for n, text in enumerate((pack / "actions.yaml").read_text().splitlines(), 1) if "spawn_item: coin" in text)
    assert f"{pack / 'actions.yaml'}:{line}" in message


def test_a_loaded_artifact_is_held_to_the_same_rule(tmp_path: Path) -> None:
    payload = compile_pack(_pack(tmp_path, [_make(REMOVE)], schedule=None)).to_dict()
    CompiledUniverse.from_dict(payload)
    (coin,) = payload["all_levels"][LEVEL]["items_appearance"]["items"]
    coin["schedule"] = dict(PERIODIC)
    with pytest.raises(ValueError, match=POCKET):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize(
    "commands",
    [
        [{"if": "true", "then": [], "else": [_make(REMOVE)]}],
        [{"delay": "2", "do": [_make(REMOVE)]}],
        [{"switch": "1", "cases": [{"when": "1", "do": [_make(REMOVE)]}], "default": []}],
        [{"switch": "1", "cases": [], "default": [_make(REMOVE)]}],
        [{"parallel": [_make(REMOVE)]}],
        [{"for_each": "bag", "do": [REMOVE]}, _make()],
        [_make(_make(REMOVE), item="apple")],
    ],
    ids=["else", "delay", "case", "default", "parallel", "removed-from-a-collection", "nested-creation"],
)
def test_creation_and_removal_are_found_inside_command_bodies(tmp_path: Path, commands: list[dict[str, Any]]) -> None:
    _refused(_pack(tmp_path, commands))


def test_an_expiring_object_needs_no_removal(tmp_path: Path) -> None:
    _refused(_pack(tmp_path, [_make()], duration=3))


@pytest.mark.parametrize("hook", ["on_spawn", "on_tick", "on_despawn", "on_interrupt"])
def test_a_spawned_effect_can_create_the_object(tmp_path: Path, hook: str) -> None:
    maker = effect("maker") | {hook: [_make(REMOVE)]}
    _refused(_pack(tmp_path / "started", [spawn("maker")], effects=[maker]))
    compile_pack(_pack(tmp_path / "idle", [], effects=[maker]))


def test_lists_of_one_name_in_several_groups_all_count(tmp_path: Path) -> None:
    """An apple's list holds coins. A medkit's list of the same name, declared later, holds apples."""
    pack = _pack(tmp_path, [_make({"for_each": "item.contents", "do": [REMOVE]}, item="apple"), _make()])

    def lists(document):
        groups = {group["name"]: group for group in document["groups"]["groups"]}
        for owner, held in (("apple", "coin"), ("medkit", "apple")):
            groups[owner]["members"].append({"id": "contents", "type": "collection", "holds": [held], "capacity": 1})

    edit_yaml(pack / "groups.yaml", lists)
    _refused(pack)


ROT = effect("rot", scope="item", on_tick=[REMOVE])
SPREAD = effect("spread", scope="item", on_spawn=[spawn("rot", "self")])


@pytest.mark.parametrize(
    "commands",
    [
        [_make(spawn("rot"))],
        [_make(spawn("spread"))],
        # The first carrier is an apple. The effect reaches the coin only later.
        [_make(spawn("spread"), item="apple"), _make(spawn("spread"))],
        [_make(), {"for_each": "bag", "do": [spawn("rot")]}],
        [_make(), _make(spawn("rot", "target + 0"), item="apple")],
    ],
    ids=["on-the-object", "through-another-effect", "on-another-item-first", "on-a-list", "on-an-expression"],
)
def test_an_effect_on_the_object_can_remove_it(tmp_path: Path, commands: list[dict[str, Any]]) -> None:
    _refused(_pack(tmp_path, commands, effects=[ROT, SPREAD]))


def test_an_affordance_can_create_the_object(tmp_path: Path) -> None:
    pack = _pack(tmp_path, duration=3)

    def produce(document):
        affordance = next(entry for entry in document["affordances"]["affordances"] if entry["name"] == "energy_station")
        stage = next(stage for stage, commands in affordance["interactions"].items() if commands)
        affordance["interactions"][stage].append(_make())

    edit_yaml(next(pack.glob("**/affordances.yaml")), produce)
    _refused(pack)
    # A level that never enables INTERACT never runs it.
    level = pack / "levels" / LEVEL / "level.yaml"
    edit_yaml(level, lambda document: document["level"].update(enabled_actions={"custom": ["UP", "WAIT"]}))
    compile_pack(pack)
    # Nor does a level that does not deploy the affordance.
    edit_yaml(level, lambda document: document["level"].update(enabled_actions={"custom": ["INTERACT", "WAIT"]}))
    _refused(pack)
    edit_yaml(level, lambda document: document["level"].update(enabled_affordances=[]))
    edit_yaml(level.parent / "arena.yaml", lambda document: document["arena"]["placement"].update(affordances={}))
    edit_yaml(level.parent / "drive.yaml", lambda document: document["drive"].update(shaping=[]))
    compile_pack(pack)


def test_a_program_creates_only_where_its_own_item_can_exist(tmp_path: Path) -> None:
    """The apple's program makes coins. No apple exists until a rule or a command supplies one."""

    def brew(pack: Path) -> Path:
        def program(document):
            apple = next(item for item in document["items"]["item_types"] if item["id"] == "apple")
            apple["programs"]["use"].append(_make(REMOVE) | {"position": "target"})

        edit_yaml(pack / "items.yaml", program)
        return pack

    compile_pack(brew(_pack(tmp_path / "absent")))
    made = brew(_pack(tmp_path / "made", [_make(item="apple")]))
    _refused(made)
    # GET leaves the program without an enabled action that runs it.
    level = made / "levels" / LEVEL / "level.yaml"
    edit_yaml(level, lambda document: document["level"].update(enabled_actions={"custom": ["ACT", "GET", "WAIT"]}))
    compile_pack(made)
    placements = {
        "placed": {"spawn_count": 1, "placement": {"mode": "fixed", "fixed_positions": [[0, 0]]}},
        "scripted": {"spawn_count": 0, "placement": {"mode": "scripted", "script": [{"tick": 3, "position": [0, 0]}]}},
    }
    for name, supply in placements.items():
        supplied = brew(_pack(tmp_path / name))
        apple = {"item_type": "apple", "schedule": None, "max_total": None, "when": None} | supply
        edit_yaml(
            supplied / "levels" / LEVEL / "items.yaml", lambda document, apple=apple: document["items_appearance"]["items"].append(apple)
        )
        _refused(supplied)


@pytest.mark.parametrize(
    "inert",
    [
        {},
        {"commands": [_make()]},
        {"commands": [_make(REMOVE)], "schedule": None},
        {"commands": [_make(REMOVE)], "enabled": False},
        {"commands": [_make(REMOVE, item="apple")]},
        {"commands": [{"for_each": "bag", "do": [REMOVE]}]},
        {"commands": [_make(), _make(spawn("rot"), item="apple")], "effects": [ROT]},
        {"commands": [_make(), _make(spawn("spread"), item="apple")], "effects": [ROT, SPREAD]},
    ],
    ids=[
        "never-created",
        "never-departs",
        "no-schedule",
        "action-not-enabled",
        "another-item",
        "only-removed",
        "effect-on-another-item",
        "effects-on-another-item",
    ],
)
def test_an_inert_empty_rule_stays_admissible(tmp_path: Path, inert: dict[str, Any]) -> None:
    CompiledUniverse.from_dict(compile_pack(_pack(tmp_path, **inert)).to_dict())
