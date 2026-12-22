"""`self` and `target` name what a pipeline binds; a command naming the wrong entity refuses at compile.

In an item interaction (a program invoked on a ground or a collected item) `self` is the
item's arena row and `target` the acting agent. An agent-scoped effect spawned on `self` there
attached to the item's row read as an agent row: with three worlds, world 1's apple (row 13)
raised at runtime as "agent 13 in world 13". It now refuses at the command, located, and
names `target: "target"`. The same check holds every other entity reference to the kind the
pipeline binds.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

SOURCE = Path("configs/test/items_smoke")
LEVEL = "L0_smoke"


def _effect(effect_id: str, scope: str, **hooks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": effect_id,
        "scope": scope,
        "duration": 5,
        "reapply_policy": "renew",
        "observable": True,
        "subject_disclosure": "hidden" if scope in ("item", "affordance") else None,
        "on_spawn": hooks.get("on_spawn", []),
        "on_tick": hooks.get("on_tick", []),
        "on_despawn": [],
        "on_interrupt": [],
    }


def _pack(tmp_path: Path, *, effects: Sequence[dict[str, Any]] = ()) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(SOURCE, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "effects.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["effects"]["effect_definitions"].extend(
        [_effect("food_poisoning", "agent", on_tick=[{"modify": "health", "value": "health - 0.01"}]), _effect("weather", "global")]
    )
    payload["effects"]["effect_definitions"].extend(effects)
    payload["effects"]["max_active_effects"].update({"agent": 4, "global": 4})
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return pack


def _edit_apple(pack: Path, mutate: Callable[[dict[str, Any]], None]) -> Path:
    path = pack / "items.yaml"
    payload = yaml.safe_load(path.read_text())
    mutate(next(item for item in payload["items"]["item_types"] if item["id"] == "apple")["programs"])
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def _compile(pack: Path) -> Any:
    return UniverseCompiler().compile(pack, use_cache=False)


def _refusal(pack: Path) -> str:
    with pytest.raises(CompilationError) as excinfo:
        _compile(pack)
    return str(excinfo.value)


def _line(path: Path, needle: str) -> int:
    lines = [number for number, line in enumerate(path.read_text().splitlines(), start=1) if needle in line]
    assert len(lines) == 1, (needle, lines)
    return lines[0]


def _spawn(effect_id: str, target: str) -> dict[str, Any]:
    return {"spawn_effect": effect_id, "target": target, "intensity": 1.0}


# The first three names have existing commands in the smoke pack. The
# remaining two exercise author-chosen ground and collection action names.
ITEM_PIPELINES = {"take": 2, "use": 1, "release": 2, "inspect": 0, "unwrap": 0}


@pytest.mark.parametrize(
    "identifier,target,marker",
    [
        ("missing", "target", "interrupt_effect references unknown id"),
        ("food_poisoning", "self", "interrupt_effect 'food_poisoning' is agent-scoped"),
        ("food_poisoning", "0", "constant row index"),
    ],
)
def test_interruption_checks_the_same_declared_target_before_play(tmp_path, identifier, target, marker):
    pack = _pack(tmp_path)
    _add_to_program(pack, "inspect", {"interrupt_effect": identifier, "target": target, "which": "newest", "if_absent": "ignore"})
    message = _refusal(pack)
    assert marker in message and "items.yaml:" in message


def _add_to_program(pack: Path, hook: str, command: dict[str, Any]) -> Path:
    if hook in {"inspect", "unwrap"}:
        source = {"type": "ground", "at": "here"} if hook == "inspect" else {"type": "collection", "path": "bag", "slot": 0}
        action = {"name": f"PROBE_{hook.upper()}", "source": source, "where": "true", "run": hook, "description": None}
        _edit_yaml(pack / "items.yaml", lambda payload: payload["items"]["actions"].append(action))
    return _edit_apple(pack, lambda programs: programs.setdefault(hook, []).append(command))


@pytest.mark.parametrize("hook", sorted(ITEM_PIPELINES))
def test_agent_effect_on_self_in_an_item_interaction_refuses_at_the_target(tmp_path: Path, hook: str) -> None:
    pack = _pack(tmp_path)
    origin = f"{hook}[{ITEM_PIPELINES[hook]}]"
    items_yaml = _add_to_program(pack, hook, _spawn("food_poisoning", "self"))

    message = _refusal(pack)

    assert "[EFFECT-SPAWN-TARGET]" in message, message
    assert f"items.yaml:{_line(items_yaml, 'target: self')} - items:item_types[0].programs.{origin}" in message, message
    assert "spawn_effect 'food_poisoning' is agent-scoped and attaches to an agent" in message, message
    assert "target 'self' is the item in an item interaction" in message, message
    assert 'Write target: "target" to spawn it on the acting agent.' in message, message


@pytest.mark.parametrize("hook", sorted(ITEM_PIPELINES))
def test_agent_effect_on_target_in_an_item_interaction_compiles(tmp_path: Path, hook: str) -> None:
    pack = _pack(tmp_path)
    _add_to_program(pack, hook, _spawn("food_poisoning", "target"))

    _compile(pack)


def test_item_effect_on_target_in_an_item_interaction_refuses_naming_self(tmp_path: Path) -> None:
    """The symmetric mismatch: `target` is the acting agent, whose row read as an item row is another item."""
    pack = _pack(tmp_path)
    items_yaml = _edit_apple(pack, lambda programs: programs["use"].append(_spawn("wear_and_tear", "target")))

    message = _refusal(pack)

    assert "[EFFECT-SPAWN-TARGET]" in message, message
    assert f"items.yaml:{_line(items_yaml, 'target: target')} - items:item_types[0].programs.use[1]" in message, message
    assert "is item-scoped and attaches to an item, but target 'target' is the acting agent" in message, message
    assert 'Write target: "self" to spawn it on the item.' in message, message


@pytest.mark.parametrize(("effect_id", "target"), [("wear_and_tear", "self"), ("weather", "self"), ("weather", "target")])
def test_matching_and_world_scoped_spawns_in_an_item_interaction_compile(tmp_path: Path, effect_id: str, target: str) -> None:
    """An item effect on the item, and a global effect (it lives in the spawning world) from either name."""
    pack = _pack(tmp_path)
    _edit_apple(pack, lambda programs: programs["use"].append(_spawn(effect_id, target)))

    _compile(pack)


def test_nested_mismatch_is_located_at_the_nested_command(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    command = {"if": "energy < 0.5", "then": [_spawn("food_poisoning", "self")], "else": []}
    items_yaml = _edit_apple(pack, lambda programs: programs["use"].append(command))

    message = _refusal(pack)

    assert "[EFFECT-SPAWN-TARGET]" in message, message
    assert f"items.yaml:{_line(items_yaml, 'target: self')} - items:item_types[0].programs.use[1].then[0]" in message, message


def test_collection_loop_rebinds_target_to_the_item(tmp_path: Path) -> None:
    """Inside `for_each: bag` from an agent effect, `target` is the loop's item."""
    loop = {"for_each": "bag", "do": [_spawn("food_poisoning", "target")]}
    pack = _pack(tmp_path, effects=[_effect("hoarder", "agent", on_spawn=[loop])])

    message = _refusal(pack)

    assert "[EFFECT-SPAWN-TARGET]" in message, message
    assert "effects:effect_definitions[6].on_spawn[0].do[0]" in message, message
    assert "target 'target' is the loop's item in an agent-scoped effect" in message, message
    assert 'Write target: "self" to spawn it on the effect\'s agent.' in message, message


@pytest.mark.parametrize("scope", ["agent", "global"])
def test_active_effects_collection_refuses_everywhere(tmp_path: Path, scope: str) -> None:
    """`for_each: active_effects` ran its body on the attached agent's own row once per active
    effect, never on an effect: no command can bind one. It is refused at compile, where it was
    admitted (an agent-scoped effect) and everywhere else, saying what it would have done."""
    loop = {"for_each": "active_effects", "do": [{"modify": "energy", "value": "energy - 0.1"}]}
    pack = _pack(tmp_path, effects=[_effect("echo", scope, on_tick=[loop])])

    message = _refusal(pack)

    assert "[EFFECT-COMPILE]" in message, message
    assert "effects.yaml:" in message, message
    assert "Effect 'echo' failed to compile at on_tick[0]" in message, message
    assert "would run its body on the agent's own row once per active effect" in message, message


def _edit_yaml(path: Path, mutate: Callable[[dict[str, Any]], None]) -> None:
    payload = yaml.safe_load(path.read_text())
    mutate(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


@pytest.mark.parametrize("site", ["item_interaction", "affordance_interaction", "custom_action"])
def test_active_effects_collection_refuses_in_every_command_pipeline(tmp_path: Path, site: str) -> None:
    """The refusal is not an effect-definition rule: every command pipeline compiles through it."""
    loop = {"for_each": "active_effects", "do": [{"modify": "energy", "value": "energy - 0.1"}]}
    pack = _pack(tmp_path)
    if site == "item_interaction":
        _edit_apple(pack, lambda programs: programs["use"].append(loop))
    elif site == "affordance_interaction":
        _edit_yaml(
            pack / "levels" / LEVEL / "affordances.yaml",
            lambda payload: payload["affordances"]["affordances"][0]["interactions"]["on_start"].append(loop),
        )
    else:
        _edit_yaml(pack / "actions.yaml", lambda payload: payload["actions"]["custom_actions"][0]["commands"].append(loop))

    message = _refusal(pack)

    assert "[EFFECT-COMPILE]" in message, message
    assert "would run its body on the agent's own row once per active effect" in message, message


def test_collection_in_an_item_interaction_binds_the_worlds_agent(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    loop = {"for_each": "bag", "do": [{"modify": "energy", "value": "energy - 0.1"}, {"remove_item": "item"}]}
    _edit_apple(pack, lambda programs: programs["use"].append(loop))
    _compile(pack)


def test_remove_item_without_binding_refuses(tmp_path: Path) -> None:
    pack = _pack(tmp_path, effects=[_effect("wipe", "agent", on_spawn=[{"remove_item": "item"}])])
    message = _refusal(pack)
    assert "remove_item" in message and "bound item" in message


@pytest.mark.parametrize(
    ("command", "suffix"),
    [
        ({"attach": "item", "to": "self"}, ""),
        ({"for_each": "bag", "do": [{"attach": "item", "to": "target"}]}, ".do[0]"),
        (
            {"spawn_item": "coin", "position": "target", "quantity": 1, "do": [{"attach": "item", "to": "target"}]},
            ".do[0]",
        ),
        ({"for_each": "all_agents", "do": [{"attach": "item", "to": "self"}]}, ".do[0]"),
    ],
)
def test_an_anchor_that_can_only_be_the_bound_item_refuses_at_the_command(tmp_path: Path, command: dict[str, Any], suffix: str) -> None:
    pack = _pack(tmp_path)
    _edit_apple(pack, lambda programs: programs["use"].append(command))
    message = _refusal(pack)
    assert "[COMMAND-ENTITY]" in message and "items.yaml:" in message
    assert f"items:item_types[0].programs.use[1]{suffix}" in message
    assert "attach" in message and ("itself" in message or "same item" in message)


@pytest.mark.parametrize("anchor", ["self", "target"])
def test_an_item_effect_cannot_attach_its_own_item_to_itself(tmp_path: Path, anchor: str) -> None:
    pack = _pack(tmp_path, effects=[_effect("anchor", "item", on_spawn=[{"attach": "item", "to": anchor}])])
    message = _refusal(pack)
    assert "[COMMAND-ENTITY]" in message and "effects.yaml:" in message
    assert "effects:effect_definitions[6].on_spawn[0]" in message
    assert "attach" in message and ("itself" in message or "same item" in message)


@pytest.mark.parametrize("anchor", ["self", "target"])
def test_an_agent_loop_keeps_a_new_items_binding_separate_from_its_creator(tmp_path: Path, anchor: str) -> None:
    pack = _pack(tmp_path)
    loop = {"for_each": "all_agents", "do": [{"attach": "item", "to": anchor}]}
    command = {"spawn_item": "coin", "position": "target", "quantity": 1, "do": [loop]}
    _edit_apple(pack, lambda programs: programs["use"].append(command))
    _compile(pack)


def test_removal_cannot_be_followed_by_a_read_of_the_deleted_item(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    _edit_apple(
        pack,
        lambda programs: programs["use"].extend([{"remove_item": "item"}, {"modify": "energy", "value": "energy + item.freshness"}]),
    )

    message = _refusal(pack)

    assert "remove_item" in message and "last" in message


def test_spawn_target_naming_no_entity_refuses(tmp_path: Path) -> None:
    """A global effect binds no entity: `self` there resolved to nothing and raised at runtime."""
    pack = _pack(tmp_path, effects=[_effect("storm", "global", on_spawn=[_spawn("weather", "self")])])

    message = _refusal(pack)

    assert "[EFFECT-SPAWN-TARGET]" in message, message
    assert "effects:effect_definitions[6].on_spawn[0]" in message, message
    assert "target 'self' names no entity in a global-scoped effect" in message, message


@pytest.mark.parametrize("position", ["self", "random"])
def test_spawn_item_position_from_an_unbound_self_refuses(tmp_path: Path, position: str) -> None:
    """`self` and `random` place from self, which a global effect does not bind."""
    command = {"spawn_item": "apple", "position": position, "quantity": 1, "do": []}
    pack = _pack(tmp_path, effects=[_effect("harvest", "global", on_spawn=[command])])

    message = _refusal(pack)

    assert "[COMMAND-ENTITY]" in message, message
    assert f"spawn_item position '{position}' is placed from 'self', which names no entity in a global-scoped effect" in message


@pytest.mark.parametrize("target", ["self", "target", "agent_ref", "item_ref"])
@pytest.mark.parametrize("operation", ["spawn_effect", "interrupt_effect"])
def test_affordance_effect_never_reinterprets_agent_or_item_rows(tmp_path, target, operation):
    pack = _pack(tmp_path, effects=[_effect("signal", "affordance")])
    _edit_yaml(pack / "effects.yaml", lambda doc: doc["effects"]["max_active_effects"].update(affordance=1))
    if target.endswith("_ref"):
        path = pack / "groups.yaml"
        roster = yaml.safe_load(path.read_text())
        agent_members(roster).append(
            dict(
                id="recipient",
                type=target,
                lifetime="episode",
                expression=None,
                bounds=None,
                initial_value=None,
                readable_by=["engine"],
                writable_by=["engine"],
                exposed_to=[],
            )
        )
        path.write_text(yaml.safe_dump(roster, sort_keys=False))
        target = "recipient"
    command = _spawn("signal", target)
    if operation == "interrupt_effect":
        command = dict(interrupt_effect="signal", target=target, which="all", if_absent="ignore")
    _add_to_program(pack, "use", command)
    message = _refusal(pack)
    assert "[EFFECT-SPAWN-TARGET]" in message and "items.yaml:" in message
    assert f"{operation} 'signal' is affordance-scoped" in message
    assert "declaration order" in message


def test_typed_reference_target_is_held_to_the_effect_scope(tmp_path: Path) -> None:
    """An `agent_ref` target expression names an agent; an item-scoped effect cannot attach to it."""
    pack = _pack(tmp_path)
    variables = pack / "groups.yaml"
    payload = yaml.safe_load(variables.read_text())
    agent_members(payload).append(
        {
            "id": "buddy",
            "type": "agent_ref",
            "lifetime": "episode",
            "expression": None,
            "bounds": None,
            "initial_value": None,
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "exposed_to": [],
        }
    )
    variables.write_text(yaml.safe_dump(payload, sort_keys=False))
    items_yaml = _edit_apple(pack, lambda programs: programs["use"].append(_spawn("wear_and_tear", "buddy")))

    message = _refusal(pack)

    assert "[EFFECT-SPAWN-TARGET]" in message, message
    assert f"items.yaml:{_line(items_yaml, 'target: buddy')}" in message, message
    assert "target 'buddy' is an agent_ref" in message, message
    assert 'Write target: "self" to spawn it on the item.' in message, message
