"""Active effects tick oldest first within each scope of a world, whichever subjects they are attached to."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.test_townlet.helpers.command_pack import (
    LEVEL,
    CommandRun,
    compile_pack,
    edit_yaml,
    effect,
    interrupt,
    member,
    modify,
    spawn,
    write_command_pack,
)
from townlet.config.effects_config import EFFECT_SEMANTICS_VERSION
from townlet.effects.admission import EffectAdmissionSnapshot
from townlet.training import checkpoint_utils
from townlet.universe import families
from townlet.universe.behavior_check import _bitwise
from townlet.universe.compiled import CompiledUniverse

REFERENCE = Path(__file__).resolve().parents[3] / "docs" / "config-schemas" / "effects.md"
ADD = modify("total", "total + 10.0")
DOUBLE = modify("total", "(total + 1.0) * 2.0")


def build(root: Path, actions: Mapping[str, Sequence[dict[str, Any]]], effects: Sequence[dict[str, Any]], *, budget: int = 4) -> CommandRun:
    """Two worlds whose commands can write the global ``total`` and mark their coins."""
    for definition in effects:
        if definition["scope"] == "affordance":
            definition["subject_disclosure"] = None
    actions = {"PASS": [], **actions}
    pack = write_command_pack(root, actions, members=[member("score")], item_members=[member("mark")], effects=effects)
    edit_yaml(pack / "variables.yaml", lambda document: document["variables"]["declarations"].extend([member("total"), member("seen")]))
    edit_yaml(pack / "variables.yaml", lambda document: document["variables"]["declarations"].append(member("offer", 0, type="int")))
    edit_yaml(
        pack / "effects.yaml", lambda document: document["effects"]["max_active_effects"].update({"item": budget, "affordance": budget})
    )
    return CommandRun(compile_pack(pack), worlds=2)


def coin(mark: int, *commands: dict[str, Any]) -> dict[str, Any]:
    """Create a marked coin in the bag. ``commands`` bind it as ``target``."""
    carry = [modify("item.mark", f"{mark}.0"), {"insert": "item", "into": "bag", "slot": None}]
    return {"spawn_item": "coin", "position": "target", "quantity": 1, "do": [*carry, *commands]}


def on_coin(mark: int, *commands: dict[str, Any]) -> dict[str, Any]:
    return {"for_each": "bag", "do": [{"if": f"item.mark == {mark}.0", "then": list(commands), "else": []}]}


def total(run: CommandRun) -> float:
    return run.read("total")[0][0]


@pytest.mark.parametrize(("order", "expected"), [(("add", "double"), 22.0), (("double", "add"), 12.0)])
def test_two_effects_on_one_target_tick_in_creation_order(tmp_path: Path, order: tuple[str, str], expected: float) -> None:
    effects = [effect("add", on_tick=[ADD]), effect("double", on_tick=[DOUBLE])]
    run = build(tmp_path, {"BOTH": [spawn(name) for name in order]}, effects)
    assert run.step("BOTH", "PASS").read("total") == [(expected,), (0.0,)]


def test_the_documented_example_gives_22(tmp_path: Path) -> None:
    section = REFERENCE.read_text().split("\n##### Tick order\n", 1)[1].split("\n---\n", 1)[0]
    definitions, commands = (yaml.safe_load(block.split("\n```", 1)[0]) for block in section.split("```yaml\n")[1:])
    run = build(tmp_path, {"BOTH": commands, "SWAPPED": commands[::-1]}, definitions["effect_definitions"])
    assert run.step("BOTH", "SWAPPED").read("score") == [(22.0,), (12.0,)]


def test_an_effect_that_ended_gives_its_target_no_priority(tmp_path: Path) -> None:
    effects = [
        effect("brief", scope="item", duration=1),
        effect("add", scope="item", on_tick=[ADD]),
        effect("double", scope="item", on_tick=[DOUBLE]),
    ]
    actions = {
        "SETUP": [coin(1, spawn("brief")), coin(2)],
        "BOTH": [on_coin(2, spawn("add")), on_coin(1, spawn("double"))],
    }
    run = build(tmp_path, actions, effects).step("SETUP", "PASS")
    assert not run.env.effect_manager.effects_in_world(0)
    assert total(run.step("BOTH", "PASS")) == 22.0


def test_an_older_effect_that_interrupts_a_newer_one_stops_it_that_tick(tmp_path: Path) -> None:
    effects = [effect("first", on_tick=[interrupt("second")]), effect("second", on_tick=[ADD])]
    run = build(tmp_path, {"BOTH": [spawn("first"), spawn("second")]}, effects)
    assert total(run.step("BOTH", "PASS")) == 0.0


@pytest.mark.parametrize(("policy", "expected"), [("renew", 22.0), ("merge", 22.0), ("replace", 12.0)])
def test_only_a_replacement_loses_its_place(tmp_path: Path, policy: str, expected: float) -> None:
    clear = modify("total", "0.0")
    effects = [effect("add", policy=policy, on_tick=[ADD]), effect("double", on_tick=[DOUBLE])]
    actions = {"BOTH": [spawn("add"), spawn("double")], "AGAIN": [spawn("add"), clear]}
    run = build(tmp_path, actions, effects).step("BOTH", "PASS")
    assert total(run.step("AGAIN", "PASS")) == expected


@pytest.mark.parametrize("target", [1, 2])
def test_an_effect_made_while_its_scope_ticks_waits_for_the_next_tick(tmp_path: Path, target: int) -> None:
    """Also on another subject that had an effect before, which once decided it."""
    effects = [
        effect("brief", scope="item", duration=1),
        effect("maker", scope="item", duration=1, on_tick=[on_coin(target, spawn("add"))]),
        effect("add", scope="item", on_tick=[ADD]),
    ]
    actions = {"SETUP": [coin(1, spawn("brief")), coin(2, spawn("brief"))], "MAKE": [on_coin(1, spawn("maker"))]}
    run = build(tmp_path, actions, effects).step("SETUP", "PASS")
    assert total(run.step("MAKE", "PASS")) == 0.0
    assert [row.effect_id for row in run.env.effect_manager.effects_in_world(0)] == ["add"]
    assert total(run.step("PASS", "PASS")) == 10.0


@pytest.mark.parametrize(
    ("scope", "made", "at_once"),
    [("global", "agent", True), ("agent", "item", True), ("item", "agent", False), ("agent", "global", False)],
)
def test_an_effect_made_for_a_later_scope_ticks_at_once(tmp_path: Path, scope: str, made: str, at_once: bool) -> None:
    make = on_coin(1, spawn("add")) if made == "item" else {"for_each": "all_agents", "do": [spawn("add")]}
    effects = [effect("maker", scope=scope, duration=1, on_tick=[make]), effect("add", scope=made, on_tick=[ADD])]
    start = [coin(1, spawn("maker"))] if scope == "item" else [coin(1), spawn("maker")]
    run = build(tmp_path, {"MAKE": start}, effects)
    assert total(run.step("MAKE", "PASS")) == (10.0 if at_once else 0.0)
    assert total(run.step("PASS", "PASS")) == (20.0 if at_once else 10.0)


def test_scopes_tick_global_agent_item_affordance(tmp_path: Path) -> None:
    """Each effect appends its digit. They are made in the opposite order."""

    def digit(value: int) -> list[dict[str, str]]:
        return [modify("total", f"total * 10.0 + {value}.0")]

    scopes = ("global", "agent", "item", "affordance")
    effects = [effect(f"on_{scope}", scope=scope, on_tick=digit(row)) for row, scope in enumerate(scopes, 1)]
    make = [spawn("on_affordance", "offer"), coin(1, spawn("on_item")), spawn("on_agent"), spawn("on_global")]
    assert total(build(tmp_path, {"ALL": make}, effects).step("ALL", "PASS")) == 1234.0


@pytest.mark.parametrize("reuse", [False, True])
def test_an_effect_whose_item_leaves_during_the_walk_does_not_tick(tmp_path: Path, reuse: bool) -> None:
    """A new item can take the row at once. Its own effect is a new one and waits."""
    refill = [coin(3, spawn("add"))] if reuse else []
    effects = [
        effect("thief", duration=1, scope="item", on_tick=[on_coin(2, {"remove_item": "item"}), *refill]),
        effect("add", scope="item", on_tick=[ADD]),
    ]
    run = build(tmp_path, {"SETUP": [coin(1, spawn("thief")), coin(2, spawn("add"))]}, effects)
    assert total(run.step("SETUP", "PASS")) == 0.0
    assert total(run.step("PASS", "PASS")) == (10.0 if reuse else 0.0)


def test_siblings_that_end_together_each_tick_and_leave_once(tmp_path: Path) -> None:
    mark = {"duration": 2, "scope": "item", "policy": "stack"}
    effects = [
        effect("add", on_tick=[ADD], **mark),
        {**effect("double", on_tick=[DOUBLE], **mark), "on_despawn": [modify("seen", "seen + 1.0")]},
    ]
    make = [coin(1), coin(2), *(on_coin(row, spawn(name)) for row, name in ((1, "add"), (2, "double"), (2, "add"), (1, "double")))]
    run = build(tmp_path, {"SETUP": make}, effects).step("SETUP", "PASS")
    assert total(run) == 66.0
    assert total(run.step("PASS", "PASS")) == 330.0
    assert run.read("seen")[0] == (2.0,) and not run.env.effect_manager.effects_in_world(0)
    assert total(run.step("PASS", "PASS")) == 330.0


def test_another_worlds_effects_change_nothing_here(tmp_path: Path) -> None:
    draw = modify("total", "total + uniform()")
    effects = [
        effect("add", scope="item", policy="stack", on_tick=[ADD, draw]),
        effect("double", scope="item", policy="replace", on_tick=[DOUBLE, draw]),
        effect("drain", on_tick=[modify("score", "score + total * uniform()"), {"delay": "0", "do": [draw]}]),
    ]
    actions = {
        "SETUP": [coin(1, spawn("double")), coin(2, spawn("add"))],
        "MORE": [spawn("drain"), on_coin(1, spawn("add")), on_coin(2, spawn("double"))],
        "DROP": [on_coin(1, {"remove_item": "item"}), coin(1, spawn("double"))],
    }
    traces = []
    for row, other in enumerate((["PASS"] * 6, ["MORE", "SETUP", "MORE", "DROP", "MORE", "DROP"])):
        run = build(tmp_path / str(row), actions, effects)
        trace = []
        for there, here in zip(other, ["SETUP", "PASS", "MORE", "MORE", "DROP", "PASS"], strict=True):
            run.step(there, here)
            env = run.env
            state = [effect for effect in env.effect_manager.effects_in_world(1)]
            streams = env.command_streams
            trace.append((run.read("total", "score")[1], run.items(1, "mark"), _bitwise(state), _bitwise(streams.world_rngs[1])))
            trace.append((_bitwise(streams.cursors[1]), env.effect_records_for_lane(1)))
        assert trace[-2][0][0] > 0.0
        traces.append(trace)
    assert traces[0] == traces[1]


def test_a_rolled_back_cascade_leaves_the_order_as_it_was(tmp_path: Path) -> None:
    effects = [effect("add", scope="item", on_tick=[ADD]), effect("double", scope="item", on_tick=[DOUBLE])]
    actions = {"SETUP": [coin(1), coin(2, spawn("add")), on_coin(1, spawn("double"))]}
    run = build(tmp_path, actions, effects).step("SETUP", "PASS")
    env, manager = run.env, run.env.effect_manager
    older, newer = sorted(manager.effects_in_world(0), key=lambda effect: effect.instance_id)
    snapshot = EffectAdmissionSnapshot.capture(manager=manager, registry=env.vfs_registry, item_manager=env.item_manager)
    manager.discard_item_effects(older.target_entity_id)
    manager.spawn_effect(
        "add", newer.target_entity_id, 1.0, 1, vfs_registry=env.vfs_registry, item_manager=env.item_manager, substrate=env.substrate
    )
    snapshot.restore()
    assert manager.is_active(older) and manager.is_active(newer)
    assert total(run) == 22.0
    assert total(run.step("PASS", "PASS")) == 66.0


# ---------------------------------------------------------------------------------- identity


def _under(monkeypatch: pytest.MonkeyPatch, pack: Path, semantics: str | None) -> CompiledUniverse:
    """The pack as an engine with other effect semantics compiles it. ``None`` had no version."""
    changed = tuple(replace(family, semantics=semantics) if family.key == "effects" else family for family in families.FAMILIES)
    with monkeypatch.context() as other:
        other.setattr(families, "FAMILIES", changed)
        return compile_pack(pack)


def _stamped(universe: CompiledUniverse) -> dict[str, Any]:
    checkpoint: dict[str, Any] = {"version": checkpoint_utils.CHECKPOINT_FORMAT_VERSION}
    checkpoint_utils.attach_universe_metadata(checkpoint, universe, LEVEL)
    return checkpoint


@pytest.mark.parametrize("semantics", [None, "earlier"])
def test_a_save_from_other_effect_semantics_does_not_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, semantics: str | None) -> None:
    """The declarations agree and only their meaning moved, so one family hash and its gates tell them apart."""
    pack = write_command_pack(tmp_path, {})
    prior, current = _under(monkeypatch, pack, semantics), compile_pack(pack)
    checkpoint, now = _stamped(prior), _stamped(current)
    assert {key for key, value in now.items() if checkpoint[key] != value} == {"effects_hash"}
    assert checkpoint_utils.assert_checkpoint_identity(now, current, LEVEL)
    with pytest.raises(ValueError, match=f"effects_hash mismatch.*how it runs.*{EFFECT_SEMANTICS_VERSION}"):
        checkpoint_utils.assert_checkpoint_identity(checkpoint, current, LEVEL)
    with pytest.raises(ValueError, match=f"Unsupported checkpoint version.*\\n.*{EFFECT_SEMANTICS_VERSION}"):
        checkpoint_utils.assert_checkpoint_identity(checkpoint | {"version": 0}, current, LEVEL)
    with pytest.raises(ValueError, match="effects_hash.*disagrees"):
        CompiledUniverse.from_dict(prior.to_dict())
    with pytest.raises(ValueError, match=f"schema mismatch.*{EFFECT_SEMANTICS_VERSION}"):
        CompiledUniverse.from_dict(current.to_dict() | {"compiled_schema_version": "earlier"})


def test_a_save_of_a_pack_without_effects_still_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty catalog has no order to change."""

    def empty(document: dict[str, Any]) -> None:
        document["effects"]["effect_definitions"] = []
        del document["effects"]["max_active_effects"]

    pack = write_command_pack(tmp_path, {})
    edit_yaml(pack / "effects.yaml", empty)
    prior, current = _under(monkeypatch, pack, None), compile_pack(pack)
    assert _stamped(prior) == _stamped(current) and current.effects_hash is not None
    assert checkpoint_utils.assert_checkpoint_identity(_stamped(prior), current, LEVEL)
