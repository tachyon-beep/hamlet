"""A ``parallel`` group gives every branch the values it was entered with, in any branch order.

Each case is a compiled pack whose custom actions run the group in both branch orders. World 0
starts from the declared values and world 1 seeds ``x`` with 5 first, so a branch that read
another world, or a sibling, would show.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers.command_pack import (
    LEVEL,
    CommandRun,
    compile_pack,
    edit_yaml,
    effect,
    interrupt,
    member,
    modify,
    run_all,
    shorten_run,
    spawn,
    write_command_pack,
)
from townlet.demo import runner as runner_module
from townlet.demo.runner import DemoRunner
from townlet.effects.branch_reads import active_branches
from townlet.training import checkpoint_utils
from townlet.universe import compiled as compiled_module
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.errors import CompilationError
from townlet.vfs import schema_hashes

MEMBERS = [member(name) for name in ("x", "y", "z", "w")]
SEED = [modify("x", "5.0")]
ORDERS = ("AB", "BA")
BUMP_X = modify("x", "x + 1.0")
APPLE = {"spawn_item": "apple", "position": "target", "quantity": 1}


def _actions(branches: Sequence[dict[str, Any]], before: Sequence[dict[str, Any]] = ()) -> dict[str, list[dict[str, Any]]]:
    """The group after ``before``, in both branch orders, and the action that seeds world 1."""
    return {"AB": [*before, {"parallel": list(branches)}], "BA": [*before, {"parallel": list(reversed(branches))}], "SEED": SEED}


def _both_orders(universe: CompiledUniverse, names: Sequence[str], *, setup: Sequence[tuple[str, str]] = ()) -> list[tuple[float, ...]]:
    """Run the group once in two worlds; the rows it left, which both orders must share."""
    rows = []
    for order in ORDERS:
        run = CommandRun(universe, 2)
        for tick in (*setup, ("WAIT", "SEED"), (order, order)):
            run.step(*tick)
        rows.append(run.read(*names))
    assert rows[0] == rows[1]
    return rows[0]


def test_a_copy_reads_the_entry_value_and_a_list_reads_the_earlier_write(tmp_path: Path) -> None:
    pair = [BUMP_X, modify("y", "x")]
    universe = compile_pack(write_command_pack(tmp_path, {**_actions(pair), "LIST": pair}, members=MEMBERS))
    assert _both_orders(universe, ("x", "y")) == [(1.0, 0.0), (6.0, 5.0)]
    assert CommandRun(universe, 2).step("WAIT", "SEED").step("LIST", "LIST").read("x", "y") == [(1.0, 1.0), (6.0, 6.0)]


def test_the_documented_exchange_swaps_two_variables(tmp_path: Path) -> None:
    """The example in ``docs/config-schemas/effects.md``, the one shipped group whose branches read each other's targets."""
    swap = [modify("left", "right"), modify("right", "left")]
    universe = compile_pack(
        write_command_pack(tmp_path, {**_actions(swap), "LIST": swap}, members=[member("left", 3.0), member("right", 7.0), member("x")])
    )
    assert _both_orders(universe, ("left", "right")) == [(7.0, 3.0)] * 2
    assert CommandRun(universe, 2).step("LIST", "WAIT").read("left", "right") == [(7.0, 7.0), (3.0, 7.0)]


COPY = modify("y", "x")
#: The copying branch, the effects it reaches, the actions run first, and what the group leaves in (x, y, z, w).
HOOK_READS: dict[str, tuple[dict, list[dict], tuple, list[tuple[float, ...]]]] = {
    "spawn hook": (spawn("copy"), [effect("copy", on_spawn=[COPY])], (), [(2, 0, 0, 0), (7, 5, 0, 0)]),
    "hook of a hook": (
        spawn("outer"),
        [effect("outer", on_spawn=[spawn("copy")]), effect("copy", on_spawn=[COPY])],
        (),
        [(2, 0, 0, 0), (7, 5, 0, 0)],
    ),
    "interrupt hook of a replacement": (
        spawn("copy"),
        [effect("copy", policy="replace", on_spawn=[modify("z", "z + 1.0")], on_interrupt=[COPY])],
        (("APPLY", "APPLY"),),
        [(2, 0, 1, 0), (7, 5, 1, 0)],
    ),
    "interrupt hook of a merge": (
        spawn("copy"),
        [effect("copy", policy="merge", on_interrupt=[COPY])],
        (("APPLY", "APPLY"),),
        [(2, 0, 0, 0), (7, 5, 0, 0)],
    ),
    "explicit interruption": (
        interrupt("copy"),
        [effect("copy", on_interrupt=[COPY])],
        (("APPLY", "APPLY"),),
        [(2, 0, 0, 0), (7, 5, 0, 0)],
    ),
    "nested group in a hook": (
        spawn("copy"),
        [effect("copy", on_spawn=[COPY, {"parallel": [modify("y", "y + 10.0"), modify("z", "y"), modify("w", "x")]}])],
        (),
        [(2, 10, 0, 0), (7, 15, 5, 5)],
    ),
    "body of a new item": ({**APPLE, "do": [COPY]}, [], (), [(2, 0, 0, 0), (7, 5, 0, 0)]),
}


@pytest.mark.parametrize("name", list(HOOK_READS))
def test_an_immediate_hook_reads_the_entry_value(tmp_path: Path, name: str) -> None:
    """The sibling writes ``x`` twice, so saving its latest value instead of its first would show too."""
    reader, effects, setup, expected = HOOK_READS[name]
    actions = _actions([run_all(BUMP_X, BUMP_X), reader])
    if setup:
        actions["APPLY"] = [spawn(effects[-1]["id"])]
        # APPLY runs its own hooks before the group. Clear what they copied.
        actions["CLEAR"] = [modify("y", "0.0"), modify("z", "0.0")]
        setup = (*setup, ("CLEAR", "CLEAR"))
    universe = compile_pack(write_command_pack(tmp_path, actions, members=MEMBERS, effects=effects))
    assert _both_orders(universe, ("x", "y", "z", "w"), setup=setup) == expected


def test_a_hooks_duration_reads_the_entry_value(tmp_path: Path) -> None:
    timed = effect("timed", duration="where(x < 1.0, 3, 7)")
    universe = compile_pack(write_command_pack(tmp_path, _actions([BUMP_X, spawn("timed")]), members=MEMBERS, effects=[timed]))
    for order in ORDERS:
        run = CommandRun(universe, 2).step("WAIT", "SEED").step(order, order)
        assert [run.env.effect_manager.agent_effects[world][0].duration_total for world in range(2)] == [3, 7]


NAMED = [
    member("doubled", lifetime="tick", expression="x * 2.0"),
    member("quoted", lifetime="tick", expression="doubled + 1.0"),
]
#: Commands before the group, its two branches, and what it leaves in (x, y, z).
BRANCHES: dict[str, tuple[list[dict], list[dict], list[tuple[float, ...]]]] = {
    "named expressions": ([], [BUMP_X, modify("y", "quoted")], [(1, 1, 0), (6, 11, 0)]),
    "reduction": ([], [BUMP_X, modify("y", "mean(x)")], [(1, 0, 0), (6, 5, 0)]),
    "condition": ([], [BUMP_X, {"if": "x >= 1.0", "then": [modify("y", "x")], "else": [modify("y", "-1.0")]}], [(1, -1, 0), (6, 5, 0)]),
    "selector": (
        [],
        [BUMP_X, {"switch": "x", "cases": [{"when": "5.0", "do": [modify("y", "50.0")]}], "default": [modify("y", "x")]}],
        [(1, 0, 0), (6, 50, 0)],
    ),
    "loop body": ([], [BUMP_X, {"for_each": "all_agents", "do": [modify("y", "x")]}], [(1, 0, 0), (6, 5, 0)]),
    "sample parameters": (
        [],
        [BUMP_X, {"sample": "uniform", "params": {"min": "x", "max": "x"}, "store_in": "y"}],
        [(1, 0, 0), (6, 5, 0)],
    ),
    "sample result": (
        [],
        [{"sample": "uniform", "params": {"min": 8.0, "max": 8.0}, "store_in": "x"}, modify("y", "x")],
        [(8, 0, 0), (8, 5, 0)],
    ),
    "let before the group": ([{"let": "seen", "value": "x + 1.0"}], [BUMP_X, modify("y", "seen + x")], [(1, 1, 0), (6, 11, 0)]),
    "let inside a branch": (
        [],
        [BUMP_X, run_all({"let": "seen", "value": "x + 1.0"}, modify("y", "seen + x"))],
        [(1, 1, 0), (6, 11, 0)],
    ),
    "a write only one world makes": (
        [],
        [{"if": "x > 1.0", "then": [BUMP_X], "else": []}, {"if": "x > 5.0", "then": [modify("y", "99.0")], "else": [modify("y", "x")]}],
        [(0, 0, 0), (6, 5, 0)],
    ),
    "a branch sees its own writes": ([], [run_all(BUMP_X, modify("y", "x")), modify("z", "x")], [(1, 1, 0), (6, 6, 5)]),
    "a nested group after a write": (
        [],
        [run_all(BUMP_X, {"parallel": [BUMP_X, modify("y", "x")]}), modify("z", "x")],
        [(2, 1, 0), (7, 6, 5)],
    ),
    "a nested group's first write": ([], [{"parallel": [BUMP_X, modify("y", "x")]}, modify("z", "x")], [(1, 0, 0), (6, 5, 5)]),
}


@pytest.mark.parametrize("name", list(BRANCHES))
def test_every_kind_of_read_sees_the_groups_entry(tmp_path: Path, name: str) -> None:
    before, branches, expected = BRANCHES[name]
    universe = compile_pack(write_command_pack(tmp_path, _actions(branches, before), members=[*MEMBERS, *NAMED]))
    assert _both_orders(universe, ("x", "y", "z")) == expected


ITEM_MEMBERS = [member("wear"), member("note")]
COPY_WEAR = effect("copy_wear", scope="item", on_spawn=[modify("item.note", "item.wear + x")])


def test_an_item_hook_reads_the_entry_value_of_its_own_item(tmp_path: Path) -> None:
    group = [modify("item.wear", "item.wear + 7.0"), spawn("copy_wear")]
    actions = _actions([])
    for order, branches in zip(ORDERS, (group, group[::-1]), strict=True):
        actions[order] = [{**APPLE, "quantity": 2, "do": [{"parallel": branches}]}]
    universe = compile_pack(write_command_pack(tmp_path, actions, members=MEMBERS, item_members=ITEM_MEMBERS, effects=[COPY_WEAR]))
    for order in ORDERS:
        run = CommandRun(universe, 2).step("WAIT", "SEED").step(order, order)
        assert [[state for _, _, state in run.items(world, "wear", "note")[-2:]] for world in range(2)] == [
            [(7.0, 0.0)] * 2,
            [(7.0, 5.0)] * 2,
        ]


def test_an_item_in_a_reused_row_is_not_mistaken_for_the_one_that_left(tmp_path: Path) -> None:
    """The program's own item leaves mid-loop and a new item takes its row. Inside the group both
    branches and the hook must agree that ``item.wear`` is the new item's."""
    group = [modify("item.wear", "7.0"), spawn("copy_wear")]
    held = [{"insert": "item", "into": "bag", "slot": None}, {"for_each": "all_agents", "do": [{"attach": "item", "to": "target"}]}]
    outcomes = []
    for order, branches in zip(ORDERS, (group, group[::-1]), strict=True):
        pack = write_command_pack(
            tmp_path / order,
            {"FILL": [{**APPLE, "quantity": 2, "do": held}]},
            members=MEMBERS,
            item_members=ITEM_MEMBERS,
            effects=[COPY_WEAR],
        )
        replace_self = {
            "if": "item.wear > 0.0",
            "then": [{"remove_item": "item"}],
            "else": [{**APPLE, "do": [{"parallel": branches}]}],
        }
        program = [modify("item.wear", "1.0"), {"for_each": "bag", "do": [replace_self]}]
        edit_yaml(pack / "items.yaml", lambda document, use=program: document["items"]["item_types"][0]["programs"].update(use=use))
        run = CommandRun(compile_pack(pack), 2).step("FILL", "FILL")
        rows = [run.items(world)[-2][1] for world in range(2)]
        run.step("USE_SLOT_0", "USE_SLOT_0")
        created = [run.items(world, "wear", "note")[-1] for world in range(2)]
        assert [row for _, row, _ in created] == rows
        outcomes.append([state for _, _, state in created])
    assert outcomes == [[(7.0, 0.0)] * 2] * 2


def test_a_refusal_inside_a_group_leaves_no_entry_values_behind(tmp_path: Path) -> None:
    missing = interrupt("absent", if_absent="error")
    actions = {"FAIL": [{"parallel": [BUMP_X, run_all(modify("y", "x"), missing)]}], "LIST": [BUMP_X, modify("y", "x")], "SEED": SEED}
    universe = compile_pack(write_command_pack(tmp_path, actions, members=MEMBERS, effects=[effect("absent")]))
    with pytest.raises(ValueError, match="found no live instance"):
        CommandRun(universe, 2).step("WAIT", "FAIL")
    assert active_branches.get(()) == ()
    assert CommandRun(universe, 2).step("WAIT", "SEED").step("LIST", "LIST").read("x", "y") == [(1.0, 1.0), (6.0, 6.0)]


SET_X = modify("x", "2.0")
INSERT = {"insert": "item", "into": "bag", "slot": None}
#: Two branches that collide, the effects they reach, and the path each one takes to the collision.
COLLISIONS: dict[str, tuple[list[dict], list[dict], tuple[str, str]]] = {
    "direct": ([BUMP_X, SET_X], [], ("modify", "modify")),
    "nested": (
        [BUMP_X, {"parallel": [modify("y", "1.0"), {"if": "y > 0.0", "then": [], "else": [SET_X]}]}],
        [],
        ("modify", "parallel.parallel[1].if.else[0].modify"),
    ),
    "sample": (
        [BUMP_X, {"sample": "uniform", "params": {"min": 0.0, "max": 1.0}, "store_in": "x"}],
        [],
        ("modify", "sample"),
    ),
    "spawn hook": (
        [BUMP_X, spawn("a")],
        [effect("a", on_spawn=[{"if": "y > 1.0", "then": [SET_X], "else": []}])],
        ("modify", "spawn_effect(a).on_spawn[0].if.then[0].modify"),
    ),
    "hook of a hook": (
        [BUMP_X, spawn("a")],
        [effect("a", on_spawn=[spawn("b")]), effect("b", on_spawn=[SET_X])],
        ("modify", "spawn_effect(a).on_spawn[0].spawn_effect(b).on_spawn[0].modify"),
    ),
    "replacement hook": (
        [BUMP_X, spawn("a")],
        [effect("a", policy="replace", on_interrupt=[SET_X])],
        ("modify", "spawn_effect(a).on_interrupt[0].modify"),
    ),
    "interruption": (
        [BUMP_X, interrupt("a")],
        [effect("a", on_interrupt=[SET_X])],
        ("modify", "interrupt_effect(a).on_interrupt[0].modify"),
    ),
    "body of a new item": ([BUMP_X, {**APPLE, "do": [SET_X]}], [], ("modify", "spawn_item.do[0].modify")),
    "effect admissions": ([spawn("a"), spawn("b")], [effect("a"), effect("b")], ("spawn_effect(a)", "spawn_effect(b)")),
    "effect identities": (
        [spawn("a"), spawn("b")],
        [effect("a"), effect("b", scope="global")],
        ("spawn_effect(a)", "spawn_effect(b)"),
    ),
    "a slot freed for a sibling": ([interrupt("a"), spawn("b")], [effect("a"), effect("b")], ("interrupt_effect(a)", "spawn_effect(b)")),
    "a row filled for a sibling": (
        [{**APPLE, "do": []}, spawn("a", target="row")],
        [effect("a", scope="item")],
        ("spawn_item", "spawn_effect(a)"),
    ),
    "item admissions": ([{**APPLE, "do": []}, {**APPLE, "spawn_item": "coin", "do": []}], [], ("spawn_item", "spawn_item")),
    "membership": (
        [{**APPLE, "do": [INSERT]}, {"if": "count(bag) > 0", "then": [modify("y", "1.0")], "else": []}],
        [],
        ("spawn_item.do[0].insert", "if"),
    ),
}


@pytest.mark.parametrize("name", list(COLLISIONS))
def test_a_collision_is_refused_naming_both_paths(tmp_path: Path, name: str) -> None:
    branches, effects, routes = COLLISIONS[name]
    for order in ORDERS:
        placed = list(zip(branches, routes, strict=True))[:: 1 if order == "AB" else -1]
        actions = {"RUN": [{"parallel": [branch for branch, _ in placed]}]}
        pack = write_command_pack(tmp_path / order, actions, members=[*MEMBERS, member("row", 0, type="int")], effects=effects)
        with pytest.raises(CompilationError) as refused:
            compile_pack(pack)
        (issue,) = refused.value.issues
        for index, (_, route) in enumerate(placed):
            assert f"parallel[{index}].{route}" in issue.message
        lines = (pack / "actions.yaml").read_text().splitlines()
        group_line = next(number for number, line in enumerate(lines, start=1) if line.strip() == "- parallel:")
        assert str(issue.location).endswith(f"actions.yaml:{group_line}")


def test_removing_the_bound_item_beside_its_reader_is_refused(tmp_path: Path) -> None:
    group = {"parallel": [{"remove_item": "item"}, modify("y", "item.condition")]}
    with pytest.raises(CompilationError, match=r"parallel\[1\]\.modify depends on item lifetime changed by parallel\[0\]\.remove_item"):
        compile_pack(write_command_pack(tmp_path, {"RUN": [{**APPLE, "do": [group]}]}, members=MEMBERS))


def test_a_collision_is_refused_again_when_an_artifact_is_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = write_command_pack(
        tmp_path, {"RUN": [{"parallel": [BUMP_X, spawn("a")]}]}, members=MEMBERS, effects=[effect("a", on_spawn=[SET_X])]
    )
    with monkeypatch.context() as unchecked:
        unchecked.setattr("townlet.effects.compiler.parallel_reads", lambda branches, *_: ((),) * len(branches))
        payload = compile_pack(pack).to_dict()
    with pytest.raises(CompilationError) as refused:
        CompiledUniverse.from_dict(payload)
    assert "parallel[0].modify and parallel[1].spawn_effect(a).on_spawn[0].modify" in str(refused.value)


def _drawing(tmp_path: Path, branches: list[dict[str, Any]], after: list[dict[str, Any]]) -> list[CompiledUniverse]:
    """The same action with its branches in either order. A draw is named by its action, so one pack cannot hold both."""
    return [
        compile_pack(write_command_pack(tmp_path / order, {"RUN": [{"parallel": listed}, *after], "SEED": SEED}, members=MEMBERS))
        for order, listed in zip(ORDERS, (branches, branches[::-1]), strict=True)
    ]


def test_bids_drawn_in_branches_are_resolved_once_after_the_group(tmp_path: Path) -> None:
    """Each branch draws the same expression, so numbering the draws by position would swap the bids."""

    def bid(target: str) -> dict[str, Any]:
        return run_all({"let": "offer", "value": "uniform()"}, modify(target, "offer + x"))

    universes = _drawing(tmp_path, [bid("y"), bid("z")], [modify("w", "where(y >= z, 1.0, 2.0)")])
    rows, reversed_rows = (CommandRun(universe, 2).step("WAIT", "SEED").step("RUN", "RUN").read("y", "z", "w") for universe in universes)
    assert rows == reversed_rows
    for world, (left, right, winner) in enumerate(rows):
        assert left != right
        assert winner == (1.0 if left >= right else 2.0)
        assert min(left, right) >= 5.0 * world
    assert rows[0][0] != pytest.approx(rows[1][0] - 5.0)


def test_equal_random_conditions_keep_their_branch_in_either_order(tmp_path: Path) -> None:
    def toss(target: str) -> dict[str, Any]:
        return {"if": "uniform() < 0.5", "then": [modify(target, f"{target} * 2.0 + 1.0")], "else": [modify(target, f"{target} * 2.0")]}

    histories = []
    for universe in _drawing(tmp_path, [toss("y"), toss("z")], []):
        run = CommandRun(universe, 2)
        for _ in range(8):
            run.step("RUN", "RUN")
        histories.append(run.read("y", "z"))
    assert histories[0] == histories[1]
    assert len({value for row in histories[0] for value in row}) == 4


# --- what an artifact and a checkpoint carry --------------------------------------------------


def _groups(payload: Any) -> list[dict[str, Any]]:
    """Every stored ``parallel`` command, wherever the artifact keeps it."""
    children = list(payload.values()) if isinstance(payload, dict) else payload if isinstance(payload, list | tuple) else []
    found = [payload] if isinstance(payload, dict) and payload.get("parallel_commands") else []
    for child in children:
        found.extend(_groups(child))
    return found


@pytest.fixture
def copying_pack(tmp_path: Path) -> Path:
    branches = [BUMP_X, spawn("copy")]
    return write_command_pack(tmp_path, _actions(branches), members=MEMBERS, effects=[effect("copy", on_spawn=[COPY])])


def test_branch_reads_are_rebuilt_on_load(copying_pack: Path) -> None:
    fresh = compile_pack(copying_pack)
    payload = fresh.to_dict()
    assert _groups(payload)
    assert "parallel_reads" not in repr(payload)
    loaded = CompiledUniverse.from_dict(payload)
    for universe in (fresh, loaded):
        programs = universe.get_level(LEVEL).interactions.custom_actions
        assert [programs[order][0].parallel_reads for order in ORDERS] == [((), ("x",)), (("x",), ())]
        assert _both_orders(universe, ("x", "y")) == [(1.0, 0.0), (6.0, 5.0)]


def test_an_artifact_supplying_branch_reads_is_refused(copying_pack: Path) -> None:
    payload = compile_pack(copying_pack).to_dict()
    for group in _groups(payload):
        group["parallel_reads"] = [[], []]
    with pytest.raises(ValueError, match="unknown fields.*parallel_reads"):
        CompiledUniverse.from_dict(payload)


def _use_earlier_semantics(patch: pytest.MonkeyPatch, semantics: str = "consumer-snapshot-v1") -> None:
    for module in (schema_hashes, checkpoint_utils):
        patch.setattr(module, "EXPRESSION_SEMANTICS_VERSION", semantics)


def test_an_artifact_from_before_the_change_is_refused_naming_the_semantics(copying_pack: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as earlier:
        _use_earlier_semantics(earlier)
        earlier.setattr(compiled_module, "COMPILED_SCHEMA_VERSION", "1.98")
        payload = compile_pack(copying_pack).to_dict()
    with pytest.raises(ValueError, match="schema mismatch.*1.98.*Expression semantics.*consumer-snapshot-v2.*`parallel` branch"):
        CompiledUniverse.from_dict(payload)


def test_the_selected_level_identity_gate_names_both_semantics(copying_pack: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Live inference and transfer use this gate too. The declarations agree and only their meaning moved."""

    def stamped(universe: CompiledUniverse) -> dict[str, Any]:
        checkpoint: dict[str, Any] = {"version": checkpoint_utils.CHECKPOINT_FORMAT_VERSION}
        checkpoint_utils.attach_universe_metadata(checkpoint, universe, LEVEL)
        return checkpoint

    with monkeypatch.context() as earlier:
        _use_earlier_semantics(earlier)
        prior = stamped(compile_pack(copying_pack))
    universe = compile_pack(copying_pack)
    current = stamped(universe)
    assert {key for key, value in current.items() if prior[key] != value} == {"vfs_hash", "expression_semantics"}
    assert checkpoint_utils.assert_checkpoint_identity(current, universe, LEVEL)
    with pytest.raises(ValueError, match="expression semantics 'consumer-snapshot-v1'.*Expected 'consumer-snapshot-v2'"):
        checkpoint_utils.assert_checkpoint_identity(prior, universe, LEVEL)


@pytest.mark.parametrize("checkpoint_format", ["current", "39"])
def test_a_run_trained_under_earlier_semantics_cannot_resume(
    copying_pack: Path, monkeypatch: pytest.MonkeyPatch, checkpoint_format: str
) -> None:
    """The runner saves and resumes for real. Format 39 is the one that the earlier semantics were saved in."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    shorten_run(copying_pack, worlds=2, time_limit=4)

    def train(episodes: int) -> None:
        root = copying_pack.parent
        with DemoRunner(copying_pack, root / "metrics.db", root / "models", level_name=LEVEL, max_episodes=episodes) as runner:
            runner.run()

    with monkeypatch.context() as earlier:
        _use_earlier_semantics(earlier)
        if checkpoint_format == "39":
            for module in (checkpoint_utils, runner_module):
                earlier.setattr(module, "CHECKPOINT_FORMAT_VERSION", 39)
        train(1)
    reason = "Unsupported checkpoint version: 39" if checkpoint_format == "39" else "Checkpoint expression semantics"
    with pytest.raises(ValueError, match=f"(?s){reason}.*'consumer-snapshot-v1'.*Expected 'consumer-snapshot-v2'"):
        train(2)
