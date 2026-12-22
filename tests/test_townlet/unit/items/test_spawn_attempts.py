"""Which worlds an appearance rule tries in, when it tries again, how many objects it asks for and what it draws.

Every pack below is the smoke pack with its own appearance rules. FLASH creates a coin that departs at
once, so one step starts the coin rule's replacement clock without a level-start batch.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers.command_pack import LEVEL, compile_pack, edit_yaml, member, modify, write_command_pack
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.config.items_config import SPAWN_SEMANTICS_VERSION
from townlet.items.manager import SpawnPredicateReads
from townlet.training import checkpoint_utils
from townlet.universe import compiled as compiled_module
from townlet.universe import families
from townlet.universe.compiled import CompiledUniverse
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.evaluator import FoldedEvaluator
from townlet.world.expression.frame import Frame

PERIODIC = {"type": "periodic", "period": 5}
NORMAL = {"type": "normal", "mean": 4.0, "std_dev": 1.0}
POISSON = {"type": "poisson", "rate": 10.0}
RANDOM = {"mode": "random"}
CORNER = {"mode": "fixed", "fixed_positions": [[0, 0]]}
RATIO = "1.0 / divisor > 0.5"

MEMBERS = (member("divisor", 1.0), member("open", 1.0))


def _make(item: str, *then: dict[str, Any]) -> dict[str, Any]:
    return {"spawn_item": item, "position": "target", "quantity": 1, "do": list(then)}


ACTIONS = {
    "FLASH": [_make("coin", {"remove_item": "item"})],
    "MAKE": [_make("coin")],
    "BREAK": [modify("divisor", "0.0")],
    "MEND": [modify("divisor", "1.0")],
    "OPEN": [modify("open", "1.0")],
    "SHUT": [modify("open", "0.0")],
    "DIE": [modify("energy", "0.0")],
}


def rule(item: str = "coin", **changes: Any) -> dict[str, Any]:
    declared = {"item_type": item, "spawn_count": 0, "placement": RANDOM, "schedule": PERIODIC, "max_total": None, "when": None}
    assert changes.keys() <= declared.keys()
    return declared | changes


def pack_with(
    root: Path,
    *rules: dict[str, Any],
    start: dict[str, float] | None = None,
    catalog: Callable[[dict[str, Any]], None] | None = None,
    capacity: int | None = None,
) -> Path:
    """The smoke pack with only these rules, optional member values at reset and an optional coin group limit."""
    members = [row | {"initial_value": (start or {}).get(row["id"], row["initial_value"])} for row in MEMBERS]
    pack = write_command_pack(root, ACTIONS, members=members)
    edit_yaml(pack / "levels" / LEVEL / "items.yaml", lambda document: document["items_appearance"].update(items=list(rules)))
    if catalog is not None:
        edit_yaml(pack / "items.yaml", lambda document: catalog({item["id"]: item for item in document["items"]["item_types"]}))
    if capacity is not None:

        def limit(document):
            next(group for group in document["groups"]["groups"] if group["name"] == "coin")["capacity"] = capacity

        edit_yaml(pack / "groups.yaml", limit)
    return pack


class Worlds:
    """Named worlds stepped together, each by its own action."""

    def __init__(self, universe: CompiledUniverse, *names: str) -> None:
        self.names = names
        self.env, self._step = start_vector_action_episode(universe, level=LEVEL, worlds=names)
        self.manager = self.env.item_manager

    def step(self, **actions: str) -> Any:
        chosen = [self.env.action_ids[actions.get(name, "WAIT")] for name in self.names]
        return self._step(torch.tensor(chosen, dtype=torch.long))

    def until(self, tick: int) -> None:
        while self.env.global_tick < tick:
            self.step()

    def state(self, name: str) -> Any:
        return self.manager.worlds[self.names.index(name)]

    def stream(self, name: str) -> list[int]:
        """The world's item stream position: equal positions give equal later draws."""
        return self.manager.world_rngs[self.names.index(name)].get_state().tolist()

    def coins(self, name: str) -> list[tuple[int, tuple[Any, ...]]]:
        """Each live coin's creation tick and cell, in creation order."""
        return [(c.spawn_tick, c.position) for c in self.manager.items_in_world(self.names.index(name)) if c.item_type == "coin"]

    def snapshot(self, name: str) -> tuple[Any, ...]:
        state, row = self.state(name), self.names.index(name)
        items = [(i.item_type, i.position, i.spawn_tick, i.instance_id // len(self.names)) for i in self.manager.items_in_world(row)]
        return items, dict(state.respawn_timers), dict(state.rule_spawn_counts), dict(state.capacity_refusals), self.stream(name)


def _script_admission(monkeypatch: pytest.MonkeyPatch, draws: dict[Any, list[float]]) -> list[tuple[Any, float]]:
    """Replace each world's admission value by the next scripted one, still advancing its generator, and log the use."""
    real, used = torch.rand, []

    def rand(*size: Any, **options: Any) -> torch.Tensor:
        drawn = real(*size, **options)
        generator = options.get("generator")
        if generator not in draws or drawn.ndim:
            return drawn
        value = draws[generator].pop(0)
        used.append((generator, value))
        return torch.full_like(drawn, value)

    monkeypatch.setattr(torch, "rand", rand)
    return used


# ------------------------------------------------------------------ only attempted worlds consult the predicate


@pytest.mark.parametrize("lanes", [("a", "b"), ("b", "a")], ids=["a-first", "b-first"])
def test_a_neighbour_waiting_on_its_deadline_cannot_fail_this_world(tmp_path: Path, lanes: tuple[str, str]) -> None:
    """World a is due at 5 with a valid divisor. World b divides by zero and is due at 6."""
    universe = compile_pack(pack_with(tmp_path, rule(when=RATIO)))
    alone, beside = Worlds(universe, "a"), Worlds(universe, *lanes)
    for run in (alone, beside):
        run.step(a="FLASH", b="BREAK")
        run.step(b="FLASH")
        run.until(5)
    assert alone.coins("a") and alone.coins("a")[0][0] == 5
    assert beside.snapshot("a") == alone.snapshot("a")
    assert beside.state("b").respawn_timers == {"coin": 6}
    with pytest.raises(ExpressionDomainError, match=rf"spawn predicate for coin at tick 6.*worlds \({lanes.index('b')},\)"):
        beside.step()


@pytest.mark.parametrize("lanes", [("a", "b"), ("b", "a")], ids=["valid-first", "invalid-first"])
def test_an_invalid_row_stays_an_error_after_another_row_was_consulted(tmp_path: Path, lanes: tuple[str, str]) -> None:
    run = Worlds(compile_pack(pack_with(tmp_path, rule(when=RATIO))), *lanes)
    run.step(a="FLASH", b="FLASH")
    run.step(b="BREAK")
    run.until(4)
    with pytest.raises(ExpressionDomainError, match=rf"spawn predicate for coin at tick 5.*worlds \({lanes.index('b')},\)"):
        run.step()


@pytest.mark.parametrize("lanes", [("a", "b"), ("b", "a")], ids=["a-first", "b-first"])
def test_a_world_whose_deferred_batch_is_placed_no_longer_consults(tmp_path: Path, lanes: tuple[str, str]) -> None:
    """The window opens at 2. World b places then and breaks its divisor. World a stays shut until 4."""
    window = {"type": "time_window", "start_tick": 2, "end_tick": 6}
    pack = pack_with(tmp_path, rule(spawn_count=2, schedule=window, when="open / divisor > 0.5"))
    universe = compile_pack(pack)
    alone, beside = Worlds(universe, "a"), Worlds(universe, *lanes)
    for run in (alone, beside):
        run.step(a="SHUT")
        run.step()
        run.step(b="BREAK")
        run.step(a="OPEN")
    assert [tick for tick, _ in beside.coins("b")] == [2, 2]
    assert [tick for tick, _ in alone.coins("a")] == [4, 4]
    assert beside.snapshot("a") == alone.snapshot("a")


@pytest.mark.parametrize("lanes", [("a", "b"), ("b", "a")], ids=["a-first", "b-first"])
def test_an_exhausted_script_consumes_its_events_without_its_predicate(tmp_path: Path, lanes: tuple[str, str]) -> None:
    """World b spends its one success on the first event and then breaks its divisor. World a drops the first event."""
    script = {"mode": "scripted", "script": [{"tick": 2, "position": [0, 0]}, {"tick": 4, "position": [1, 0]}]}
    universe = compile_pack(pack_with(tmp_path, rule(placement=script, schedule=None, max_total=1, when="open / divisor > 0.5")))
    alone, beside = Worlds(universe, "a"), Worlds(universe, *lanes)
    for run in (alone, beside):
        run.step(a="SHUT")
        run.step()
        run.step(a="OPEN", b="BREAK")
        run.step()
    assert beside.coins("b") == [(2, (0, 0))]
    assert alone.coins("a") == [(4, (1, 0))]
    assert beside.snapshot("a") == alone.snapshot("a")
    assert set(beside.state("b").script_cursor.values()) == {2}


def test_two_script_events_on_one_tick_share_the_last_success(tmp_path: Path) -> None:
    script = {"mode": "scripted", "script": [{"tick": 2, "position": [0, 0]}, {"tick": 2, "position": [1, 0]}]}
    run = Worlds(compile_pack(pack_with(tmp_path, rule(placement=script, schedule=None, max_total=1))), "a")
    run.until(3)
    assert run.coins("a") == [(2, (0, 0))] and run.state("a").rule_spawn_counts == {"rule_0_coin": 1}


@pytest.mark.parametrize("lanes", [("a", "b"), ("b", "a")], ids=["a-first", "b-first"])
def test_a_world_that_loses_its_admission_draw_does_not_consult(
    tmp_path: Path, lanes: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Worlds(compile_pack(pack_with(tmp_path, rule(when=RATIO, schedule={"type": "poisson", "rate": 1.0}))), *lanes)
    streams = {name: run.manager.world_rngs[lanes.index(name)] for name in lanes}
    _script_admission(monkeypatch, {streams["a"]: [0.0], streams["b"]: [0.99]})
    run.step(b="BREAK")
    run.step(a="FLASH", b="FLASH")
    assert [tick for tick, _ in run.coins("a")] == [2] and run.state("a").respawn_timers == {}
    assert run.coins("b") == [] and run.state("b").respawn_timers == {"coin": 3}


def test_a_lost_admission_draw_hides_an_invalid_row_until_a_draw_is_won(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = Worlds(compile_pack(pack_with(tmp_path, rule(when=RATIO, schedule={"type": "poisson", "rate": 1.0}))), "a", "b")
    a, b = run.manager.world_rngs
    _script_admission(monkeypatch, {a: [0.99, 0.0], b: [0.99, 0.0]})
    run.step(b="BREAK")
    run.step(a="FLASH", b="FLASH")  # Both lose at tick 2.
    assert run.state("b").respawn_timers == {"coin": 3}
    with pytest.raises(ExpressionDomainError, match=r"coin at tick 3.*worlds \(1,\)"):
        run.step()


def test_an_invalid_row_at_reset_fails_only_a_rule_that_places_there(tmp_path: Path) -> None:
    empty = compile_pack(pack_with(tmp_path / "empty", rule(when=RATIO), start={"divisor": 0.0}))
    run = Worlds(empty, "a", "b")
    assert [state.respawn_timers for state in run.manager.worlds] == [{}, {}]
    batch = compile_pack(pack_with(tmp_path / "batch", rule(when=RATIO, spawn_count=1), start={"divisor": 0.0}))
    with pytest.raises(ExpressionDomainError, match=r"spawn predicate for coin at tick 0.*worlds \(0,\)"):
        Worlds(batch, "a", "b")


def test_a_world_keeps_its_replacement_on_the_transition_that_stops_it(tmp_path: Path) -> None:
    """World a stops on the tick its replacement is due. World b stopped earlier, so its due replacement never runs."""
    run = Worlds(compile_pack(pack_with(tmp_path, rule(when=RATIO))), "a", "b")
    run.step(a="FLASH", b="FLASH")
    run.step(b="BREAK")
    run.step(b="DIE")
    run.step()
    assert run.env.dones.tolist() == [False, True]
    frozen = run.snapshot("b")
    assert run.step(a="DIE").dones.tolist() == [True, True]
    assert [tick for tick, _ in run.coins("a")] == [5]
    assert run.snapshot("b") == frozen and run.state("b").respawn_timers == {"coin": 5}


@pytest.mark.parametrize("due", [1, 6], ids=["sparse", "dense"])
def test_one_batched_evaluation_serves_every_world_due_on_a_tick(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, due: int) -> None:
    names = [f"w{index}" for index in range(6)]
    run = Worlds(compile_pack(pack_with(tmp_path, rule(when=RATIO))), *names)
    run.step(**dict.fromkeys(names[:due], "FLASH"))
    predicate = run.env.level.spawn_program.items[0].when_ast
    evaluated: list[int] = []
    real = FoldedEvaluator.evaluate

    def count(self, node):
        if node is predicate:
            evaluated.append(run.env.global_tick)
        return real(self, node)

    monkeypatch.setattr(FoldedEvaluator, "evaluate", count)
    run.until(7)
    assert evaluated == [5]
    assert [len(run.coins(name)) for name in names] == [1] * due + [0] * (6 - due)


def test_spawning_changes_nothing_a_spawn_predicate_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A later world or rule reads the snapshot it would read alone: placing objects writes item storage only."""
    rules = [rule("coin", spawn_count=2), rule("medkit", spawn_count=1), rule("apple", spawn_count=3)]
    run = Worlds(compile_pack(pack_with(tmp_path, *rules)), "a", "b")
    manager = run.manager

    def reads() -> dict[str, Any]:
        registry = run.env.vfs_registry
        served = SpawnPredicateReads.context(frame=Frame(2, ()), registry=registry, device=manager.device).reads
        return {name: value.tolist() for name, (_, value) in served.items()}

    before, spawned, real = reads(), [], manager.spawn_item

    def spawn_item(*args: Any, **options: Any) -> Any:
        item = real(*args, **options)
        spawned.append(item)
        assert reads() == before
        return item

    monkeypatch.setattr(manager, "spawn_item", spawn_item)
    manager.reset_state(run.env.vfs_randomness.context)
    manager.spawn_initial_items(run.env.level.spawn_program, 0)
    for state in manager.worlds:
        state.respawn_timers.update(coin=1, medkit=1, apple=1)
    manager.process_respawns(1, live=torch.tensor([True, True]))
    assert sum(item is not None for item in spawned) == 2 * (6 + 3)


# ------------------------------------------------------------------------------- periodic retries


def _blocked(tmp_path: Path, reason: str) -> tuple[Worlds, dict[int, str]]:
    """A coin departs at tick 0 with period 5. The named obstacle holds at tick 5 and has cleared by tick 7."""
    if reason == "predicate":
        return Worlds(compile_pack(pack_with(tmp_path, rule(when="open > 0.5"))), "a"), {1: "SHUT", 6: "OPEN"}
    if reason == "cooldown":
        return Worlds(compile_pack(pack_with(tmp_path, rule(), catalog=lambda items: items["coin"].update(cooldown=7))), "a"), {}
    # An apple holds the only cell the coin rule names until it expires at tick 7.
    placement = {"fixed": CORNER, "grid": {"mode": "grid", "grid_spacing": 5}}[reason]
    apple = rule("apple", spawn_count=1, placement=CORNER, schedule=None)
    pack = pack_with(tmp_path, apple, rule(placement=placement), catalog=lambda items: items["apple"].update(duration=6))
    return Worlds(compile_pack(pack), "a"), {}


@pytest.mark.parametrize("reason", ["predicate", "cooldown", "fixed", "grid"])
def test_a_refused_periodic_replacement_waits_one_whole_period(tmp_path: Path, reason: str) -> None:
    run, actions = _blocked(tmp_path, reason)
    run.step(a="FLASH")
    deadlines, streams = {}, {}
    for tick in range(1, 10):
        if tick > 1:
            run.step(a=actions.get(tick - 1, "WAIT"))
        deadlines[tick], streams[tick] = run.state("a").respawn_timers.get("coin"), run.stream("a")
    assert deadlines == {tick: 5 if tick < 5 else 10 for tick in range(1, 10)}
    assert all(streams[tick] == streams[5] for tick in range(6, 10))
    run.step()
    assert [tick for tick, _ in run.coins("a")] == [10]
    assert run.state("a").respawn_timers == {}


def test_a_full_group_is_tried_once_per_period(tmp_path: Path) -> None:
    run = Worlds(compile_pack(pack_with(tmp_path, rule(spawn_count=3), capacity=1)), "a")
    # Two of the three candidates at reset were refused. The first coin stays and keeps the group full.
    refusals = [run.state("a").capacity_refusals["coin"]]
    run.state("a").respawn_timers["coin"] = 5
    for _ in range(11):
        run.step()
        refusals.append(run.state("a").capacity_refusals["coin"])
    assert refusals == [2] * 5 + [3] * 5 + [4] * 2
    assert run.state("a").respawn_timers == {"coin": 15}


def test_two_departures_share_the_newest_deadline(tmp_path: Path) -> None:
    run = Worlds(compile_pack(pack_with(tmp_path, rule())), "a", "b")
    run.step(b="FLASH")
    run.step(a="FLASH")
    run.step()
    run.step(a="FLASH")
    assert run.state("a").respawn_timers == {"coin": 8} and run.state("b").respawn_timers == {"coin": 5}
    run.until(9)
    assert [tick for tick, _ in run.coins("a")] == [8] and [tick for tick, _ in run.coins("b")] == [5]


def test_a_refused_normal_replacement_draws_one_new_delay(tmp_path: Path) -> None:
    pack = pack_with(tmp_path, rule(schedule=NORMAL, when="open > 0.5"), start={"open": 0.0})
    run = Worlds(compile_pack(pack), "a")
    run.step(a="FLASH")
    due = run.state("a").respawn_timers["coin"]
    run.until(due - 1)
    expected = torch.Generator()
    expected.set_state(run.manager.world_rngs[0].get_state())
    run.step()
    delay = max(1, round(torch.normal(torch.tensor([4.0]), torch.tensor([1.0]), generator=expected).item()))
    assert run.state("a").respawn_timers == {"coin": due + delay}
    assert run.stream("a") == expected.get_state().tolist()


def test_a_refused_window_replacement_tries_every_tick_and_ends_with_the_window(tmp_path: Path) -> None:
    window = {"type": "time_window", "start_tick": 3, "end_tick": 5}
    run = Worlds(compile_pack(pack_with(tmp_path, rule(schedule=window, when="open > 0.5"), start={"open": 0.0})), "a")
    deadlines = []
    run.step(a="FLASH")
    for _ in range(6):
        deadlines.append(run.state("a").respawn_timers.get("coin"))
        run.step()
    assert deadlines == [3, 3, 4, 5, 6, None]


# ---------------------------------------------------------------- initial batches and replacements


@pytest.mark.parametrize("schedule", [PERIODIC, NORMAL, POISSON, {"type": "time_window", "start_tick": 3, "end_tick": None}])
def test_an_empty_batch_does_nothing_at_level_start(tmp_path: Path, schedule: dict[str, Any]) -> None:
    """The predicate is false and then invalid. Neither is consulted, armed or drawn for."""
    for name, start in (("false", {"open": 0.0}), ("invalid", {"divisor": 0.0})):
        pack = pack_with(tmp_path / name, rule(schedule=schedule, when="open / divisor > 0.5"), start=start)
        run = Worlds(compile_pack(pack), "a")
        untouched = run.manager._world_generators(run.env.vfs_randomness.context)[0].get_state().tolist()
        run.until(6)
        state = run.state("a")
        assert (state.respawn_timers, state.pending_initial_rules, run.coins("a")) == ({}, set(), [])
        assert run.stream("a") == untouched


def test_a_created_objects_departure_is_replaced_one_period_later(tmp_path: Path) -> None:
    run = Worlds(compile_pack(pack_with(tmp_path, rule())), "a")
    run.until(2)
    run.step(a="FLASH")
    assert run.state("a").respawn_timers == {"coin": 7}
    run.until(8)
    assert [tick for tick, _ in run.coins("a")] == [7]


def test_a_refused_batch_leaves_one_replacement_and_a_deferred_batch_stays_whole(tmp_path: Path) -> None:
    window = {"type": "time_window", "start_tick": 10, "end_tick": None}
    rules = [rule("coin", spawn_count=3, when="tick >= 7"), rule("apple", spawn_count=3, schedule=window, when="tick >= 7")]
    run = Worlds(compile_pack(pack_with(tmp_path, *rules)), "a")
    history = {0: 0}
    for tick in range(1, 12):
        run.step()
        history[tick] = len(run.coins("a"))
    assert history == {tick: int(tick >= 10) for tick in range(12)}
    apples = [item.spawn_tick for item in run.manager.items_in_world(0) if item.item_type == "apple"]
    assert apples == [10, 10, 10]


@pytest.mark.parametrize("opens", [True, False])
def test_a_deferred_batch_keeps_its_size_until_it_is_tried_or_the_window_closes(tmp_path: Path, opens: bool) -> None:
    window = {"type": "time_window", "start_tick": 5, "end_tick": 9}
    run = Worlds(compile_pack(pack_with(tmp_path, rule(spawn_count=3, schedule=window, when="open > 0.5"), start={"open": 0.0})), "a")
    run.until(6)
    assert run.state("a").pending_initial_rules == {0}
    run.step(a="OPEN" if opens else "WAIT")
    assert [tick for tick, _ in run.coins("a")] == [7] * (3 * opens)
    run.until(9)
    run.step(a="OPEN")
    assert len(run.coins("a")) == 3 * opens
    assert run.state("a").pending_initial_rules == set() and run.state("a").respawn_timers == {}


def test_one_replacement_is_independent_of_the_initial_count(tmp_path: Path) -> None:
    """Both batches are refused at reset. A created coin then fills the group at tick 5, and leaves for tick 10."""
    seen = []
    for count in (1, 3):
        pack = pack_with(tmp_path / str(count), rule(spawn_count=count, when="open > 0.5"), start={"open": 0.0}, capacity=1)
        run = Worlds(compile_pack(pack), "a")
        run.step(a="OPEN")
        run.step(a="MAKE")
        run.until(5)
        assert run.state("a").capacity_refusals == {"coin": 1}
        full = run.snapshot("a")
        (coin,) = run.manager.items_in_world(0)
        run.manager.despawn_item(coin.instance_id, 5)
        run.until(10)
        assert [tick for tick, _ in run.coins("a")] == [10]
        seen.append((full, run.snapshot("a")))
    assert seen[0] == seen[1]


@pytest.mark.parametrize(
    ("placement", "cell"),
    [({"mode": "fixed", "fixed_positions": [[0, 0], [3, 2]]}, (3, 2)), ({"mode": "grid", "grid_spacing": 3}, (0, 3))],
    ids=["fixed", "grid"],
)
def test_one_replacement_searches_past_an_occupied_cell(tmp_path: Path, placement: dict[str, Any], cell: tuple[int, int]) -> None:
    apple = rule("apple", spawn_count=1, placement=CORNER, schedule=None)
    run = Worlds(compile_pack(pack_with(tmp_path, apple, rule(placement=placement))), "a")
    run.step(a="FLASH")
    run.until(5)
    assert run.coins("a") == [(5, cell)]


@pytest.mark.parametrize("schedule", [PERIODIC, NORMAL, {"type": "poisson", "rate": 0.5}], ids=["periodic", "normal", "poisson"])
def test_a_spent_limit_ends_the_request_without_a_draw_or_a_check(tmp_path: Path, schedule: dict[str, Any]) -> None:
    pack = pack_with(
        tmp_path, rule(spawn_count=1, max_total=1, schedule=schedule, when=RATIO), catalog=lambda items: items["coin"].update(duration=1)
    )
    run = Worlds(compile_pack(pack), "a")
    spent = run.stream("a")
    run.step(a="BREAK")
    run.step()  # The only coin expires at tick 2.
    assert run.coins("a") == []
    assert run.state("a").respawn_timers == {}
    run.until(20)
    assert run.stream("a") == spent and run.state("a").rule_spawn_counts == {"rule_0_coin": 1}


def test_a_batch_that_spends_the_limit_retires_a_replacement_due_on_the_same_tick(tmp_path: Path) -> None:
    window = {"type": "time_window", "start_tick": 3, "end_tick": None}
    pack = pack_with(tmp_path, rule(spawn_count=1, max_total=1, schedule=window))
    universe = compile_pack(pack)
    replaced, plain = Worlds(universe, "a"), Worlds(universe, "a")
    replaced.step(a="FLASH")
    assert replaced.state("a").respawn_timers == {"coin": 3}
    replaced.until(4)
    plain.until(4)
    assert replaced.state("a").respawn_timers == {}
    assert replaced.coins("a") == plain.coins("a") and replaced.stream("a") == plain.stream("a")


@pytest.mark.parametrize("schedule", [None, {"type": "time_window", "start_tick": 2, "end_tick": None}], ids=["reset", "deferred"])
def test_the_last_success_in_a_batch_ends_its_draws(tmp_path: Path, schedule: dict[str, Any] | None) -> None:
    runs = []
    for count in (1, 3):
        pack = pack_with(tmp_path / str(count), rule(spawn_count=count, max_total=1, schedule=schedule))
        runs.append(Worlds(compile_pack(pack), "a"))
        runs[-1].until(3)
    single, batch = runs
    assert len(batch.coins("a")) == 1
    assert batch.snapshot("a") == single.snapshot("a")


def test_a_refused_candidate_does_not_spend_the_limit(tmp_path: Path) -> None:
    """Every candidate of a full group is tried and refused, and none counts as a success."""
    apples = rule("apple", spawn_count=10, schedule=None)
    run = Worlds(compile_pack(pack_with(tmp_path, rule(spawn_count=3, max_total=2, schedule=None), capacity=1)), "a")
    assert run.state("a").rule_spawn_counts == {"rule_0_coin": 1} and run.state("a").capacity_refusals == {"coin": 2}
    # The ground is full of apples, so no coin candidate is a group refusal or a success.
    run = Worlds(compile_pack(pack_with(tmp_path / "ground", apples, rule(spawn_count=3, max_total=2, schedule=None))), "a")
    assert run.state("a").rule_spawn_counts == {"rule_0_apple": 10, "rule_1_coin": 0}


# ----------------------------------------------------------------------------- poisson admission


def _admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rate: float, *draws: float, **changes: Any) -> tuple[Worlds, list[Any]]:
    """World a's coin departs at tick 0. Its admission values follow the script, one per tick from tick 1."""
    run = Worlds(compile_pack(pack_with(tmp_path, rule(schedule={"type": "poisson", "rate": rate}, **changes))), "a", "b")
    return run, _script_admission(monkeypatch, {run.manager.world_rngs[0]: list(draws)})


def test_a_near_certain_admission_can_still_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """1 - exp(-10) is about 0.9999546."""
    run, used = _admission(tmp_path, monkeypatch, 10.0, 0.99999, 0.9999)
    untouched = run.stream("b")
    run.step(a="FLASH")
    assert run.coins("a") == [] and run.state("a").respawn_timers == {"coin": 2}
    run.step()
    assert [tick for tick, _ in run.coins("a")] == [2]
    assert [value for _, value in used] == [0.99999, 0.9999]
    run.until(4)
    assert len(used) == 2 and run.stream("b") == untouched


def test_admission_above_the_boundary_leaves_the_other_checks_in_force(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, used = _admission(tmp_path, monkeypatch, 10.0, 0.9999, 0.9999, when="tick >= 2")
    run.step(a="FLASH")
    assert run.coins("a") == []
    run.step()
    assert len(run.coins("a")) == 1 and len(used) == 2


@pytest.mark.parametrize("rate", [1e-8, 1e-17])
def test_a_tiny_rate_has_a_positive_probability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rate: float) -> None:
    """In double precision 1 - exp(-1e-17) is zero."""
    run, used = _admission(tmp_path, monkeypatch, rate, 2 * rate, 0.0)
    run.step(a="FLASH")
    assert run.coins("a") == []
    run.step()
    assert len(run.coins("a")) == 1 and len(used) == 2


def test_a_draw_equal_to_the_probability_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    threshold = -math.expm1(-0.7)
    run, used = _admission(tmp_path, monkeypatch, 0.7, threshold, math.nextafter(threshold, 0.0))
    run.step(a="FLASH")
    assert run.coins("a") == []
    run.step()
    assert len(run.coins("a")) == 1 and len(used) == 2


def test_a_certain_admission_still_spends_its_draw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, used = _admission(tmp_path, monkeypatch, 50.0, 0.9999999999999999)
    run.step(a="FLASH")
    assert len(run.coins("a")) == 1 and len(used) == 1


def test_a_level_start_batch_spends_no_admission_draw(tmp_path: Path) -> None:
    streams = []
    for name, schedule in (("poisson", POISSON), ("none", None)):
        run = Worlds(compile_pack(pack_with(tmp_path / name, rule(spawn_count=2, schedule=schedule))), "a")
        run.until(3)
        assert len(run.coins("a")) == 2
        streams.append(run.stream("a"))
    assert streams[0] == streams[1]


# ---------------------------------------------------------------------------------- identity


def test_the_same_rules_under_other_attempt_semantics_do_not_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The declarations agree and only their meaning moved, so one family hash and its gates tell them apart."""

    def stamped(universe: CompiledUniverse) -> dict[str, Any]:
        checkpoint: dict[str, Any] = {"version": checkpoint_utils.CHECKPOINT_FORMAT_VERSION}
        checkpoint_utils.attach_universe_metadata(checkpoint, universe, LEVEL)
        return checkpoint

    pack = pack_with(tmp_path, rule())
    roster = families.FAMILIES
    with monkeypatch.context() as earlier:
        changed = tuple(replace(f, semantics="earlier") if f.key == "items_appearance" else f for f in roster)
        earlier.setattr(families, "FAMILIES", changed)
        prior = compile_pack(pack)
        payload, checkpoint = prior.to_dict(), stamped(prior)
        earlier.setattr(compiled_module, "COMPILED_SCHEMA_VERSION", "earlier")
        versioned = prior.to_dict()
    current = compile_pack(pack)
    now = stamped(current)
    assert {key for key, value in now.items() if checkpoint[key] != value} == {"items_appearance_hash"}
    assert checkpoint_utils.assert_checkpoint_identity(now, current, LEVEL)
    with pytest.raises(ValueError, match=f"items_appearance_hash mismatch.*how it runs.*{SPAWN_SEMANTICS_VERSION}"):
        checkpoint_utils.assert_checkpoint_identity(checkpoint, current, LEVEL)
    with pytest.raises(ValueError, match=f"Unsupported checkpoint version.*\\n.*{SPAWN_SEMANTICS_VERSION}"):
        checkpoint_utils.assert_checkpoint_identity(checkpoint | {"version": 0}, current, LEVEL)
    with pytest.raises(ValueError, match="items_appearance_hash.*disagrees"):
        CompiledUniverse.from_dict(payload)
    with pytest.raises(ValueError, match=f"schema mismatch.*{SPAWN_SEMANTICS_VERSION}"):
        CompiledUniverse.from_dict(versioned)


@pytest.mark.parametrize("schedule", [PERIODIC, NORMAL, {"type": "poisson", "rate": 0.5}], ids=["periodic", "normal", "poisson"])
def test_a_reloaded_pack_makes_the_same_attempts(tmp_path: Path, schedule: dict[str, Any]) -> None:
    pack = pack_with(
        tmp_path, rule(spawn_count=2, max_total=6, schedule=schedule, when=RATIO), catalog=lambda items: items["coin"].update(duration=2)
    )
    fresh = compile_pack(pack)
    fresh.save_to_cache(tmp_path / "saved.msgpack")
    runs = [Worlds(universe, "a", "b") for universe in (fresh, CompiledUniverse.load_from_cache(tmp_path / "saved.msgpack"))]
    for run in runs:
        run.until(30)
    assert runs[0].state("a").rule_spawn_counts["rule_0_coin"] > 2
    assert [runs[0].snapshot(name) for name in "ab"] == [runs[1].snapshot(name) for name in "ab"]
