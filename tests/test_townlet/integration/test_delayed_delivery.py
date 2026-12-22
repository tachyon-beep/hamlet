"""A delay fixes its due tick when it is queued, and due work runs in the order it was queued.

``log`` records deliveries as decimal digits, so 12 means that job 1 ran and then job 2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers.command_pack import (
    LEVEL,
    CommandRun,
    compile_pack,
    effect,
    interrupt,
    member,
    modify,
    shorten_run,
    spawn,
    write_command_pack,
)
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.effects.admission import EffectAdmissionSnapshot
from townlet.environment.viewer_world import ViewerWorld
from townlet.population.vectorized import VectorizedPopulation
from townlet.universe.behavior_check import _apply, _restore_branch, _world_state

MEMBERS = [member("x"), member("log")]


def log(job: int) -> dict[str, str]:
    return modify("log", f"log * 10.0 + {job}.0")


def delay(ticks: int | str, *commands: dict[str, Any]) -> dict[str, Any]:
    return {"delay": str(ticks), "do": list(commands)}


def _history(run: CommandRun, plan: list[tuple[str, ...]], name: str) -> list[list[float]]:
    """``name`` in every world after each tick of ``plan``."""
    return [[row[0] for row in run.step(*names).read(name)] for names in plan]


# --- the due tick is fixed when the delay is queued ---------------------------------------------


@pytest.mark.parametrize("site", ["branch", "spawn hook"])
def test_a_siblings_write_cannot_move_the_due_tick(tmp_path: Path, site: str) -> None:
    """World 0 enters with a delay of 2 and world 1 with 3. The sibling writes 5 in both."""
    scheduled = delay("wait", modify("log", "wait * 1.0"))
    effects = [effect("late", duration=9, on_spawn=[scheduled])] if site == "spawn hook" else []
    write, schedule = modify("wait", "5"), spawn("late") if effects else scheduled
    actions = {"AB": [{"parallel": [write, schedule]}], "BA": [{"parallel": [schedule, write]}], "LIST": [write, schedule]}
    pack = write_command_pack(
        tmp_path, {**actions, "THREE": [modify("wait", "3")]}, members=[*MEMBERS, member("wait", 2, type="int")], effects=effects
    )
    universe = compile_pack(pack)
    waits = [("WAIT", "WAIT")] * 5
    for order in ("AB", "BA"):
        # The body reads the variable at delivery, after the sibling's write.
        deliveries = _history(CommandRun(universe, 2), [("WAIT", "THREE"), (order, order), *waits], "log")
        assert deliveries == [[0.0, 0.0]] * 3 + [[5.0, 0.0]] + [[5.0, 5.0]] * 3
    assert _history(CommandRun(universe, 2), [("LIST", "LIST"), *waits], "log") == [[0.0, 0.0]] * 5 + [[5.0, 5.0]]


# --- the order of delivery -----------------------------------------------------------------------


@pytest.mark.parametrize("grouped", [False, True], ids=["list", "parallel"])
def test_a_zero_delay_write_follows_the_immediate_one(tmp_path: Path, grouped: bool) -> None:
    pair = [delay(0, modify("x", "2.0")), modify("x", "1.0")]
    actions = {name: [{"parallel": order}] if grouped else order for name, order in (("AB", pair), ("BA", pair[::-1]))}
    universe = compile_pack(write_command_pack(tmp_path, actions, members=MEMBERS))
    assert CommandRun(universe, 3).step("AB", "BA", "WAIT").read("x") == [(2.0,), (2.0,), (0.0,)]


def test_jobs_due_together_run_in_the_order_they_were_queued(tmp_path: Path) -> None:
    """Three ticks queue work for one due tick. World 1 queues its pair the other way round."""
    actions = {
        "FIRST": [delay(2, log(1)), delay(2, log(2))],
        "OTHER": [delay(2, log(2)), delay(2, log(1))],
        "SECOND": [delay(1, log(3))],
        "LAST": [delay(0, log(4))],
    }
    universe = compile_pack(write_command_pack(tmp_path, actions, members=MEMBERS))
    plan = [("FIRST", "OTHER", "WAIT"), ("SECOND", "WAIT", "SECOND"), ("LAST", "LAST", "WAIT")]
    assert _history(CommandRun(universe, 3), plan, "log") == [[0.0] * 3, [0.0] * 3, [1234.0, 214.0, 3.0]]


@pytest.mark.parametrize("site", ["action", "effect tick"])
def test_new_zero_delay_work_joins_behind_ready_siblings(tmp_path: Path, site: str) -> None:
    """The action queues its jobs before the tick's delivery. The effect queues them when it first ticks."""
    jobs = [delay(0, log(1), delay(0, log(3), delay(0, log(5)))), delay(0, log(2), delay(0, log(4)))]
    effects = [effect("ticker", duration=2, on_tick=jobs)] if site == "effect tick" else []
    commands = [spawn("ticker")] if effects else jobs
    universe = compile_pack(write_command_pack(tmp_path, {"RUN": commands}, members=MEMBERS, effects=effects))
    run = CommandRun(universe, 2).step("WAIT", "RUN")
    if effects:
        run.step("WAIT", "WAIT")
    assert run.read("log") == [(0.0,), (12345.0,)]


# --- a cancelled owner ---------------------------------------------------------------------------

LATE = effect("late", policy="stack", on_spawn=[delay(2, modify("log", "log * 10.0 + intensity"))])


def test_work_of_an_interrupted_effect_is_skipped_and_charged_at_its_due_tick(tmp_path: Path) -> None:
    """World 0 interrupts, world 1 does not and world 2 never queued anything."""
    actions = {"START": [spawn("late")], "STOP": [interrupt("late")]}
    universe = compile_pack(write_command_pack(tmp_path, actions, members=MEMBERS, effects=[LATE]))
    run = CommandRun(universe, 3).step("START", "START", "WAIT").step("STOP", "WAIT", "WAIT")
    assert run.charged(0) == 1  # the interruption alone, since the cancelled block is not due yet
    run.step("WAIT", "WAIT", "WAIT")
    assert run.read("log") == [(0.0,), (1.0,), (0.0,)]
    # The handoff costs one in both worlds. Only the live block goes on to run its command.
    assert [run.charged(world) for world in range(3)] == [1, 2, 0]
    run.step("WAIT", "WAIT", "WAIT")
    assert [run.charged(world) for world in range(3)] == [0, 0, 0]


def test_work_cancelled_by_a_ready_sibling_is_skipped_and_charged(tmp_path: Path) -> None:
    """The interruption is due first on the same tick, after both blocks have left the queue."""
    actions = {"RUN": [delay(2, interrupt("late")), spawn("late")], "ALONE": [spawn("late")]}
    universe = compile_pack(write_command_pack(tmp_path, actions, members=MEMBERS, effects=[LATE]))
    run = CommandRun(universe, 2).step("RUN", "ALONE").step("WAIT", "WAIT").step("WAIT", "WAIT")
    assert run.read("log") == [(0.0,), (1.0,)]
    assert [run.charged(world) for world in range(2)] == [3, 2]


def test_a_new_effect_on_the_same_agent_does_not_inherit_cancelled_work(tmp_path: Path) -> None:
    actions = {"START": [spawn("late")], "RESTART": [interrupt("late"), spawn("late", intensity=2.0)]}
    universe = compile_pack(write_command_pack(tmp_path, actions, members=MEMBERS, effects=[LATE]))
    plan = [("START", "START"), ("RESTART", "WAIT"), ("WAIT", "WAIT"), ("WAIT", "WAIT")]
    assert _history(CommandRun(universe, 2), plan, "log") == [[0.0, 0.0], [0.0, 0.0], [0.0, 1.0], [2.0, 1.0]]


def test_a_new_item_in_the_same_row_does_not_inherit_cancelled_work(tmp_path: Path) -> None:
    """The item leaves with its work pending, and a new one takes its row before the due tick."""
    drop = {"spawn_item": "apple", "position": "target", "quantity": 1}
    keep = {"insert": "item", "into": "bag", "slot": None}
    actions = {
        "DROP": [{**drop, "do": [keep, spawn("mark")]}],
        "SWAP": [{"for_each": "bag", "do": [{"remove_item": "item"}]}, {**drop, "do": []}],
    }
    mark = effect("mark", scope="item", on_spawn=[delay(2, modify("item.note", "item.note + 1.0"))])
    universe = compile_pack(write_command_pack(tmp_path, actions, item_members=[member("note")], effects=[mark]))
    run = CommandRun(universe, 2).step("DROP", "DROP")
    before = [run.items(world, "note")[-1] for world in range(2)]
    run.step("SWAP", "WAIT").step("WAIT", "WAIT")
    after = [run.items(world, "note")[-1] for world in range(2)]
    assert after[0][0] != before[0][0] and after[0][1] == before[0][1]
    assert [state for _, _, state in after] == [(0.0,), (1.0,)]
    assert [run.charged(world) for world in range(2)] == [1, 2]


def test_a_rolled_back_cancellation_costs_no_delivery(tmp_path: Path) -> None:
    universe = compile_pack(write_command_pack(tmp_path, {"START": [spawn("late")]}, members=MEMBERS, effects=[LATE]))
    run = CommandRun(universe, 2).step("START", "START")
    env = run.env
    snapshot = EffectAdmissionSnapshot.capture(manager=env.effect_manager, registry=env.vfs_registry, item_manager=env.item_manager)
    env.delayed_commands.scheduler.cancel_effect_instance(env.effect_manager.agent_effects[0][0].instance_id)
    snapshot.restore()
    run.step("WAIT", "WAIT").step("WAIT", "WAIT")
    assert run.read("log") == [(1.0,), (1.0,)]
    assert [run.charged(world) for world in range(2)] == [2, 2]


# --- pending work and saved state ----------------------------------------------------------------

#: Two live jobs and one owned by an effect that CANCEL interrupts, all due two ticks after JOBS.
JOBS = {"JOBS": [delay(2, log(1)), spawn("late"), delay(2, log(2))], "CANCEL": [interrupt("late")]}
OWNED = effect("late", policy="stack", on_spawn=[delay(2, log(9))])


def test_a_copied_world_delivers_its_pending_jobs_as_the_original_does(tmp_path: Path) -> None:
    """``check`` explores from an in-memory copy taken between ticks, the one copy that carries a queue."""
    universe = compile_pack(write_command_pack(tmp_path, JOBS, members=MEMBERS, effects=[OWNED]))

    def viewer() -> ViewerWorld:
        world = ViewerWorld.from_universe(
            universe,
            level_name=LEVEL,
            num_agents=1,
            device="cpu",
            world_roster=WorldRosterDeclaration(("copy",)),
            training_seed=7,
            lane_world_ids=("copy",),
        )
        world.begin_viewer_episode()
        return world

    source, branch = viewer(), viewer()
    for name in ("JOBS", "CANCEL"):
        _apply(source, source.action_ids[name], 100)
    _restore_branch(source, branch)
    (entries,) = branch.delayed_commands.scheduler.pending.values()
    assert len(entries) == 2
    for world in (source, branch):
        _apply(world, world.action_ids["WAIT"], 100)
        assert world.vfs_registry.get("log", reader="engine").tolist() == [12.0]
        # Two deliveries, their two commands and the cancelled block's handoff.
        assert world.delayed_commands.scheduler.work(0, world.delayed_commands.scheduler.current_tick) == 5
    assert _world_state(source) == _world_state(branch)


#: Both episodes of the run below. The last CANCEL leaves two live jobs and a cancelled one in world 0.
PLAN = (("JOBS", "WAIT"), ("CANCEL", "JOBS"), ("JOBS", "CANCEL"), ("CANCEL", "WAIT"))


def test_a_resumed_run_delivers_the_same_jobs_on_the_same_ticks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A checkpoint is written only between episodes, where the queue is always discarded.

    The first episode ends with live and cancelled work. Neither the uninterrupted run nor the
    resumed one may deliver it, and their second episodes must agree on every job and weight.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seen: list[tuple] = []

    def choose(population, values, state, masks, eligible):
        env = population.env
        tick, scheduler = env.global_tick, env.delayed_commands.scheduler
        pending = [(due, item.world) for due, items in sorted(scheduler.pending.items()) for item in items]
        seen.append((tick, env.vfs_registry.get("log", reader="engine").tolist(), pending, dict(scheduler.cancelled)))
        return torch.tensor([env.action_ids[name] for name in PLAN[tick]], device=values.device)

    monkeypatch.setattr(VectorizedPopulation, "_select_eligible", choose)

    def train(pack: Path, episodes: int) -> tuple[list[tuple], tuple[int, dict], dict[str, torch.Tensor]]:
        seen.clear()
        with DemoRunner(pack, pack.parent / "metrics.db", pack.parent / "models", level_name=LEVEL, max_episodes=episodes) as runner:
            runner.run()
            scheduler = runner.env.delayed_commands.scheduler
            left = sum(map(len, scheduler.pending.values())), dict(scheduler.cancelled)
            return seen.copy(), left, {name: value.clone() for name, value in runner.population.q_network.state_dict().items()}

    def pack(name: str) -> Path:
        written = write_command_pack(tmp_path / name, JOBS, members=MEMBERS, effects=[OWNED])
        shorten_run(written, worlds=2, time_limit=len(PLAN))
        return written

    whole, _, whole_weights = train(pack("whole"), 2)
    split = pack("split")
    first, left, first_weights = train(split, 1)
    second, _, resumed_weights = train(split, 2)
    assert left == (2, {(4, 0): 1})
    assert first + second == whole
    assert second == [
        (0, [0.0, 0.0], [], {}),
        (1, [0.0, 0.0], [(2, 0)] * 3, {}),
        (2, [0.0, 0.0], [(2, 0)] * 2 + [(3, 1)] * 3, {(2, 0): 1}),
        (3, [12.0, 0.0], [(3, 1)] * 2 + [(4, 0)] * 3, {(3, 1): 1}),
    ]
    assert all(torch.equal(value, resumed_weights[name]) for name, value in whole_weights.items())
    assert any(not torch.equal(value, resumed_weights[name]) for name, value in first_weights.items())
