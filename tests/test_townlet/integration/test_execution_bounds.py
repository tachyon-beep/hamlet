"""Declared limits stop a runaway tick, charge each world alone, and let nothing of the tick out."""

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.helpers.relay_pack import LINK_WORK, agent_effect, edit_yaml, line_of, relay_pack, spawn
from tests.test_townlet.regressions.fixtures.episode_lanes import LEVEL_NAME, controlled_action_schedule
from townlet.demo.database import DemoDatabase
from townlet.demo.runner import DemoRunner
from townlet.effects.scheduler import Scheduler
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.checkpoint_utils import load_checkpoint_publication
from townlet.universe.behavior_check import check
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

TICK = 7
LINKS = 300


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, write_cache=False)


def _at_tick_seven(universe: CompiledUniverse, worlds: tuple[str, ...]):
    """The environment after seven idle ticks, its scheduler, and a step by action names."""
    env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=worlds)

    def act(*names: str) -> None:
        step(torch.tensor([env.action_ids[name] for name in names], dtype=torch.long))

    for _ in range(TICK):
        act(*["WAIT"] * len(worlds))
    assert env.global_tick == TICK
    return env, env.delayed_commands.scheduler, act


def _reading(env, name: str, row: int) -> float:
    return env.vfs_registry.get(name, reader="engine")[row].item()


def test_a_self_scheduling_job_stops_at_the_declared_work_limit_and_runs_on_under_a_higher_one(tmp_path, monkeypatch):
    waiting = []
    schedule = Scheduler.schedule

    def watched(self, *args, **kwargs):
        schedule(self, *args, **kwargs)
        waiting.append(sum(len(jobs) for jobs in self.pending.values()))

    monkeypatch.setattr(Scheduler, "schedule", watched)
    pack = relay_pack(tmp_path / "pack", links=LINKS, max_work_per_world_tick=1_000)
    env, scheduler, act = _at_tick_seven(_compile(pack), ("quiet", "relay"))
    with pytest.raises(RuntimeError) as caught:
        act("WAIT", "RELAY")
    message = str(caught.value)
    effects = pack / "effects.yaml"
    assert "world 1 at tick 7" in message
    assert f"`execution_limits.max_work_per_world_tick` 1000 declared at {pack}/{line_of(effects, 'max_work_per_world_tick')}" in message
    # The first job is scheduled as the effect starts, and every later one by the job before it.
    first, later = (number for number, line in enumerate(effects.read_text().splitlines(), start=1) if "delay:" in line)
    chain = re.search(r"Command chain: delay at (\S+) in tick 7 -> delay at (\S+) in tick 7 \(x(\d+)\) -> ", message)
    assert chain is not None, message
    assert chain.group(1).endswith(f"effects.yaml:{first}") and chain.group(2).endswith(f"effects.yaml:{later}")
    assert int(chain.group(3)) == _reading(env, "links", 1) - 1 >= 1_000 // LINK_WORK - 2
    assert set(waiting) == {1}
    assert scheduler.work(1, TICK) == 1_001
    # A failed tick can only be discarded, so no later drain can complete it.
    with pytest.raises(RuntimeError, match="work limit exceeded in world 1 at tick 7"):
        scheduler.drain_due()

    waiting.clear()
    edit_yaml(effects, lambda document: document["effects"]["execution_limits"].update(max_work_per_world_tick=5_000))
    env, scheduler, act = _at_tick_seven(_compile(pack), ("quiet", "relay"))
    act("WAIT", "RELAY")
    assert _reading(env, "links", 1) == LINKS and len(waiting) == LINKS and set(waiting) == {1}
    assert 1_000 < LINKS * LINK_WORK <= scheduler.work(1, TICK) < 5_000
    act("WAIT", "WAIT")
    assert env.global_tick == TICK + 2


@pytest.mark.parametrize("limit", [1_000, 5_000], ids=["the other world fails the step", "the other world finishes"])
@pytest.mark.parametrize("row", [0, 1])
def test_an_ordinary_world_is_charged_and_decided_as_if_alone(tmp_path, limit, row):
    universe = _compile(relay_pack(tmp_path / "pack", links=LINKS, max_work_per_world_tick=limit))

    def outcome(env, scheduler, row: int) -> tuple:
        state = env.vfs_registry.agent_state()[row].tolist()
        return scheduler.work(row, TICK), _reading(env, "reading", row), _reading(env, "links", row), state

    alone, scheduler, act = _at_tick_seven(universe, ("ordinary",))
    act("ORDINARY")
    expected = outcome(alone, scheduler, 0)
    # A write, a delay, its delivery and the write it holds.
    assert expected[0] == 4 and expected[1] > 0.0

    worlds, actions = ["relay"], ["RELAY"]
    worlds.insert(row, "ordinary")
    actions.insert(row, "ORDINARY")
    beside, scheduler, act = _at_tick_seven(universe, tuple(worlds))
    if limit == 1_000:
        with pytest.raises(RuntimeError, match=f"work limit exceeded in world {1 - row} at tick 7"):
            act(*actions)
    else:
        act(*actions)
    assert scheduler.work(1 - row, TICK) > 1_000
    work, reading, links, state = outcome(beside, scheduler, row)
    assert (work, reading, links) == expected[:3]
    if limit == 5_000:
        assert state == expected[3]


def _charged_program_pack(destination: Path, effect: dict, start: list[dict], limit: int) -> Path:
    """The relay pack with ``RELAY`` running ``start`` on ``effect`` instead."""
    pack = relay_pack(destination, links=0, max_work_per_world_tick=limit)
    edit_yaml(pack / "effects.yaml", lambda document: document["effects"].update(effect_definitions=[effect]))
    edit_yaml(pack / "effects.yaml", lambda document: document["effects"]["max_active_effects"].update(agent=2))

    def restart(document: dict) -> None:
        (action,) = [action for action in document["actions"]["custom_actions"] if action["name"] == "RELAY"]
        action["commands"] = start

    edit_yaml(pack / "actions.yaml", restart)
    return pack


def _assert_costs_exactly(tmp_path: Path, effect: dict, start: list[dict], cost: int):
    """The program fits a limit of ``cost`` and fails one lower. Returns the world that finished it."""
    env, scheduler, act = _at_tick_seven(_compile(_charged_program_pack(tmp_path / "fits", effect, start, cost)), ("only",))
    act("RELAY")
    assert scheduler.work(0, TICK) == cost
    _, _, short = _at_tick_seven(_compile(_charged_program_pack(tmp_path / "short", effect, start, cost - 1)), ("only",))
    with pytest.raises(RuntimeError, match=rf"work limit exceeded in world 0 at tick 7: .* {cost - 1} declared at "):
        short("RELAY")
    return env


def test_a_delivery_cancelled_by_its_sibling_is_charged_against_the_declared_limit(tmp_path):
    interrupt = {"interrupt_effect": "owner", "target": "self", "which": "all", "if_absent": "error"}
    doomed = {"modify": "reading", "value": "1.0"}
    owner = agent_effect("owner", "stack", on_spawn=[{"delay": "0", "do": [interrupt]}, {"delay": "0", "do": [doomed]}])
    # The spawn, two delays, two deliveries and the interruption. The write never runs.
    env = _assert_costs_exactly(tmp_path, owner, [spawn("owner", "target")], 6)
    assert _reading(env, "reading", 0) == 0.0


@pytest.mark.parametrize(("policy", "hook_commands"), [("stack", 2), ("renew", 1), ("merge", 3), ("replace", 4)])
def test_a_reapplication_is_charged_with_the_hooks_it_runs(tmp_path, policy, hook_commands):
    mark = {"modify": "reading", "value": "reading + 1.0"}
    effect = agent_effect("again", policy, on_spawn=[mark], on_interrupt=[mark, mark])
    start = [spawn("again", "target")] * 2
    env = _assert_costs_exactly(tmp_path, effect, start, len(start) + hook_commands)
    assert _reading(env, "reading", 0) == hook_commands


def test_check_still_finds_two_actions_alike_when_their_delays_stand_on_different_lines(tmp_path):
    """The pending work names where it was written for a failure message, which is no difference in play."""
    pack = relay_pack(tmp_path / "pack", links=0)
    waiting = [{"delay": "2", "do": [{"modify": "reading", "value": "1.0"}, {"delay": "1", "do": [{"modify": "links", "value": "1.0"}]}]}]

    def twins(document: dict) -> None:
        for action in document["actions"]["custom_actions"]:
            if action["name"] in ("RELAY", "ORDINARY"):
                action["commands"] = waiting

    edit_yaml(pack / "actions.yaml", twins)
    findings = check(_compile(pack), level_name=LEVEL_NAME, ticks=2, seed=3)
    (alike,) = [group for group in findings.indistinguishable if "RELAY" in group]
    assert "ORDINARY" in alike and "WAIT" not in alike


def _saves(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in directory.rglob("*") if path.is_file() and ".pt" in path.name}


@pytest.mark.parametrize("recorded_lane", [0, 1], ids=["records the ordinary world", "records the exhausting world"])
def test_an_exhausted_tick_reaches_no_replay_row_recording_frame_or_checkpoint(tmp_path, monkeypatch, recorded_lane):
    """Train for one whole episode, then exhaust world 1 at tick 7 of the next beside an ordinary world."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    horizon = 10
    pack = relay_pack(tmp_path / "pack", links=LINKS, horizon=horizon, max_work_per_world_tick=1_000)
    level = pack / "levels" / LEVEL_NAME
    recording = {
        "output_dir": "recordings",
        "max_queue_size": 128,
        "lane": recorded_lane,
        "compression": "lz4",
        "criteria": {"periodic": {"interval": 1}},
    }
    edit_yaml(level / "run.yaml", lambda document: document["run"]["identity"].update(episodes=2))
    edit_yaml(level / "learner.yaml", lambda document: document["learner"]["replay"].update(capacity=256, batch_size=4, min_size=4))
    edit_yaml(level / "run.yaml", lambda document: document["run"]["envelope"].update(checkpoint_interval=1, recording=recording))

    schedule = iter([("WAIT", "WAIT")] * (horizon + TICK) + [("ORDINARY", "RELAY")])
    step = VectorizedPopulation.step_population
    observed: list[tuple] = []

    def stores(population) -> tuple:
        rows = population.replay_buffer.serialize()
        contents = {name: value.tolist() for name, value in rows.items() if isinstance(value, torch.Tensor)}
        return rows["size"], json.dumps(contents, sort_keys=True), runner.recorder._open_frames, _saves(runner.checkpoint_dir)

    def selected_step(population, env):
        observed.append(stores(population))
        with controlled_action_schedule(population.exploration, env, [next(schedule)]):
            try:
                return step(population, env)
            except RuntimeError:
                observed.append(stores(population))
                raise

    with (
        patch.object(VectorizedPopulation, "step_population", selected_step),
        DemoRunner(pack, tmp_path / "run.db", tmp_path / "saves", level_name=LEVEL_NAME) as runner,
        pytest.raises(RuntimeError, match="work limit exceeded in world 1 at tick 7") as caught,
    ):
        runner.run()

    # Both stores were filling, and the failed step added nothing to either.
    before, after = observed[-2:]
    assert before == after
    assert before[0] == 2 * (horizon + TICK) and before[2] == TICK
    # Only the finished episode was ever published.
    receipt = runner.result
    assert receipt.status == "failed" and receipt.lifetime.completed_batch_episodes == 1
    assert receipt.lifetime.eligible_transitions == 2 * horizon and receipt.lifetime.optimizer_updates > 0
    (note,) = caught.value.__notes__
    for fact in (f"run={receipt.run_id} ", f"level={LEVEL_NAME} ", "batch=1 ", f"safe save={receipt.checkpoint['path']} "):
        assert fact in note
    _, saved = load_checkpoint_publication(Path(receipt.checkpoint["path"]), source_run_id=receipt.run_id, requested_mode="inference")
    assert saved["population_state"]["replay_buffer"]["size"] == 2 * horizon
    with closing(DemoDatabase(runner.db_path)) as database:
        recorded = database.list_scoped_recordings(run_id=runner.training_run.run_id, lane=recorded_lane)
    assert [(row["episode_id"], row["frame_count"]) for row in recorded] == [(0, horizon)]
    with closing(sqlite3.connect(runner.db_path)) as database:
        assert database.execute("select distinct episode_id from episodes").fetchall() == [(0,)]
