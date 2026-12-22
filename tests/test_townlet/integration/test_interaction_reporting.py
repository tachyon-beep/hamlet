"""Training reports count effort, interruptions and completions from the resolved decisions.

Job takes three ticks and pays on the last one, which ends the world. Bed takes one tick, can be used
once and is tried only when Job refuses. CUT leaves Job two more ticks of work.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

import lz4.frame
import msgpack
import pytest
import torch
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
from tensorboard.util.tensor_util import make_ndarray

from tests.test_townlet.helpers.command_pack import edit_yaml, member, modify
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL, offer_pack
from townlet.demo.database import OWNED_BATCH_PREFIX, DemoDatabase
from townlet.demo.runner import DemoRunner
from townlet.environment.interaction import interaction_record
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.telemetry import InteractionTelemetry

WORK, WAIT, CUT = "INTERACT", "WAIT", "CUT"
#: Two interrupted attempts, then a whole one that ends the world. Its row keeps asking to interact.
RESTARTS = (WORK, WORK, WAIT, WORK, WORK, WAIT, WORK, WORK, WORK, WORK, WORK, WORK)
#: Job refuses the third attempt, so the same tick interrupts Job and completes Bed. Bed then refuses too.
SWITCHES = (CUT, WORK, WORK, WORK, WORK, WAIT, WAIT, WAIT, WAIT, WAIT, WAIT, WAIT)
#: (effort ticks, interruptions, completions) of each offer over the whole plan.
RESTARTED = {"Job": (7, 2, 1)}
SWITCHED = {"Job": (2, 1, 0), "Bed": (1, 0, 1)}
#: Two episodes in which the worlds trade plans.
EPISODES = ((RESTARTS, SWITCHES), (SWITCHES, RESTARTS))


def _pack(root: Path, *, time_limit: int = 12, episodes: int = 1, recorded_lane: int | None = None) -> Path:
    root.mkdir()
    pack = offer_pack(root, spatial=False)
    level = pack / "levels" / OFFER_LEVEL

    def offers(document: Any) -> None:
        job, bed = document["affordances"]["affordances"]
        job.update(interaction_type="multi_tick", duration_ticks=3, requires="shift > 0")
        job["interactions"] = {"per_tick": [modify("shift", "shift - 1")], "on_completion": [modify("money", "money + 1.0")]}
        bed.update(requires="beds > 0")
        bed["interactions"] = {"on_start": [modify("beds", "beds - 1")]}

    def drive(document: Any) -> None:
        document["drive"]["extrinsic"] += [
            {"id": "wage", "kind": "step", "eligibility": "live", "weight": "1.0", "when": 'completed("Job")', "value": "5.0"},
            {"id": "paid_pay", "kind": "terminal", "weight": "1.0", "terminal": "paid", "when": "true", "value": "2.0"},
        ]

    def terminals(document: Any) -> None:
        document["terminals"]["stops"].append("paid")
        document["terminals"]["conditions"].append({"id": "paid", "when": "money >= 1.0"})

    def run(document: Any) -> None:
        document["run"]["identity"].update(worlds=2, episodes=episodes)
        document["run"]["envelope"].update(checkpoint_interval=1)
        if recorded_lane is not None:
            document["run"]["envelope"]["recording"] = {
                "output_dir": "recordings",
                "max_queue_size": 100,
                "compression": "lz4",
                "criteria": {"periodic": {"interval": 1}},
                "lane": recorded_lane,
            }

    cut = {"name": CUT, "when": "true", "description": CUT, "writes": [], "source_affordance": None, "commands": [modify("shift", "2")]}
    edit_yaml(pack / "groups.yaml", lambda doc: agent_members(doc).extend([member("shift", 9, type="int"), member("beds", 1, type="int")]))
    edit_yaml(pack / "actions.yaml", lambda doc: doc["actions"]["custom_actions"].append(cut))
    edit_yaml(level / "affordances.yaml", offers)
    edit_yaml(level / "drive.yaml", drive)
    edit_yaml(level / "terminals.yaml", terminals)
    edit_yaml(level / "run.yaml", run)

    def horizon(document: Any) -> None:
        document["level"]["episode"].update(time_limit=time_limit)
        document["level"].update(enabled_actions={"custom": [WAIT, CUT]})

    edit_yaml(level / "level.yaml", horizon)
    return pack


def _follow(monkeypatch: pytest.MonkeyPatch, *episodes: tuple[tuple[str, ...], ...]) -> list[dict[str, Any]]:
    """Play each episode's plans, one per world, and keep what every decision resolved to."""
    seen: list[dict[str, Any]] = []
    step = VectorizedPopulation.step_population

    def choose(population, values, state, masks, eligible):
        plans = episodes[population._accepted.batch_episode]
        return torch.tensor([population.env.action_ids[plan[population.env.global_tick]] for plan in plans], device=values.device)

    def observe(population, env):
        result = step(population, env)
        live = result.info["active_on_entry"].tolist()
        seen.append(
            {
                "episode": population._accepted.batch_episode,
                "facts": [interaction_record(result.info["interaction"], lane) if on else None for lane, on in enumerate(live)],
                "rewards": result.rewards.tolist(),
                "observations": result.observations.clone(),
            }
        )
        return result

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(VectorizedPopulation, "_select_eligible", choose)
    monkeypatch.setattr(VectorizedPopulation, "step_population", observe)
    return seen


def _runner(pack: Path, *, episodes: int = 1) -> DemoRunner:
    root = pack.parent
    return DemoRunner(pack, root / "metrics.db", root / "models", level_name=OFFER_LEVEL, max_episodes=episodes)


def _count(facts: list[dict[str, Any]]) -> dict[str, tuple[int, int, int]]:
    """Recount one world's decision records, independently of the runner."""
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for fact in facts:
        if fact["resolved"] is not None:
            totals[fact["resolved"]][0] += 1
            totals[fact["resolved"]][2] += fact["completed"]
        if fact["interrupted"] is not None:
            totals[fact["interrupted"]][1] += 1
    return {name: tuple(counts) for name, counts in totals.items()}


def _summaries(caplog: pytest.LogCaptureFixture) -> list[tuple[str, dict[str, tuple[int, int, int]]]]:
    """The world and the offer totals that each console summary names."""
    summaries = []
    for record in caplog.records:
        if record.getMessage().startswith("Affordances:"):
            world, _, offers = record.getMessage().removeprefix("Affordances:").strip().partition(" | ")
            found = re.findall(r"(\w+): (\d+) ticks, (\d+) interrupted, (\d+) completed", offers)
            summaries.append((world, {name: tuple(map(int, counts)) for name, *counts in found}))
    return summaries


def _points(root: Path) -> Counter:
    """How often each per-offer (tag, episode, value) is in the raw event files."""
    points: Counter = Counter()
    for path in root.rglob("events.out.tfevents.*"):
        for event in EventFileLoader(str(path)).Load():
            for value in event.summary.value:
                if re.fullmatch(r"agent_\d/(Affordances|Interruptions|Completions)/\w+", value.tag):
                    points[value.tag, event.step, int(make_ndarray(value.tensor))] += 1
    return points


def _expected_points(*episodes: tuple[dict[str, tuple[int, int, int]], ...]) -> Counter:
    return Counter(
        (f"agent_{lane}/{family}/{offer}", episode, count)
        for episode, lanes in enumerate(episodes)
        for lane, offers in enumerate(lanes)
        for offer, counts in offers.items()
        for family, count in zip(("Affordances", "Interruptions", "Completions"), counts, strict=True)
    )


EXPECTED = _expected_points((RESTARTED, SWITCHED), (SWITCHED, RESTARTED))


@pytest.mark.parametrize(
    "ticks,job",
    [(5, (4, 1, 0)), (6, (4, 2, 0)), (12, (7, 2, 1))],
    ids=["unfinished at the cap", "two interrupted attempts", "restarted and completed"],
)
def test_summary_counts_only_resolved_completions(tmp_path: Path, monkeypatch, caplog, ticks: int, job: tuple[int, int, int]) -> None:
    """Four ticks at a three-tick job complete nothing. An attempt the time limit cuts was not interrupted."""
    _follow(monkeypatch, (RESTARTS, SWITCHES))
    caplog.set_level(logging.INFO, logger="townlet.demo.runner")
    with _runner(_pack(tmp_path / "run", time_limit=ticks)) as runner:
        runner.run()
        world = runner.env.world_ids[0]
    assert _summaries(caplog) == [(f"world {world}", {"Job": job})]


@pytest.mark.parametrize("recording", [True, False], ids=["recorded", "unrecorded"])
@pytest.mark.parametrize("recorded_lane", [0, 1])
def test_every_world_reports_its_own_decisions(tmp_path: Path, monkeypatch, caplog, recorded_lane: int, recording: bool) -> None:
    """One world completes on its stop while the recorded one interrupts Job and completes Bed on one tick."""
    plans, totals = (RESTARTS, SWITCHES), (RESTARTED, SWITCHED)
    if recorded_lane == 0:
        plans, totals = plans[::-1], totals[::-1]
    seen = _follow(monkeypatch, plans)
    caplog.set_level(logging.INFO, logger="townlet.demo.runner")
    pack = _pack(tmp_path / "run", recorded_lane=recorded_lane if recording else None)
    with _runner(pack) as runner:
        runner.run()
        assert [ending.reason for ending in runner.population.episode_completions] == [
            "cap" if lane == recorded_lane else "authored_terminal" for lane in range(2)
        ]
    with DemoDatabase(runner.db_path) as database:
        recordings = database.list_scoped_recordings(run_id=runner.training_run.run_id, lane=recorded_lane)
    paths = [runner.recordings_root / row["file_path"] for row in recordings]

    lanes = [[tick["facts"][lane] for tick in seen if tick["facts"][lane] is not None] for lane in range(2)]
    assert [len(facts) for facts in lanes] == [12 if lane == recorded_lane else 9 for lane in range(2)]
    assert lanes[recorded_lane][3] == {"resolved": "Bed", "completed": True, "interrupted": "Job", "elapsed_ticks": 1}
    assert tuple(map(_count, lanes)) == totals
    assert [offers for _, offers in _summaries(caplog)] == [totals[0]]
    assert _points(tmp_path) == _expected_points(totals)
    assert len(paths) == int(recording)
    for path in paths:
        payload = msgpack.unpackb(lz4.frame.decompress(path.read_bytes()), raw=False)
        assert _count([step["interaction"] for step in payload["steps"]]) == SWITCHED
        assert payload["metadata"]["affordance_visits"] == {"Job": 2, "Bed": 1}


OWNED_BATCHES = f"SELECT value FROM system_state WHERE key LIKE '{OWNED_BATCH_PREFIX}%' ORDER BY key"


def test_counting_changes_no_reward_measure_draw_or_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def train(name: str) -> dict[str, Any]:
        with monkeypatch.context() as played:
            seen = _follow(played, *EPISODES)
            with _runner(_pack(tmp_path / name, episodes=2), episodes=2) as runner:
                runner.run()
        with closing(sqlite3.connect(runner.db_path)) as connection:
            batches = [json.loads(row[0]) for row in connection.execute(OWNED_BATCHES)]
        assert [batch["measures"]["episode_length"]["value"] for batch in batches] == [10.5, 10.5]
        return {
            "ticks": [{**tick, "observations": tick["observations"].tolist()} for tick in seen],
            "batches": batches,
            "draws": runner._last_native_checkpoint["vfs_random_state"],
            "weights": {name: value.tolist() for name, value in runner.population.q_network.state_dict().items()},
        }

    counted = train("counted")
    monkeypatch.setattr(InteractionTelemetry, "record", lambda self, batch: self)
    uncounted = train("uncounted")
    assert _points(tmp_path / "counted") == EXPECTED
    assert not any("/Completions/" in tag or "/Interruptions/" in tag for tag, _, _ in _points(tmp_path / "uncounted"))
    assert counted == uncounted
    assert sum(sum(tick["rewards"]) for tick in counted["ticks"]) == 14.0


@pytest.mark.parametrize("site", ["tick", "insert_owned_batch", "_publish_observed_episode", "_publish_checkpoint"])
def test_a_replayed_episode_is_counted_once(tmp_path: Path, monkeypatch, caplog, site: str) -> None:
    """The second episode fails at ``site``. A resume from the last save drops what it published and replays it."""
    _follow(monkeypatch, *EPISODES)
    monkeypatch.setattr(DemoRunner, "HEARTBEAT_INTERVAL", 1)
    monkeypatch.setattr(DemoRunner, "SUMMARY_INTERVAL", 1)
    pack = _pack(tmp_path / "run", episodes=2)
    with monkeypatch.context() as broken:
        if site == "tick":
            broken.setattr(VectorizedPopulation, "step_population", _failing_step())
        else:
            owner = DemoDatabase if site == "insert_owned_batch" else DemoRunner
            broken.setattr(owner, site, _failing_publication(getattr(owner, site), episode=2 if site == "_publish_checkpoint" else 1))
        with pytest.raises(RuntimeError, match=FAILED), _runner(pack, episodes=2) as runner:
            runner.run()
    discarded = {(tag, value) for tag, episode, value in _points(tmp_path) if episode == 1}
    assert bool(discarded) == (site != "tick")

    caplog.set_level(logging.INFO, logger="townlet.demo.runner")
    with _runner(pack, episodes=2) as runner:
        runner.run()
        assert runner.current_episode == 2
    assert _points(tmp_path) == EXPECTED
    assert [offers for _, offers in _summaries(caplog)] == [SWITCHED]


FAILED = "the second episode fails"


def _failing_step():
    """Fail once the environment has resolved the tick on which world 0 interrupts Job and completes Bed."""
    step = VectorizedPopulation.step_population

    def failing(population, env):
        result = step(population, env)
        if population._accepted.batch_episode == 1 and env.global_tick == 4:
            raise RuntimeError(FAILED)
        return result

    return failing


def _failing_publication(publish, *, episode: int):
    def failing(owner, *args, **kwargs):
        current = owner.current_episode if isinstance(owner, DemoRunner) else args[0].batch_episode
        if current == episode:
            raise RuntimeError(FAILED)
        return publish(owner, *args, **kwargs)

    return failing
