"""T39 (C07/C13): one owned outcome ledger reaches every persisted output of a real run.

The real compiler, runner, population, DAC, SQLite, TensorBoard, registry, recorder and
replay/export reader execute normally. The test controls only action selection, observes
``env.step`` as the independent witness, and holds the recording writer behind a barrier so
every run reaches its ordinary shutdown with accepted recording work still queued.
"""

from __future__ import annotations

import hashlib
import json
import math
import signal
import threading
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, get_args
from unittest.mock import patch

import lz4.frame
import msgpack
import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util.tensor_util import make_ndarray

from tests.test_townlet.regressions.fixtures.episode_lanes import LEVEL_NAME, action_ids, copy_authored_config
from tests.test_townlet.utils.demo_db import latest_episodes, owned_batch
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.database import DemoDatabase
from townlet.demo.run_identity import training_event_directory
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.population.runtime_registry import OwnedSinkBatch, verify_owned_sink_reconciliation
from townlet.population.vectorized import VectorizedPopulation
from townlet.recording.receipts import RecordingDrainError
from townlet.recording.recorder import EpisodeRecorder, RecordingWriter
from townlet.recording.replay import ReplayManager
from townlet.training.episode import NativeCompletionReason
from townlet.training.tensorboard_logger import TensorBoardLogger

WORLDS = ("joint-cedar", "joint-elm")
LIFESPAN = 10
WATCHDOG_SECONDS = 600  # Deadlock guard only; ordering comes from the drain barrier.
AT = "authored_terminal"

# scenario -> (runner controls, per-episode lane endings (survival, reason), vector ticks, status)
SCENARIOS: dict[str, tuple[dict[str, Any], list[list[tuple[int, str]]], list[int], str]] = {
    "lanes-2-5": ({"end_ticks": (2, 5)}, [[(2, AT), (5, AT)]] * 2, [5, 5], "completed"),
    "lanes-5-2": ({"end_ticks": (5, 2)}, [[(5, AT), (2, AT)]] * 2, [5, 5], "completed"),
    "horizon": ({"end_ticks": (2, None)}, [[(2, AT), (LIFESPAN, "cap")]] * 2, [LIFESPAN] * 2, "completed"),
    "cap": ({"end_ticks": (2, None), "cap": 4}, [[(2, AT), (4, "cap")]] * 2, [4, 4], "completed"),
    "budget": ({"end_ticks": (2, 5), "budget": 9}, [[(2, AT), (5, AT)], [(1, "budget"), (1, "budget")]], [5, 1], "completed"),
    "shutdown": (
        {"end_ticks": (5, 2), "interrupt_at": 3, "interval": 1},
        # The stop lands inside episode 1, which is discarded and reaches no sink.
        [[(5, AT), (2, AT)]],
        [5],
        "interrupted",
    ),
    "writer-failure": ({"end_ticks": (2, 5), "refuse_index": True}, [[(2, AT), (5, AT)]] * 2, [5, 5], "failed"),
}


def test_scenarios_cover_every_native_ending_reason() -> None:
    # ``checkpoint`` has no producer inside ``DemoRunner.run``; it is reconciled at the sink boundary.
    reached = {reason for _, endings, _, _ in SCENARIOS.values() for lanes in endings for _, reason in lanes}
    # ``shutdown`` discards its open episode, so no sink ever observes that reason.
    assert not reached & {"checkpoint", "shutdown"}
    assert reached | {"checkpoint", "shutdown"} == set(get_args(NativeCompletionReason))


@dataclass
class Observed:
    runner: DemoRunner
    interval: int
    ticks: list[dict[str, Any]] = field(default_factory=list)
    batches: list[OwnedSinkBatch] = field(default_factory=list)
    published: list[tuple[Any, tuple]] = field(default_factory=list)
    frozen: dict[int, tuple[Any, Any]] = field(default_factory=dict)
    queued_at_drain: list[int] = field(default_factory=list)
    error: BaseException | None = None


def _outcome_snapshot(event) -> tuple:
    outcome = event.outcome
    rewards = (event.reward_total, event.reward_extrinsic, event.reward_intrinsic, event.reward_shaping)
    return (event.world_id, event.world_episode_seq, outcome.reason, outcome.survival_time, rewards,
            outcome.final_observation.clone(), outcome.final_state.clone())  # fmt: skip


def _run(tmp_path: Path, *, end_ticks, interval=2, cap=None, budget=None, interrupt_at=None, refuse_index=False) -> Observed:
    pack = copy_authored_config(tmp_path / "pack", lifespan=LIFESPAN if cap is None else cap, num_agents=2)
    path = pack / "levels" / LEVEL_NAME / "run.yaml"
    authored = yaml.safe_load(path.read_text())
    authored["run"]["envelope"]["recording"] = {
        "enabled": True,
        "output_dir": "recordings",
        "max_queue_size": 100,
        "lane": 0,
        "compression": "lz4",
        "criteria": {"periodic": {"interval": interval}},
    }
    path.write_text(yaml.safe_dump(authored, sort_keys=False))
    holder: dict[str, Any] = {"episode": -1}
    release_writer = threading.Event()
    real_reset, real_step, real_drain = VectorizedPopulation.reset, VectorizedHamletEnv.step, EpisodeRecorder.shutdown
    real_write, real_insert = RecordingWriter._write_episode, DemoDatabase.insert_owned_batch
    real_index = DemoDatabase.insert_scoped_recording

    def reset(population, *, reservation, retired_world_ids):
        result = real_reset(population, reservation=reservation, retired_world_ids=retired_world_ids)
        holder["episode"] += 1
        runner, env = observed.runner, population.env
        if holder["episode"]:  # The previous outcome as published, read back before the next episode acts.
            previous = holder["episode"] - 1
            observed.frozen[previous] = (owned_batch(runner.db, previous), population.runtime_registry.get_owned_batch(previous))
        start = env.global_tick

        def select(q_values, agent_states, action_masks, *, draws):
            eligible = torch.nonzero(~env.dones & ~population.episode_completed, as_tuple=False).flatten()
            tick = env.global_tick + 1 - start
            names = tuple("END_LANE" if end is not None and tick >= end else "WAIT" for end in end_ticks)
            return action_ids(env, names)[eligible]

        population.exploration.select_actions = select
        return result

    def step(env, actions, *, vector_step):
        active = (~env.dones).clone()
        result = real_step(env, actions, vector_step=vector_step)
        _, rewards, dones, info = result
        components = {key: info["reward_components"][key].detach().cpu().clone() for key in ("extrinsic", "intrinsic", "shaping")}
        observed.ticks.append(
            {
                "episode": holder["episode"],
                "active": active.cpu(),
                "dones": dones.cpu().clone(),
                "rewards": rewards.detach().cpu().clone(),
                **components,
            }
        )
        episode_ticks = sum(1 for tick in observed.ticks if tick["episode"] == holder["episode"])
        if interrupt_at is not None and holder["episode"] == 1 and episode_ticks == interrupt_at:
            observed.runner._handle_shutdown(signal.SIGINT, None)
        return result

    def insert_owned(db, batch):
        observed.batches.append(batch)
        events = observed.runner.population.completed_outcomes
        observed.published.extend((event, _outcome_snapshot(event)) for event in events)
        return real_insert(db, batch)

    def gated_write(writer, metadata):
        # Barrier: no selected episode is written until ordinary shutdown has begun.
        assert release_writer.wait(WATCHDOG_SECONDS), "drain barrier never opened"
        return real_write(writer, metadata)

    def drain(recorder):
        if not release_writer.is_set():
            observed.queued_at_drain.append(recorder.queue.unfinished_tasks)
            release_writer.set()
        return real_drain(recorder)

    def index(db, **kwargs):
        if refuse_index:
            raise OSError("selected episode index refused")
        return real_index(db, **kwargs)

    with (
        patch.object(VectorizedPopulation, "reset", reset),
        patch.object(VectorizedHamletEnv, "step", step),
        patch.object(DemoDatabase, "insert_owned_batch", insert_owned),
        patch.object(DemoDatabase, "insert_scoped_recording", index),
        patch.object(RecordingWriter, "_write_episode", gated_write),
        patch.object(EpisodeRecorder, "shutdown", drain),
    ):
        runner = DemoRunner(
            config_dir=pack,
            world_roster=WorldRosterDeclaration(WORLDS),
            db_path=tmp_path / "demo.db",
            checkpoint_dir=tmp_path / "checkpoints",
            max_episodes=2,
            level_name=LEVEL_NAME,
            max_environment_steps=budget,
        )
        observed = Observed(runner=runner, interval=interval)
        try:
            with runner:
                runner.run()
        except BaseException as error:  # noqa: BLE001 - the explicit failure is itself under test.
            observed.error = error
    return observed


def _drain_error(error: BaseException | None) -> RecordingDrainError | None:
    pending = [error]
    while pending:
        candidate = pending.pop()
        if isinstance(candidate, RecordingDrainError):
            return candidate
        if candidate is not None:
            pending.extend((candidate.__cause__, candidate.__context__, *getattr(candidate, "exceptions", ())))
    return None


def _tensorboard_payload(events: EventAccumulator, episode: int) -> dict[str, Any]:
    (event,) = [event for event in events.Tensors("Owned/Batch/text_summary") if event.step == episode]
    return json.loads(make_ndarray(event.tensor_proto).item())


def _independent_lanes(ticks: list[dict[str, Any]]) -> tuple[list[int], list[tuple[float, float, float, float]]]:
    """Per-lane eligible counts and reward sums from the environment, never from a sink."""
    counts, rewards = [], []
    for lane in range(2):
        rows = [tick for tick in ticks if bool(tick["active"][lane])]
        counts.append(len(rows))
        rewards.append(tuple(math.fsum(float(row[key][lane]) for row in rows) for key in ("rewards", "extrinsic", "intrinsic", "shaping")))
    return counts, rewards


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_joint_owned_output_pipeline(tmp_path: Path, scenario: str) -> None:
    controls, endings, vector_ticks, status = SCENARIOS[scenario]
    observed = _run(tmp_path, **controls)
    runner = observed.runner
    run_id = runner.training_run.run_id
    drain_error = _drain_error(observed.error)
    if status == "failed":
        assert drain_error is not None and drain_error.run_id == run_id, observed.error
    else:
        assert observed.error is None, observed.error
    # Ordinary shutdown reached the drain while accepted recording work was still owned by the queue.
    assert len(observed.queued_at_drain) == 1 and observed.queued_at_drain[0] > 0
    episodes = len(endings)
    assert [batch.batch_episode for batch in observed.batches] == list(range(episodes))

    events = EventAccumulator(str(training_event_directory(runner.db_path, run_id=run_id)), size_guidance={"tensors": 0}).Reload()
    registry = runner.population.runtime_registry
    with closing(DemoDatabase(runner.db_path)) as db:
        sql = [owned_batch(db, episode) for episode in range(episodes)]
        rows = {row["episode_id"]: row for row in latest_episodes(db, limit=100)}
        index_rows = db.list_scoped_recordings(run_id=run_id, lane=0)
        assert db.get_system_state("training_status") == status
        telemetry = json.loads(db.get_system_state("effective_telemetry"))
    tensorboard = [_tensorboard_payload(events, episode) for episode in range(episodes)]
    assert make_ndarray(events.Tensors("Owned/Terminal_Status/text_summary")[-1].tensor_proto).item() == status.encode()
    assert registry.owned_terminal_status == status

    # The registry is a live view of the latest batch; earlier receipts were read at their boundary.
    registry_receipts = [observed.frozen[episode][1] for episode in range(episodes - 1)] + [registry.get_owned_batch(episodes - 1)]

    # One ledger: every sink reconciles to the published batch, which matches the environment.
    sequences = []
    for episode, expected in enumerate(endings):
        batch = observed.batches[episode]
        payload = verify_owned_sink_reconciliation(
            batch, sql=sql[episode], tensorboard=tensorboard[episode], registry=registry_receipts[episode]
        )
        ticks = [tick for tick in observed.ticks if tick["episode"] == episode]
        counts, rewards = _independent_lanes(ticks)
        assert counts == [survival for survival, _ in expected]
        assert payload["clocks"]["vector_ticks"] == len(ticks) == vector_ticks[episode]
        assert payload["clocks"]["eligible_transitions"] == sum(counts)
        assert payload["native_completions"] == len(expected)
        for lane, (survival, reason) in enumerate(expected):
            owned = payload["lanes"][lane]
            assert (owned["world_id"], owned["survival_time"], owned["completion_reason"]) == (WORLDS[lane], survival, reason)
            assert owned["native_completion"] is True
            totals = tuple(owned[f"{name}_reward"] for name in ("total", "extrinsic", "intrinsic", "shaping"))
            assert totals == pytest.approx(rewards[lane], rel=1e-5, abs=1e-6)
        sequences.append([lane["world_episode_seq"] for lane in payload["lanes"]])
        row = rows[episode]
        slot = payload["lanes"][0]
        assert (row["survival_time"], row["completion_reason"]) == (slot["survival_time"], slot["completion_reason"])
        assert (row["batch_episode_steps"], row["live_agent_transitions"]) == (vector_ticks[episode], sum(counts))
        assert [row[f"{name}_reward"] for name in ("total", "extrinsic", "intrinsic", "shaping")] == [
            slot[f"{name}_reward"] for name in ("total", "extrinsic", "intrinsic", "shaping")
        ]
    assert [seq[0] + 1 for seq in sequences[:-1]] == [seq[0] for seq in sequences[1:]]
    assert all(len(set(seq)) == 1 for seq in sequences)

    # Earlier outcomes are frozen: SQL still holds exactly what each earlier boundary published.
    # A discarded open episode also froze the boundary before it.
    assert sorted(observed.frozen) == list(range(episodes - (status != "interrupted")))
    assert all(observed.frozen[episode][0] == sql[episode] for episode in observed.frozen)
    assert len(observed.published) == sum(len(lanes) for lanes in endings)
    for event, snapshot in observed.published:
        now = _outcome_snapshot(event)
        assert now[:5] == snapshot[:5] and torch.equal(now[5], snapshot[5]) and torch.equal(now[6], snapshot[6])
    # No post-terminal row became experience: replay holds exactly the eligible transitions.
    live = sum(int(tick["active"].sum()) for tick in observed.ticks)
    assert runner.population.replay_buffer.retained_transitions == live

    # Selected recordings: one readable file and one committed index row per selected episode,
    # with receipts naming exactly that file and row; unselected work resolves without output.
    selected = [episode for episode in range(episodes) if episode % observed.interval == 0]
    receipts = tuple(runner.recorder.writer.receipts) if drain_error is not None else runner.recorder.shutdown()
    by_episode: dict[int, set] = {}
    for receipt in receipts:
        by_episode.setdefault(receipt.ticket.episode, set()).add((receipt.status, receipt.path, receipt.index_id))
    if status == "interrupted":
        # The discarded episode's provisional frames resolve without output.
        assert by_episode.pop(episodes) == {("discarded", None, None)}
    assert sorted(by_episode) == list(range(episodes))
    if status == "failed":
        assert index_rows == []
        assert {state[0] for episode in selected for state in by_episode[episode]} == {"failed"}
        assert drain_error.errors and all(receipt.status != "persisted" for receipt in receipts)
    else:
        assert [row["episode_id"] for row in index_rows] == selected
    replay = ReplayManager(runner.db_path, runner.recordings_root, run_id=run_id, lane=0)
    for row in index_rows:
        episode = row["episode_id"]
        assert by_episode[episode] == {("persisted", (runner.recordings_root / row["file_path"]), row["index_id"])}
        data = (runner.recordings_root / row["file_path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["file_sha256"] and row["codec"] == "lz4"
        artifact = msgpack.unpackb(lz4.frame.decompress(data), raw=False)
        assert artifact["metadata"] == json.loads(row["metadata_json"])
        slot = sql[episode]["lanes"][0]
        metadata = artifact["metadata"]
        assert (metadata["episode_id"], metadata["survival_steps"], metadata["completion_reason"]) == (
            episode,
            slot["survival_time"],
            slot["completion_reason"],
        )
        for name in ("total", "extrinsic", "intrinsic", "shaping"):
            assert metadata[f"{name}_reward"] == row[f"{name}_reward"] == slot[f"{name}_reward"]
        frames = artifact["steps"]
        assert [frame["step"] for frame in frames] == list(range(slot["survival_time"])) and row["frame_count"] == len(frames)
        assert [frame["done"] for frame in frames] == [False] * (len(frames) - 1) + [slot["completion_reason"] == AT]
        assert math.fsum(frame["reward"] for frame in frames) == pytest.approx(slot["total_reward"], rel=1e-5, abs=1e-6)
        # Export input: the replay reader serves the same verified episode.
        assert replay.load_episode(episode) and replay.get_metadata() == metadata and replay.get_total_steps() == len(frames)
    for episode in set(range(episodes)) - set(selected):
        assert by_episode[episode] == {("not_selected", None, None)}
        assert not replay.load_episode(episode)
    assert [item["episode_id"] for item in replay.list_recordings()] == sorted((row["episode_id"] for row in index_rows), reverse=True)

    # Periodic selection is reported from the executing run envelope.
    assert telemetry["settings"]["run"]["envelope"]["recording"]["criteria"] == {
        "periodic": {"interval": observed.interval},
    }

    # Malformed sink controls refuse: each tampered receipt names its sink; damaged bytes never export.
    batch = observed.batches[0]
    good = {"sql": sql[0], "tensorboard": tensorboard[0], "registry": registry_receipts[0]}
    for sink, name in (("sql", "SQL"), ("tensorboard", "TensorBoard"), ("registry", "registry")):
        damaged = json.loads(json.dumps(good[sink]))
        damaged["lanes"][0]["survival_time"] += 1
        with pytest.raises(ValueError, match=name):
            verify_owned_sink_reconciliation(batch, **{**good, sink: damaged})
    if index_rows:
        artifact_path = runner.recordings_root / index_rows[0]["file_path"]
        corrupt = bytearray(artifact_path.read_bytes())
        corrupt[-1] ^= 0xFF
        artifact_path.write_bytes(bytes(corrupt))
        assert not replay.load_episode(index_rows[0]["episode_id"])

    # The ``checkpoint`` ending reaches the same three real sinks from this run's own ledger.
    cut = replace(
        batch, lanes=tuple(replace(lane, completion_reason="checkpoint", terminal_id=None, terminal_outcome=None) for lane in batch.lanes)
    )
    with DemoDatabase(tmp_path / "boundary.db") as db, TensorBoardLogger(tmp_path / "boundary-events", segment=0, flush_every=10) as logger:
        db.insert_owned_batch(cut)
        logger.log_owned_batch(cut, episode_metrics=None)
        logger.flush()
        registry.record_owned_batch(cut, survival_by_agent={lane.agent_id: lane.survival_time for lane in cut.lanes})
        replayed = EventAccumulator(str(tmp_path / "boundary-events"), size_guidance={"tensors": 0}).Reload()
        receipt = verify_owned_sink_reconciliation(
            cut, sql=owned_batch(db, 0), tensorboard=_tensorboard_payload(replayed, 0), registry=registry.get_owned_batch(0)
        )
    assert {lane["completion_reason"] for lane in receipt["lanes"]} == {"checkpoint"}
