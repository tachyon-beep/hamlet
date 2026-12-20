"""Real authored runner artifacts agree through persistence, playback and exports."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import inspect
import json
import math
import os
import queue
import random
import shutil
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lz4.frame
import msgpack
import pytest
import torch
from tensorboard.compat.proto.types_pb2 import DT_DOUBLE, DT_INT64

from scripts.l2_baseline import cmd_curves
from scripts.l2_token_regression import write_training_curves
from tests.test_townlet.regressions.fixtures.episode_lanes import LEVEL_NAME
from tests.test_townlet.regressions.test_episode_lane_sinks import chart_value, events_for, run_lane_runner
from townlet.demo.database import DemoDatabase
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.runner import DemoRunner
from townlet.environment.reward_ledger import derive_composition
from townlet.recording.data_structures import (
    RECORDING_FORMAT_VERSION,
    EpisodeEndMarker,
    EpisodeMetadata,
    RecordedStep,
    validate_recording_episode,
)
from townlet.recording.recorder import RecordingWriter, _Boundary, _Capture
from townlet.recording.replay import ReplayManager
from townlet.training.checkpoint_utils import persist_checkpoint_digest
from townlet.training.load_modes import checkpoint_path, run_directory, select_latest_checkpoint

REWARD_FIELDS = {
    "reward": "total_reward",
    "extrinsic_reward": "extrinsic_reward",
    "intrinsic_reward": "intrinsic_reward",
    "shaping_reward": "shaping_reward",
    "adjustment_reward": "adjustment_reward",
    "composition_reward": "composition_reward",
}
CURVE_HEADER = (
    "episode,live_transitions_agent0,batch_episode_steps,live_agent_transitions,"
    "total_live_agent_transitions_cumulative,epsilon,intrinsic_weight"
)


def _json_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _unpack(path: Path) -> dict:
    return msgpack.unpackb(lz4.frame.decompress(path.read_bytes()), raw=False)


@dataclass
class PersistedRun:
    root: Path
    runner: DemoRunner
    ticks: list[dict]
    episodes: list[dict]
    recordings: list[dict]
    payloads: list[dict]
    accepted: list[RecordedStep | EpisodeEndMarker]
    outcome: dict


@pytest.fixture(scope="module")
def persisted_run(tmp_path_factory: pytest.TempPathFactory):
    """Use ordinary public cleanup, then inspect once before any replay/export opens."""
    root = tmp_path_factory.mktemp("episode-lane-artifacts")
    run_dir = root / "run"
    accepted: list[RecordedStep | EpisodeEndMarker] = []
    dequeued: list[RecordedStep | EpisodeEndMarker] = []
    published_sizes: dict[int, tuple[int, int]] = {}
    insert = DemoDatabase.insert_scoped_recording

    def observe_insert(database: DemoDatabase, **fields: Any) -> int:
        index_id = insert(database, **fields)
        published_sizes[index_id] = fields["compressed_size"], fields["file_size"]
        return index_id

    original_put, original_get = queue.Queue._put, queue.Queue._get
    source_root = Path(__file__).resolve().parents[3]
    source_paths = {
        model.__name__: Path(inspect.getfile(model)).resolve()
        for model in (DemoRunner, DemoDatabase, RecordedStep, RecordingWriter, ReplayManager, LiveInferenceServer)
    }
    outcome: dict = {
        "status": "started",
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=source_root, check=True, capture_output=True, text=True
        ).stdout.strip(),
        "source_identity": {
            name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name, path in source_paths.items()
        },
    }

    def recording_entry(item: Any) -> RecordedStep | EpisodeEndMarker | None:
        if isinstance(item, _Capture):
            return item.frame
        if isinstance(item, _Boundary):
            return item.marker
        if isinstance(item, (RecordedStep, EpisodeEndMarker)):
            return item
        return None

    def describe_entry(item: Any) -> dict[str, Any]:
        observed = recording_entry(item)
        if observed is not None:
            return {"kind": type(item).__name__, "data": asdict(observed)}
        return {"kind": type(item).__name__, "repr": repr(item)}

    def put(real_queue: queue.Queue, item: Any) -> None:
        original_put(real_queue, item)
        observed = recording_entry(item)
        if observed is not None:
            accepted.append(observed)

    def get(real_queue: queue.Queue) -> Any:
        item = original_get(real_queue)
        observed = recording_entry(item)
        if observed is not None:
            dequeued.append(observed)
        return item

    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.chdir(root)
            monkeypatch.setattr(DemoDatabase, "insert_scoped_recording", observe_insert)
            monkeypatch.setattr(queue.Queue, "_put", put)
            monkeypatch.setattr(queue.Queue, "_get", get)
            runner, ticks, _ = run_lane_runner(run_dir, episodes=2, budget=None, cap=None, end_ticks=(2, 5), real_dac=True, recording=True)
        assert runner.recorder is not None
        recorder = runner.recorder
        with recorder.queue.mutex:
            outstanding = list(recorder.queue.queue)
        with closing(sqlite3.connect(runner.db_path)) as connection:
            connection.row_factory = sqlite3.Row
            episodes = [dict(row) for row in connection.execute("SELECT * FROM episodes ORDER BY episode_id")]
        run_id = runner.training_run.run_id
        with DemoDatabase(runner.db_path) as reopened:
            recordings = reopened.list_scoped_recordings(run_id=run_id, lane=0)
            assert reopened.list_scoped_recordings(run_id=run_id, lane=1) == []
        payloads = []
        files = []
        for recording in recordings:
            path = runner.recordings_root / recording["file_path"]
            assert path.resolve().is_relative_to(run_directory(runner.checkpoint_dir, run_id).resolve())
            files.append({"path": str(path), "exists": path.is_file()})
            if path.is_file():
                compressed = path.read_bytes()
                serialized = lz4.frame.decompress(compressed)
                assert recording["recording_reason"] == "periodic"
                assert (recording["compressed_size_bytes"], recording["file_size_bytes"]) == (len(compressed), len(serialized))
                assert published_sizes[recording["index_id"]] == (len(compressed), len(serialized))
                payloads.append(msgpack.unpackb(serialized, raw=False))
                files[-1].update(
                    sha256=hashlib.sha256(compressed).hexdigest(), compressed_size=len(compressed), serialized_size=len(serialized)
                )
        outcome.update(
            accepted=[{"kind": type(item).__name__, "data": asdict(item)} for item in accepted],
            dequeued=[{"kind": type(item).__name__, "data": asdict(item)} for item in dequeued],
            outstanding=[describe_entry(item) for item in outstanding],
            buffered=[asdict(item) for item in recorder.writer.episode_buffer],
            writer_alive=recorder.writer_thread.is_alive(),
            files=files,
            episodes=episodes,
            recordings=recordings,
            ticks=_json_value(ticks),
            realized_live_agent_steps=runner.completed_live_agent_steps,
            config_sha256={
                str(path.relative_to(run_dir / "pack")): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted((run_dir / "pack").rglob("*.yaml"))
            },
        )
        (root / "ordinary-cleanup.json").write_text(json.dumps(outcome, indent=2) + "\n")
        assert not outcome["writer_alive"], f"ORDINARY_RECORDING_LOSS: {outcome}"
        assert not outstanding and not recorder.writer.episode_buffer, f"ORDINARY_RECORDING_LOSS: {outcome}"
        assert [id(item) for item in dequeued] == [id(item) for item in accepted], f"ORDINARY_RECORDING_LOSS: {outcome}"
        assert len(recordings) == len(payloads) == 2, f"ORDINARY_RECORDING_LOSS: {outcome}"
        assert len([item for item in accepted if isinstance(item, RecordedStep)]) == 4
        assert len([item for item in accepted if isinstance(item, EpisodeEndMarker)]) == 2
        assert len(episodes) == runner.current_episode == 2
        assert runner.completed_live_agent_steps == sum(int(item["active"].sum()) for item in ticks) == 14
        # Realized metadata is measured from this actual runner, never synthesized from batch size.
        (run_dir / "meta.json").write_text(json.dumps({"realized_live_agent_steps": runner.completed_live_agent_steps}) + "\n")
        outcome["status"] = "ordinary_cleanup_passed"
        yield PersistedRun(root, runner, ticks, episodes, recordings, payloads, accepted, outcome)
    except BaseException as error:
        outcome.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        (root / "ordinary-cleanup.json").write_text(json.dumps(outcome, indent=2) + "\n")
        evidence_dir = os.environ.get("EPISODE_LANE_ARTIFACT_EVIDENCE_DIR")
        if evidence_dir is not None:
            shutil.copytree(root, Path(evidence_dir) / root.name)


def _episode_rewards_from_frames(steps: list[dict]) -> dict[str, float]:
    totals = {
        metadata_key: math.fsum(row[frame_key] for row in steps)
        for frame_key, metadata_key in REWARD_FIELDS.items()
        if metadata_key != "composition_reward"
    }
    totals["composition_reward"] = math.fsum(
        (
            totals["total_reward"],
            -totals["extrinsic_reward"],
            -totals["intrinsic_reward"],
            -totals["shaping_reward"],
            -totals["adjustment_reward"],
        )
    )
    return totals


def _assert_payload_ledger(data: dict, ticks: list[dict], action_ids: dict[str, int]) -> None:
    """Independent semantic proof; structural validation cannot infer true eligibility."""
    metadata = data["metadata"]
    observed = [item for item in ticks if item["episode"] == metadata["episode_id"] and bool(item["active"][0])]
    assert data["version"] == RECORDING_FORMAT_VERSION
    assert metadata["completion_reason"] == "authored_terminal"
    assert len(data["steps"]) == metadata["live_transitions"] == len(observed) == 2
    usage = Counter(int(item["actions"][0]) for item in observed)
    assert metadata["custom_action_uses"] == {name: usage[number] for name, number in action_ids.items() if usage[number]}
    for index, (frame, tick) in enumerate(zip(data["steps"], observed, strict=True)):
        assert frame["step"] == index
        assert frame["action"] == int(tick["actions"][0])
        assert frame["done"] == bool(tick["dones"][0])
        assert frame["state"] == pytest.approx(tick["meters"][0].tolist())
        assert frame["reward"] == pytest.approx(float(tick["rewards"][0]), rel=1e-5, abs=1e-6)
        for name in ("extrinsic", "intrinsic", "shaping", "adjustment", "composition"):
            assert frame[f"{name}_reward"] == pytest.approx(float(tick["components"][name][0]), rel=1e-5, abs=1e-6)
    for metadata_key, expected in _episode_rewards_from_frames(data["steps"]).items():
        assert metadata[metadata_key] == expected
    assert data["steps"][0]["reward"] > 0.0
    assert data["steps"][0]["shaping_reward"] > 0.0
    # With no composition step, the column carries only the float32 rounding of the delivered reward. That
    # rounding is not zero here, so a sink that drops or zeroes the column fails these two checks.
    first = data["steps"][0]
    assert first["composition_reward"] == derive_composition(
        first["reward"], first["extrinsic_reward"], first["intrinsic_reward"], first["shaping_reward"], first["adjustment_reward"]
    )
    assert first["composition_reward"] != 0.0
    assert data["steps"][1]["reward"] == 0.0


def test_ordinary_two_episode_files_index_sql_and_tb_match_actual_eligible_ledger(persisted_run: PersistedRun) -> None:
    run = persisted_run
    assert run.runner.env is not None
    accumulator = events_for(run.runner)
    accepted = iter(run.accepted)
    for episode, (payload, recording, row) in enumerate(zip(run.payloads, run.recordings, run.episodes, strict=True)):
        queued_frames = []
        for item in accepted:
            if isinstance(item, EpisodeEndMarker):
                marker = item
                break
            queued_frames.append(asdict(item))
        queued = msgpack.unpackb(msgpack.packb({"metadata": asdict(marker.metadata), "steps": queued_frames}), raw=False)
        assert payload["metadata"] == queued["metadata"]
        assert payload["steps"] == queued["steps"]
        _assert_payload_ledger(payload, run.ticks, run.runner.env.action_ids)
        # The level has no temporal mechanics, so frames carry no clock or progress, not 00:00 / 0% (#104).
        assert not run.runner.env.enable_temporal_mechanics
        assert all(frame["time_of_day"] is None and frame["interaction_progress"] is None for frame in payload["steps"])
        # The runner records its own level's arena (the two-size probe covers a non-8x8 level).
        assert payload["metadata"]["substrate"]["sizes"] == [axis.size for axis in run.runner.level.arena.arena.axes] == [8, 8]
        observed = [item for item in run.ticks if item["episode"] == episode]
        layout = observed[0]["layout"]
        assert not torch.equal(layout[0], layout[1])
        expected_layout = {name: layout[0, slot].tolist() for name, slot in run.runner.env.affordance_slots.items()}
        assert payload["affordances"] == payload["metadata"]["affordance_layout"] == expected_layout
        assert torch.stack([item["active"] for item in observed]).sum(dim=0).tolist() == [2, 5]
        assert row["live_transitions"] == recording["frame_count"] == 2
        assert row["batch_episode_steps"] == 5
        assert row["live_agent_transitions"] == 7
        assert row["completion_reason"] == recording["completion_reason"] == "authored_terminal"
        assert (recording["run_id"], recording["lane"], recording["episode_id"]) == (run.runner.training_run.run_id, 0, episode)
        assert json.loads(recording["metadata_json"]) == payload["metadata"]
        assert recording["final_done"] == int(payload["steps"][-1]["done"])
        assert recording["codec"] == "lz4"
        assert recording["file_sha256"] == hashlib.sha256((run.runner.recordings_root / recording["file_path"]).read_bytes()).hexdigest()
        for metadata_key in REWARD_FIELDS.values():
            assert recording[metadata_key] == pytest.approx(payload["metadata"][metadata_key], rel=1e-5, abs=1e-6)
        for agent in range(2):
            assert chart_value(accumulator, f"agent_{agent}/Episode/Live_Transitions", episode=episode, dtype=DT_INT64) == (2, 5)[agent]
            for frame_key, metadata_key in REWARD_FIELDS.items():
                values = [
                    float(item["rewards"][agent] if frame_key == "reward" else item["components"][frame_key.removesuffix("_reward")][agent])
                    for item in observed
                    if bool(item["active"][agent])
                ]
                total = math.fsum(values)
                tag = "Total" if frame_key == "reward" else frame_key.removesuffix("_reward").title()
                assert chart_value(accumulator, f"agent_{agent}/Episode/{tag}_Reward", episode=episode, dtype=DT_DOUBLE) == pytest.approx(
                    total, rel=1e-5, abs=1e-6
                )
                if agent == 0:
                    assert row[metadata_key] == pytest.approx(total, rel=1e-5, abs=1e-6)


@pytest.mark.asyncio
async def test_actual_replay_manager_and_observer_seek_back_reset_and_episode_reload(
    persisted_run: PersistedRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = persisted_run
    with DemoDatabase(run.runner.db_path) as database:
        run_id = run.runner.training_run.run_id
        replay = ReplayManager(database, run.runner.recordings_root, run_id=run_id, lane=0)
        for episode, payload in enumerate(run.payloads):
            assert replay.load_episode(episode)
            assert replay.steps == payload["steps"]
            for index in (0, 1, 0, 1):
                assert replay.seek(index)
                assert replay.get_current_cumulative_reward() == pytest.approx(
                    sum(frame["reward"] for frame in payload["steps"][: index + 1])
                )
            replay.reset()
            assert replay.get_current_cumulative_reward() == pytest.approx(payload["steps"][0]["reward"])
    monkeypatch.chdir(run.root)

    class Transport:
        def __init__(self) -> None:
            self.messages: list[dict] = []

        async def send_json(self, message: dict) -> None:
            self.messages.append(copy.deepcopy(message))

    server = LiveInferenceServer(
        world_roster=run.runner.world_roster,
        source_run_id=run.runner.training_run.run_id,
        checkpoint_dir=run.runner.checkpoint_dir,
        level_name=LEVEL_NAME,
        port=8766,
        step_delay=0.01,
        total_episodes=2,
        config_dir=run.runner.config_dir,
        source_db_path=run.runner.db_path,
    )
    client = Transport()
    server.clients.add(client)
    try:
        await server.startup()
        for episode in (0, 1, 0):
            payload = run.payloads[episode]
            await server._handle_load_replay(client, {"run_id": server.source_run_id, "lane": 0, "episode_id": episode})
            loaded = client.messages[-2]
            assert loaded["type"] == "replay_loaded" and loaded["total_steps"] == 2
            assert loaded["metadata"]["completion_reason"] == "authored_terminal"
            for index in (0, 1, 0, 1):
                await server._handle_replay_control(client, {"action": "seek", "seek_step": index})
                update = client.messages[-1]
                frame = payload["steps"][index]
                assert update["type"] == "state_update" and update["mode"] == "replay"
                assert update["episode_id"] == episode and update["step"] == frame["step"]
                for name in REWARD_FIELDS:
                    assert update[name] == frame[name]
                assert update["cumulative_reward"] == pytest.approx(sum(item["reward"] for item in payload["steps"][: index + 1]))
                agent = update["grid"]["agents"][0]
                assert (agent["x"], agent["y"]) == tuple(frame["position"])
                assert agent["last_action"] == frame["action"]
                assert list(update["agent_meters"]["agent_0"]["meters"].values()) == frame["state"]
                assert update["replay_metadata"]["current_step"] == index
                assert update["replay_metadata"]["completion_reason"] == payload["metadata"]["completion_reason"]
                for name in REWARD_FIELDS.values():
                    assert update["replay_metadata"][name] == payload["metadata"][name]
                assert update["q_values"] == (frame["q_values"] or [])
                assert update["step_reward"] == frame["reward"]
                assert update["temporal"] == {
                    "time_of_day": frame["time_of_day"],
                    "interaction_progress": frame["interaction_progress"],
                    "agent_age": index + 1,
                    "lifetime_progress": None,
                }
            await server._handle_command(client, {"command": "reset"})
            assert client.messages[-1]["replay_metadata"]["current_step"] == 0
            assert client.messages[-1]["cumulative_reward"] == pytest.approx(payload["steps"][0]["reward"])
        (run.root / "observer-messages.json").write_text(json.dumps(client.messages, indent=2) + "\n")
    finally:
        await server.shutdown()
        assert server.replay_manager is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field",
    (
        "completed_live_agent_steps",
        "vfs_random_state",
        "completed_boundary_key",
        "manifest_digest",
        "world_episode_seqs",
        "command_draw_domain",
        "missing_domain",
        "missing_rng",
        "version",
    ),
)
async def test_observer_refuses_contradictory_completed_checkpoint_before_publication(persisted_run, tmp_path, monkeypatch, field):
    runner = persisted_run.runner
    publication = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
    assert publication is not None and publication.next_episode == 2
    source = publication.path
    accepted = source.read_bytes()
    # Re-saved on the training device: only the named field may contradict the source.
    payload = torch.load(source, weights_only=False)
    assert payload["native_boundary"]["kind"] == "COMPLETED"
    if field == "completed_live_agent_steps":
        payload[field] += 1
        expected = "continuation fields"
    elif field == "vfs_random_state":
        payload[field] = copy.deepcopy(payload[field])
        payload[field]["world_episode_seqs"][0] += 1
        expected = "VFS context disagrees"
    elif field == "completed_boundary_key":
        payload["native_boundary"]["world_state"][field] += 1
        expected = "completed checkpoint disagrees with last world closure"
    elif field == "manifest_digest":
        payload["native_boundary"]["world_state"][field] = "0" * 64
        expected = "world snapshot declaration"
    elif field == "command_draw_domain":
        payload[field] = "world-cursor"
        expected = "command_draw_domain"
    elif field == "missing_domain":
        del payload["command_draw_domain"]
        expected = "command_draw_domain"
    elif field == "missing_rng":
        del payload["native_boundary"]["rng_state"]
        expected = "rng_state"
    elif field == "version":
        payload[field] -= 1
        expected = "Unsupported checkpoint version"
    else:
        payload["population_state"]["vector_step_progress"]["accepted_identity"][field][0] += 1
        expected = "disagree with the last closed world episode"
    path = checkpoint_path(
        tmp_path, run_id=runner.training_run.run_id, sequence=publication.sequence, next_episode=publication.next_episode
    )
    path.parent.mkdir()
    torch.save(payload, path)
    persist_checkpoint_digest(path)

    monkeypatch.chdir(tmp_path)
    server = LiveInferenceServer(
        world_roster=runner.world_roster,
        source_run_id=runner.training_run.run_id,
        checkpoint_dir=tmp_path,
        level_name=LEVEL_NAME,
        port=8766,
        step_delay=0.01,
        total_episodes=2,
        config_dir=runner.config_dir,
    )
    try:
        server._initialize_components()
        weights = copy.deepcopy(server.population.q_network.state_dict())
        vfs = server.env.vfs_random_state()
        python_rng, torch_rng = random.getstate(), torch.get_rng_state()
        with pytest.raises(ValueError, match=expected):
            await server._check_and_load_checkpoint()
        assert server.current_checkpoint_path is None
        assert source.read_bytes() == accepted
        assert server.env.vfs_random_state() == vfs
        assert random.getstate() == python_rng and torch.equal(torch.get_rng_state(), torch_rng)
        for key, tensor in server.population.q_network.state_dict().items():
            assert torch.equal(tensor, weights[key])
    finally:
        await server.shutdown()


def test_both_real_exporters_use_same_run_and_actual_fourteen_transition_metadata(persisted_run: PersistedRun) -> None:
    run = persisted_run
    run_dir = run.runner.db_path.parent
    cmd_curves(argparse.Namespace(run_dir=str(run_dir)))
    baseline = (run_dir / "curves.csv").read_text()
    (run.root / "baseline-curves.csv").write_text(baseline)
    write_training_curves(run_dir)
    token = (run_dir / "curves.csv").read_text()
    assert token == baseline
    assert token.splitlines()[0] == CURVE_HEADER
    rows = list(csv.DictReader(token.splitlines()))
    assert [(int(row["live_transitions_agent0"]), int(row["batch_episode_steps"]), int(row["live_agent_transitions"])) for row in rows] == [
        (2, 5, 7),
        (2, 5, 7),
    ]
    assert [int(row["total_live_agent_transitions_cumulative"]) for row in rows] == [7, 14]
    transitions = list(csv.DictReader((run_dir / "transitions.csv").read_text().splitlines()))
    assert int(transitions[-1]["completed_live_agent_steps"]) == 14
    assert json.loads((run_dir / "meta.json").read_text())["realized_live_agent_steps"] == 14


def _publish_replay_copy(run: PersistedRun, root: Path, compressed: bytes, metadata: dict) -> tuple[Path, Path]:
    """Publish a copy with its own exact locator and digest in an isolated database."""
    run_id = run.runner.training_run.run_id
    relative = Path(run.recordings[0]["file_path"])
    target = root / "checkpoints" / relative
    target.parent.mkdir(parents=True)
    target.write_bytes(compressed)
    db_path = root / "demo.db"
    with DemoDatabase(db_path) as database:
        with database.recording_publication(run_id=run_id, episode_id=0, lane=0):
            database.insert_scoped_recording(
                run_id=run_id,
                lane=0,
                sequence=run.recordings[0]["sequence"],
                file_path=str(relative),
                codec="lz4",
                file_sha256=hashlib.sha256(compressed).hexdigest(),
                frame_count=metadata["live_transitions"],
                final_done=bool(run.recordings[0]["final_done"]),
                metadata=EpisodeMetadata(**metadata),
                reason="periodic",
                file_size=len(lz4.frame.decompress(compressed)),
                compressed_size=len(compressed),
            )
    return db_path, target


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("population", "world count"),
        ("duration", "lane duration"),
        ("aggregate", "invalid duration"),
        ("identity", "measures_hash"),
        ("scale", "scale"),
        ("weight", "intrinsic ledger"),
        ("base_weight", "base weight"),
        ("ledger", "term contributions"),
        ("operands", "term contributions"),
        ("contribution", "realised product"),
    ],
)
def test_recording_refuses_inconsistent_measurements_and_reward_inputs(persisted_run, change, message):
    data = copy.deepcopy(persisted_run.payloads[0])
    validate_recording_episode(data, expected_episode_id=0)
    measurements = data["metadata"]["measurements"]
    assert measurements["world_count"] == 2
    inputs = data["steps"][0]["reward_inputs"]
    if change == "population":
        measurements["aggregates"]["episode_length"]["samples"] = 999
    elif change == "duration":
        measurements["measures"]["episode_length"] = 998.0
    elif change == "aggregate":
        measurements["aggregates"]["episode_length"]["value"] = -1
    elif change == "identity":
        measurements["measures_hash"] = "x" * 64
    elif change == "scale":
        inputs["novelty"]["scale"] = -3.0
    elif change == "weight":
        inputs["novelty"]["weight"] = 0.0
    elif change == "base_weight":
        inputs["novelty"]["base_weight"] = 0.0
    elif change == "ledger":
        inputs["terms"][0]["ledger"] = "shaping"
    elif change == "operands":
        inputs["terms"][0].update(value=999.0, weight=1.0, contribution=999.0)
    elif change == "contribution":
        inputs["terms"][0]["contribution"] = 999.0
    with pytest.raises(ValueError, match=message):
        validate_recording_episode(data, expected_episode_id=0)


@pytest.mark.parametrize(
    "corruption",
    ["schema", "reason", "missing_component", "nan", "sum", "phantom", "consistent_phantom", "raw_intrinsic", "event_tick", "subtotal"],
)
def test_copied_real_artifact_corruption_is_refused_or_detected_against_ledger(persisted_run: PersistedRun, corruption: str) -> None:
    run = persisted_run
    assert run.runner.env is not None
    run_id = run.runner.training_run.run_id
    original = run.runner.recordings_root / run.recordings[0]["file_path"]
    original_digest = hashlib.sha256(original.read_bytes()).hexdigest()
    _assert_payload_ledger(_unpack(original), run.ticks, run.runner.env.action_ids)
    root = run.root / f"corruption-{corruption}"
    clean = root / "clean"
    clean_db, _ = _publish_replay_copy(run, clean, original.read_bytes(), run.payloads[0]["metadata"])
    with DemoDatabase(clean_db) as database:
        replay = ReplayManager(database, clean / "checkpoints", run_id=run_id, lane=0)
        assert replay.load_episode(0)
        assert replay.steps == run.payloads[0]["steps"]
    data = copy.deepcopy(_unpack(original))
    semantic = corruption in {"consistent_phantom", "raw_intrinsic"}
    if corruption == "schema":
        data["version"] = 1
    elif corruption == "reason":
        data["metadata"]["completion_reason"] = "unsupported"
    elif corruption == "missing_component":
        del data["steps"][0]["shaping_reward"]
    elif corruption == "nan":
        data["steps"][0]["reward"] = float("nan")
    elif corruption == "sum":
        data["steps"][0]["reward"] += 1.0
    elif corruption == "event_tick":
        data["steps"][0]["events"].update(decision_tick=1, tick=2)
    elif corruption == "subtotal":
        data["steps"][0]["reward_inputs"]["subtotal"] += 1.0
    elif corruption in {"phantom", "consistent_phantom"}:
        frame = copy.deepcopy(data["steps"][-1])
        if semantic:
            data["steps"][-1]["done"] = False
            data["steps"][-1]["events"].update(matched=[], terminal_id=None)
            data["steps"][-1]["successor_action_masks"] = frame["action_masks"]
            frame["step"] = 2
            frame["events"].update(decision_tick=2, tick=3)
            data["metadata"]["live_transitions"] = 3
            measurements = data["metadata"]["measurements"]
            measurements["measures"]["episode_length"] = 3.0
            measurements["aggregates"]["episode_length"]["value"] = 4.0  # fabricated 3 plus the other world's 5
            data["metadata"].update(_episode_rewards_from_frames([*data["steps"], frame]))
        data["steps"].append(frame)
    elif corruption == "raw_intrinsic":
        frame = data["steps"][0]
        raw = float(run.ticks[0]["components"]["intrinsic_raw"][0])
        assert raw != frame["intrinsic_reward"]
        frame["intrinsic_reward"] = raw
        extrinsic, intrinsic, shaping = (
            torch.tensor(frame[f"{key}_reward"], dtype=torch.float32) for key in ("extrinsic", "intrinsic", "shaping")
        )
        frame["reward"] = float((extrinsic + intrinsic) + shaping)
        frame["composition_reward"] = math.fsum((frame["reward"], -float(extrinsic), -raw, -float(shaping)))
        frame["reward_inputs"]["subtotal"] = frame["reward"]
        frame["reward_inputs"]["novelty"]["weight"] = 1.0
        data["metadata"].update(_episode_rewards_from_frames(data["steps"]))
    corrupt_root = root / "corrupted"
    compressed = lz4.frame.compress(msgpack.packb(data, use_bin_type=True))
    metadata = data["metadata"] if semantic else run.payloads[0]["metadata"]
    copied_db_path, target = _publish_replay_copy(run, corrupt_root, compressed, metadata)
    with DemoDatabase(copied_db_path) as database:
        replay = ReplayManager(database, corrupt_root / "checkpoints", run_id=run_id, lane=0)
        loaded = replay.load_episode(0)
        if semantic:
            assert loaded
            assert replay.steps == data["steps"]
            with pytest.raises(AssertionError):
                _assert_payload_ledger(_unpack(target), run.ticks, run.runner.env.action_ids)
        else:
            assert not loaded
            assert replay.episode_id is None and not replay.steps and replay.metadata is None
    assert hashlib.sha256(original.read_bytes()).hexdigest() == original_digest
    (root / "outcome.json").write_text(json.dumps({"reader_loaded": loaded, "independent_ledger_detected": semantic}) + "\n")


@pytest.mark.asyncio
async def test_training_and_viewer_inspect_latest_numeric_sequence(persisted_run, tmp_path, monkeypatch):
    runner = persisted_run.runner
    # Distinct invalid versions identify which artifact each loader verified and read.
    for sequence, version in ((99999, 2), (100000, 3)):
        path = checkpoint_path(tmp_path, run_id=runner.training_run.run_id, sequence=sequence, next_episode=1)
        path.parent.mkdir(exist_ok=True)
        torch.save({"version": version}, path)
        persist_checkpoint_digest(path)
    monkeypatch.setattr(runner, "checkpoint_dir", tmp_path)
    monkeypatch.chdir(tmp_path)
    server = LiveInferenceServer(
        world_roster=runner.world_roster,
        source_run_id=runner.training_run.run_id,
        checkpoint_dir=tmp_path,
        level_name=LEVEL_NAME,
        port=8766,
        step_delay=0.01,
        total_episodes=2,
        config_dir=runner.config_dir,
    )
    try:
        server._initialize_components()
        with pytest.raises(ValueError, match="Unsupported checkpoint version: 3"):
            await server._check_and_load_checkpoint()
        with pytest.raises(ValueError, match="Unsupported checkpoint version: 3"):
            runner.load_checkpoint()
    finally:
        await server.shutdown()
