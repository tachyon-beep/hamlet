"""Ordinary runner shutdown must retain every accepted recording entry."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import queue
import shutil
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any

import lz4.frame
import msgpack
import pytest

from tests.test_townlet.helpers.config_builder import PRIMARY_LEVEL_NAME
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.database import DemoDatabase
from townlet.demo.runner import DemoRunner
from townlet.recording.data_structures import RECORDING_FORMAT_VERSION, EpisodeEndMarker, RecordedStep
from townlet.recording.recorder import EpisodeRecorder, RecordingWriter, _Boundary, _Capture
from townlet.training.load_modes import run_directory


@pytest.mark.parametrize("attempt", range(10))
def test_ordinary_runner_shutdown_persists_accepted_episode(
    attempt: int,
    tmp_path: Path,
    config_pack_factory: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check ten fresh real runs immediately after their ordinary cleanup."""
    accepted: list[RecordedStep | EpisodeEndMarker] = []
    dequeued: list[RecordedStep | EpisodeEndMarker] = []
    publications: list[tuple[int, str, int, int]] = []
    insert_scoped_recording = DemoDatabase.insert_scoped_recording

    def observe_publication(database: DemoDatabase, **fields: Any) -> int:
        index_id = insert_scoped_recording(database, **fields)
        publications.append((index_id, fields["reason"], fields["file_size"], fields["compressed_size"]))
        return index_id

    monkeypatch.setattr(DemoDatabase, "insert_scoped_recording", observe_publication)
    original_put = queue.Queue._put
    original_get = queue.Queue._get

    def recording_entry(entry: Any) -> RecordedStep | EpisodeEndMarker | None:
        if isinstance(entry, _Capture):
            return entry.frame
        if isinstance(entry, _Boundary):
            return entry.marker
        if isinstance(entry, (RecordedStep, EpisodeEndMarker)):
            return entry
        return None

    def describe_entry(entry: Any) -> dict[str, Any]:
        observed = recording_entry(entry)
        if observed is not None:
            return {"kind": type(entry).__name__, "data": asdict(observed)}
        return {"kind": type(entry).__name__, "repr": repr(entry)}

    def observe_put(real_queue: queue.Queue, entry: Any) -> None:
        original_put(real_queue, entry)
        observed = recording_entry(entry)
        if observed is not None:
            accepted.append(observed)

    def observe_get(real_queue: queue.Queue) -> Any:
        entry = original_get(real_queue)
        observed = recording_entry(entry)
        if observed is not None:
            dequeued.append(observed)
        return entry

    # Observe the existing queue under its own mutex; production and consumption
    # still use the real recorder, real queue methods, and real writer thread.
    monkeypatch.setattr(queue.Queue, "_put", observe_put)
    monkeypatch.setattr(queue.Queue, "_get", observe_get)

    def configure(data: dict[str, Any]) -> None:
        data["run"]["identity"]["worlds"] = 1
        data["curriculum"]["episode"]["time_limit"] = 2
        data["run"]["envelope"]["recording"] = {
            "enabled": True,
            "output_dir": "recordings",
            "max_queue_size": 100,
            "lane": 0,
            "compression": "lz4",
            "criteria": {"periodic": {"interval": 1}},
        }

    config_dir = config_pack_factory(modifier=configure)
    db_path = tmp_path / "demo.db"
    checkpoint_dir = tmp_path / "checkpoints"
    outcome: dict[str, Any] = {
        "attempt": attempt,
        "source_paths": {cls.__name__: str(Path(inspect.getfile(cls)).resolve()) for cls in (DemoRunner, EpisodeRecorder, RecordingWriter)},
        "status": "started",
    }

    try:
        with DemoRunner(
            config_dir=config_dir,
            world_roster=WorldRosterDeclaration(("recording-world",)),
            db_path=db_path,
            checkpoint_dir=checkpoint_dir,
            max_episodes=1,
            level_name=PRIMARY_LEVEL_NAME,
        ) as runner:
            runner.run()

        # Inspect once immediately after the public run/context-manager cleanup.
        # No sleeps, file polls, manual finish calls, or additional writer joins.
        assert runner.recorder is not None
        recorder = runner.recorder
        with recorder.queue.mutex:
            outstanding = list(recorder.queue.queue)
        with DemoDatabase(db_path) as reopened:
            rows = reopened.list_scoped_recordings(run_id=runner.training_run.run_id, lane=0)
        with closing(sqlite3.connect(db_path)) as connection:
            connection.row_factory = sqlite3.Row
            episodes = [dict(row) for row in connection.execute("SELECT * FROM episodes")]
        frames = [entry for entry in accepted if isinstance(entry, RecordedStep)]
        markers = [entry for entry in accepted if isinstance(entry, EpisodeEndMarker)]
        outcome.update(
            accepted=[{"kind": type(entry).__name__, "data": asdict(entry)} for entry in accepted],
            dequeued=[{"kind": type(entry).__name__, "data": asdict(entry)} for entry in dequeued],
            outstanding=[describe_entry(entry) for entry in outstanding],
            buffered=[asdict(entry) for entry in recorder.writer.episode_buffer],
            writer_alive=recorder.writer_thread.is_alive(),
            index_rows=rows,
            episode_rows=episodes,
            completed_live_agent_steps=runner.completed_live_agent_steps,
        )
        decoded = None
        if len(rows) == 1:
            recording_base = run_directory(checkpoint_dir, runner.training_run.run_id)
            recording_path = runner.recordings_root / rows[0]["file_path"]
            assert recording_path.resolve().is_relative_to(recording_base.resolve())
            outcome["recording_path"] = str(recording_path)
            if recording_path.is_file():
                compressed = recording_path.read_bytes()
                assert hashlib.sha256(compressed).hexdigest() == rows[0]["file_sha256"]
                serialized = lz4.frame.decompress(compressed)
                decoded = msgpack.unpackb(serialized, raw=False)
                outcome["decoded"] = decoded
                outcome["compressed_size"] = len(compressed)
                outcome["serialized_size"] = len(serialized)

        assert runner.current_episode == 1
        assert runner.completed_live_agent_steps == 2
        assert len(frames) == 2, outcome
        assert len(markers) == 1, outcome
        assert not outcome["writer_alive"], outcome
        assert len(rows) == 1, f"ordinary shutdown lost recording index: {outcome}"
        assert decoded is not None, f"ordinary shutdown lost recording artifact: {outcome}"
        assert not outstanding, f"ordinary shutdown left accepted entries queued: {outcome}"
        assert not recorder.writer.episode_buffer, outcome
        assert dequeued == accepted, outcome
        expected = msgpack.unpackb(
            msgpack.packb({"metadata": asdict(markers[0].metadata), "steps": [asdict(frame) for frame in frames]}, use_bin_type=True),
            raw=False,
        )
        assert decoded["metadata"] == expected["metadata"]
        assert decoded["steps"] == expected["steps"]
        assert decoded["version"] == RECORDING_FORMAT_VERSION
        assert [frame["step"] for frame in decoded["steps"]] == [0, 1]
        assert decoded["metadata"]["survival_steps"] == 2
        assert rows[0]["episode_id"] == decoded["metadata"]["episode_id"] == 0
        assert rows[0]["run_id"] == runner.training_run.run_id
        assert rows[0]["lane"] == 0
        assert rows[0]["generation"] == 0
        assert rows[0]["frame_count"] == len(decoded["steps"])
        assert rows[0]["final_done"] == int(decoded["steps"][-1]["done"])
        assert json.loads(rows[0]["metadata_json"]) == decoded["metadata"]
        for name in ("total_reward", "extrinsic_reward", "intrinsic_reward", "shaping_reward", "completion_reason"):
            assert rows[0][name] == decoded["metadata"][name]
        assert rows[0]["recording_reason"] == "periodic"
        assert rows[0]["file_size_bytes"] == outcome["serialized_size"]
        assert rows[0]["compressed_size_bytes"] == outcome["compressed_size"]
        assert publications == [(rows[0]["index_id"], "periodic", outcome["serialized_size"], outcome["compressed_size"])]
        outcome["status"] = "passed"
    except BaseException as error:
        outcome["status"] = "failed"
        outcome["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (tmp_path / "outcome.json").write_text(json.dumps(outcome, indent=2) + "\n")
        evidence_dir = os.environ.get("EPISODE_RECORDING_SHUTDOWN_EVIDENCE_DIR")
        if evidence_dir is not None:
            shutil.copytree(tmp_path, Path(evidence_dir) / f"attempt-{attempt:02d}")
