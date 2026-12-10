"""Reject pre-terminal storage before interpreting its missing fields."""

import hashlib
import sqlite3
from contextlib import closing

import lz4.frame
import msgpack
import pytest
import torch

from tests.test_townlet.utils.builders import make_test_recording_payload
from tests.test_townlet.utils.recording_index import index_fixture
from townlet.demo.database import DEMO_SCHEMA_DDL, DemoDatabase, inspect_recording_index
from townlet.recording import video_export
from townlet.recording.data_structures import UnsupportedRecordingFormatError
from townlet.recording.replay import ReplayManager
from townlet.recording.video_export import batch_export_videos, export_episode_video
from townlet.training.episode import EpisodeCompletion, LaneEnding


def test_schema_seven_is_refused_by_db_open_and_recording_readers(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(video_export, "ffmpeg_available", lambda: True)
    path = tmp_path / "old.db"
    with closing(sqlite3.connect(path)) as connection:
        # This is the previous DDL, whose four terminal columns did not exist.
        connection.executescript(
            DEMO_SCHEMA_DDL.replace("                terminal_id TEXT,\n                terminal_outcome TEXT,\n", "")
            + "PRAGMA user_version=7;"
        )
    message = "Unsupported demo schema version: 7"
    with pytest.raises(ValueError, match=message):
        DemoDatabase(path)
    replay = ReplayManager(path, tmp_path, run_id="example", lane=0)
    with pytest.raises(UnsupportedRecordingFormatError, match=message):
        replay.list_recordings()
    with pytest.raises(UnsupportedRecordingFormatError, match=message):
        replay.read_episode(7)
    assert not export_episode_video(7, path, tmp_path, tmp_path / "video.mp4", run_id="example", lane=0)
    assert batch_export_videos(path, tmp_path, tmp_path / "videos", run_id="example", lane=0) == 0
    assert caplog.text.count(message) == 2


def test_old_recording_format_names_version_in_listing_replay_and_exports(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr(video_export, "ffmpeg_available", lambda: True)
    path = tmp_path / "latest.db"
    file = tmp_path / "episode.msgpack.lz4"
    payload = make_test_recording_payload(episode_id=7, completion_reason="authored_terminal")
    file.write_bytes(lz4.frame.compress(msgpack.packb(payload)))
    with DemoDatabase(path) as db:
        index_fixture(db, file, root=tmp_path, run_id="example", lane=0, reason="periodic")

    # Put true v5-shaped bytes at the indexed locator, with a matching digest
    # so each reader reaches the wire-format gate.
    payload["version"] = 5
    del payload["metadata"]["terminal_id"], payload["metadata"]["terminal_outcome"]
    packed = msgpack.packb(payload)
    data = lz4.frame.compress(packed)
    file.write_bytes(data)
    with closing(sqlite3.connect(tmp_path / "latest.db.recordings.sqlite3")) as connection, connection:
        connection.execute(
            "UPDATE recordings SET file_sha256=?, file_size_bytes=?, compressed_size_bytes=?",
            (hashlib.sha256(data).hexdigest(), len(packed), len(data)),
        )
    replay = ReplayManager(path, tmp_path, run_id="example", lane=0)
    message = "Unsupported recording format version 5; expected 6"
    with pytest.raises(UnsupportedRecordingFormatError, match=message):
        replay.list_recordings()
    with pytest.raises(UnsupportedRecordingFormatError, match=message):
        replay.read_episode(7)
    assert not export_episode_video(7, path, tmp_path, tmp_path / "video.mp4", run_id="example", lane=0)
    assert batch_export_videos(path, tmp_path, tmp_path / "videos", run_id="example", lane=0) == 0
    assert caplog.text.count(message) == 2


def test_old_index_is_refused_at_its_version_header(tmp_path):
    path = tmp_path / "old.recordings.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript("CREATE TABLE recording_index_meta (schema_version INTEGER); PRAGMA user_version=6;")
    with pytest.raises(UnsupportedRecordingFormatError, match="recording-index schema version: 6"):
        inspect_recording_index(path, {"family_id": "a" * 32})


@pytest.mark.parametrize(
    ("reason", "terminal_id", "outcome"),
    [("authored_terminal", None, None), ("authored_terminal", "goal", None), ("cap", "goal", "success")],
)
def test_episode_completion_and_lane_ending_refuse_inconsistent_terminal_identity(reason, terminal_id, outcome):
    fields = dict(
        agent_idx=0,
        reason=reason,
        survival_time=1,
        final_observation=torch.empty(0),
        final_meters=torch.empty(0),
        terminal=terminal_id,
        terminal_outcome=outcome,
    )
    with pytest.raises(ValueError, match="(?i)terminal"):
        EpisodeCompletion(**fields)
    with pytest.raises(ValueError, match="(?i)terminal"):
        LaneEnding(batch_episode=0, world_id="one", world_episode_seq=0, **fields)
