"""Checkpoint frontier and writer admission use the live SQLite families."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tests.test_townlet.utils.demo_db import owned_batch
from townlet.demo import database


def test_frontier_and_truncation_share_one_transaction(tmp_path):
    path = tmp_path / "metrics.db"
    assert database.read_checkpoint_frontier(path) == database.CheckpointFrontier(sequence=0, next_episode=0)
    assert not path.exists()
    with database.DemoDatabase(path) as db:
        for episode in (1, 2, 12):
            db.insert_affordance_visits(episode, {"a": {"b": 1}})
            with db.conn:
                db.conn.execute(
                    "INSERT INTO system_state VALUES (?, ?)",
                    (f"{database.OWNED_BATCH_PREFIX}{episode}", json.dumps({"batch_episode": episode})),
                )
        db.set_system_state("training_status", "running")
        db.set_checkpoint_frontier(sequence=2, next_episode=2)
        for _ in range(2):
            db.truncate_from(sequence=1, next_episode=2)
        assert owned_batch(db, 1) == {"batch_episode": 1}
        assert owned_batch(db, 2) is None
        assert owned_batch(db, 12) is None
        assert db.get_system_state("training_status") == "running"
        assert [row[0] for row in db.conn.execute("SELECT episode_id FROM affordance_visits")] == [1]
    assert database.read_checkpoint_frontier(path) == database.CheckpointFrontier(sequence=1, next_episode=2)


def test_unbound_recording_index_left_by_a_crash_is_recovered(tmp_path):
    path = tmp_path / "metrics.db"
    index_path = path.with_name(path.name + ".recordings.sqlite3")
    with database.DemoDatabase(path):
        pass
    with closing(sqlite3.connect(index_path)) as index:
        with index:
            for ddl in database.RECORDING_INDEX_DDL.values():
                index.execute(ddl)
            index.execute(f"PRAGMA user_version={database.RECORDING_INDEX_VERSION}")
    with database.DemoDatabase(path) as db:
        assert not index_path.exists()
        db._ensure_recording_index()
    with database.DemoDatabase(path):
        assert index_path.exists()


def test_nonempty_unbound_index_is_refused(tmp_path):
    path = tmp_path / "metrics.db"
    with database.DemoDatabase(path) as db:
        index = db._ensure_recording_index()
        index.execute("DROP TABLE recordings")
        index.execute("CREATE TABLE recordings (episode_id INTEGER)")
        index.execute("INSERT INTO recordings VALUES (1)")
        index.commit()
        db.conn.execute("DELETE FROM system_state WHERE key=?", (database.RECORDING_BINDING_KEY,))
        db.conn.commit()
    index_path = path.with_name(path.name + ".recordings.sqlite3")
    original = index_path.read_bytes()
    with pytest.raises(ValueError, match="unassociated recording-index"):
        database.DemoDatabase(path)
    assert index_path.read_bytes() == original


def test_writer_recovers_metrics_and_bound_recordings_with_wal(tmp_path):
    path = tmp_path / "metrics.db"
    index_path = path.with_name(path.name + ".recordings.sqlite3")
    with database.DemoDatabase(path) as db:
        db._ensure_recording_index()
    with closing(sqlite3.connect(path)) as metrics, closing(sqlite3.connect(index_path)) as index:
        assert metrics.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        assert index.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        with metrics:
            metrics.execute("INSERT INTO system_state VALUES ('committed', 'yes')")
        with index:
            index.execute("UPDATE recording_index_meta SET metric_name='formerly.db'")
        # Copy the open families without closing the writer, as left by process death.
        recovered = tmp_path / "recovered"
        recovered.mkdir()
        for base in (path, index_path):
            for suffix in ("", "-wal", "-shm"):
                original = Path(str(base) + suffix)
                (recovered / original.name).write_bytes(original.read_bytes())

    with database.DemoDatabase(recovered / path.name) as db:
        assert db.get_system_state("committed") == "yes"
        assert db._ensure_recording_index().execute("SELECT metric_name FROM recording_index_meta").fetchone()[0] == "formerly.db"
