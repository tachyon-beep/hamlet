"""Test-side read-back of DemoDatabase sinks that no production path reads."""

import json
from pathlib import Path
from typing import Any

from townlet.demo.database import (
    DEMO_EXPECTED_COLUMNS,
    OWNED_BATCH_PREFIX,
    DemoDatabase,
    _read_recording_binding,
    demo_family_snapshot,
    inspect_existing_demo_schema,
    inspect_recording_index,
)


def recording_index_path(db: DemoDatabase) -> Path:
    """The recording-index family path this owner admits or would create."""
    return db._index_path


def latest_episodes(db: DemoDatabase, *, limit: int) -> list[dict[str, Any]]:
    with db._lock:
        db._ensure_open()
        cursor = db.conn.execute("SELECT * FROM episodes ORDER BY episode_id DESC LIMIT ?", (limit,))
        return [dict(row) for row in cursor.fetchall()]


def owned_batch(db: DemoDatabase, batch_episode: int) -> dict[str, Any] | None:
    """Read back the SQL owned-batch receipt, refusing one whose identity disagrees with its key."""
    encoded = db.get_system_state(f"{OWNED_BATCH_PREFIX}{batch_episode}")
    if encoded is None:
        return None
    payload = json.loads(encoded)
    if not isinstance(payload, dict) or type(payload.get("batch_episode")) is not int or payload["batch_episode"] != batch_episode:
        raise ValueError("SQL owned batch receipt has an invalid identity")
    return payload


def scoped_recording_by_index(db: DemoDatabase, *, index_id: int) -> dict[str, Any] | None:
    with db._lock:
        db._ensure_open()
        if db._index_conn is None:
            return None
        row = db._index_conn.execute("SELECT * FROM recordings WHERE index_id=?", (index_id,)).fetchone()
        return None if row is None else dict(row)


def closed_family_paths(db: DemoDatabase) -> tuple[Path, ...]:
    """Validate a closed owner's metrics and recording-index families independently; return their paths."""
    with db._lock:
        if not db._closed or db._close_errors or db._index_pending:
            raise RuntimeError("A complete recording family requires successful drain/close and coherent ownership")
        association = db._association
    inspect_existing_demo_schema(db.db_path, DEMO_EXPECTED_COLUMNS, exclusive_custody=True)
    binding = _read_recording_binding(db.db_path)
    if binding != association:
        raise ValueError("Recording-index association changed after owner closure")
    index = recording_index_path(db)
    if binding is None:
        if any(member is not None for member in demo_family_snapshot(index)):
            raise ValueError("Unexpected recording-index family")
        return (db.db_path,)
    inspect_recording_index(index, binding)
    return (db.db_path, index)
