"""SQLite database for multi-day demo state management."""

import hashlib
import json
import logging
import os
import shlex
import shutil
import sqlite3
import stat
import tempfile
import threading
import uuid
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import asdict, dataclass, fields
from functools import wraps
from pathlib import Path
from typing import Any, Concatenate, cast, get_args

from townlet.demo import attempts
from townlet.environment.reward_ledger import require_composition
from townlet.population.runtime_registry import OwnedSinkBatch, TrainingStatus
from townlet.recording.codec import RecordingCodec
from townlet.recording.data_structures import EpisodeMetadata, UnsupportedRecordingFormatError
from townlet.recording.receipts import RecordingPublicationError
from townlet.training.accounting import TrainingResult
from townlet.training.episode import NativeCompletionReason, require_terminal_ending
from townlet.training.load_modes import recording_root_locator

logger = logging.getLogger(__name__)

# v12: the attempts table is added, and each batch receipt carries its practice and candidate decisions.
# v10: the position_heatmap table is deleted. v9: the legacy episode_recordings table is deleted.
DEMO_SCHEMA_VERSION = 12
CHECKPOINT_FRONTIER_KEY = "checkpoint_frontier"
RUN_SINK_ENVELOPE_KEY = "run_sink_envelope"
DEMO_FAMILY_SUFFIXES = ("", "-wal", "-shm", "-journal")
OWNED_BATCH_PREFIX = "townlet.owned-batch:"
RECORDING_BINDING_PREFIX = "townlet.recording-index:"
# v9 records the selected stop without a verdict, and separates delivery adjustment from rounding.
RECORDING_INDEX_VERSION = 9
RECORDING_BINDING_KEY = f"townlet.recording-index:v{RECORDING_INDEX_VERSION}"
RECORDING_BINDING_TAG = f"townlet-recording-index:v{RECORDING_INDEX_VERSION}"
RECORDING_INDEX_DDL = {
    "recording_index_meta": (
        "CREATE TABLE recording_index_meta (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
        f"schema_version INTEGER NOT NULL CHECK(schema_version={RECORDING_INDEX_VERSION}), "
        "family_id TEXT NOT NULL UNIQUE, metric_name TEXT NOT NULL)"
    ),
    "recordings": (
        "CREATE TABLE recordings (index_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, episode_id INTEGER NOT NULL, "
        "lane INTEGER NOT NULL CHECK(lane>=0), sequence INTEGER NOT NULL, "
        "file_path TEXT NOT NULL, file_sha256 TEXT NOT NULL, codec TEXT NOT NULL CHECK(codec IN('lz4','none')), "
        "frame_count INTEGER NOT NULL, completion_reason TEXT NOT NULL, terminal_id TEXT, "
        "total_reward REAL NOT NULL, extrinsic_reward REAL NOT NULL, "
        "intrinsic_reward REAL NOT NULL, shaping_reward REAL NOT NULL, adjustment_reward REAL NOT NULL, composition_reward REAL NOT NULL, "
        "final_done INTEGER NOT NULL CHECK(final_done IN(0,1)), "
        "recording_reason TEXT NOT NULL, file_size_bytes INTEGER NOT NULL, compressed_size_bytes INTEGER NOT NULL, "
        "metadata_json TEXT NOT NULL, UNIQUE(run_id,episode_id,lane))"
    ),
}


@dataclass(frozen=True, slots=True)
class CheckpointFrontier:
    sequence: int
    next_episode: int

    def __post_init__(self) -> None:
        if (
            type(self.sequence) is not int
            or type(self.next_episode) is not int
            or self.sequence < 0
            or self.next_episode < 0
            or (self.sequence == 0 and self.next_episode != 0)
        ):
            raise ValueError("Invalid checkpoint frontier")


def _regular_family(path: Path) -> list[Path]:
    members = []
    for suffix in DEMO_FAMILY_SUFFIXES:
        member = path.with_name(path.name + suffix)
        try:
            mode = member.lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"Unsupported nonregular artifact: {member}")
        members.append(member)
    return members


def read_metrics_identity(path: Path) -> tuple[int, int] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular metrics file: {path}")
    return info.st_dev, info.st_ino


def _open_existing(path: Path, *, check_same_thread: bool) -> sqlite3.Connection:
    return sqlite3.connect(path.absolute().as_uri() + "?mode=rw", uri=True, check_same_thread=check_same_thread)


def _locked[Result, **Parameters](
    method: Callable[Concatenate[DemoDatabase, Parameters], Result],
) -> Callable[Concatenate[DemoDatabase, Parameters], Result]:
    @wraps(method)
    def call(self: DemoDatabase, /, *args: Parameters.args, **kwargs: Parameters.kwargs) -> Result:
        with self._lock:
            return method(self, *args, **kwargs)

    return call


def _recording_binding(value):
    try:
        binding = json.loads(value)
    except (ValueError, TypeError) as error:
        raise ValueError("Malformed recording-index association") from error
    if not isinstance(binding, dict) or set(binding) != {"tag", "family_id", "index_name"}:
        raise ValueError("Unsupported recording-index association")
    if binding["tag"] != RECORDING_BINDING_TAG:
        raise UnsupportedRecordingFormatError(f"Unsupported recording-index association version: {binding['tag']!r}")
    family_id, name = binding["family_id"], binding["index_name"]
    if not isinstance(family_id, str) or len(family_id) != 32 or any(character not in "0123456789abcdef" for character in family_id):
        raise ValueError("Malformed recording-index family identity")
    if not isinstance(name, str) or not name or Path(name).name != name or "\\" in name or not name.endswith(".recordings.sqlite3"):
        raise ValueError("Recording-index association must use a safe relative basename")
    return binding


def _read_recording_binding(path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    with read_existing_demo_snapshot(path, exclusive_custody=True) as connection:
        return _recording_binding_from(connection)


def _recording_binding_from(connection: sqlite3.Connection) -> dict[str, str] | None:
    rows = connection.execute(
        "SELECT key,value FROM system_state WHERE substr(key,1,?)=?", (len(RECORDING_BINDING_PREFIX), RECORDING_BINDING_PREFIX)
    ).fetchall()
    if not rows:
        return None
    if len(rows) != 1:
        raise ValueError("Conflicting recording-index associations must be preserved unchanged")
    if rows[0][0] != RECORDING_BINDING_KEY:
        raise UnsupportedRecordingFormatError(f"Unsupported recording-index association version: {rows[0][0]!r}")
    return cast(dict[str, str], _recording_binding(rows[0][1]))


def inspect_recording_index(path, binding):
    """Validate the complete stopped index privately before any owner opens it.

    All schema entries are pinned, including SQLite's two implicit UNIQUE
    indexes. Additional triggers, views, tables, columns or internal tables are
    unsupported. Neither recovery nor opportunistic adoption is performed.
    """
    _inspect_recording_index(path, binding, require_current_metadata=True)


def _inspect_recording_index(path: Path, binding: dict[str, str], *, require_current_metadata: bool) -> None:
    before = demo_family_snapshot(path)
    try:
        if before[0] is None or before[0][2] == 0:
            raise ValueError(f"A nonempty recording index is required: {path}")
        if any(member is not None for member in before[1:]):
            raise ValueError(_open_family(path))
        data, signature = _read_regular(path)
        if signature != before[0] or len(data) < 100 or data[:16] != b"SQLite format 3\x00":
            raise ValueError("Malformed or changing recording-index family")
        version = int.from_bytes(data[60:64], "big")
        if version != RECORDING_INDEX_VERSION:
            raise UnsupportedRecordingFormatError(f"Unsupported recording-index schema version: {version}")
        with tempfile.TemporaryDirectory(prefix="recording-index-preflight-") as directory:
            private = Path(directory) / "index.db"
            private.write_bytes(data)
            connection = sqlite3.connect(private.as_uri() + "?mode=ro", uri=True)
            try:
                _inspect_recording_connection(connection, binding, require_current_metadata=require_current_metadata)
            except sqlite3.DatabaseError as error:
                raise ValueError("Malformed recording-index database") from error
            finally:
                connection.close()
    finally:
        if demo_family_snapshot(path) != before:
            raise ValueError("Recording-index family changed during preflight")


def _inspect_recording_connection(connection: sqlite3.Connection, binding: dict[str, str], *, require_current_metadata: bool) -> None:
    if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        raise ValueError("Corrupt recording index")
    expected = sorted(
        [("table", table, table, ddl) for table, ddl in RECORDING_INDEX_DDL.items()]
        + [("index", "sqlite_autoindex_" + table + "_1", table, None) for table in RECORDING_INDEX_DDL]
    )
    actual = sorted(connection.execute("SELECT type,name,tbl_name,sql FROM sqlite_schema").fetchall())
    (version,) = connection.execute("PRAGMA user_version").fetchone()
    if version != RECORDING_INDEX_VERSION:
        raise UnsupportedRecordingFormatError(f"Unsupported recording-index schema version: {version}")
    if actual != expected:
        raise ValueError("Unsupported recording-index closed schema")
    rows = connection.execute("SELECT singleton,schema_version,family_id,metric_name FROM recording_index_meta").fetchall()
    if len(rows) == 1 and rows[0][1] != RECORDING_INDEX_VERSION:
        raise UnsupportedRecordingFormatError(f"Unsupported recording-index schema version: {rows[0][1]!r}")
    if len(rows) != 1 or rows[0][:3] != (1, RECORDING_INDEX_VERSION, binding["family_id"]) or not rows[0][3]:
        raise ValueError("Recording-index ownership does not match its metric association")
    connection.row_factory = sqlite3.Row
    for row in connection.execute("SELECT * FROM recordings"):
        _validate_recording_row(dict(row), require_current_metadata=require_current_metadata)


def _validate_recording_row(row, *, require_current_metadata: bool):
    if not isinstance(row["run_id"], str) or not row["run_id"]:
        raise ValueError("Recording index has an invalid run identity")
    if any(type(row[key]) is not int or row[key] < 0 for key in ("index_id", "episode_id", "lane", "sequence", "frame_count")):
        raise ValueError("Recording index has an invalid integer identity/count")
    if not isinstance(row["recording_reason"], str) or not row["recording_reason"]:
        raise ValueError("Recording index requires a selection reason")
    for key in ("file_size_bytes", "compressed_size_bytes"):
        if type(row[key]) is not int or row[key] <= 0:
            raise ValueError("Recording index requires positive artifact sizes")
    RecordingCodec(row["codec"])
    path, digest = row["file_path"], row["file_sha256"]
    if not isinstance(path, str) or not Path(path).parts or Path(path).is_absolute() or ".." in Path(path).parts:
        raise ValueError("Recording index requires a safe path relative to the recordings root")
    if not isinstance(digest, str) or len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError("Recording index has an invalid published artifact digest")
    try:
        metadata = json.loads(row["metadata_json"])
        if not isinstance(metadata, dict):
            raise ValueError("Recording metadata must be an object")
        if require_current_metadata and set(metadata) != {field.name for field in fields(EpisodeMetadata)}:
            raise ValueError("Recording metadata must retain the exact episode schema")
        if metadata["episode_id"] != row["episode_id"] or metadata["live_transitions"] != row["frame_count"]:
            raise ValueError("Recording metadata identity/count differs from its index")
        if metadata["completion_reason"] != row["completion_reason"] or row["completion_reason"] not in get_args(NativeCompletionReason):
            raise ValueError("Recording index has an invalid ending")
        require_terminal_ending(row["completion_reason"], row["terminal_id"])
        if require_current_metadata and metadata["terminal_id"] != row["terminal_id"]:
            raise ValueError("Recording terminal identity differs from its index")
        if row["final_done"] != int(row["terminal_id"] is not None):
            raise ValueError("Recording index has an inconsistent final done flag")
        for key in ("total_reward", "extrinsic_reward", "intrinsic_reward", "shaping_reward", "adjustment_reward", "composition_reward"):
            if metadata[key] != row[key]:
                raise ValueError("Recording metadata reward differs from its index")
        require_composition(
            row["total_reward"],
            row["extrinsic_reward"],
            row["intrinsic_reward"],
            row["shaping_reward"],
            row["adjustment_reward"],
            row["composition_reward"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Malformed immutable recording metadata") from error


Column = tuple[int, str, str, int, str | None, int, int]
Signature = tuple[int, int, int, int, int, str]
DEMO_TABLE_COLUMNS = {
    "episodes": (
        ("episode_id", "INTEGER PRIMARY KEY"),
        ("timestamp", "REAL NOT NULL"),
        ("live_transitions", "INTEGER NOT NULL"),
        ("batch_episode_steps", "INTEGER NOT NULL"),
        ("live_agent_transitions", "INTEGER NOT NULL"),
        ("completion_reason", "TEXT NOT NULL"),
        ("terminal_id", "TEXT"),
        ("total_reward", "REAL NOT NULL"),
        ("extrinsic_reward", "REAL NOT NULL"),
        ("intrinsic_reward", "REAL NOT NULL"),
        ("shaping_reward", "REAL NOT NULL"),
        ("adjustment_reward", "REAL NOT NULL"),
        ("composition_reward", "REAL NOT NULL"),
        ("intrinsic_weight", "REAL NOT NULL"),
        ("curriculum_stage", "INTEGER NOT NULL"),
        ("epsilon", "REAL NOT NULL"),
        ("observation_schema_hash", "TEXT NOT NULL"),
    ),
    "affordance_visits": (
        ("episode_id", "INTEGER NOT NULL"),
        ("from_affordance", "TEXT NOT NULL"),
        ("to_affordance", "TEXT NOT NULL"),
        ("visit_count", "INTEGER NOT NULL"),
    ),
    "system_state": (("key", "TEXT PRIMARY KEY"), ("value", "TEXT NOT NULL")),
    "attempts": attempts.ATTEMPT_COLUMNS,
}
DEMO_EXPECTED_COLUMNS: dict[str, tuple[Column, ...]] = {
    table: tuple(
        (cid, name, declaration.split()[0], int("NOT NULL" in declaration), None, int("PRIMARY KEY" in declaration), 0)
        for cid, (name, declaration) in enumerate(columns)
    )
    for table, columns in DEMO_TABLE_COLUMNS.items()
}
DEMO_SCHEMA_DDL = """
            CREATE TABLE episodes (
                episode_id INTEGER PRIMARY KEY,
                timestamp REAL NOT NULL,
                live_transitions INTEGER NOT NULL,
                batch_episode_steps INTEGER NOT NULL,
                live_agent_transitions INTEGER NOT NULL,
                completion_reason TEXT NOT NULL,
                terminal_id TEXT,
                total_reward REAL NOT NULL,
                extrinsic_reward REAL NOT NULL,
                intrinsic_reward REAL NOT NULL,
                shaping_reward REAL NOT NULL,
                adjustment_reward REAL NOT NULL,
                composition_reward REAL NOT NULL,
                intrinsic_weight REAL NOT NULL,
                curriculum_stage INTEGER NOT NULL,
                epsilon REAL NOT NULL,
                observation_schema_hash TEXT NOT NULL
            );
            CREATE INDEX idx_episodes_timestamp ON episodes(timestamp);

            CREATE TABLE affordance_visits (
                episode_id INTEGER NOT NULL,
                from_affordance TEXT NOT NULL,
                to_affordance TEXT NOT NULL,
                visit_count INTEGER NOT NULL,
                FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
            );
            CREATE INDEX idx_visits_episode ON affordance_visits(episode_id);

            CREATE TABLE system_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
""" + attempts.ATTEMPT_DDL


def _unsupported_schema(version: int) -> str:
    return (
        f"Unsupported demo schema version: {version}. This release reads version {DEMO_SCHEMA_VERSION}, which records every "
        "attempt at an episode. Start a new run with an unused metrics database and checkpoint directory."
    )


def _open_family(path: Path) -> str:
    return (
        f"{path} has a write-ahead log or journal beside it, and this reader needs a closed database. A trainer still has it open, was "
        "killed, or finished while another process was reading. Nothing is lost. Once no process uses the database, close it with: "
        f"python -m sqlite3 {shlex.quote(str(path))} 'PRAGMA wal_checkpoint(TRUNCATE)'"
    )


def _read_regular(path: Path) -> tuple[bytes, Signature]:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"Unsupported nonregular artifact: {path.name}")
        data = stream.read()
        after = os.fstat(stream.fileno())

    def fields(value: os.stat_result) -> tuple[int, int, int, int, int]:
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns

    if fields(before) != fields(after) or len(data) != after.st_size:
        raise ValueError("Demo artifact changed during read")
    return data, (*fields(after), hashlib.sha256(data).hexdigest())


def demo_family_snapshot(path: Path) -> tuple[Signature | None, ...]:
    """Raw OS reads only; include companion existence and bytes."""
    readings: list[Signature | None] = []
    for suffix in DEMO_FAMILY_SUFFIXES:
        member = Path(str(path) + suffix)
        try:
            _, signature = _read_regular(member)
        except FileNotFoundError:
            readings.append(None)
        else:
            readings.append(signature)
    return tuple(readings)


def _demo_schema_is_empty(connection: sqlite3.Connection) -> bool:
    """Validate the live schema, or recognize a database not yet initialized."""
    (version,) = connection.execute("PRAGMA user_version").fetchone()
    objects = connection.execute("SELECT type,name FROM sqlite_schema").fetchall()
    if version == 0 and not objects:
        return True
    if version != DEMO_SCHEMA_VERSION:
        raise UnsupportedRecordingFormatError(_unsupported_schema(version))
    tables = {name for kind, name in objects if kind == "table" and not name.startswith("sqlite_")}
    if tables != set(DEMO_EXPECTED_COLUMNS):
        raise ValueError("Unsupported demo table layout")
    for table, columns in DEMO_EXPECTED_COLUMNS.items():
        if tuple(connection.execute(f'PRAGMA table_xinfo("{table}")')) != columns:
            raise ValueError(f"Unsupported demo columns: {table}")
    return False


@contextmanager
def _private_frontier_connection(path: Path, family: list[Path]) -> Iterator[sqlite3.Connection]:
    if family == [path]:
        # An immutable open does not create WAL/SHM. Both writer locks are held.
        with closing(sqlite3.connect(path.absolute().as_uri() + "?immutable=1", uri=True)) as connection:
            yield connection
        return
    with tempfile.TemporaryDirectory(prefix="demo-frontier-") as directory:
        private = Path(directory) / path.name
        # Rebuild the shared index from the WAL on the private copy. A hot
        # rollback journal can likewise be recovered only on this copy.
        for member in family:
            if member.name != f"{path.name}-shm":
                shutil.copyfile(member, private.with_name(member.name))
        with closing(_open_existing(private, check_same_thread=True)) as connection:
            yield connection


def read_checkpoint_frontier(path: Path) -> CheckpointFrontier:
    """Read the last acknowledged checkpoint without recovering the live SQLite family."""
    family = _regular_family(path)
    if not family or (family == [path] and path.stat().st_size == 0):
        return CheckpointFrontier(sequence=0, next_episode=0)
    try:
        with _private_frontier_connection(path, family) as connection:
            if _demo_schema_is_empty(connection):
                return CheckpointFrontier(sequence=0, next_episode=0)
            row = connection.execute("SELECT value FROM system_state WHERE key=?", (CHECKPOINT_FRONTIER_KEY,)).fetchone()
            if row is None:
                return CheckpointFrontier(sequence=0, next_episode=0)
            try:
                return CheckpointFrontier(**json.loads(row[0]))
            except (ValueError, TypeError) as error:
                raise ValueError(f"Invalid checkpoint frontier in {path}") from error
    except sqlite3.DatabaseError as error:
        raise ValueError(f"Cannot read checkpoint frontier in {path}: {error}") from error


def read_recording_roots(path: Path) -> frozenset[Path]:
    """The recording roots a run's sink binding admits, read without recovering the live SQLite family.

    Each root is a locator relative to the run's checkpoint namespace, the same base every
    recording index row's ``file_path`` is relative to. Empty when the run never bound a sink.
    """
    family = _regular_family(path)
    if not family or (family == [path] and path.stat().st_size == 0):
        return frozenset()
    try:
        with _observing_reader(path, family) as connection:
            if _demo_schema_is_empty(connection):
                return frozenset()
            row = connection.execute("SELECT value FROM system_state WHERE key=?", (RUN_SINK_ENVELOPE_KEY,)).fetchone()
            if row is None:
                return frozenset()
            return _read_run_sink_binding(row[0], path=path)[1]
    except sqlite3.DatabaseError as error:
        raise ValueError(f"Cannot read the run sink binding in {path}: {error}") from error


def _validate_unbound_index(connection: sqlite3.Connection, path: Path) -> None:
    objects = connection.execute("SELECT type,name FROM sqlite_schema").fetchall()
    tables = {name for kind, name in objects if kind == "table"}
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    empty = version == 0 and not objects
    if not empty and version != RECORDING_INDEX_VERSION:
        raise UnsupportedRecordingFormatError(f"Unsupported recording-index schema version: {version}")
    if not empty and (tables != set(RECORDING_INDEX_DDL) or connection.execute("SELECT 1 FROM recordings LIMIT 1").fetchone() is not None):
        raise ValueError(f"Unexpected unassociated recording-index family: {path}")


def _discard_unbound_index(path: Path) -> None:
    family = _regular_family(path)
    if not family:
        return
    try:
        with closing(_open_existing(path, check_same_thread=True)) as connection:
            _validate_unbound_index(connection, path)
    except sqlite3.DatabaseError as error:
        raise ValueError(f"Cannot verify unassociated recording-index family: {path}") from error
    for member in reversed(family):
        member.unlink(missing_ok=True)


_METRIC_EPISODE_TABLES = ("affordance_visits", "episodes")
_OWNED_BATCH_KEY = "substr(key,1,?)=?"
_OWNED_BATCH_EPISODE = "CAST(substr(key,?) AS INTEGER)"
_OWNED_BATCH_CUT = f"{_OWNED_BATCH_KEY} AND {_OWNED_BATCH_EPISODE}>=?"


def _owned_batch_cut_args(next_episode: int) -> tuple[int, str, int, int]:
    return len(OWNED_BATCH_PREFIX), OWNED_BATCH_PREFIX, len(OWNED_BATCH_PREFIX) + 1, next_episode


@dataclass(frozen=True, slots=True)
class TrainingDatabaseInspection:
    fresh: bool
    binding: dict[str, str] | None
    unbound_index: tuple[Path, ...]
    status: str | None
    has_tail: bool
    sink_envelope: dict[str, Any] | None
    recording_roots: frozenset[Path]


def require_episode_completion_reason(reason: object) -> None:
    if type(reason) is not str or reason not in get_args(NativeCompletionReason):
        raise ValueError(f"Unsupported episode completion reason {reason!r}")


def require_owned_completion_reasons(connection: sqlite3.Connection, *, next_episode: int | None) -> None:
    """Check each stored lane. Export sees all rows, while recovery discards the uncommitted suffix."""
    query = f"SELECT key, value FROM system_state WHERE {_OWNED_BATCH_KEY}"
    args: tuple[object, ...] = (len(OWNED_BATCH_PREFIX), OWNED_BATCH_PREFIX)
    if next_episode is not None:
        query += f" AND {_OWNED_BATCH_EPISODE}<?"
        args = _owned_batch_cut_args(next_episode)
    for key, value in connection.execute(query, args):
        try:
            lanes = json.loads(value)["lanes"]
            if not isinstance(lanes, list):
                raise TypeError("expected an array of lanes")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Cannot read episode completion reasons from {key}") from error
        for index, lane in enumerate(lanes):
            try:
                require_episode_completion_reason(lane["completion_reason"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid completion reason in {key}, lane {index}: {error}") from error


def inspect_training_database(
    path: Path, *, metrics_identity: tuple[int, int] | None, run_id: str, next_episode: int
) -> TrainingDatabaseInspection:
    """Validate both SQLite sinks privately and report terminal status and uncommitted rows."""
    if read_metrics_identity(path) != metrics_identity:
        raise ValueError(f"Metrics file identity changed since checkpoint selection: {path}")
    family = _regular_family(path)
    fresh = True
    binding = None
    status = None
    has_tail = False
    sink_envelope = None
    recording_roots: frozenset[Path] = frozenset()
    unbound_index: tuple[Path, ...] = ()
    try:
        if family:
            with _private_frontier_connection(path, family) as connection:
                fresh = _demo_schema_is_empty(connection)
                if not fresh:
                    trigger = connection.execute("SELECT name FROM sqlite_schema WHERE type='trigger'").fetchone()
                    if trigger is not None:
                        raise ValueError(f"Unexpected metrics trigger {trigger[0]} in {path}")
                    # A failed write can leave an incomplete suffix for recovery to discard.
                    for (reason,) in connection.execute(
                        "SELECT DISTINCT completion_reason FROM episodes WHERE episode_id<?", (next_episode,)
                    ):
                        require_episode_completion_reason(reason)
                    require_owned_completion_reasons(connection, next_episode=next_episode)
                    binding = _recording_binding_from(connection)
                    sink = connection.execute("SELECT value FROM system_state WHERE key=?", (RUN_SINK_ENVELOPE_KEY,)).fetchone()
                    if sink is not None:
                        sink_envelope, recording_roots = _read_run_sink_binding(sink[0], path=path)
                    state = connection.execute("SELECT value FROM system_state WHERE key='training_status'").fetchone()
                    if state is not None:
                        status = state[0]
                    has_tail = any(
                        connection.execute(f"SELECT 1 FROM {table} WHERE episode_id>=? LIMIT 1", (next_episode,)).fetchone() is not None
                        for table in _METRIC_EPISODE_TABLES
                    )
                    has_tail |= (
                        connection.execute(
                            f"SELECT 1 FROM system_state WHERE {_OWNED_BATCH_CUT} LIMIT 1", _owned_batch_cut_args(next_episode)
                        ).fetchone()
                        is not None
                    )
        index = path.with_name(path.name + ".recordings.sqlite3" if binding is None else binding["index_name"])
        index_family = _regular_family(index)
        if binding is not None and index not in index_family:
            raise ValueError(f"Missing recording-index family: {index}")
        if index_family:
            with _private_frontier_connection(index, index_family) as connection:
                if binding is None:
                    _validate_unbound_index(connection, index)
                    unbound_index = tuple(index_family)
                else:
                    _inspect_recording_connection(connection, binding, require_current_metadata=True)
                    has_tail |= (
                        connection.execute(
                            "SELECT 1 FROM recordings WHERE run_id=? AND episode_id>=? LIMIT 1", (run_id, next_episode)
                        ).fetchone()
                        is not None
                    )
    except sqlite3.DatabaseError as error:
        raise ValueError(f"Cannot inspect training database family {path}: {error}") from error
    if read_metrics_identity(path) != metrics_identity:
        raise ValueError(f"Metrics file identity changed during sink preflight: {path}")
    return TrainingDatabaseInspection(fresh, binding, unbound_index, status, has_tail, sink_envelope, recording_roots)


def _read_run_sink_binding(value: str, *, path: Path) -> tuple[dict[str, Any], frozenset[Path]]:
    try:
        binding = json.loads(value)
    except ValueError as error:
        raise ValueError(f"Invalid run sink binding in {path}") from error
    if type(binding) is not dict or binding.keys() != {"envelope", "recording_roots"}:
        raise ValueError(f"Invalid run sink binding in {path}")
    envelope, roots = binding["envelope"], binding["recording_roots"]
    if type(envelope) is not dict or envelope.keys() != {"recording", "output_subdir"} or type(roots) is not list:
        raise ValueError(f"Invalid run sink binding in {path}")
    return envelope, frozenset(recording_root_locator(root, context=str(path)) for root in roots)


def inspect_existing_demo_schema(
    path: Path,
    expected_columns: Mapping[str, tuple[Column, ...]],
    *,
    exclusive_custody: bool,
) -> None:
    """Require stopped owners and custody through the following real open.

    Only absent/zero-byte companion-free new files and closed companion-free
    current files are supported. Any WAL/SHM/journal presence is refused, even
    an empty companion. No checkpoint, recovery, migration or original-file
    SQLite open occurs here. Fingerprints detect changes, not atomic snapshots.
    """
    if not exclusive_custody:
        raise ValueError("Exclusive demo artifact custody is required")
    path = path.absolute()
    if any(not table.isidentifier() for table in expected_columns):
        raise ValueError("Invalid internal schema table name")
    before = demo_family_snapshot(path)
    try:
        if any(reading is not None for reading in before[1:]):
            raise ValueError(_open_family(path))
        if before[0] is None or before[0][2] == 0:
            return
        data, signature = _read_regular(path)
        if signature != before[0]:
            raise ValueError("Demo artifact changed before private validation")
        if len(data) < 100 or data[:16] != b"SQLite format 3\x00":
            raise ValueError("Malformed nonempty demo database header")
        version = int.from_bytes(data[60:64], "big")
        if version != DEMO_SCHEMA_VERSION:
            raise UnsupportedRecordingFormatError(_unsupported_schema(version))
        # WAL may exist only in this private directory. No immutable assumption.
        with tempfile.TemporaryDirectory(prefix="demo-schema-preflight-") as directory:
            private_path = Path(directory) / "probe.db"
            private_path.write_bytes(data)
            connection = sqlite3.connect(private_path.as_uri() + "?mode=ro", uri=True)
            try:
                if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError("Corrupt demo database")
                (stamp,) = connection.execute("PRAGMA user_version").fetchone()
                if stamp != DEMO_SCHEMA_VERSION:
                    raise UnsupportedRecordingFormatError(_unsupported_schema(stamp))
                actual_tables = {
                    row[0]
                    for row in connection.execute("SELECT name FROM sqlite_schema WHERE type='table' AND substr(name, 1, 7) != 'sqlite_'")
                }
                if actual_tables != set(expected_columns):
                    raise ValueError("Unsupported demo table layout")
                for table, columns in expected_columns.items():
                    actual = tuple(connection.execute(f'PRAGMA table_xinfo("{table}")'))
                    if actual != columns:
                        raise ValueError(f"Unsupported demo columns: {table}")
            except sqlite3.DatabaseError as error:
                raise ValueError("Malformed demo database") from error
            finally:
                connection.close()
    finally:
        if demo_family_snapshot(path) != before:
            raise ValueError("Demo artifact family changed during preflight")


@contextmanager
def read_existing_demo_snapshot(path: Path, *, exclusive_custody: bool) -> Iterator[sqlite3.Connection]:
    """Read a validated private copy while retaining the stopped original family.

    The caller must hold exclusive custody throughout the context. Existing,
    nonempty, companion-free current databases are required. SQLite never opens
    the original; final fingerprints detect external changes without repairing
    them. The private connection stays open through downstream reconciliation.
    """
    if not exclusive_custody:
        raise ValueError("Exclusive demo artifact custody is required")
    path = path.absolute()
    before = demo_family_snapshot(path)
    try:
        if before[0] is None:
            raise FileNotFoundError(f"Existing demo database required: {path}")
        if before[0][2] == 0:
            raise ValueError("Existing nonempty demo database required")
        inspect_existing_demo_schema(path, DEMO_EXPECTED_COLUMNS, exclusive_custody=True)
        data, signature = _read_regular(path)
        if signature != before[0] or demo_family_snapshot(path) != before:
            raise ValueError("Demo artifact family changed before private read")
        with tempfile.TemporaryDirectory(prefix="demo-accounting-read-") as directory:
            private_path = Path(directory) / "snapshot.db"
            private_path.write_bytes(data)
            connection = sqlite3.connect(private_path.as_uri() + "?mode=ro", uri=True)
            try:
                yield connection
            finally:
                connection.close()
    finally:
        if demo_family_snapshot(path) != before:
            raise ValueError("Demo artifact family changed during private read")


def _live_family_identity(path: Path) -> tuple[tuple[int, int], ...]:
    identities = []
    for member in (path, Path(str(path) + "-wal"), Path(str(path) + "-shm")):
        info = member.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Live observation requires an existing regular WAL family")
        identities.append((info.st_dev, info.st_ino))
    if Path(str(path) + "-journal").exists():
        raise ValueError("Mixed journaling family cannot be observed live")
    return tuple(identities)


@contextmanager
def _live_reader(path: Path) -> Iterator[sqlite3.Connection]:
    before = _live_family_identity(path)
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        yield connection
    finally:
        connection.close()
        if _live_family_identity(path) != before:
            raise ValueError("Live WAL family changed identity during observation")


def _observing_reader(path: Path, family: list[Path]) -> AbstractContextManager[sqlite3.Connection]:
    """Read a family that a trainer may have open, or may have left with its write-ahead log."""
    if Path(str(path) + "-wal") in family:
        return _live_reader(path)
    return _private_frontier_connection(path, family)


def read_system_state(metrics_path: Path, key: str) -> str | None:
    """Read one recorded setting without opening a writer or recovering the source."""
    path = metrics_path.absolute()
    family = _regular_family(path)
    if not family:
        return None
    try:
        with _observing_reader(path, family) as connection:
            if _demo_schema_is_empty(connection):
                return None
            row = connection.execute("SELECT value FROM system_state WHERE key=?", (key,)).fetchone()
            if row is None:
                return None
            return str(row[0])
    except sqlite3.DatabaseError as error:
        raise ValueError(f"Cannot read {key} in {path}: {error}") from error


def _read_attempts[Result](metrics_path: Path, select: Callable[[sqlite3.Connection], Result], *, absent: Result) -> Result:
    """Read the run's attempts while its trainer may still be writing, without recovering the source."""
    path = metrics_path.absolute()
    family = _regular_family(path)
    if not family:
        return absent
    try:
        with _observing_reader(path, family) as connection:
            return absent if _demo_schema_is_empty(connection) else select(connection)
    except sqlite3.DatabaseError as error:
        raise ValueError(f"Cannot read the attempt history in {path}: {error}") from error


def read_attempt_history(metrics_path: Path, *, limit: int | None) -> tuple[attempts.AttemptRecord, ...]:
    """The run's latest ``limit`` attempts, or all of them for ``None``."""
    return _read_attempts(metrics_path, lambda connection: attempts.read_attempts(connection, limit=limit), absent=())


def read_withdrawn_attempts(metrics_path: Path, *, limit: int) -> tuple[attempts.AttemptRecord, ...]:
    """The run's latest ``limit`` withdrawn attempts."""
    return _read_attempts(metrics_path, lambda connection: attempts.read_withdrawn(connection, limit=limit), absent=())


def read_named_attempts(metrics_path: Path, attempt_ids: Collection[str]) -> dict[str, attempts.AttemptRecord]:
    """These attempts of the run, by identity."""
    return _read_attempts(metrics_path, lambda connection: attempts.read_named(connection, attempt_ids), absent={})


def read_scoped_recordings(metrics_path: Path, *, run_id: str, lane: int | None) -> list[dict[str, Any]]:
    """Read one admitted recording index without opening a writable sink.

    ``lane=None`` reads every lane the run recorded.

    A closed family is copied and fingerprinted. One with a write-ahead log, whether
    its trainer is running or left the log behind, is read in a pinned transaction.
    The artifact, not the SQLite row, carries the recording format version.
    Consumers validate format-specific metadata after checking that version.
    """
    metrics = Path(metrics_path).absolute()
    live = Path(str(metrics) + "-wal").exists()
    query = "SELECT * FROM recordings WHERE run_id=?1 AND (?2 IS NULL OR lane=?2) ORDER BY lane,episode_id,index_id"

    def selected(connection: sqlite3.Connection, binding: dict[str, str]) -> list[dict[str, Any]]:
        _inspect_recording_connection(connection, binding, require_current_metadata=False)
        return [dict(row) for row in connection.execute(query, (run_id, lane))]

    def recorded(binding: dict[str, str]) -> list[dict[str, Any]]:
        # Each family was closed or left open on its own, whatever became of the other.
        path = metrics.with_name(binding["index_name"])
        if Path(str(path) + "-wal").exists():
            with _live_reader(path) as index:
                return selected(index, binding)
        before = demo_family_snapshot(path)
        _inspect_recording_index(path, binding, require_current_metadata=False)
        data, signature = _read_regular(path)
        if signature != before[0]:
            raise ValueError("Recording index changed before observation")
        with tempfile.TemporaryDirectory(prefix="recording-index-read-") as directory:
            copy_path = Path(directory) / "read.sqlite3"
            copy_path.write_bytes(data)
            with closing(sqlite3.connect(copy_path.as_uri() + "?mode=ro", uri=True)) as connection:
                result = selected(connection, binding)
        if demo_family_snapshot(path) != before:
            raise ValueError("Recording index changed during observation")
        return result

    if live:
        with _live_reader(metrics) as connection:
            tables = {
                row[0] for row in connection.execute("SELECT name FROM sqlite_schema WHERE type='table' AND substr(name,1,7) != 'sqlite_'")
            }
            (version,) = connection.execute("PRAGMA user_version").fetchone()
            if version != DEMO_SCHEMA_VERSION:
                raise UnsupportedRecordingFormatError(_unsupported_schema(version))
            if tables != set(DEMO_EXPECTED_COLUMNS):
                raise ValueError("Unsupported live demo schema")
            for table, columns in DEMO_EXPECTED_COLUMNS.items():
                if tuple(connection.execute(f'PRAGMA table_xinfo("{table}")')) != columns:
                    raise ValueError("Unsupported live demo columns")
            binding = _recording_binding_from(connection)
            if binding is None:
                return []
            return recorded(binding)

    baseline = demo_family_snapshot(metrics)
    if any(member is not None for member in baseline[1:]):
        raise ValueError("Incomplete metric family cannot be observed")
    try:
        binding = _read_recording_binding(metrics)
        if binding is None:
            candidate = metrics.with_name(metrics.name + ".recordings.sqlite3")
            if any(member is not None for member in demo_family_snapshot(candidate)):
                raise ValueError("Unassociated recording-index family")
            return []
        return recorded(binding)
    finally:
        if demo_family_snapshot(metrics) != baseline:
            raise ValueError("Metric family changed during observation")


class DemoDatabase:
    """Manages SQLite database for demo metrics and state.

    The caller owns the writer lock and admits the live SQLite families, including
    WAL left by a dead writer. The connections support cross-thread use under this
    owner. Offline readers still require stopped families.
    """

    def __init__(self, db_path: Path | str):
        """Initialize database, creating schema if needed.

        Args:
            db_path: Path to SQLite database file
        """
        self._initialize(db_path, inspection=None)

    @classmethod
    def open_for_training(cls, db_path: Path, *, inspection: TrainingDatabaseInspection) -> DemoDatabase:
        """Open the inspected sinks while still holding the run writer locks."""
        db = cls.__new__(cls)
        db._initialize(db_path, inspection=inspection)
        return db

    def _initialize(self, db_path: Path | str, *, inspection: TrainingDatabaseInspection | None) -> None:
        self._lock = threading.RLock()
        self._closed = True
        self._close_errors: tuple[BaseException, ...] = ()
        self._index_conn = None
        self._episode_conn: sqlite3.Connection | None = None
        self._status_conn: sqlite3.Connection | None = None
        self._association = None
        self._index_pending = False
        self._publication_stack: list[tuple[str, int, int]] = []
        self.db_path = Path(db_path)
        self._metrics_path = self.db_path.absolute()
        self._index_path = self.db_path.with_name(self.db_path.name + ".recordings.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        if inspection is None:
            _regular_family(self.db_path)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._confirmed_training_status: TrainingStatus | None = None
        self._training_receipt: Callable[[str], TrainingResult] | None = None
        try:
            if inspection is None:
                fresh = _demo_schema_is_empty(self.conn)
                if not fresh:
                    self._association = _recording_binding_from(self.conn)
            else:
                fresh = inspection.fresh
                self._association = inspection.binding
            if self._association is None:
                if inspection is None:
                    _discard_unbound_index(self._index_path)
                else:
                    for member in reversed(inspection.unbound_index):
                        member.unlink(missing_ok=True)
            else:
                self._index_path = self.db_path.parent / self._association["index_name"]
                if inspection is None:
                    _regular_family(self._index_path)
                self._index_conn = _open_existing(self._index_path, check_same_thread=False)
                if inspection is None:
                    _inspect_recording_connection(self._index_conn, self._association, require_current_metadata=True)
                else:
                    self._index_conn.row_factory = sqlite3.Row
        except BaseException as error:
            if self._index_conn is not None:
                self._index_conn.close()
            self.conn.close()
            if isinstance(error, sqlite3.DatabaseError):
                raise ValueError(f"Cannot admit demo database family {self.db_path}: {error}") from error
            raise

        self._closed = False
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.row_factory = sqlite3.Row
            if fresh:
                self._create_schema()
            self._metrics_identity = self._metrics_file_identity()
            self._episode_conn = sqlite3.connect(self._metrics_path.as_uri() + "?mode=rw", uri=True, check_same_thread=False)
            self._episode_conn.execute("PRAGMA synchronous=NORMAL")
            # Bind the terminal publisher while the caller still has exclusive admission custody.
            self._status_conn = sqlite3.connect(self._metrics_path.as_uri() + "?mode=rw", uri=True, check_same_thread=False)
            if self._index_conn is not None:
                self._index_conn.execute("PRAGMA journal_mode=WAL")
                self._index_conn.execute("PRAGMA synchronous=NORMAL")
        except BaseException as admission_error:
            try:
                self.close()
            except BaseException as close_error:
                raise admission_error from close_error
            raise

    def _ensure_open(self):
        """Ensure database connection is open.

        Raises:
            RuntimeError: If database connection is closed
        """
        if self._closed:
            raise RuntimeError(
                "Database connection is closed. Cannot perform database operations "
                "after close() has been called. Create a new DemoDatabase instance."
            )

    def _create_schema(self):
        """Create and stamp the fresh schema in one transaction."""
        self.conn.executescript("BEGIN IMMEDIATE;" + DEMO_SCHEMA_DDL + f"PRAGMA user_version={DEMO_SCHEMA_VERSION}; COMMIT;")

    @_locked
    def set_checkpoint_frontier(self, *, sequence: int, next_episode: int) -> None:
        self._ensure_open()
        self._assert_metrics_identity()
        frontier = CheckpointFrontier(sequence, next_episode)
        with self.conn:
            self._write_system_state(self.conn, CHECKPOINT_FRONTIER_KEY, json.dumps(asdict(frontier)))
            attempts.retain_attempts(self.conn, sequence=sequence, next_episode=next_episode)

    @_locked
    def open_attempt(self, *, attempt_id: str, batch_episode: int, world_episodes: tuple[int, ...]) -> None:
        self._ensure_open()
        with self.conn:
            attempts.open_attempt(self.conn, attempt_id=attempt_id, batch_episode=batch_episode, world_episodes=world_episodes)

    @_locked
    def accept_attempt(self, *, attempt_id: str, ticks: int) -> None:
        self._ensure_open()
        with self.conn:
            attempts.accept_attempt(self.conn, attempt_id=attempt_id, ticks=ticks)

    @_locked
    def withdraw_attempt(self, *, attempt_id: str, ticks: int, reason: attempts.WithdrawalReason) -> None:
        self._ensure_open()
        with self.conn:
            attempts.withdraw_attempt(self.conn, attempt_id=attempt_id, ticks=ticks, reason=reason)

    @_locked
    def attempt_history(self) -> tuple[attempts.AttemptRecord, ...]:
        self._ensure_open()
        return attempts.read_attempts(self.conn, limit=None)

    @_locked
    def acknowledge_rewind(self, *, frontier: CheckpointFrontier) -> None:
        """Lower the frontier before unlinking publications, after sink preflight."""
        with self.conn:
            self._write_system_state(self.conn, CHECKPOINT_FRONTIER_KEY, json.dumps(asdict(frontier)))

    @_locked
    def truncate_from(self, *, next_episode: int, sequence: int) -> None:
        """Atomically drop metric batches at or after the checkpoint boundary and settle every attempt against it."""
        frontier = CheckpointFrontier(sequence, next_episode)
        self._ensure_open()
        assert self._episode_conn is not None
        with self._episode_conn as connection:
            for table in _METRIC_EPISODE_TABLES:
                connection.execute(f"DELETE FROM {table} WHERE episode_id >= ?", (next_episode,))
            connection.execute(
                f"DELETE FROM system_state WHERE {_OWNED_BATCH_CUT}",
                _owned_batch_cut_args(next_episode),
            )
            self._write_system_state(connection, CHECKPOINT_FRONTIER_KEY, json.dumps(asdict(frontier)))
            attempts.reconcile_attempts(connection, sequence=sequence, next_episode=next_episode)

    @_locked
    def truncate_recordings_from(self, *, run_id: str, next_episode: int) -> None:
        self._ensure_open()
        if self._index_conn is not None:
            with self._index_conn:
                self._index_conn.execute("DELETE FROM recordings WHERE run_id=? AND episode_id>=?", (run_id, next_episode))

    @_locked
    def insert_episode(
        self,
        episode_id: int,
        timestamp: float,
        live_transitions: int,
        batch_episode_steps: int,
        live_agent_transitions: int,
        completion_reason: NativeCompletionReason,
        terminal_id: str | None,
        total_reward: float,
        extrinsic_reward: float,
        intrinsic_reward: float,
        shaping_reward: float,
        adjustment_reward: float,
        composition_reward: float,
        intrinsic_weight: float,
        curriculum_stage: int,
        epsilon: float,
        observation_schema_hash: str,
    ):
        """Insert episode metrics into database.

        Args:
            episode_id: Episode number
            timestamp: Unix timestamp
            live_transitions: Eligible slot-zero transitions
            batch_episode_steps: Vector ticks in this batch
            live_agent_transitions: Eligible transitions across all lanes
            completion_reason: Frozen slot-zero completion reason
            total_reward: Combined reward
            extrinsic_reward: Environment reward
            intrinsic_reward: Effective canonical DAC contributor
            shaping_reward: Canonical DAC shaping contributor
            adjustment_reward: Authored delivery change
            composition_reward: Reward rounding
            intrinsic_weight: Current intrinsic weight
            curriculum_stage: Curriculum stage the episode was played at
            epsilon: Current exploration epsilon
            observation_schema_hash: Compiled observation ABI hash for this run

        Raises:
            RuntimeError: If database connection is closed
        """
        self._ensure_open()
        require_episode_completion_reason(completion_reason)
        require_terminal_ending(completion_reason, terminal_id)
        require_composition(total_reward, extrinsic_reward, intrinsic_reward, shaping_reward, adjustment_reward, composition_reward)
        assert self._episode_conn is not None
        with self._episode_conn:
            self._episode_conn.execute(
                """INSERT OR REPLACE INTO episodes
                   (episode_id, timestamp, live_transitions, batch_episode_steps, live_agent_transitions,
                    completion_reason, terminal_id,
                    total_reward, extrinsic_reward,
                    intrinsic_reward, shaping_reward, adjustment_reward, composition_reward, intrinsic_weight, curriculum_stage, epsilon,
                    observation_schema_hash)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    episode_id,
                    timestamp,
                    live_transitions,
                    batch_episode_steps,
                    live_agent_transitions,
                    completion_reason,
                    terminal_id,
                    total_reward,
                    extrinsic_reward,
                    intrinsic_reward,
                    shaping_reward,
                    adjustment_reward,
                    composition_reward,
                    intrinsic_weight,
                    curriculum_stage,
                    epsilon,
                    observation_schema_hash,
                ),
            )

    @_locked
    def insert_owned_batch(self, batch: OwnedSinkBatch) -> None:
        """Commit one immutable batch receipt to the admitted metrics database."""
        self._ensure_open()
        self._assert_metrics_identity()
        key = f"{OWNED_BATCH_PREFIX}{batch.batch_episode}"
        contents = json.dumps(batch.to_payload(), sort_keys=True, allow_nan=False)
        assert self._episode_conn is not None
        with self._episode_conn:
            self._episode_conn.execute("INSERT OR IGNORE INTO system_state (key, value) VALUES (?, ?)", (key, contents))
            stored = self._episode_conn.execute("SELECT value FROM system_state WHERE key=?", (key,)).fetchone()
            if stored != (contents,):
                raise ValueError("SQL owned batch already exists with different outcomes or clocks")
            self._assert_metrics_identity()

    @_locked
    def set_system_state(self, key: str, value: str):
        """Set system state key-value pair.

        Args:
            key: State key
            value: State value (will be converted to string)

        Raises:
            RuntimeError: If database connection is closed
        """
        self._ensure_open()
        if key == CHECKPOINT_FRONTIER_KEY:
            raise ValueError("Checkpoint frontier is reserved")
        if key == RUN_SINK_ENVELOPE_KEY:
            raise ValueError("Run sink envelope is reserved")
        if key.startswith(RECORDING_BINDING_PREFIX):
            raise ValueError("Recording-index ownership metadata is reserved")
        if key.startswith(OWNED_BATCH_PREFIX):
            raise ValueError("Owned batch receipt keys are reserved")
        self._write_system_state(self.conn, key, value)
        self.conn.commit()

    @_locked
    def bind_run_sink_envelope(self, envelope: Mapping[str, Any], *, recording_roots: set[Path]) -> None:
        """Stamp the admitted launch and root history together before writing new output."""
        self._ensure_open()
        binding = {"envelope": dict(envelope), "recording_roots": sorted(root.as_posix() for root in recording_roots)}
        encoded = json.dumps(binding, sort_keys=True, separators=(",", ":"))
        # In WAL mode, NORMAL can lose a committed root on power loss even when
        # its recording files survive. Sync this admission before starting capture.
        self.conn.execute("PRAGMA synchronous=FULL")
        try:
            with self.conn:
                self._write_system_state(self.conn, RUN_SINK_ENVELOPE_KEY, encoded)
        finally:
            self.conn.execute("PRAGMA synchronous=NORMAL")

    @staticmethod
    def _write_system_state(connection: sqlite3.Connection, key: str, value: str) -> None:
        connection.execute("INSERT OR REPLACE INTO system_state (key, value) VALUES (?, ?)", (key, str(value)))

    @_locked
    def get_system_state(self, key: str) -> str | None:
        """Get system state value.

        Args:
            key: State key

        Returns:
            State value or None if not found

        Raises:
            RuntimeError: If database connection is closed
        """
        self._ensure_open()
        cursor = self.conn.execute("SELECT value FROM system_state WHERE key = ?", (key,))
        row = cursor.fetchone()
        return row["value"] if row else None

    @_locked
    def insert_affordance_visits(self, episode_id: int, transitions: dict[str, dict[str, int]]):
        """Insert how often one successful interaction tick followed another in an episode.

        A repeat at the same affordance counts, so consecutive ticks of one multi-tick
        interaction are transitions too. These counts say nothing about completions.

        Args:
            episode_id: Episode number
            transitions: Dict mapping from_affordance -> {to_affordance: count}

        Example:
            transitions = {
                "Bed": {"Hospital": 3, "Job": 1},
                "Hospital": {"Bed": 2}
            }
            # Inserts 3 rows:
            #   (episode_id, "Bed", "Hospital", 3)
            #   (episode_id, "Bed", "Job", 1)
            #   (episode_id, "Hospital", "Bed", 2)

        Raises:
            RuntimeError: If database connection is closed
        """
        self._ensure_open()
        if not transitions:
            return  # No transitions to insert (empty episode)

        rows = []
        for from_aff, to_affs in transitions.items():
            for to_aff, count in to_affs.items():
                rows.append((episode_id, from_aff, to_aff, count))

        assert self._episode_conn is not None
        with self._episode_conn:
            self._episode_conn.executemany(
                "INSERT INTO affordance_visits (episode_id, from_affordance, to_affordance, visit_count) VALUES (?, ?, ?, ?)", rows
            )

    def _ensure_recording_index(self):
        self._ensure_open()
        if self._index_pending:
            raise RuntimeError("An incomplete recording-index association requires explicit reconciliation")
        if self._index_conn is not None:
            self._assert_recording_binding(self._association)
            return self._index_conn
        if self.conn.in_transaction:
            raise RuntimeError("Cannot associate recording storage during a pending metric transaction")
        if (
            self.conn.execute(
                "SELECT key FROM system_state WHERE substr(key,1,?)=?", (len(RECORDING_BINDING_PREFIX), RECORDING_BINDING_PREFIX)
            ).fetchone()
            is not None
        ):
            raise ValueError("Unexpected reserved recording-index association; refusing replacement")
        if any(member is not None for member in demo_family_snapshot(self._index_path)):
            raise ValueError("Refusing to adopt or overwrite an unassociated recording-index family")
        binding = {"tag": RECORDING_BINDING_TAG, "family_id": uuid.uuid4().hex, "index_name": self._index_path.name}
        _recording_binding(json.dumps(binding))
        descriptor = os.open(self._index_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(descriptor)
        self._index_pending = True
        connection = sqlite3.connect(self._index_path, check_same_thread=False)
        self._index_conn = connection
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.row_factory = sqlite3.Row
            connection.executescript("BEGIN IMMEDIATE;" + ";".join(RECORDING_INDEX_DDL.values()) + ";")
            connection.execute(
                "INSERT INTO recording_index_meta VALUES (1,?,?,?)", (RECORDING_INDEX_VERSION, binding["family_id"], self.db_path.name)
            )
            connection.execute(f"PRAGMA user_version={RECORDING_INDEX_VERSION}")
            connection.commit()
            self.conn.execute(
                "INSERT INTO system_state (key,value) VALUES (?,?)",
                (RECORDING_BINDING_KEY, json.dumps(binding, sort_keys=True, separators=(",", ":"))),
            )
            self.conn.commit()
            committed_binding = self.conn.execute("SELECT value FROM system_state WHERE key=?", (RECORDING_BINDING_KEY,)).fetchone()
            if committed_binding is None or _recording_binding(committed_binding[0]) != binding:
                raise RuntimeError("Committed recording-index association differs from its owned family binding")
        except BaseException:
            connection.rollback()
            self.conn.rollback()
            raise
        self._association = binding
        self._index_pending = False
        return connection

    def _assert_recording_binding(self, expected):
        rows = self.conn.execute(
            "SELECT key,value FROM system_state WHERE substr(key,1,?)=?", (len(RECORDING_BINDING_PREFIX), RECORDING_BINDING_PREFIX)
        ).fetchall()
        try:
            if len(rows) != 1 or rows[0][0] != RECORDING_BINDING_KEY or _recording_binding(rows[0][1]) != expected:
                raise ValueError("Committed recording-index ownership differs from its admitted association")
        except Exception:
            self._index_pending = True
            raise

    @contextmanager
    def recording_publication(self, *, run_id: str, episode_id: int, lane: int) -> Iterator[None]:
        with self._lock:
            try:
                if not isinstance(run_id, str) or not run_id or type(episode_id) is not int or episode_id < 0:
                    raise ValueError("Recording publication requires exact run and episode identity")
                if type(lane) is not int or lane < 0:
                    raise ValueError("Recording publication requires a valid lane")
                connection = self._ensure_recording_index()
                if (
                    connection.execute(
                        "SELECT index_id FROM recordings WHERE run_id=? AND episode_id=? AND lane=?", (run_id, episode_id, lane)
                    ).fetchone()
                    is not None
                ):
                    raise ValueError("Scoped recording identity already has an immutable publication")
            except Exception as error:
                raise RecordingPublicationError(
                    phase="admission",
                    cause=error,
                    path=None,
                    index_id=None,
                    canonical_state="not_attempted",
                    index_state="not_attempted",
                ) from error
            self._publication_stack.append((run_id, episode_id, lane))
            try:
                yield
                self._assert_recording_binding(self._association)
            finally:
                self._publication_stack.pop()

    @_locked
    def insert_scoped_recording(
        self,
        *,
        run_id,
        lane,
        sequence,
        file_path,
        file_sha256,
        codec,
        frame_count,
        final_done,
        metadata,
        reason,
        file_size,
        compressed_size,
    ):
        """Commit a qualified immutable row to the recording index.

        Success is returned only after the commit and its readback. A failed
        commit is an explicit recorder failure whose run/ticket/path remain
        available for reconciliation; it is never downgraded to file-only.
        """
        self._ensure_open()
        row = {
            "index_id": 0,
            "run_id": run_id,
            "episode_id": metadata.episode_id,
            "lane": lane,
            "sequence": sequence,
            "file_path": file_path,
            "file_sha256": file_sha256,
            "codec": codec,
            "frame_count": frame_count,
            "recording_reason": reason,
            "file_size_bytes": file_size,
            "compressed_size_bytes": compressed_size,
            "completion_reason": metadata.completion_reason,
            "terminal_id": metadata.terminal_id,
            "total_reward": metadata.total_reward,
            "extrinsic_reward": metadata.extrinsic_reward,
            "intrinsic_reward": metadata.intrinsic_reward,
            "shaping_reward": metadata.shaping_reward,
            "adjustment_reward": metadata.adjustment_reward,
            "composition_reward": metadata.composition_reward,
            "final_done": int(final_done),
            "metadata_json": json.dumps(asdict(metadata), sort_keys=True, separators=(",", ":"), allow_nan=False),
        }
        _validate_recording_row(row, require_current_metadata=True)
        if self.conn.in_transaction:
            raise RuntimeError("Recording commit cannot take ownership of a pending metric transaction")
        connection = self._ensure_recording_index()
        identity = (run_id, metadata.episode_id, lane)
        if self._publication_stack and self._publication_stack[-1] != identity:
            raise ValueError("Recording insertion differs from its enclosing publication context")
        columns = tuple(key for key in row if key != "index_id")
        phase = "index"
        index_state = "not_attempted"
        index_id = None
        try:
            index_state = "unconfirmed"
            cursor = connection.execute(
                f"INSERT INTO recordings ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                tuple(row[key] for key in columns),
            )
            index_id = cursor.lastrowid
            connection.commit()
            actual = connection.execute("SELECT * FROM recordings WHERE index_id=?", (index_id,)).fetchone()
            row["index_id"] = index_id
            if actual is None or dict(actual) != row:
                raise RuntimeError("Committed recording-index readback differs from publication metadata")
            index_state = "confirmed"
            phase = "reconciliation"
            self._assert_recording_binding(self._association)
        except Exception as error:
            causes = [error]
            for owner in (connection, self.conn):
                try:
                    owner.rollback()
                except Exception as cleanup:
                    causes.append(cleanup)
            cause = error
            if len(causes) > 1:
                cause = ExceptionGroup("Recording transaction and cleanup failed", causes)
            raise RecordingPublicationError(
                phase=phase,
                cause=cause,
                path=Path(file_path),
                index_id=index_id,
                canonical_state="not_attempted",
                index_state=index_state,
            ) from error
        return index_id

    @_locked
    def get_scoped_recording(self, *, run_id: str, episode_id: int, lane: int) -> dict[str, Any] | None:
        self._ensure_open()
        if self._index_conn is None:
            return None
        row = self._index_conn.execute(
            "SELECT * FROM recordings WHERE run_id=? AND episode_id=? AND lane=?",
            (run_id, episode_id, lane),
        ).fetchone()
        return None if row is None else dict(row)

    @_locked
    def list_scoped_recordings(self, *, run_id: str, lane: int) -> list[dict[str, Any]]:
        self._ensure_open()
        if self._index_conn is None:
            return []
        return [
            dict(row)
            for row in self._index_conn.execute(
                "SELECT * FROM recordings WHERE run_id=? AND lane=? ORDER BY episode_id,index_id", (run_id, lane)
            )
        ]

    def close(self) -> None:
        """Close both owned SQLite families without publishing a training outcome."""
        self._close(training_status=None)

    @property
    def confirmed_training_status(self) -> TrainingStatus | None:
        """The terminal value confirmed by this connection's close publisher."""
        return self._confirmed_training_status

    def stage_training_receipt(self, receipt: Callable[[str], TrainingResult]) -> None:
        """Resolve the receipt under the final status, including any data-owner close failure."""
        self._training_receipt = receipt

    def close_training(self, *, status: str) -> None:
        """Publish the terminal outcome through the owner of the SQLite close checks."""
        if type(status) is not str or status not in get_args(TrainingStatus):
            raise ValueError("Training close requires a terminal training status")
        self._close(training_status=cast(TrainingStatus, status))

    @staticmethod
    def _checkpoint_for_close(connection: sqlite3.Connection, path: Path) -> None:
        """Fold the write-ahead log into the file. The log already holds every commit, so a reader cannot fail the run."""
        if connection.in_transaction:
            connection.rollback()
        if connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] != 0:
            logger.warning(
                "%s keeps its write-ahead log, because another process was still reading it when it closed. "
                "Its contents are complete, and the next launch recovers them.",
                path,
            )

    def _metrics_file_identity(self) -> tuple[int, int]:
        info = self._metrics_path.stat(follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Training status requires the admitted regular metrics file")
        return info.st_dev, info.st_ino

    def _assert_metrics_identity(self) -> None:
        if self._metrics_file_identity() != self._metrics_identity:
            raise ValueError("Metrics file identity changed before training status publication")

    @staticmethod
    def _release_connection(connection: sqlite3.Connection, errors: list[BaseException], *, committed_status: str | None) -> None:
        try:
            connection.close()
        except BaseException as error:
            if committed_status is not None:
                error.add_note(f"Training status {committed_status!r} was committed before closing its publisher")
            errors.append(error)
            try:
                # Finish releasing the owned native handle even if its close wrapper raised.
                sqlite3.Connection.close(connection)
            except BaseException as release_error:
                errors.append(release_error)

    def _publish_training_status(self, status: TrainingStatus, timeout: int, errors: list[BaseException]) -> TrainingStatus | None:
        """Commit one status on the admitted metrics file after both data owners close."""
        connection = self._status_conn
        assert connection is not None
        status_query = "SELECT value FROM system_state WHERE key='training_status'"
        prior = None
        committed_status = None
        commit_attempted = False
        try:
            self._assert_metrics_identity()
            # Setting synchronous reads the database. Keep the admitted publisher out of the
            # WAL until the data handles close and the metrics path passes its identity check.
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute(f"PRAGMA busy_timeout={timeout}")
            connection.execute("BEGIN IMMEDIATE")
            self._assert_metrics_identity()
            prior = connection.execute(status_query).fetchone()
            if self._training_receipt is not None:
                result = self._training_receipt(status)
                if result.status != status:
                    raise RuntimeError("Training receipt disagrees with terminal status")
                encoded = json.dumps(result.to_dict(), allow_nan=False, sort_keys=True)
                # One row per admitted launch. Never rewrite an earlier attempt to describe a later save.
                connection.execute("INSERT INTO system_state(key,value) VALUES(?,?)", (f"townlet.launch:{uuid.uuid4().hex}", encoded))
                self._write_system_state(connection, "training_receipt", encoded)
            self._write_system_state(connection, "training_status", status)
            if connection.execute(status_query).fetchone() != (status,):
                raise RuntimeError("Terminal training status did not match the written value")
            self._assert_metrics_identity()
            commit_attempted = True
            connection.commit()
            committed_status = status
        except BaseException as error:
            errors.append(error)
            try:
                if connection.in_transaction:
                    connection.rollback()
                elif commit_attempted and prior != (status,) and connection.execute(status_query).fetchone() == (status,):
                    committed_status = status
                    error.add_note(f"Training status {status!r} was confirmed after its commit raised")
            except BaseException as resolution_error:
                errors.append(resolution_error)
        return committed_status

    @_locked
    def _close(self, *, training_status: TrainingStatus | None) -> None:
        if self._closed:
            if self._close_errors:
                raise self._close_errors[0]
            return
        errors: list[BaseException] = []
        timeout = None
        if training_status is not None:
            try:
                timeout = self.conn.execute("PRAGMA busy_timeout").fetchone()[0]
            except BaseException as error:
                errors.append(error)
        if self._episode_conn is not None:
            self._release_connection(self._episode_conn, errors, committed_status=None)
            self._episode_conn = None
        # Close the recording index first so its outcome informs the training status.
        for connection, path in ((self._index_conn, self._index_path), (self.conn, self._metrics_path)):
            if connection is None:
                continue
            try:
                self._checkpoint_for_close(connection, path)
            except BaseException as error:
                errors.append(error)
            finally:
                self._release_connection(connection, errors, committed_status=None)
        if self._status_conn is not None:
            committed_status = None
            try:
                if training_status is not None and timeout is not None:
                    if errors:
                        training_status = "failed"
                    committed_status = self._publish_training_status(training_status, timeout, errors)
                    self._confirmed_training_status = committed_status
            except BaseException as error:
                errors.append(error)
            finally:
                self._release_connection(self._status_conn, errors, committed_status=committed_status)
                self._status_conn = None
        self._closed = True
        self._close_errors = tuple(errors)
        if errors:
            primary, *secondary = errors
            if secondary:
                if primary.__cause__ is not None:
                    secondary.insert(0, primary.__cause__)
                raise primary from BaseExceptionGroup("Additional SQLite close failures", secondary)
            raise primary

    def __enter__(self):
        """Context manager entry - returns self."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures database is closed."""
        self.close()
        return False  # Don't suppress exceptions

    def __del__(self):
        """Destructor - ensures database is closed during garbage collection."""
        try:
            self.close()
        except Exception:
            # Explicit close/checkpoint retains and reports failures to its owner.
            pass
