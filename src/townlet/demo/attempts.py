"""Attempts at each batch episode, kept in the run database next to the results they produced.

A logical decision is one actor's choice on one tick of one world episode. Training can play it more than
once: a stop, a failure, a crash or a rewind discards work that a later launch plays again. Each playing of
a batch episode is an attempt with its own random identity. The history shows which attempt counts and what
became of the others.

An attempt opens when its episode is reserved. It is accepted when the batch boundary is captured, and
retained by the first save that holds it. A withdrawn attempt never counts again. The identity comes from
the operating system. It never reaches a seed, a draw key, a resume check or a learner input.
"""

import json
import os
import sqlite3
from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal, cast, get_args

AttemptStatus = Literal["open", "accepted", "retained", "withdrawn"]
#: ``shutdown`` and ``failure`` end a batch before acceptance, or lose an accepted one that was never saved.
#: ``crash`` is found by the next launch. ``rewind`` discards work that a save already held.
WithdrawalReason = Literal["shutdown", "failure", "crash", "rewind"]

ATTEMPT_COLUMNS = (
    ("ordinal", "INTEGER PRIMARY KEY"),
    ("attempt_id", "TEXT NOT NULL"),
    ("batch_episode", "INTEGER NOT NULL"),
    ("world_episodes", "TEXT NOT NULL"),
    ("status", "TEXT NOT NULL"),
    ("ticks", "INTEGER"),
    ("sequence", "INTEGER"),
    ("reason", "TEXT"),
)
# The partial index allows one standing attempt per batch episode, so no logical decision can count twice.
ATTEMPT_DDL = """
            CREATE TABLE attempts (
                ordinal INTEGER PRIMARY KEY,
                attempt_id TEXT NOT NULL UNIQUE,
                batch_episode INTEGER NOT NULL CHECK(batch_episode>=0),
                world_episodes TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN('open','accepted','retained','withdrawn')),
                ticks INTEGER,
                sequence INTEGER,
                reason TEXT,
                CHECK((status='withdrawn')=(reason IS NOT NULL)),
                CHECK(status!='retained' OR sequence IS NOT NULL)
            );
            CREATE UNIQUE INDEX idx_attempts_standing ON attempts(batch_episode) WHERE status!='withdrawn';
"""
_SELECT = "SELECT ordinal,attempt_id,batch_episode,world_episodes,status,ticks,sequence,reason FROM attempts"


@dataclass(frozen=True, slots=True)
class LogicalDecision:
    """One choice, named by where it happened. A retry of the same choice has the same name."""

    run_id: str
    level: str
    world_id: str
    world_episode: int
    actor: int
    tick: int


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """One playing of a batch episode. ``ticks`` is unknown (``None``) when a crash cut the attempt."""

    ordinal: int
    attempt_id: str
    batch_episode: int
    #: Each world's episode number, in the run's world order.
    world_episodes: tuple[int, ...]
    status: AttemptStatus
    ticks: int | None
    #: The first save that held the attempt. A later rewind keeps it.
    sequence: int | None
    reason: WithdrawalReason | None


def new_attempt_id() -> str:
    """An identity from the operating system, so that no training stream moves."""
    return os.urandom(16).hex()


def _record(row: tuple) -> AttemptRecord:
    ordinal, attempt_id, batch_episode, world_episodes, status, ticks, sequence, reason = row
    if status not in get_args(AttemptStatus) or (reason is not None and reason not in get_args(WithdrawalReason)):
        raise ValueError(f"Invalid attempt {attempt_id}: status {status!r}, reason {reason!r}")
    return AttemptRecord(
        ordinal=ordinal,
        attempt_id=attempt_id,
        batch_episode=batch_episode,
        world_episodes=tuple(json.loads(world_episodes)),
        status=cast(AttemptStatus, status),
        ticks=ticks,
        sequence=sequence,
        reason=cast(WithdrawalReason | None, reason),
    )


def _read_one(connection: sqlite3.Connection, attempt_id: str) -> AttemptRecord:
    row = connection.execute(f"{_SELECT} WHERE attempt_id=?", (attempt_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown attempt {attempt_id}")
    return _record(tuple(row))


def read_attempts(connection: sqlite3.Connection, *, limit: int | None) -> tuple[AttemptRecord, ...]:
    """The latest ``limit`` attempts (all of them for ``None``), in the order they were opened."""
    rows = connection.execute(f"{_SELECT} ORDER BY ordinal DESC LIMIT ?", (-1 if limit is None else limit,)).fetchall()
    return tuple(_record(tuple(row)) for row in reversed(rows))


def read_withdrawn(connection: sqlite3.Connection, *, limit: int) -> tuple[AttemptRecord, ...]:
    """The latest ``limit`` withdrawn attempts, in the order they were opened, however many others came after them."""
    rows = connection.execute(f"{_SELECT} WHERE status='withdrawn' ORDER BY ordinal DESC LIMIT ?", (limit,)).fetchall()
    return tuple(_record(tuple(row)) for row in reversed(rows))


def read_named(connection: sqlite3.Connection, attempt_ids: Collection[str]) -> dict[str, AttemptRecord]:
    """These attempts, by identity."""
    return {attempt_id: _read_one(connection, attempt_id) for attempt_id in attempt_ids}


def open_attempt(connection: sqlite3.Connection, *, attempt_id: str, batch_episode: int, world_episodes: tuple[int, ...]) -> None:
    connection.execute(
        "INSERT INTO attempts (attempt_id,batch_episode,world_episodes,status) VALUES (?,?,?,'open')",
        (attempt_id, batch_episode, json.dumps(list(world_episodes))),
    )


def accept_attempt(connection: sqlite3.Connection, *, attempt_id: str, ticks: int) -> None:
    """Record acceptance. Repeating the acknowledgement of an accepted or saved attempt changes nothing."""
    record = _read_one(connection, attempt_id)
    if record.status == "withdrawn":
        raise ValueError(f"Attempt {attempt_id} was withdrawn ({record.reason}) and cannot be accepted")
    if record.status == "open":
        connection.execute("UPDATE attempts SET status='accepted',ticks=? WHERE attempt_id=?", (ticks, attempt_id))
    elif record.ticks != ticks:
        raise ValueError(f"Attempt {attempt_id} was accepted with {record.ticks} ticks, not {ticks}")


def withdraw_attempt(connection: sqlite3.Connection, *, attempt_id: str, ticks: int, reason: WithdrawalReason) -> None:
    """Withdraw an attempt that was never accepted. A repeat keeps the first reason."""
    record = _read_one(connection, attempt_id)
    if record.status in ("accepted", "retained"):
        raise ValueError(f"Attempt {attempt_id} is {record.status}. Only the next launch can withdraw it")
    if record.status == "open":
        connection.execute("UPDATE attempts SET status='withdrawn',ticks=?,reason=? WHERE attempt_id=?", (ticks, reason, attempt_id))


def retain_attempts(connection: sqlite3.Connection, *, sequence: int, next_episode: int) -> None:
    """Mark the attempts that a save holds. A later save does not take over an earlier one's work.

    The save proves acceptance, so an attempt whose acceptance was never acknowledged is retained too.
    """
    connection.execute(
        "UPDATE attempts SET status='retained',sequence=? WHERE status IN('open','accepted') AND batch_episode<?",
        (sequence, next_episode),
    )


def reconcile_attempts(connection: sqlite3.Connection, *, sequence: int, next_episode: int) -> None:
    """Settle the previous launch's attempts against the save this launch continues from.

    The trainer writes ``training_status`` when it stops, so a status still ``running`` means that it crashed.
    """
    retain_attempts(connection, sequence=sequence, next_episode=next_episode)
    status = connection.execute("SELECT value FROM system_state WHERE key='training_status'").fetchone()
    lost: WithdrawalReason = "failure"
    if status is None or status[0] == "running":
        lost = "crash"
    connection.execute(
        "UPDATE attempts SET reason=CASE status WHEN 'retained' THEN 'rewind' ELSE ? END,status='withdrawn' "
        "WHERE status!='withdrawn' AND batch_episode>=?",
        (lost, next_episode),
    )
