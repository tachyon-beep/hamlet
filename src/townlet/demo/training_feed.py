"""A bounded, disposable view of one training world, written by the trainer for any number of readers.

The feed is one file beside the run's metrics database. The trainer appends a record per decision of the
selected world and overwrites the oldest when the file reaches its fixed size. It never learns whether anyone
reads, so a slow, stopped or killed reader cannot delay it. Readers check every record, and report one that was
overwritten or never written as a gap. They never fill it in.

The trainer locks the file before any reader can find it, and holds the lock while it lives. Readers only test
the lock. If it is free and the feed was not closed, the trainer stopped without saying how its work ended.

Nothing depends on the feed. If it can no longer record, the trainer goes on, and the feed says so and still tells
what became of the decisions it holds. The run database keeps the history of attempts. A new launch starts a new feed.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import struct
import time
import zlib
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Concatenate, Literal, cast

import msgpack  # type: ignore[import-untyped]
import numpy as np
import torch

from townlet.demo.attempts import AttemptStatus, WithdrawalReason
from townlet.demo.decision_record import DecisionCapture, DecisionRecord

if TYPE_CHECKING:
    from townlet.environment.vectorized_env import VectorizedHamletEnv
    from townlet.population.vectorized import VectorizedPopulation

logger = logging.getLogger(__name__)

# v2: the state says how recording ended and counts saves.
FEED_VERSION = 2
DEFAULT_FEED_BYTES = 16 * 1024 * 1024
MIN_FEED_BYTES = 64 * 1024

_MAGIC = b"TOWNFEED"
_PAGE = 4096
_PREFIX = struct.Struct("<8sIII")  # magic, version, length and checksum of the JSON header
_STATE_SIZE = 512
_STATE = struct.Struct("<II")  # length and checksum of a msgpack state
_STATES_AT = _PAGE
_INDEX_AT = 2 * _PAGE
_ENTRY = struct.Struct("<qqII16sqq")  # cursor, offset, length, record checksum, attempt, its number, its first cursor
_CHECKSUM = struct.Struct("<I")
_SLOT = _ENTRY.size + _CHECKSUM.size
#: One index slot for each this many bytes, so the index never runs out before the records do.
_BYTES_PER_SLOT = 1024


def _index_slots(limit: int) -> int:
    return (limit - _INDEX_AT) // (_BYTES_PER_SLOT + _SLOT)


GapReason = Literal["overwritten", "not recorded"]
#: Why no further decision can come. ``unrecorded``: the trainer goes on, but its decisions are no longer recorded.
#: ``unknown``: the trainer stopped without saying how its work ended, and the next launch settles that.
SourceEnd = Literal["complete", "unrecorded", "unknown"]


def feed_path(db_path: Path) -> Path:
    return db_path.with_name(f"{db_path.name}.feed")


def _request_path(db_path: Path) -> Path:
    return db_path.with_name(f"{db_path.name}.feed-request")


@dataclass(frozen=True, slots=True)
class FeedRequest:
    """What the operator asked for at launch: the world to follow first, and the feed's fixed size in bytes."""

    world_id: str
    limit: int

    def __post_init__(self) -> None:
        if type(self.limit) is not int or self.limit < MIN_FEED_BYTES:
            raise ValueError(f"A training feed needs at least {MIN_FEED_BYTES} bytes, got {self.limit!r}")


def discard_feed(db_path: Path) -> None:
    """Remove the previous launch's feed. Its attempts are in the run database."""
    try:
        for path in (feed_path(db_path), _request_path(db_path)):
            path.unlink(missing_ok=True)
    except OSError as error:
        logger.warning("Could not remove the previous launch's training feed: %s", error)


def request_world(db_path: Path, world_id: str) -> None:
    """Ask the trainer to follow another world from its next batch."""
    path = _request_path(db_path)
    staged = path.with_name(f"{path.name}.{os.getpid()}")
    staged.write_text(json.dumps({"world_id": world_id}))
    os.replace(staged, path)


def cancel_request(db_path: Path) -> None:
    """Drop a request that the trainer has not taken up."""
    _request_path(db_path).unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class FeedIdentity:
    """One feed file shows one world of one launch. ``feed_id`` names the source for its readers."""

    feed_id: str
    run_id: str
    level: str
    world_id: str
    lane: int
    limit: int


@dataclass(frozen=True, slots=True)
class FeedState:
    """Where the feed has got to. Attempts are numbered from one within the feed, zero meaning none."""

    revision: int = 0
    #: The oldest record kept and the newest written. ``latest`` is -1 before the first.
    first: int = 0
    latest: int = -1
    #: Attempts are accepted in the order they are played and a save holds every accepted one, so two
    #: numbers give the standing of all of them.
    attempt: int = 0
    accepted: int = 0
    retained: int = 0
    withdrawn: int = 0
    withdrawn_reason: WithdrawalReason | None = None
    #: Decisions of the followed world that were played but could not be recorded.
    dropped: int = 0
    #: Saves since this feed began. Each may have settled attempts that an earlier feed holds.
    saves: int = 0
    #: Why the writer adds no further decision. A writer that vanished could not say.
    ended: Literal["complete", "unrecorded"] | None = None

    def standing(self, attempt: int) -> AttemptStatus:
        if attempt == self.withdrawn:
            return "withdrawn"
        if attempt <= self.retained:
            return "retained"
        return "accepted" if attempt <= self.accepted else "open"


class FeedEntry(DecisionRecord):
    """A decision as the feed stores it, with the batch it belongs to."""

    batch_episode: int
    stage: int


@dataclass(frozen=True, slots=True)
class FeedSlot:
    """Where one cursor's record is, and which attempt it belongs to."""

    cursor: int
    offset: int
    length: int
    checksum: int
    attempt_id: str
    #: The attempt's number within this feed, from one.
    attempt: int
    attempt_first: int


def _checksummed(payload: bytes) -> bytes:
    return payload + _CHECKSUM.pack(zlib.crc32(payload))


def _encode(entry: FeedEntry) -> bytes:
    packed: dict[str, Any] = dict(entry)
    for side in ("entry", "successor"):
        # Observations are float32, so this is exact and less than half the size.
        packed[side] = {**packed[side], "observation": np.asarray(packed[side]["observation"], dtype="<f4").tobytes()}
    return cast(bytes, msgpack.packb(packed))


def _decode(payload: bytes) -> FeedEntry:
    entry = msgpack.unpackb(payload)
    for side in ("entry", "successor"):
        entry[side]["observation"] = np.frombuffer(entry[side]["observation"], dtype="<f4").tolist()
    return cast(FeedEntry, entry)


def _write(descriptor: int, payload: bytes, offset: int) -> None:
    if os.pwrite(descriptor, payload, offset) != len(payload):
        raise OSError("The feed file accepted only part of a record")


class FeedWriter:
    """The ring itself. It has one writer, and its methods raise. ``TrainingFeed`` contains their failures."""

    def __init__(self, path: Path, identity: FeedIdentity) -> None:
        self.identity = identity
        self.state = FeedState()
        self._slots = _index_slots(identity.limit)
        self._ring_at = _INDEX_AT + self._slots * _SLOT
        self.capacity = identity.limit - self._ring_at
        #: (cursor, position) of each record kept. Positions keep counting up, and modulo the capacity they
        #: give the offset, so the records in the way of a new one are always the oldest.
        self._kept: deque[tuple[int, int]] = deque()
        self._position = 0
        header = json.dumps(asdict(identity)).encode()
        if _PREFIX.size + len(header) > _PAGE:
            raise ValueError("The feed's identity is too long")
        # The new file replaces the old one whole. A reader of the old one keeps a consistent file.
        staged = path.with_name(f"{path.name}.new")
        staged.unlink(missing_ok=True)
        self._descriptor = os.open(staged, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
        try:
            # Reserve the space now, so that a full disk stops the feed here and not in the middle of a run.
            os.posix_fallocate(self._descriptor, 0, identity.limit)
            # The file has no reader yet, so nothing can hold this lock. The kernel frees it however the trainer ends.
            fcntl.flock(self._descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _write(self._descriptor, _PREFIX.pack(_MAGIC, FEED_VERSION, len(header), zlib.crc32(header)) + header, 0)
            self.publish()
            os.replace(staged, path)
        except BaseException:
            os.close(self._descriptor)
            staged.unlink(missing_ok=True)
            raise

    def publish(self, **changes: Any) -> None:
        """Publish a new state. Two copies alternate, so a reader always finds a whole one."""
        self.state = replace(self.state, revision=self.state.revision + 1, **changes)
        payload = msgpack.packb(asdict(self.state))
        if _STATE.size + len(payload) > _STATE_SIZE:
            raise ValueError("The feed's state is too long")
        _write(
            self._descriptor, _STATE.pack(len(payload), zlib.crc32(payload)) + payload, _STATES_AT + self.state.revision % 2 * _STATE_SIZE
        )

    def append(self, payload: bytes | None, *, attempt_id: str, attempt_first: int) -> None:
        """Append one record, or for ``None`` a cursor whose decision could not be recorded."""
        cursor = self.state.latest + 1
        length = checksum = 0
        if payload is not None:
            length, checksum = len(payload), zlib.crc32(payload)
        if length > self.capacity:
            raise ValueError(f"A decision of {length} bytes does not fit a feed of {self.identity.limit} bytes")
        position = self._position
        if position % self.capacity + length > self.capacity:
            position += self.capacity - position % self.capacity
        end = position + length
        while self._kept and (self._kept[0][1] < end - self.capacity or len(self._kept) >= self._slots):
            self._kept.popleft()
        self._kept.append((cursor, position))
        self._position = end
        offset = self._ring_at + position % self.capacity
        if payload is not None:
            _write(self._descriptor, payload, offset)
        entry = _ENTRY.pack(cursor, offset, length, checksum, bytes.fromhex(attempt_id), self.state.attempt, attempt_first)
        _write(self._descriptor, _checksummed(entry), _INDEX_AT + cursor % self._slots * _SLOT)
        self.publish(latest=cursor, first=self._kept[0][0], dropped=self.state.dropped + (payload is None))

    def close(self) -> None:
        os.close(self._descriptor)


class FeedReader:
    """Read one feed file. The reader never writes, and a record that changes under it reads as a gap."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        try:
            info = os.fstat(self._descriptor)
            self._file = (info.st_dev, info.st_ino)
            page = os.pread(self._descriptor, _PAGE, 0)
            if len(page) < _PAGE or not page.startswith(_MAGIC):
                raise ValueError(f"{path} is not a training feed")
            _, version, length, checksum = _PREFIX.unpack_from(page)
            if version != FEED_VERSION:
                raise ValueError(f"{path} is a version {version} training feed. This release reads version {FEED_VERSION}")
            header = page[_PREFIX.size : _PREFIX.size + length]
            if zlib.crc32(header) != checksum:
                raise ValueError(f"{path} has a damaged header")
            self.identity = FeedIdentity(**json.loads(header))
            self._slots = _index_slots(self.identity.limit)
            self.state = FeedState()
            self.refresh()
        except BaseException:
            os.close(self._descriptor)
            raise

    def refresh(self) -> FeedState:
        """Read the newest whole state. A state caught halfway through a write leaves the previous one."""
        pages = os.pread(self._descriptor, 2 * _STATE_SIZE, _STATES_AT)
        for start in (0, _STATE_SIZE):
            length, checksum = _STATE.unpack_from(pages, start)
            payload = pages[start + _STATE.size : start + _STATE.size + length]
            if length and zlib.crc32(payload) == checksum:
                state = FeedState(**msgpack.unpackb(payload))
                if state.revision > self.state.revision:
                    self.state = state
        return self.state

    def end(self) -> SourceEnd | None:
        """Why this file gets no further decision, or ``None`` while its writer may still add one."""
        ended = self.refresh().ended
        if ended is not None or not self.released():
            return ended
        # The writer has gone. It may have closed the feed since the state was read above.
        return self.refresh().ended or "unknown"

    def released(self) -> bool:
        """Whether the writer has let go of this file, so that nothing in it changes again."""
        try:
            fcntl.flock(self._descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(self._descriptor, fcntl.LOCK_UN)
        return True

    def replaced(self) -> bool:
        """Whether the trainer has moved on to another feed, or removed this one."""
        try:
            info = self.path.stat()
        except FileNotFoundError:
            return True
        return (info.st_dev, info.st_ino) != self._file

    def slot(self, cursor: int) -> FeedSlot | GapReason:
        """Find one cursor's record without reading it."""
        page = os.pread(self._descriptor, _SLOT, _INDEX_AT + cursor % self._slots * _SLOT)
        if _checksummed(page[: _ENTRY.size]) != page:
            return "overwritten"
        found, offset, length, checksum, attempt_id, attempt, attempt_first = _ENTRY.unpack_from(page)
        if found != cursor:
            return "overwritten" if found > cursor else "not recorded"
        return FeedSlot(cursor, offset, length, checksum, attempt_id.hex(), attempt, attempt_first)

    def read(self, cursor: int) -> tuple[FeedSlot, FeedEntry] | GapReason:
        slot = self.slot(cursor)
        if isinstance(slot, str):
            return slot
        if not slot.length:
            return "not recorded"
        payload = os.pread(self._descriptor, slot.length, slot.offset)
        if zlib.crc32(payload) != slot.checksum:
            return "overwritten"
        return slot, _decode(payload)

    def last_cursor(self, attempt: int, *, since: int) -> int:
        """The attempt's last decision so far. ``since`` is one that belongs to it."""
        low, high = since, self.state.latest
        while low < high:
            middle = (low + high + 1) // 2
            slot = self.slot(middle)
            # A slot that was overwritten is older than the ring. If the attempt ended there, its end is unknown.
            if isinstance(slot, str) or slot.attempt <= attempt:
                low = middle
            else:
                high = middle - 1
        return low

    def close(self) -> None:
        os.close(self._descriptor)


class FeedWatch:
    """The run's current feed, for asking again and again. It opens a file once and then only looks for another one."""

    def __init__(self, db_path: Path) -> None:
        self._path = feed_path(db_path)
        self._reader: FeedReader | None = None
        self._refused: tuple[tuple[int, ...], str] | None = None

    def reader(self) -> FeedReader:
        """The reader of the current feed. Raises ``OSError`` or ``ValueError`` if there is none that can be read."""
        if self._reader is not None:
            if not self._reader.replaced():
                return self._reader
            self.close()
        info = self._path.stat()
        found = info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns
        if self._refused is not None and self._refused[0] == found:
            raise ValueError(self._refused[1])
        try:
            self._reader = FeedReader(self._path)
        except ValueError as error:
            self._refused = found, str(error)
            raise
        return self._reader

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None


def _contained[**Parameters](
    method: Callable[Concatenate[TrainingFeed, Parameters], None],
) -> Callable[Concatenate[TrainingFeed, Parameters], None]:
    """Keep every failure of the feed out of training. An interrupt still passes."""

    @wraps(method)
    def call(self: TrainingFeed, /, *args: Parameters.args, **kwargs: Parameters.kwargs) -> None:
        try:
            method(self, *args, **kwargs)
        except Exception as error:
            self._fail(error)

    return call


class TrainingFeed:
    """The trainer's side. No method raises an ``Exception``, waits for a reader or changes what it reads."""

    def __init__(self, db_path: Path, *, run_id: str, level: str, world_ids: tuple[str, ...], request: FeedRequest) -> None:
        self._db_path = db_path
        self._run_id = run_id
        self._level = level
        self._world_ids = world_ids
        self._world_id = request.world_id
        self._limit = request.limit
        self._entry_error: Exception | None = None
        self._writer: FeedWriter | None = None
        self._capture: DecisionCapture | None = None
        #: Set when no further decision is recorded. The standing of those recorded is still told.
        self._stopped = False
        self._warned = False
        #: Decisions of every followed world in this launch, and those that could not be recorded.
        self.decisions = 0
        self.dropped = 0
        self.seconds = 0.0

    def _fail(self, error: Exception) -> None:
        """Stop recording. Readers are told, and the trainer goes on alone."""
        self._capture = None
        if not self._stopped:
            self._stopped = True
            logger.warning("The training feed stopped after %d decisions: %s: %s", self.decisions, type(error).__name__, error)
        if self._writer is not None and self._writer.state.ended is None:
            # If this cannot be written either, the next change of standing carries it.
            with suppress(Exception):
                self._writer.publish(ended="unrecorded")

    def _requested_world(self) -> str:
        path = _request_path(self._db_path)
        try:
            requested = json.loads(path.read_text())["world_id"]
        except FileNotFoundError:
            return self._world_id
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning("Ignored an unreadable request to follow another world: %s", error)
            requested = None
        path.unlink(missing_ok=True)
        if requested not in self._world_ids:
            logger.warning("Ignored a request to follow world %r, which this run does not play", requested)
            return self._world_id
        return cast(str, requested)

    def _open(self, world_id: str) -> FeedWriter:
        """Start a new file for this world. Followers of the old one see it replaced."""
        previous = self._writer
        identity = FeedIdentity(os.urandom(16).hex(), self._run_id, self._level, world_id, self._world_ids.index(world_id), self._limit)
        writer = self._writer = FeedWriter(feed_path(self._db_path), identity)
        self._world_id = world_id
        # Closed only now, so its followers never see an end without a successor. The new feed does not depend on it.
        if previous is not None:
            with suppress(Exception):
                previous.publish(ended="complete")
            with suppress(Exception):
                previous.close()
        logger.info("Training feed follows world %s in %s", world_id, feed_path(self._db_path))
        return writer

    @_contained
    def begin_batch(self, env: VectorizedHamletEnv, *, attempt_id: str, batch_episode: int, stages: tuple[int, ...]) -> None:
        """Start an attempt, after its worlds are reset. A request to follow another world takes effect here."""
        if self._stopped:
            return
        world_id = self._requested_world()
        writer = self._writer
        if writer is None:
            writer = self._open(world_id)
        elif world_id != self._world_id:
            try:
                writer = self._open(world_id)
            except (OSError, ValueError) as error:
                logger.warning("The training feed stays with world %s. It could not change to %s: %s", self._world_id, world_id, error)
        lane = writer.identity.lane
        self._attempt_id, self._batch_episode, self._stage = attempt_id, batch_episode, stages[lane]
        self._first = writer.state.latest + 1
        self._capture = DecisionCapture(env, lane)
        self._capture.begin()
        env.requirement_observer = self._observe_requirement
        writer.publish(attempt=writer.state.attempt + 1)

    @_contained
    def _observe_requirement(self, name: str, resolving: torch.Tensor, held: torch.Tensor) -> None:
        if self._capture is not None and not self._capture.done:
            self._capture.refuse(name, resolving, held)

    @_contained
    def enter(self, population: VectorizedPopulation) -> None:
        """Take the entry readings, before the step that also updates the learner."""
        capture = self._capture
        if capture is None or capture.done:
            return
        started = time.perf_counter()
        try:
            capture.enter(
                observations=population.current_obs,
                epsilon=population.current_epsilons,
                optimizer_updates=population.clock_ledger.optimizer_updates,
            )
            self._entry_error = None
        except Exception as error:
            self._entry_error = error
        self.seconds += time.perf_counter() - started

    @_contained
    def leave(self, state: Any) -> None:
        """Record the decision that the step resolved (``state`` is the population's ``BatchedAgentState``)."""
        capture, writer = self._capture, self._writer
        if capture is None or writer is None or capture.done:
            return
        started = time.perf_counter()
        record: DecisionRecord | None = None
        payload: bytes | None = None
        try:
            if self._entry_error is not None:
                raise self._entry_error
            record = capture.leave(
                actions=state.actions,
                q_values=state.info["q_values"][capture.lane],
                rewards=state.rewards,
                observations=state.observations,
                dones=state.dones,
                info=state.info,
            )
            payload = _encode({**record, "batch_episode": self._batch_episode, "stage": self._stage})
            if len(payload) > writer.capacity:
                raise ValueError(f"a decision of {len(payload)} bytes does not fit a feed of {self._limit} bytes")
        except Exception as error:
            # The decision happened, so its cursor is spent and readers see that it is missing.
            payload = None
            self.dropped += 1
            if record is None:
                capture.miss(reward=float(state.rewards[capture.lane]), done=bool(state.dones[capture.lane]))
            if not self._warned:
                self._warned = True
                logger.warning("The training feed could not record a decision: %s: %s", type(error).__name__, error)
        self.decisions += 1
        writer.append(payload, attempt_id=self._attempt_id, attempt_first=self._first)
        self.seconds += time.perf_counter() - started

    @_contained
    def accept(self) -> None:
        writer = self._writer
        if writer is not None and writer.state.accepted < writer.state.attempt:
            self._capture = None
            writer.publish(accepted=writer.state.attempt)

    @_contained
    def retain(self) -> None:
        """A save holds every attempt accepted so far, in this feed and before it."""
        writer = self._writer
        if writer is not None:
            writer.publish(retained=writer.state.accepted, saves=writer.state.saves + 1)

    @_contained
    def withdraw(self, reason: WithdrawalReason) -> None:
        writer = self._writer
        if writer is not None and writer.state.accepted < writer.state.attempt:
            self._capture = None
            writer.publish(withdrawn=writer.state.attempt, withdrawn_reason=reason)

    @_contained
    def close(self) -> None:
        writer, self._writer = self._writer, None
        complete, self._stopped = not self._stopped, True
        if writer is None:
            return
        logger.info("Training feed closed: %d decisions, %d not recorded, %.2fs of capture", self.decisions, self.dropped, self.seconds)
        try:
            writer.publish(ended="complete" if complete else "unrecorded")
        finally:
            writer.close()
