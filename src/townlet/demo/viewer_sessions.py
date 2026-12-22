"""What one viewer connection follows, and how it moves through it.

Each connection owns its source, cursor, speed and pause, and one task sends everything it receives. A client
that stops reading therefore stops only its own task. Sources hold decisions by cursor. A decision that a
source no longer has is reported as a gap, never replaced.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import torch

from townlet.demo.attempts import AttemptRecord, AttemptStatus, WithdrawalReason
from townlet.demo.decision_record import REWARD_COMPONENTS, OfferCounts, OfferTally, occupied_offers
from townlet.demo.training_feed import FeedReader, SourceEnd
from townlet.demo.viewer_frames import (
    VIEWER_PROTOCOL,
    DecisionStatus,
    Message,
    SourceKind,
    ViewedLevel,
    decision_status,
    totals_by_standing,
)
from townlet.environment.reward_ledger import RunningTotal

if TYPE_CHECKING:
    from fastapi import WebSocket

    from townlet.substrate.base import SpatialSubstrate

logger = logging.getLogger(__name__)

#: How often a waiting connection looks for new decisions or a change of standing, in seconds.
POLL_SECONDS = 0.05
#: Unsent replies after which a connection's further commands wait.
MAX_UNSENT = 64
#: Bytes of decisions kept for each world that policy play shows.
PLAY_LOG_BYTES = 16 * 1024 * 1024

#: How long a stopping server waits for a trainer that is going away at the same moment, in seconds.
END_SECONDS = 0.25

Layout = Mapping[str, Sequence[int | float]]


class CommandRefusedError(ValueError):
    """A command the server does not carry out. It answers ``refused`` with the reason and keeps the connection.

    ``private`` marks a reason that names something only the operator may know.
    """

    def __init__(self, command: object, reason: str, *, private: bool):
        super().__init__(reason)
        self.command = command
        self.private = private


class Frame(NamedTuple):
    #: The operator's ``state_update``. The connection adds ``latest_cursor``.
    message: Message
    #: Where each offer is in this decision's episode.
    layout: Layout


class Source(Protocol):
    """Decisions by cursor. ``latest`` is below ``first`` while there are none."""

    kind: SourceKind
    source_id: str
    world_id: str
    lane: int

    def range(self) -> tuple[int, int]: ...

    def start(self) -> int:
        """The cursor a new connection begins at."""

    def resume(self) -> int:
        """The cursor a running connection moves to when it has fallen behind everything held."""

    def read(self, cursor: int) -> Frame | str:
        """One decision, or the reason it is missing."""

    async def advance(self, cursor: int) -> None:
        """Play up to this decision if the source plays on demand."""

    def ended(self) -> SourceEnd | None:
        """Why no further decision can come, or ``None`` while one may."""

    def joined(self) -> int:
        """How many notices a new connection has no use for."""

    def notices(self, seen: int, cursor: int) -> tuple[int, list[Message]]:
        """Messages that belong before ``cursor`` and follow the ``seen`` ones, with the new count."""

    def changes(self) -> list[Message]:
        """A ``status`` for each attempt read here that changed standing since the last call."""

    def close(self) -> None: ...


class RunHistory(Protocol):
    """The run database, for what became of attempts that a feed can no longer tell about."""

    def mark(self) -> object:
        """A value that differs once a save or a launch may have changed the standing of earlier attempts."""

    def attempts(self, attempt_ids: Collection[str]) -> Mapping[str, AttemptRecord] | None:
        """These attempts as they stand now, or ``None`` if the database could not be read."""


@dataclass(slots=True)
class _Told:
    """An attempt whose decisions this connection was sent, and the standing it was last told."""

    attempt: str
    world_episode: int
    first_cursor: int
    standing: AttemptStatus


_SETTLED: tuple[AttemptStatus, ...] = ("retained", "withdrawn")


def attempt_status(
    source_id: str,
    attempt: str,
    status: DecisionStatus,
    *,
    world_episode: int,
    reason: WithdrawalReason | None,
    cursors: tuple[int, int] | None,
    totals: dict[str, float] | None,
) -> Message:
    """An attempt's standing. ``cursors`` is ``None`` for an attempt whose decisions this source does not hold."""
    first = last = None
    if cursors is not None:
        first, last = cursors
    return {
        "type": "status",
        "source_id": source_id,
        "attempt": attempt,
        "status": status,
        "world_episode": world_episode,
        "reason": reason,
        "first_cursor": first,
        "last_cursor": last,
        "totals": totals,
    }


class TrainingSource:
    """The trainer's feed, through this connection's own reader."""

    kind: SourceKind = "training"

    def __init__(self, reader: FeedReader, level: ViewedLevel, history: RunHistory) -> None:
        identity = reader.identity
        self.reader = reader
        self.source_id, self.world_id, self.lane = identity.feed_id, identity.world_id, identity.lane
        self._level = level
        self._history = history
        #: By attempt number, until the attempt is settled.
        self._told: dict[int, _Told] = {}
        #: Attempts of an earlier feed that were not settled when this connection left it, and what it was told.
        self._carried: dict[str, AttemptStatus] = {}
        #: What the run database said about this feed's attempts after the feed ended.
        self._settled: dict[int, AttemptRecord] = {}
        self._mark: object = None
        self._asked: set[str] = set()
        self._shown: tuple[int, float] | None = None

    def range(self) -> tuple[int, int]:
        state = self.reader.refresh()
        return state.first, state.latest

    def start(self) -> int:
        return max(self.range()[1], 0)

    def resume(self) -> int:
        first, latest = self.range()
        newest = self.reader.slot(latest)
        return latest if isinstance(newest, str) or newest.attempt_first < first else newest.attempt_first

    def read(self, cursor: int) -> Frame | str:
        found = self.reader.read(cursor)
        if isinstance(found, str):
            return found
        slot, entry = found
        self.reader.refresh()
        standing = self._standing(slot.attempt)
        self._told[slot.attempt] = _Told(slot.attempt_id, entry["events"]["world_episode_seq"], slot.attempt_first, standing)
        self._shown = slot.attempt, entry["episode_reward"]
        message = self._level.decision(
            entry,
            run_id=self.reader.identity.run_id,
            attempt=slot.attempt_id,
            status=decision_status(standing),
            stage=entry["stage"],
        )
        return Frame({**message, "source_id": self.source_id, "cursor": cursor}, entry["layout"])

    async def advance(self, cursor: int) -> None:
        """The trainer plays at its own pace."""

    def ended(self) -> SourceEnd | None:
        return None if self.succeeded() else self.reader.end()

    def succeeded(self) -> bool:
        """Whether the trainer writes another feed now."""
        return self.reader.replaced() and self.reader.path.exists()

    def joined(self) -> int:
        return 0

    def notices(self, seen: int, cursor: int) -> tuple[int, list[Message]]:
        return seen, []

    def _standing(self, number: int) -> AttemptStatus:
        if number in self._settled:
            return self._settled[number].status
        return self.reader.state.standing(number)

    def carry(self, earlier: TrainingSource, *, settled: Collection[str]) -> None:
        """Go on telling what becomes of the attempts that ``earlier`` had not settled, apart from these."""
        unsettled = {**earlier._carried, **{told.attempt: told.standing for told in earlier._told.values()}}
        self._carried = {attempt: standing for attempt, standing in unsettled.items() if attempt not in settled}

    def _ask(self, attempt_ids: Collection[str]) -> Mapping[str, AttemptRecord]:
        """The database's word on these attempts, asked for once after each time that it may have changed."""
        if not attempt_ids:
            return {}
        mark = self._history.mark()
        if mark != self._mark:
            self._mark, self._asked = mark, set()
        waiting = set(attempt_ids) - self._asked
        if not waiting:
            return {}
        records = self._history.attempts(waiting)
        if records is None:
            return {}
        self._asked |= waiting
        return records

    def changes(self) -> list[Message]:
        self.reader.refresh()
        unsettled = {told.attempt: number for number, told in self._told.items() if self._standing(number) not in _SETTLED}
        if unsettled and self.reader.end() is None:
            # The feed itself will tell.
            unsettled = {}
        records = self._ask({*self._carried, *unsettled})
        self._settled.update({number: records[attempt] for attempt, number in unsettled.items() if attempt in records})
        messages = []
        for attempt, record in records.items():
            told = self._carried.get(attempt)
            if told is None:
                continue
            self._carried[attempt] = record.status
            if record.status in _SETTLED:
                del self._carried[attempt]
            if record.status != told:
                messages.append(
                    attempt_status(
                        self.source_id,
                        attempt,
                        decision_status(record.status),
                        world_episode=record.world_episodes[self.lane],
                        reason=record.reason,
                        cursors=None,
                        totals=None,
                    )
                )
        starts = {number: told.first_cursor for number, told in self._told.items()}
        for number, known in list(self._told.items()):
            standing, before = self._standing(number), known.standing
            known.standing = standing
            if standing in _SETTLED:
                del self._told[number]
            if standing != before and self._shown is not None:
                shown, reward = self._shown
                # The feed cannot tell where an attempt ended once it has overwritten the place.
                later = [start - 1 for other, start in starts.items() if other > number]
                last = min([self.reader.last_cursor(number, since=known.first_cursor), *later])
                messages.append(
                    attempt_status(
                        self.source_id,
                        known.attempt,
                        decision_status(standing),
                        world_episode=known.world_episode,
                        reason=self._reason(number, standing),
                        cursors=(known.first_cursor, last),
                        totals=totals_by_standing(decision_status(self._standing(shown)), reward),
                    )
                )
        return messages

    def _reason(self, number: int, standing: AttemptStatus) -> WithdrawalReason | None:
        if standing != "withdrawn":
            return None
        if number in self._settled:
            return self._settled[number].reason
        return self.reader.state.withdrawn_reason

    def close(self) -> None:
        self.reader.close()


class PlayLog:
    """The decisions policy play has shown in one world, shared by everyone who follows it there.

    ``play`` takes further decisions. Nothing is played while nobody asks for the next one.
    """

    def __init__(
        self, kind: SourceKind, source_id: str, world_id: str, lane: int, play: Callable[[PlayLog, int], Awaitable[None]], *, limit: int
    ) -> None:
        self.kind, self.source_id, self.world_id, self.lane = kind, source_id, world_id, lane
        #: Set when another model takes over. Its followers move to the new source.
        self.superseded = False
        #: Set when the server stops, which is the end of its play.
        self.stopped = False
        self._play = play
        self._limit = limit
        self._frames: deque[tuple[bytes, Layout]] = deque()
        self._bytes = 0
        self._first = 0
        self._notices: deque[tuple[int, int, Message]] = deque(maxlen=16)
        self._notice = 0

    def append(self, message: Message, layout: Layout) -> Message:
        placed = {**message, "source_id": self.source_id, "cursor": self._first + len(self._frames)}
        frame = json.dumps(placed, allow_nan=False).encode()
        self._frames.append((frame, layout))
        self._bytes += len(frame)
        while self._bytes > self._limit and len(self._frames) > 1:
            self._bytes -= len(self._frames.popleft()[0])
            self._first += 1
        return placed

    def note(self, message: Message) -> Message:
        """Add a message that belongs before the next decision."""
        self._notice += 1
        placed = {**message, "source_id": self.source_id}
        self._notices.append((self._notice, self._first + len(self._frames), placed))
        return placed

    def range(self) -> tuple[int, int]:
        return self._first, self._first + len(self._frames) - 1

    def start(self) -> int:
        return max(self.range()[1], 0)

    def resume(self) -> int:
        return self._first

    def read(self, cursor: int) -> Frame | str:
        if cursor < self._first:
            return "overwritten"
        frame, layout = self._frames[cursor - self._first]
        return Frame(json.loads(frame), layout)

    async def advance(self, cursor: int) -> None:
        await self._play(self, cursor)

    def ended(self) -> SourceEnd | None:
        return "complete" if self.superseded or self.stopped else None

    def notices(self, seen: int, cursor: int) -> tuple[int, list[Message]]:
        due = [(number, message) for number, position, message in self._notices if number > seen and position <= cursor]
        return (due[-1][0] if due else seen), [message for _, message in due]

    def joined(self) -> int:
        """All before the current episode's start."""
        starts = [number for number, _, message in self._notices if message["type"] == "episode_start"]
        return starts[-1] - 1 if starts else self._notice

    def changes(self) -> list[Message]:
        return []

    def close(self) -> None:
        """The log belongs to the server."""


class RecordingSource:
    """One verified recording, held whole."""

    kind: SourceKind = "recording"

    def __init__(
        self,
        episode: Mapping[str, Any],
        level: ViewedLevel,
        *,
        space: SpatialSubstrate,
        run_id: str,
        world_id: str,
        lane: int,
        attempt: str | None,
        status: DecisionStatus,
    ) -> None:
        metadata = episode["metadata"]
        self.source_id = f"recording-{run_id}-{lane}-{metadata['episode_id']}"
        self.world_id, self.lane = world_id, lane
        self._layout: Layout = episode["affordances"]
        self._level, self._run_id, self._attempt, self._status = level, run_id, attempt, status
        self._steps, self._metadata = episode["steps"], metadata
        #: Where the actor stood before each decision and after the last one. Without places, all are empty.
        self._positions = [episode["start_position"] or [], *(step["position"] for step in episode["steps"])]
        #: After each decision: the counts of every offer and the delivered payment. Any cursor reads its own.
        self._counts: list[tuple[OfferCounts, ...]] = []
        self._totals: list[float] = []
        self._add_up(space)

    def range(self) -> tuple[int, int]:
        return 0, len(self._steps) - 1

    def start(self) -> int:
        return 0

    def resume(self) -> int:
        return 0

    async def advance(self, cursor: int) -> None:
        """A recording is complete."""

    def ended(self) -> SourceEnd | None:
        return "complete"

    def joined(self) -> int:
        return 0

    def notices(self, seen: int, cursor: int) -> tuple[int, list[Message]]:
        return seen, []

    def changes(self) -> list[Message]:
        return []

    def close(self) -> None:
        """Nothing is open."""

    def _add_up(self, space: SpatialSubstrate) -> None:
        """Go through the decisions once, in order, counting as the live feed does."""
        positions = torch.tensor(self._positions, dtype=space.position_dtype)
        places = {name: torch.tensor([place], dtype=space.position_dtype) for name, place in self._layout.items()}
        tally, total = OfferTally(tuple(self._layout), placed=space.position_dim > 0), RunningTotal(())
        occupied = occupied_offers(space, positions, places)
        for step, before, after in zip(self._steps, occupied[:-1], occupied[1:], strict=True):
            tally.count(step["interaction"], before=before, after=after)
            total = total.plus(step["reward"])
            self._counts.append(tally.rows())
            self._totals.append(total.value)

    def read(self, cursor: int) -> Frame | str:
        return Frame(self._message(cursor), self._layout)

    def _message(self, cursor: int) -> Message:
        step, metadata, events = self._steps[cursor], self._metadata, self._steps[cursor]["events"]
        total = self._totals[cursor]
        placed = self._level.substrate["rank"] > 0
        last = cursor + 1 == len(self._steps)
        # Null marks a reading that the recording format does not hold.
        return {
            "type": "state_update",
            "source_id": self.source_id,
            "cursor": cursor,
            "decision": {
                "run_id": self._run_id,
                "level": self._level.level_name,
                "world_id": events["world_id"],
                "world_episode": events["world_episode_seq"],
                "actor": events["actor"],
                "tick": step["step"],
                "attempt": self._attempt,
                "status": self._status,
                "optimizer_updates": None,
                "stage": self._level.stage_name(metadata["curriculum_stage"]),
            },
            "entry": {
                "observation": None,
                "action_masks": step["action_masks"],
                "q_values": step["q_values"],
                "epsilon": metadata["epsilon"] if step["epsilon"] is None else step["epsilon"],
                "position": self._positions[cursor] if placed else None,
            },
            "successor": {
                "observation": None,
                "action_masks": step["successor_action_masks"],
                "position": step["position"] if placed else None,
            },
            "resolution": self._level.resolution(step["action"], step["interaction"]["resolved"], None),
            # The recording does not keep which offers were available.
            "offers": self._level.offer_rows(self._counts[cursor]),
            "totals": totals_by_standing(self._status, total),
            **self._level.world(position=step["position"], layout=self._layout, action=step["action"], state=step["state"]),
            # The recording names its own state roster.
            "agent_meters": {"agent_0": {"meters": dict(zip(metadata["state_names"], step["state"], strict=True))}},
            "temporal": {
                "time_of_day": step["time_of_day"],
                "interaction_progress": step["interaction_progress"],
                "agent_age": step["step"] + 1,
                "lifetime_progress": None,
            },
            "events": events,
            "interaction": step["interaction"],
            "active_effects": step["active_effects"],
            "reward_inputs": step["reward_inputs"],
            "measurements": metadata["measurements"] if last else None,
            "reward": step["reward"],
            "cumulative_total_reward": total,
            "reward_metric": "total",
            "step_reward": step["reward"],
            "cumulative_reward": total,
            **{f"{name}_reward": step[f"{name}_reward"] for name in REWARD_COMPONENTS},
            "terminal_id": metadata["terminal_id"] if step["done"] else None,
            "completion_reason": metadata["completion_reason"] if last else None,
            "episode_id": metadata["episode_id"],
            "replay_metadata": {
                "total_steps": len(self._steps),
                "current_step": cursor,
                "events": [row["events"] for row in self._steps if row["events"]["matched"]] if last else None,
                **{
                    name: metadata[name]
                    for name in (
                        "live_transitions",
                        "total_reward",
                        *(f"{part}_reward" for part in REWARD_COMPONENTS),
                        "completion_reason",
                        "terminal_id",
                        "measurements",
                        "curriculum_stage",
                    )
                },
            },
        }


@dataclass(slots=True)
class _Position:
    """Where a connection is in its source."""

    source: Source
    #: The next decision to show.
    cursor: int
    #: Notices of the source already sent.
    notices: int
    #: The offers' places and the end told in the last ``source`` message.
    layout: Layout | None = None
    ended: SourceEnd | None = None


class ViewerSession:
    """One connection. ``run`` is its only sender, and commands only change what ``run`` does next."""

    def __init__(
        self,
        websocket: WebSocket,
        *,
        describe: Callable[[Source, Layout | None], Message],
        renew: Callable[[ViewerSession], tuple[Source, list[Message]] | None],
        audience: Callable[[Message], Message],
        refusal: Callable[[CommandRefusedError], Message],
        delay: float,
    ) -> None:
        self._websocket = websocket
        self._describe = describe
        self._renew = renew
        self._audience = audience
        self._refusal = refusal
        self._delay = delay
        self._position: _Position | None = None
        self._outbox: deque[Message] = deque()
        self._wake = asyncio.Event()
        self._due = 0.0
        self._steps = 0
        self._deadline: float | None = None
        self.paused = False
        self.speed = 1.0
        #: Whether the client chose its source. Until then the server may offer a better one.
        self.chosen = False

    @property
    def source(self) -> Source | None:
        return None if self._position is None else self._position.source

    # What commands change. None of these waits for the client.

    def post(self, message: Message) -> None:
        self._outbox.append(message)
        self._wake.set()

    def announce(self, message: Message) -> None:
        """Post news of which only the latest matters, so a client that never reads gathers no backlog."""
        self._outbox = deque(waiting for waiting in self._outbox if waiting["type"] != message["type"])
        self.post(message)

    def refuse(self, error: CommandRefusedError) -> None:
        self.post(self._refusal(error))

    async def room(self) -> None:
        """Wait until the client has read enough replies to be sent another."""
        while len(self._outbox) >= MAX_UNSENT:
            await asyncio.sleep(POLL_SECONDS)

    def close(self) -> None:
        if self._position is not None:
            self._position.source.close()

    def follow(self, source: Source, *messages: Message) -> None:
        """Join a source at the place it gives a new connection. Following the present source again moves nothing."""
        previous = self.source
        if previous is not None and previous.source_id == source.source_id:
            if previous is not source:
                source.close()
            self._post_source()
            return
        self._move(source, source.start(), source.joined(), messages)

    def _move(self, source: Source, cursor: int, notices: int, messages: Sequence[Message]) -> None:
        """Change sources, telling of any decisions of the old one that this connection was still to be sent."""
        previous = self._position
        if previous is not None:
            latest = previous.source.range()[1]
            if previous.cursor <= latest:
                self.post(gap(previous.source, previous.cursor, latest, "the source changed"))
            previous.source.close()
        self._position = _Position(source, cursor, notices)
        # A recording waits on its first frame. Live play goes on.
        self.paused = source.kind == "recording"
        self._steps = int(self.paused)
        self._due = 0.0
        self._post_source()
        for message in messages:
            self.post(message)

    def _post_source(self) -> None:
        position = self._position
        if position is not None:
            description = self._describe(position.source, position.layout)
            position.ended = description["ended"]
            self.post({**description, "playback": {"paused": self.paused, "speed": self.speed}})

    def pause(self) -> None:
        self.paused, self._steps = True, 0
        self._post_source()

    def resume(self) -> None:
        self.paused, self._steps, self._due = False, 0, 0.0
        self._post_source()

    def step(self) -> None:
        """Hold the view and show exactly one more decision."""
        position = self._require_source("step")
        if position.cursor > position.source.range()[1] and position.source.ended() and not isinstance(position.source, PlayLog):
            raise CommandRefusedError("step", "This source has ended. There is no further decision.", private=False)
        if not self.paused:
            self.paused = True
            self._post_source()
        self._steps += 1
        self._wake.set()

    def seek(self, cursor: int) -> None:
        position = self._require_source("seek")
        first, latest = position.source.range()
        if not first <= cursor <= latest:
            held = f"decisions {first} to {latest}"
            if latest < first:
                held = "no decisions yet"
            raise CommandRefusedError("seek", f"Decision {cursor} is not available. This source holds {held}.", private=False)
        position.cursor = cursor
        self._steps, self._due = int(self.paused), 0.0
        self._wake.set()

    def set_speed(self, value: float) -> None:
        self.speed = value
        self._post_source()

    def _require_source(self, command: str) -> _Position:
        if self._position is None:
            raise CommandRefusedError(command, "This connection follows no source yet.", private=False)
        return self._position

    # What the connection's task does.

    def finish(self, deadline: float) -> None:
        """Have ``run`` send what is known already and return. ``deadline`` is when decisions stop, in loop time."""
        self._deadline = deadline
        self._wake.set()

    async def run(self) -> None:
        """Send until the client goes away or the server stops."""
        while self._deadline is None:
            self._wake.clear()
            wait = await self._turn()
            # Another connection gets its turn even when this one never has to wait.
            await asyncio.sleep(0)
            try:
                await asyncio.wait_for(self._wake.wait(), wait)
            except TimeoutError:
                pass
        await self._finish(self._deadline)

    async def _finish(self, deadline: float) -> None:
        """Send what is left. Only training is played out: a recording and a saved policy can be watched again."""
        await self._flush()
        position, loop = self._position, asyncio.get_running_loop()
        if position is not None and isinstance(position.source, PlayLog):
            position.source.stopped = True
            self._post_source()
            await self._flush()
        if position is None or not isinstance(position.source, TrainingSource):
            return
        source = position.source
        patience = min(deadline, loop.time() + END_SECONDS)
        while not source.reader.released() and loop.time() < patience:
            await asyncio.sleep(0.01)
        # The standing of what the client has seen matters most, so it goes first.
        for message in source.changes():
            await self._send(message)
        # A paused connection keeps its view.
        while not self.paused and loop.time() < deadline and await self._show(position):
            await asyncio.sleep(0)
        latest = source.range()[1]
        if not self.paused and self._position is position and position.cursor <= latest:
            self.post(gap(source, position.cursor, latest, "the viewer stopped"))
        if source.ended() != position.ended:
            self._post_source()
        await self._flush()

    async def _send(self, message: Message) -> None:
        stamped = self._audience({**message, "protocol": VIEWER_PROTOCOL})
        await self._websocket.send_text(json.dumps(stamped, allow_nan=False))

    async def _flush(self) -> None:
        while self._outbox:
            await self._send(self._outbox.popleft())

    def _moving(self) -> bool:
        return not self.paused or self._steps > 0

    async def _turn(self) -> float:
        """Send what is due now and return how long to wait before looking again."""
        await self._flush()
        if self._position is not None:
            # Before any change of source, so that what is known of the present one is told.
            for message in self._position.source.changes():
                await self._send(message)
        if self._moving() and (renewed := self._renew(self)) is not None:
            source, messages = renewed
            paused = self.paused
            # Nobody asked for this change, so it leaves nothing out: whatever the new source has lost is a gap.
            self._move(source, 0, 0, messages)
            if paused:
                self.paused, self._steps = True, 1
                self._post_source()
            await self._flush()
        position = self._position
        if position is None:
            return POLL_SECONDS
        if position.source.ended() != position.ended:
            self._post_source()
            await self._flush()
        now = asyncio.get_running_loop().time()
        if not self._moving():
            return POLL_SECONDS
        if not self._steps and now < self._due:
            return min(self._due - now, POLL_SECONDS)
        try:
            shown = await self._show(position)
        except CommandRefusedError as error:
            # The source could not take the decision. Hold the view, so that it is not tried without end.
            self.pause()
            self.refuse(error)
            return 0.0
        if not shown:
            return POLL_SECONDS
        delay = self._delay / self.speed
        self._due = now + delay
        return 0.0 if self._steps else min(delay, POLL_SECONDS)

    async def _show(self, position: _Position) -> bool:
        """Send the next decision this source still has, after a ``gap`` for any it has lost. False: none yet."""
        source = position.source
        # A command can move the connection during any wait for the client, so positions change before each send.
        while self._position is position:
            position.notices, notices = source.notices(position.notices, position.cursor)
            for message in notices:
                await self._send(message)
            if self._position is not position:
                break
            first, latest = source.range()
            if position.cursor > latest:
                await source.advance(position.cursor)
                if self._position is not position or position.cursor > source.range()[1]:
                    break
                continue
            if position.cursor < first:
                # A stepping viewer takes the oldest decision left. A running one catches up.
                target = first
                if not self._steps:
                    target = max(source.resume(), first)
                missed = gap(source, position.cursor, target - 1, "overwritten")
                position.cursor = target
                await self._send(missed)
                continue
            frame = source.read(position.cursor)
            if isinstance(frame, str):
                last = position.cursor
                while last < latest and source.read(last + 1) == frame:
                    last += 1
                missed = gap(source, position.cursor, last, frame)
                position.cursor = last + 1
                await self._send(missed)
                continue
            position.cursor += 1
            self._steps = max(self._steps - 1, 0)
            if frame.layout != position.layout:
                position.layout = frame.layout
                self._post_source()
                await self._flush()
                if self._position is not position:
                    break
            await self._send({**frame.message, "latest_cursor": latest})
            return True
        return False


def gap(source: Source, first: int | None, last: int | None, reason: str) -> Message:
    return {"type": "gap", "source_id": source.source_id, "first_cursor": first, "last_cursor": last, "reason": reason}
