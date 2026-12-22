"""Tick-aligned scheduler for delayed effect commands."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Never

if TYPE_CHECKING:
    from townlet.effects.schema import CommandNode

MAX_DELAY_TICKS = 1000
MAX_SCHEDULED_ITEMS = 10000
# A fail-closed execution limit, independent of queue occupancy and authored admission.
MAX_WORK_PER_WORLD_TICK = 100_000

type EffectInstanceId = tuple[str, int]  # world ID, successful spawn ordinal within that world


@dataclass(frozen=True)
class ScheduledItem:
    world: int
    due_tick: int
    commands: list[Any]
    scope: str | None = None
    entity_id: Hashable | None = None
    context_overrides: dict[str, Any] = field(default_factory=dict)
    # The effect instance that owns this work, if any: cancelling that effect cancels
    # exactly its own work (two effects can share one scope/entity key, e.g. two global
    # effects in one world).
    effect_instance: EffectInstanceId | None = None


class Scheduler:
    """Simple tick-based scheduler with caps and cancellation."""

    def __init__(self, time_enabled: bool) -> None:
        self.time_enabled = time_enabled
        self.current_tick: int = 0
        self.pending: dict[int, list[ScheduledItem]] = {}
        self._pending_by_world: Counter[int] = Counter()
        # Cancelled blocks by due tick and world. They free their queue slots at once
        # and still cost a delivery when they would have run.
        self.cancelled: Counter[tuple[int, int]] = Counter()
        self._work_tick: dict[int, int] = {}
        self._work_by_world: dict[int, int] = {}
        self._failure: str | None = None

    def abort(self, message: str) -> Never:
        """A failed tick can only be discarded. Later drains must never complete it."""
        self._failure = message
        raise RuntimeError(message)

    def charge(
        self,
        world: int,
        tick: int,
        operation: str,
        chain: Sequence[CommandNode],
        scheduled_at: tuple[int, ...] | None,
    ) -> None:
        """Count performed work, including work later cancelled or rolled back.

        Actions run before the scheduler advances, so charge their actual tick.
        Both drains and all immediate lifecycle hooks share this counter.
        """
        if self._failure is not None:
            raise RuntimeError(self._failure)
        if self._work_tick.get(world) != tick:
            self._work_tick[world] = tick
            self._work_by_world[world] = 0
        self._work_by_world[world] += 1
        if self._work_by_world[world] > MAX_WORK_PER_WORLD_TICK:
            path = [f"delay at tick {instant}" for instant in scheduled_at or ()]
            for command in chain:
                names = (command.type.value, command.effect_id, command.item_type, command.path, command.sample_store_path)
                path.append(" ".join(name for name in names if name))
            path.append(operation)
            self.abort(
                f"Command work limit {MAX_WORK_PER_WORLD_TICK} exceeded in world {world} at tick {tick}. "
                f"Command chain: {' -> '.join(path)}"
            )

    def restore_pending(self, pending: dict[int, list[ScheduledItem]]) -> None:
        """Restore the queue and its per-world capacity after rollback or a behavior branch."""
        self.pending = pending
        self._pending_by_world = Counter(item.world for entries in pending.values() for item in entries)

    def schedule(
        self,
        commands: list[Any],
        delay_ticks: int,
        scope: str | None = None,
        entity_id: Hashable | None = None,
        context_overrides: dict[str, Any] | None = None,
        base_tick: int | None = None,
        effect_instance: EffectInstanceId | None = None,
        *,
        world: int,
    ) -> None:
        """Schedule commands to run after delay_ticks, relative to base_tick (or current_tick)."""
        if not self.time_enabled:
            raise RuntimeError("Scheduling is disabled (time disabled)")
        if type(world) is not int or world < 0:
            raise ValueError("Scheduled work requires a nonnegative world row")
        if delay_ticks < 0:
            raise ValueError("delay_ticks must be >= 0")
        if delay_ticks > MAX_DELAY_TICKS:
            raise ValueError(f"delay_ticks {delay_ticks} exceeds cap {MAX_DELAY_TICKS}")

        anchor = self.current_tick if base_tick is None else base_tick
        due = anchor + delay_ticks
        if self._pending_by_world[world] >= MAX_SCHEDULED_ITEMS:
            chain: list[str] = []
            if context_overrides is not None and "scheduled_at" in context_overrides:
                chain.extend(f"delay at tick {tick}" for tick in context_overrides["scheduled_at"])
            chain.append(f"schedule for tick {due}")
            raise RuntimeError(
                f"Scheduling rejected at tick {anchor}. Pending items in world {world} would exceed cap {MAX_SCHEDULED_ITEMS}. "
                f"Command chain: {' -> '.join(chain)}"
            )
        item = ScheduledItem(
            world=world,
            due_tick=due,
            commands=commands,
            scope=scope,
            entity_id=entity_id,
            context_overrides=context_overrides or {},
            effect_instance=effect_instance,
        )

        self.pending.setdefault(due, []).append(item)
        self._pending_by_world[world] += 1

    def advance(self, tick: int) -> list[ScheduledItem]:
        """Advance scheduler to tick and drain due items."""
        if tick < self.current_tick:
            raise ValueError("Cannot decrease scheduler tick")
        self.current_tick = tick
        return self.drain_due()

    def drain_due(self) -> list[ScheduledItem]:
        """Return and remove items due at current_tick."""
        if self._failure is not None:
            raise RuntimeError(self._failure)
        # Charge on handoff so a batch waiting in the dispatcher stays counted.
        # A sibling might invalidate the owner before delivery. Binding and
        # checking even that skipped block still takes work.
        for due, world in [key for key in self.cancelled if key[0] == self.current_tick]:
            for _ in range(self.cancelled.pop((due, world))):
                self.charge(world, due, "skip cancelled delay", (), None)
        items = self.pending.get(self.current_tick)
        if items is None:
            return []
        for item in items:
            self.charge(item.world, self.current_tick, "deliver delay", (), item.context_overrides.get("scheduled_at"))
        del self.pending[self.current_tick]
        for item in items:
            self._pending_by_world[item.world] -= 1
        return items

    def cancel(self, scope: str | None, entity_id: Hashable | None) -> None:
        """Cancel all pending items matching scope/entity_id."""

        def matches(item: ScheduledItem) -> bool:
            if item.scope == scope and item.entity_id == entity_id:
                return True
            # A collection loop can schedule item work under a different owner
            # (for example its enclosing agent effect). Either lifetime ends it.
            bindings = item.context_overrides
            if scope == "item" and entity_id is not None and bindings.get("enclosing_item_row") == entity_id:
                return True
            return scope == "item" and any(
                bindings.get(f"{name}_is_item") and bindings.get(f"{name}_index") == entity_id for name in ("self", "target")
            )

        self._cancel_matching(matches)

    def cancel_effect_instance(self, effect_instance: EffectInstanceId) -> None:
        """Cancel all pending items owned by one effect instance."""
        self.cancel_effect_instances(frozenset((effect_instance,)))

    def cancel_effect_instances(self, instances: frozenset[EffectInstanceId]) -> None:
        """Remove a selected stack in a single queue pass. Independent commands have no instance."""
        self._cancel_matching(lambda item: item.effect_instance in instances)

    def _cancel_matching(self, matches: Callable[[ScheduledItem], bool]) -> None:
        for tick, items in list(self.pending.items()):
            filtered = []
            for item in items:
                if matches(item):
                    self._pending_by_world[item.world] -= 1
                    self.cancelled[tick, item.world] += 1
                else:
                    filtered.append(item)
            if filtered:
                self.pending[tick] = filtered
            else:
                self.pending.pop(tick, None)

    def reset(self, current_tick: int = 0) -> None:
        """Clear all pending items and reset the clock."""
        self.pending.clear()
        self.cancelled.clear()
        self._pending_by_world.clear()
        self._work_by_world.clear()
        self._failure = None
        self._work_tick.clear()
        self.current_tick = current_tick
