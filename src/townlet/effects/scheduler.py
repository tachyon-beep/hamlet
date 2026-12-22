"""Tick-aligned scheduler for delayed effect commands."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Never, cast

if TYPE_CHECKING:
    from townlet.effects.limits import ExecutionLimits
    from townlet.effects.schema import CommandNode

type EffectInstanceId = tuple[str, int]  # world ID, successful spawn ordinal within that world

#: Entries of a long scheduling chain that a message keeps at each end.
_CHAIN_ENDS = 4


@dataclass(frozen=True)
class SchedulingChain:
    """The authored delays behind a delivery. They explain a failure and never affect play."""

    # Delay site, tick and consecutive repeats.
    links: tuple[tuple[str, int, int], ...] = field(metadata={"runtime": True})

    def then(self, site: str, tick: int) -> SchedulingChain:
        """Add a delay. A job that repeats itself within a tick stays one entry."""
        if self.links and self.links[-1][:2] == (site, tick):
            return SchedulingChain((*self.links[:-1], (site, tick, self.links[-1][2] + 1)))
        return SchedulingChain((*self.links, (site, tick, 1)))

    def steps(self) -> list[str]:
        """One entry for each delay that led here, as a failure message lists them."""
        steps = [f"delay at {site} in tick {tick}{f' (x{count})' if count > 1 else ''}" for site, tick, count in self.links]
        if len(steps) > 2 * _CHAIN_ENDS:
            steps[_CHAIN_ENDS:-_CHAIN_ENDS] = [f"({len(steps) - 2 * _CHAIN_ENDS} more)"]
        return steps


#: The chain of work that no delay led to.
UNDELAYED: Final = SchedulingChain(())


def _history(context_overrides: dict[str, Any] | None) -> SchedulingChain:
    if context_overrides and "scheduled_by" in context_overrides:
        return cast(SchedulingChain, context_overrides["scheduled_by"])
    return UNDELAYED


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
    """Tick-based scheduler with cancellation, bounded by the limits its pack declares."""

    def __init__(self, time_enabled: bool, *, limits: ExecutionLimits | None) -> None:
        self.time_enabled = time_enabled
        # None only for a pack without a command program, which has nothing to charge.
        self._limits = limits
        self.current_tick: int = 0
        self.pending: dict[int, list[ScheduledItem]] = {}
        self._pending_by_world: Counter[int] = Counter()
        # Cancelled blocks by due tick and world. They free their queue slots at once
        # and still cost a delivery when they would have run.
        self.cancelled: Counter[tuple[int, int]] = Counter()
        self._work_tick: dict[int, int] = {}
        self._work_by_world: dict[int, int] = {}
        self._failure: str | None = None

    @property
    def limits(self) -> ExecutionLimits:
        if self._limits is None:
            raise RuntimeError("A command ran in a pack that declares no `execution_limits`")
        return self._limits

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
        scheduled_by: SchedulingChain,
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
        limit = self.limits.max_work_per_world_tick
        if self._work_by_world[world] > limit.value:
            path = scheduled_by.steps()
            for command in chain:
                names = (command.type.value, command.effect_id, command.item_type, command.path, command.sample_store_path)
                path.append(" ".join(name for name in names if name))
            path.append(operation)
            self.abort(f"Command work limit exceeded in world {world} at tick {tick}: {limit}. Command chain: {' -> '.join(path)}")

    def work(self, world: int, tick: int) -> int:
        """What ``world`` has been charged at ``tick``."""
        if self._work_tick.get(world) != tick:
            return 0
        return self._work_by_world[world]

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
        anchor = self.current_tick if base_tick is None else base_tick
        due = anchor + delay_ticks
        longest = self.limits.max_delay_ticks
        capacity = self.limits.max_pending_per_world
        refusal: type[Exception] | None = None
        if delay_ticks > longest.value:
            refusal, reason = ValueError, f"A delay of {delay_ticks} ticks exceeds {longest}"
        elif self._pending_by_world[world] >= capacity.value:
            refusal, reason = RuntimeError, f"Its pending work would exceed {capacity}"
        if refusal is not None:
            path = " -> ".join([*_history(context_overrides).steps(), f"schedule for tick {due}"])
            raise refusal(f"Scheduling rejected in world {world} at tick {anchor}. {reason}. Command chain: {path}")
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
                self.charge(world, due, "skip cancelled delay", (), UNDELAYED)
        items = self.pending.get(self.current_tick)
        if items is None:
            return []
        for item in items:
            self.charge(item.world, self.current_tick, "deliver delay", (), _history(item.context_overrides))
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
