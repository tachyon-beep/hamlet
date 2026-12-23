"""Rollback state for one immediate effect-admission cascade.

This snapshot covers the finite mutation surface of CommandExecutor lifecycle
commands: registry (meter, ordinary and item) writes, affordance availability, effect
admission/reapplication, scheduling/cancellation, object membership, placement,
spawning/removal and torch RNG.
It shares immutable catalog/compiler objects and retains original runtime
objects. It is not a transaction for arbitrary callbacks, environment ticks,
variable declaration changes, or future delayed execution.

The manager captures once at the outer admission boundary, lets nested hooks
execute in their normal order, and restores on a denied write, membership failure or required missing instance. In
particular, dynamic targets see earlier sibling writes and random expressions
are evaluated once. Successful cascades require no commit/copy-back step.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from townlet.config.effects_config import EffectScope
    from townlet.effects.context import ExecutionContext
    from townlet.effects.manager import ActiveEffect, EffectManager
    from townlet.effects.scheduler import ScheduledItem, Scheduler
    from townlet.effects.streams import CommandCursors
    from townlet.items.instance import ItemInstance, SpatialParent
    from townlet.items.manager import FreeRows, ItemManager, WorldItemState
    from townlet.vfs.collections import CollectionSnapshot
    from townlet.vfs.registry import VariableRegistry

__all__ = ["EffectAdmissionError", "EffectAdmissionSnapshot", "permission_denial_rng"]


class EffectAdmissionError(ValueError):
    """An immediate effect operation could not acquire or change a required subject or membership."""


@contextmanager
def permission_denial_rng(context: ExecutionContext) -> Iterator[None]:
    """Undo target-expression sampling if the effect command is denied."""
    # The target is evaluated before the manager starts the admission transaction.
    # Capture its one stream without materializing an unused world generator.
    stream = context.rng
    streams = context.streams
    world = None
    cursor = None
    if stream is None and streams is not None:
        world = context.world_row()
        stream = streams.world_rngs.get(world)
        if world in streams.cursors:
            cursor = streams.cursors[world].copy()
    before = None
    if stream is not None:
        before = stream.get_state()
    cpu_rng = torch.get_rng_state()
    if torch.cuda.is_initialized():
        cuda_rng = torch.cuda.get_rng_state_all()
    else:
        cuda_rng = None
    try:
        yield
    except PermissionError, EffectAdmissionError:
        if stream is not None and before is not None:
            stream.set_state(before)
        elif streams is not None and world is not None:
            streams.world_rngs.pop(world, None)
        if streams is not None and world is not None:
            if cursor is None:
                streams.cursors.pop(world, None)
            else:
                streams.cursors[world] = cursor
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        raise


@dataclass
class _TensorMappingState:
    mapping: dict[str, torch.Tensor]
    entries: dict[str, torch.Tensor]
    values: list[tuple[torch.Tensor, torch.Tensor]]

    @classmethod
    def capture(cls, mapping: dict[str, torch.Tensor]) -> _TensorMappingState:
        return cls(mapping=mapping, entries=mapping.copy(), values=[(tensor, tensor.detach().clone()) for tensor in mapping.values()])

    def restore(self) -> None:
        # Rebind replaced non-arena variables to their original tensors;
        # in-place copy also repairs all arena views and external aliases.
        self.mapping.clear()
        self.mapping.update(self.entries)
        for tensor, value in self.values:
            tensor.copy_(value)


@dataclass
class _ListMappingState[Key, Value]:
    mapping: dict[Key, list[Value]]
    entries: dict[Key, list[Value]]
    values: list[tuple[list[Value], list[Value]]]

    @classmethod
    def capture(cls, mapping: dict[Key, list[Value]]) -> _ListMappingState[Key, Value]:
        return cls(mapping=mapping, entries=mapping.copy(), values=[(items, items.copy()) for items in mapping.values()])

    def restore(self) -> None:
        self.mapping.clear()
        self.mapping.update(self.entries)
        for items, contents in self.values:
            items[:] = contents


@dataclass
class _RegistryState:
    registry: VariableRegistry
    storage: _TensorMappingState
    item_tensor: torch.Tensor | None
    item_values: torch.Tensor | None
    item_profiles: dict[int, str]
    profile_entries: dict[int, str]

    @classmethod
    def capture(cls, registry: VariableRegistry) -> _RegistryState:
        return cls(
            registry=registry,
            storage=_TensorMappingState.capture(registry._storage),
            item_tensor=registry.item_vfs,
            item_values=None if registry.item_vfs is None else registry.item_vfs.detach().clone(),
            item_profiles=registry.item_vfs_index_to_profile,
            profile_entries=registry.item_vfs_index_to_profile.copy(),
        )

    def restore(self) -> None:
        self.registry._storage = self.storage.mapping
        self.storage.restore()
        self.registry.item_vfs = self.item_tensor
        if self.item_tensor is not None and self.item_values is not None:
            self.item_tensor.copy_(self.item_values)
        self.registry.item_vfs_index_to_profile = self.item_profiles
        self.item_profiles.clear()
        self.item_profiles.update(self.profile_entries)


@dataclass
class _WorldSpawnState:
    """One world's live rows, ground occupancy, item positions and lifecycle timers."""

    state: WorldItemState
    next_instance_ordinal: int
    active_items: dict[int, ItemInstance]
    active_entries: dict[int, ItemInstance]
    row_entries: dict[int, ItemInstance]
    attachments: dict[int, SpatialParent]
    item_positions: list[tuple[ItemInstance, tuple[int, ...] | tuple[float, ...]]]
    cooldowns: dict[str, int]
    respawn_timers: dict[str, int]
    capacity_refusals: dict[str, int]
    free_rows: FreeRows
    live: Counter[str]
    positions: dict[Any, set[int]]
    position_entries: dict[Any, set[int]]
    position_values: list[tuple[set[int], set[int]]]

    @classmethod
    def capture(cls, state: WorldItemState) -> _WorldSpawnState:
        return cls(
            state=state,
            next_instance_ordinal=state.next_instance_ordinal,
            active_items=state.active,
            active_entries=state.active.copy(),
            row_entries=state.by_row.copy(),
            attachments=state.attachments.copy(),
            item_positions=[(item, item.position) for item in state.by_row.values()],
            cooldowns=state.cooldown_until.copy(),
            respawn_timers=state.respawn_timers.copy(),
            capacity_refusals=state.capacity_refusals.copy(),
            free_rows=state.free_rows.copy(),
            live=state.live.copy(),
            positions=state.position_index,
            position_entries=state.position_index.copy(),
            position_values=[(values, values.copy()) for values in state.position_index.values()],
        )

    def restore(self) -> None:
        self.state.next_instance_ordinal = self.next_instance_ordinal
        self.state.active = self.active_items
        self.active_items.clear()
        self.active_items.update(self.active_entries)
        self.state.by_row.clear()
        self.state.by_row.update(self.row_entries)
        self.state.attachments.clear()
        self.state.attachments.update(self.attachments)
        for item, position in self.item_positions:
            item.position = position
        self.state.cooldown_until.clear()
        self.state.cooldown_until.update(self.cooldowns)
        self.state.respawn_timers.clear()
        self.state.respawn_timers.update(self.respawn_timers)
        self.state.capacity_refusals.clear()
        self.state.capacity_refusals.update(self.capacity_refusals)
        self.state.free_rows = self.free_rows.copy()
        self.state.live = self.live.copy()
        self.state.position_index = self.positions
        self.positions.clear()
        self.positions.update(self.position_entries)
        for values, contents in self.position_values:
            values.clear()
            values.update(contents)


@dataclass
class _ItemSpawnState:
    manager: ItemManager
    worlds: list[WorldItemState]
    world_states: list[_WorldSpawnState]
    live_items: dict[int, ItemInstance]
    live_entries: dict[int, ItemInstance]
    collections: CollectionSnapshot
    world_rng_states: list[torch.Tensor]

    @classmethod
    def capture(cls, manager: ItemManager) -> _ItemSpawnState:
        return cls(
            manager=manager,
            worlds=manager.worlds,
            world_states=[_WorldSpawnState.capture(state) for state in manager.worlds],
            live_items=manager.live_items,
            live_entries=manager.live_items.copy(),
            collections=manager.collections.snapshot(),
            world_rng_states=[generator.get_state() for generator in manager.world_rngs],
        )

    def restore(self) -> None:
        self.manager.worlds = self.worlds
        for world_state in self.world_states:
            world_state.restore()
        self.manager.live_items = self.live_items
        self.live_items.clear()
        self.live_items.update(self.live_entries)
        # Resolve every owner and target against the restored object identities.
        self.manager.collections.restore(self.collections)
        for generator, state in zip(self.manager.world_rngs, self.world_rng_states, strict=True):
            generator.set_state(state)


@dataclass
class EffectAdmissionSnapshot:
    """Original identities plus copied values; capture once, restore on denial.

    Tensor memory and copy cost are linear in the registry (meters and ordinary VFS),
    and item arena. Container cost is linear in active effects/items and pending
    scheduler entries. No compiled command, catalog, or item definition is copied.
    Callers supply actual runtime managers/registries or explicit None for absent
    services; disabled-service placeholders have no state in this domain.
    """

    manager: EffectManager
    global_effects: _ListMappingState[int, ActiveEffect]
    agent_effects: _ListMappingState[int, ActiveEffect]
    item_effects: _ListMappingState[int, ActiveEffect]
    affordance_effects: _ListMappingState[tuple[int, int], ActiveEffect]
    world_order: dict[EffectScope, tuple[int, ...]]
    effect_values: list[tuple[ActiveEffect, dict[str, Any]]]
    next_instance_ids: list[int]
    refusal_count: int
    current_step: int
    scheduler: Scheduler
    pending: _ListMappingState[int, ScheduledItem]
    cancelled: Counter[tuple[int, int]]
    scheduler_tick: int
    registry: _RegistryState | None
    item_manager: _ItemSpawnState | None
    cpu_rng: torch.Tensor
    cuda_rng: list[torch.Tensor] | None
    world_rngs: dict[int, torch.Generator]
    world_rng_entries: dict[int, tuple[torch.Generator, torch.Tensor]]
    command_cursors: dict[int, CommandCursors]

    @classmethod
    def capture(
        cls,
        *,
        manager: EffectManager,
        registry: VariableRegistry | None,
        item_manager: ItemManager | None,
    ) -> EffectAdmissionSnapshot:
        effects = manager.get_all_active_effects()
        return cls(
            manager=manager,
            global_effects=_ListMappingState.capture(manager.global_effects),
            agent_effects=_ListMappingState.capture(manager.agent_effects),
            item_effects=_ListMappingState.capture(manager.item_effects),
            affordance_effects=_ListMappingState.capture(manager.affordance_effects),
            world_order=manager.world_order(),
            effect_values=[(effect, {field.name: getattr(effect, field.name) for field in fields(effect)}) for effect in effects],
            next_instance_ids=manager.next_instance_ids.copy(),
            refusal_count=len(manager.spawn_refusals),
            current_step=manager.current_step,
            scheduler=manager.scheduler,
            pending=_ListMappingState.capture(manager.scheduler.pending),
            cancelled=manager.scheduler.cancelled.copy(),
            scheduler_tick=manager.scheduler.current_tick,
            registry=None if registry is None else _RegistryState.capture(registry),
            item_manager=None if item_manager is None else _ItemSpawnState.capture(item_manager),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
            world_rngs=manager.streams.world_rngs,
            world_rng_entries={world: (generator, generator.get_state()) for world, generator in manager.streams.world_rngs.items()},
            command_cursors={world: cursor.copy() for world, cursor in manager.streams.cursors.items()},
        )

    def restore(self) -> None:
        """Restore values in place, then recover original mappings/references."""
        with torch.no_grad():
            if self.registry is not None:
                self.registry.restore()
            if self.item_manager is not None:
                self.item_manager.restore()
        for effect, values in self.effect_values:
            for name, value in values.items():
                setattr(effect, name, value)
        self.manager.global_effects = self.global_effects.mapping
        self.global_effects.restore()
        self.manager.agent_effects = self.agent_effects.mapping
        self.agent_effects.restore()
        self.manager.item_effects = self.item_effects.mapping
        self.item_effects.restore()
        self.manager.affordance_effects = self.affordance_effects.mapping
        self.affordance_effects.restore()
        self.manager.rebuild_age_order(self.world_order)
        self.manager.next_instance_ids[:] = self.next_instance_ids
        del self.manager.spawn_refusals[self.refusal_count :]
        self.manager.current_step = self.current_step
        self.manager.scheduler = self.scheduler
        self.pending.restore()
        self.scheduler.restore_pending(self.pending.mapping)
        self.scheduler.cancelled = self.cancelled
        self.scheduler.current_tick = self.scheduler_tick
        torch.set_rng_state(self.cpu_rng)
        if self.cuda_rng is not None:
            torch.cuda.set_rng_state_all(self.cuda_rng)
        self.manager.streams.world_rngs = self.world_rngs
        self.manager.streams.cursors.clear()
        self.manager.streams.cursors.update(self.command_cursors)
        self.world_rngs.clear()
        for world, (generator, state) in self.world_rng_entries.items():
            generator.set_state(state)
            self.world_rngs[world] = generator
