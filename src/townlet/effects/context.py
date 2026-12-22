"""Execution context for effect command evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import torch

from townlet.config.effects_config import EffectScope
from townlet.effects.scheduler import UNDELAYED, SchedulingChain
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.storage_dtype import storage_dtype, to_storage_dtype
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.references import ENTITY_SELF, Reference, ReferenceKind, parse_reference, split_collection_path

if TYPE_CHECKING:
    from townlet.effects.streams import CommandStreams
    from townlet.items.instance import ItemInstance
    from townlet.substrate.base import SpatialSubstrate
    from townlet.world.expression.context import CollectionRead

__all__ = ["ExecutionContext"]


class DepartedCollectionOwnerError(Exception):
    """A command needs the original owner's collection after that owner left."""


class _NullEffectManager:
    def spawn_effect(self, *args: Any, **kwargs: Any) -> None:  # pragma: no cover
        raise RuntimeError("EffectManager is not configured; spawn_effect unavailable")


class _NullItemManager:
    def spawn_item(self, *args: Any, **kwargs: Any) -> None:  # pragma: no cover
        raise RuntimeError("ItemManager is not configured; spawn_item unavailable")

    find_spawn_location = spawn_item

    @property
    def num_worlds(self) -> int:  # pragma: no cover
        raise RuntimeError("ItemManager is not configured; spawn_item unavailable")


@dataclass
class ExecutionContext:
    """Runtime context for effect command execution."""

    vfs_registry: VariableRegistry | None = None
    self_index: int | None = None
    target_index: int | None = None
    effect: Any | None = None
    self_is_item: bool = False
    effect_manager: Any | None = None
    item_manager: Any | None = None
    spawn_depth: int = 0
    # Spatial state of the tick: raw agent positions (spawn_item origins), affordance
    # positions by name, and the substrate whose declared metric measures distance.
    agent_positions: torch.Tensor | None = None
    affordance_layout: AffordanceLayout | None = None
    substrate: SpatialSubstrate | None = None
    interrupt_reason: str | None = None
    current_tick: int = 0
    target_is_item: bool = False
    # An inner agent loop rebinds target. The closest outer item loop still binds item.
    enclosing_item_row: int | None = None
    scheduler: Any | None = None  # Scheduler for delay commands
    rng: torch.Generator | None = None
    # The environment's per-world command streams: the bound world's is the pipeline's stream.
    streams: CommandStreams | None = None
    # A nested delay retains the instants at which each enclosing block was scheduled.
    scheduled_at: tuple[int, ...] = ()
    # The authored delays behind this delivery, for diagnostics. Draws depend only on the instants.
    scheduled_by: SchedulingChain = UNDELAYED
    # The enclosing tick's liveness mask. Every write checks its bound world's row.
    write_mask: torch.Tensor | None = None
    # The slot of the affordance whose own pipeline this is (None outside one): an
    # affordance-scope read there is that affordance's row.
    affordance_row: int | None = None
    # An expiring or replaced owner can finish its immediate commands but
    # cannot enqueue delays, even if a command changes its timer.
    effect_ending: bool = False
    _self_instance: ItemInstance | None = field(init=False, repr=False, compare=False)
    _target_instance: ItemInstance | None = field(init=False, repr=False, compare=False)
    _enclosing_instance: ItemInstance | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        from townlet.items.manager import ItemManager

        self._self_instance = self._target_instance = self._enclosing_instance = None
        if self.effect_manager is None:
            self.effect_manager = _NullEffectManager()
        if self.item_manager is None:
            self.item_manager = _NullItemManager()
        elif isinstance(self.item_manager, ItemManager):
            # A loop can bind item.<x> to a new target while self remains the
            # original item. Either row can be reused before the loop ends.
            if self.enclosing_item_row is not None:
                self._enclosing_instance = self.item_manager.item_at_row(self.enclosing_item_row)
            if self.self_is_item and self.self_index is not None:
                self._self_instance = self.item_manager.item_at_row(self.self_index)
            if self.target_is_item and self.target_index is not None:
                if self.self_is_item and self.target_index == self.self_index:
                    self._target_instance = self._self_instance
                else:
                    self._target_instance = self.item_manager.item_at_row(self.target_index)

    @property
    def _bound_instance(self) -> ItemInstance | None:
        if self.target_is_item and self.target_index is not None:
            return self._target_instance
        if self.enclosing_item_row is not None:
            return self._enclosing_instance
        return self._self_instance

    def _instance_is_live(self, item: ItemInstance | None) -> bool:
        assert self.item_manager is not None
        return item is None or self.item_manager.live_items.get(item.instance_id) is item

    def bound_item_is_live(self) -> bool:
        """An item pipeline ends when its instance leaves, even if its row is immediately reused."""
        return self._instance_is_live(self._bound_instance)

    def self_item_is_live(self) -> bool:
        """A loop can still act on its live target after its original owner leaves."""
        return self._instance_is_live(self._self_instance)

    def bound_generation(self) -> int | None:
        """The instance ``item.<x>`` names, or None for a raw engine row without one."""
        item = self._bound_instance
        return None if item is None else item.instance_id

    def item_bindings(self) -> tuple[tuple[int, int], ...]:
        """Live references captured on entry, distinct from an unbound raw row index."""
        return tuple(
            (item.vfs_index, item.instance_id)
            for item in (self._self_instance, self._target_instance, self._enclosing_instance)
            if item is not None
        )

    def all_items_are_live(self) -> bool:
        return (
            self._instance_is_live(self._self_instance)
            and self._instance_is_live(self._target_instance)
            and self._instance_is_live(self._enclosing_instance)
        )

    def collection_read(self) -> CollectionRead | None:
        """Use the original instances even when an arena row has been reused."""
        from townlet.items.manager import ItemManager
        from townlet.vfs.collection_reads import world_collection_read

        if not isinstance(self.item_manager, ItemManager):
            return None
        read = world_collection_read(self.item_manager, world=self.world_row(), item=self._bound_instance, self_item=self._self_instance)
        if read is None or self.self_item_is_live():
            return read

        def read_surviving(operation: str, path: str, argument: str | int | None) -> torch.Tensor:
            if self.owner_departed(path):
                raise DepartedCollectionOwnerError(path)
            return read(operation, path, argument)

        return read_surviving

    def owner_departed(self, path: str) -> bool:
        return split_collection_path(path)[0] == ENTITY_SELF and not self.self_item_is_live()

    def collection_address(self, path: str) -> tuple[str, ItemInstance | None]:
        from townlet.vfs.collection_reads import resolve_collection_path

        if self.owner_departed(path):
            raise DepartedCollectionOwnerError(path)
        return resolve_collection_path(path, item=self._bound_instance, self_item=self._self_instance)

    def object_target(self, operation: str) -> ItemInstance:
        """Resolve the exact instance captured when this context was bound."""
        item = self._bound_instance
        if item is None or not self.bound_item_is_live():
            raise ValueError(f"{operation} requires a live bound item")
        assert self.item_manager is not None
        self.require_same_world(f"{operation} row {item.vfs_index}", self.item_manager.world_of(item))
        return item

    def copy(self, **overrides: Any) -> ExecutionContext:
        """Shallow copy with field overrides for child contexts."""
        child = replace(self, **overrides)
        # Narrowing a mask or entering a branch keeps the captured instance.
        # Only rebinding the item (for instance to a loop element) acquires another.
        if child.item_manager is self.item_manager:
            if child.self_is_item == self.self_is_item and child.self_index == self.self_index:
                child._self_instance = self._self_instance
            if child.target_is_item == self.target_is_item and child.target_index == self.target_index:
                child._target_instance = self._target_instance
            if child.enclosing_item_row == self.enclosing_item_row:
                child._enclosing_instance = self._enclosing_instance
            elif self.target_is_item and self.target_index == child.enclosing_item_row:
                child._enclosing_instance = self._target_instance
        return child

    # -- write mask ---------------------------------------------------------------------

    def agent_row(self) -> int | None:
        """The agent row this context addresses, or None when it addresses no agent."""
        if self.target_index is not None and not self.target_is_item:
            return self.target_index
        if self.self_index is not None and not self.self_is_item:
            return self.self_index
        return None

    def item_world(self, item_row: int) -> int:
        """The world an item-arena row belongs to (items are per world, S1)."""
        if self.vfs_registry is None:
            raise ValueError("VFS registry not set in context; an item row has no world without it")
        return self.vfs_registry.item_world(item_row)

    def item_row(self) -> int | None:
        """The item-arena row this context addresses (self first, then target), if any."""
        if self.self_index is not None and self.self_is_item:
            return self.self_index
        if self.target_index is not None and self.target_is_item:
            return self.target_index
        return None

    def world_row(self) -> int:
        """The pipeline's single world, owned by its effect, agent or item."""
        if self.effect is not None:
            return int(self.effect.world)
        agent = self.agent_row()
        if agent is not None:
            return agent
        item = self.item_row()
        if item is not None:
            return self.item_world(item)
        raise ValueError("Engine defect: command pipeline has no bound world")

    def live_worlds(self) -> list[int]:
        world = self.world_row()
        return [world] if self.row_is_live(world) else []

    def draw_subject(self) -> tuple[object, ...]:
        """Identify captured items by world-local birth, even if a slot has been reused."""

        def item_id(instance: ItemInstance | None, row: int | None) -> tuple[str, int] | None:
            if instance is not None:
                assert self.item_manager is not None
                # ItemManager interleaves the local sequence with its world row.
                return ("instance", instance.instance_id // self.item_manager.num_worlds)
            if row is not None:
                # Engine-created registry-only contexts have no item allocator.
                return ("slot", row if self.vfs_registry is None else row % self.vfs_registry.items_per_world)
            return None

        return (
            item_id(self._self_instance, self.self_index if self.self_is_item else None),
            item_id(self._target_instance, self.target_index if self.target_is_item else None),
            item_id(self._enclosing_instance, self.enclosing_item_row),
            self.scheduled_at,
            None if self.effect is None else self.effect.draw_instance,
            self.effect.target_entity_id if self.effect is not None and self.effect.scope == EffectScope.AFFORDANCE else None,
        )

    def require_same_world(self, what: str, entity_world: int) -> None:
        world = self.world_row()
        if entity_world != world:
            raise ValueError(
                f"{what} is in world {entity_world}, but this pipeline runs in world {world}: worlds are independent, "
                "so a pipeline reads and writes only its own world"
            )

    def item_row_is_live(self, item_row: int) -> bool:
        """Whether the world of item row `item_row` is live under the write mask.

        An item has one world, so a per-agent condition gates its write by that world's
        row alone (S1: world i is agent i's), never by the whole batch.
        """
        return self.row_is_live(self.item_world(item_row))

    def row_is_live(self, index: int) -> bool:
        """Whether agent row `index` is live under the write mask."""
        if self.write_mask is None:
            return True
        return bool(self.write_mask[index].item())

    def bound_item(self) -> int | None:
        """The item-arena row ``item.<x>`` names: the innermost bound item (a loop's element first)."""
        if self.target_index is not None and self.target_is_item:
            return self.target_index
        if self.enclosing_item_row is not None:
            return self.enclosing_item_row
        if self.self_index is not None and self.self_is_item:
            return self.self_index
        return None

    def _reference(self, path: str) -> Reference:
        reference = parse_reference(path)
        if reference is None:
            raise ValueError(f"'{path}' is not a reference spelling (a bare name or 'item.<name>')")
        return reference

    def _registry(self) -> VariableRegistry:
        if self.vfs_registry is None:
            raise ValueError("VFS registry not set in context")
        return self.vfs_registry

    def _required_item(self, path: str) -> int:
        item = self.bound_item()
        if item is None:
            raise ValueError(f"'{path}' reads item state, but this pipeline is bound to no item")
        return item

    def read_item_state(self, item_row: int) -> dict[str, torch.Tensor]:
        """Every state variable of the item at ``item_row``, by name, in its declared type's storage dtype.

        The item arena is one float32 tensor shared by every profile, so a ``bool`` or a
        reference column holds a float. Each read is cast to the dtype its declared type
        stores as (``vfs.storage_dtype``), the dtype the type checker proved the
        expression against: ``not item.flag`` needs a bool tensor, ``item.owner == r`` a
        long one.
        """
        registry = self._registry()
        profile_name = registry.get_item_profile_for_index(item_row)
        if profile_name is None:
            raise KeyError(f"No item profile registered for vfs_index {item_row}")
        state: dict[str, torch.Tensor] = {}
        for name in registry.item_profile_map[profile_name]:
            var_type = registry.get_item_variable_type(profile_name, name)
            assert var_type is not None, (profile_name, name)
            value = registry.read_item(profile_name, name, item_row, reader="engine")
            state[name] = torch.as_tensor(value, dtype=storage_dtype(var_type), device=registry.device)
        return state

    def get_path(self, path: str) -> torch.Tensor:
        """The value ``path`` names in this pipeline's world, resolved through the one reference grammar.

        A bare global or affordance variable is this world's row; a bare agent variable
        (a meter among them) is this world's agent's row; ``item.<x>`` is the bound item's
        state.
        """
        reference = self._reference(path)
        if reference.kind == ReferenceKind.ITEM:
            return self.read_item_state(self._required_item(path))[reference.name]
        registry = self._registry()
        var_def = registry.variables.get(reference.name)
        if var_def is None:
            raise KeyError(f"VFS variable '{reference.name}' not found")
        tensor = registry.get(reference.name, reader="engine")
        return tensor[self.world_row()]

    def authorize_write_path(self, path: str) -> None:
        """Preflight one resolved command target without reading or mutating storage."""
        reference = self._reference(path)
        registry = self._registry()
        if reference.kind == ReferenceKind.ITEM:
            item = self._required_item(path)
            profile = registry.get_item_profile_for_index(item)
            if profile is None:
                raise KeyError(f"No item profile registered for vfs_index {item}")
            registry.authorize_item_write(profile, reference.name, writer="engine")
            return
        registry.authorize_write(reference.name, writer="engine")

    def set_path(self, path: str, value: torch.Tensor) -> None:
        """Write ``path`` in this pipeline's world (the same resolution as ``get_path``), under the write mask."""
        self.authorize_write_path(path)
        reference = self._reference(path)
        registry = self._registry()
        if reference.kind == ReferenceKind.ITEM:
            item = self._required_item(path)
            if not self.item_row_is_live(item):
                return
            write_value = value.item() if isinstance(value, torch.Tensor) and value.numel() == 1 else value
            profile_name = registry.get_item_profile_for_index(item)
            if profile_name is None:
                raise KeyError(f"No item profile registered for vfs_index {item}")
            registry.write_item(profile_name, reference.name, write_value, item, writer="engine")
            return
        var_def = registry.variables.get(reference.name)
        if var_def is None:
            raise KeyError(f"VFS variable '{reference.name}' not found")
        row = self.world_row()
        if self.row_is_live(row):
            self._write_agent_vfs_value(reference.name, row, value)

    def _write_agent_vfs_value(self, var_name: str, index: int, value: torch.Tensor) -> None:
        """Write one row of a batched (agent- or global-scoped) VFS variable.

        A global's row is the world of agent ``index`` (S1: one agent per world).
        """
        if self.vfs_registry is None:
            raise RuntimeError("VFS registry is not configured; cannot write VFS variable")
        batch = self.vfs_registry.get(var_name, reader="engine")
        batch[index] = to_storage_dtype(value, batch.dtype, f"Command value for '{var_name}'")
        self.vfs_registry.set(var_name, batch, writer="engine")
