"""Execution context for effect command evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import torch

from townlet.vfs.registry import VariableRegistry
from townlet.vfs.storage_dtype import storage_dtype
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.references import Reference, ReferenceKind, parse_reference

if TYPE_CHECKING:
    from townlet.substrate.base import SpatialSubstrate

__all__ = ["ExecutionContext"]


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

    bars: dict[str, torch.Tensor] = field(default_factory=dict)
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
    iterator_value: Any | None = None
    inventory: Any | None = None
    scheduler: Any | None = None  # Scheduler for delay commands
    rng: torch.Generator | None = None
    # The enclosing tick's liveness mask. Every write checks its bound world's row.
    write_mask: torch.Tensor | None = None
    # The slot of the affordance whose own pipeline this is (None outside one): an
    # affordance-scope read there is that affordance's row.
    affordance_row: int | None = None

    def __post_init__(self) -> None:
        if self.effect_manager is None:
            self.effect_manager = _NullEffectManager()
        if self.item_manager is None:
            self.item_manager = _NullItemManager()
        if self.bars is None:
            self.bars = {}

    def copy(self, **overrides: Any) -> ExecutionContext:
        """Shallow copy with field overrides for child contexts."""

        return replace(self, **overrides)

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
        if self.self_index is not None and self.self_is_item:
            return self.self_index
        return None

    def _device(self) -> torch.device:
        return self.bars[next(iter(self.bars))].device if self.bars else torch.device("cpu")

    def _reference(self, path: str) -> Reference:
        reference = parse_reference(path)
        if reference is None:
            raise ValueError(f"'{path}' is not a reference spelling (a bare name, 'bar.<meter>' or 'item.<name>')")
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
            state[name] = torch.as_tensor(value, dtype=storage_dtype(var_type), device=self._device())
        return state

    def get_path(self, path: str) -> torch.Tensor:
        """The value ``path`` names in this pipeline's world, resolved through the one reference grammar.

        A bare global or affordance variable is this world's row; a bare agent variable
        and ``bar.<m>`` are this world's agent's row; ``item.<x>`` is the bound item's
        state.
        """
        reference = self._reference(path)
        if reference.kind == ReferenceKind.METER:
            if reference.name not in self.bars:
                raise KeyError(f"Bar '{reference.name}' not found. Available: {list(self.bars.keys())}")
            return self.bars[reference.name][self.world_row()]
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
        if reference.kind == ReferenceKind.METER:
            return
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
        if reference.kind == ReferenceKind.METER:
            if reference.name not in self.bars:
                raise KeyError(f"Bar '{reference.name}' not found")
            destination = self.bars[reference.name]
            row = self.world_row()
            if self.row_is_live(row):
                destination[row] = value
            return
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
        batch[index] = value
        self.vfs_registry.set(var_name, batch, writer="engine")
