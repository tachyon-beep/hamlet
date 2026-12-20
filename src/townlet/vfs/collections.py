"""Fixed-slot collections of live object references, scoped to an owning group instance."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from heapq import heappop, heappush
from typing import TYPE_CHECKING, Literal

import torch

from townlet.vfs.limits import MAX_TENSOR_ELEMENTS

if TYPE_CHECKING:
    from townlet.items.instance import ItemInstance
    from townlet.items.manager import ItemManager
    from townlet.vfs.random_draws import VFSWorldContext


@dataclass(frozen=True)
class CollectionSpec:
    """A compiled member. Dynamic paths resolve relative to the bound item's group."""

    owner: str
    kind: Literal["agent", "affordance", "item"]
    name: str
    capacity: int
    holds: tuple[str, ...]

    @property
    def path(self) -> str:
        if self.kind == "agent":
            return self.name
        if self.kind == "item":
            return f"item.{self.name}"
        return f"{self.owner}.{self.name}"


@dataclass(frozen=True)
class CollectionSnapshot:
    """An independent copy of the references, valid for one layout and episode."""

    specs: tuple[CollectionSpec, ...]
    context: VFSWorldContext
    _cells: torch.Tensor


@dataclass(frozen=True)
class _Binding:
    spec: CollectionSpec
    columns: slice


@dataclass(frozen=True)
class _OwnerPool:
    """Equal-width blocks shared by groups competing for the same pooled arena."""

    start: int
    width: int
    count: int

    @property
    def stop(self) -> int:
        return self.start + self.count * self.width


class CollectionLayout:
    """Column bindings and allocation size shared by the compiler and the runtime."""

    def __init__(self, specs: tuple[CollectionSpec, ...], *, capacities: Mapping[str, int], arena_capacity: int) -> None:
        self.bindings: dict[tuple[str | None, str], _Binding] = {}
        self.widths: dict[str | None, int] = {None: 0}
        for spec in specs:
            owner = None
            if spec.kind == "item":
                owner = spec.owner
            key = (owner, spec.path)
            if key in self.bindings or type(spec.capacity) is not int or spec.capacity < 1:
                raise ValueError(f"Invalid collection binding {spec.owner}.{spec.name}")
            if owner not in self.widths:
                self.widths[owner] = 1  # only dynamic owners need an identity pair
            start = self.widths[owner]
            self.widths[owner] += spec.capacity
            self.bindings[key] = _Binding(spec, slice(start, self.widths[owner]))
        self.static = self.widths[None]
        # A shared block per arena row remains optimal for common, equally wide owners.
        # For scarce wider owners, cost only the blocks they could actually use. Choose
        # the cheapest split in a single pass over widths, never more than the old layout.
        by_width: dict[int, list[str]] = defaultdict(list)
        for name, width in self.widths.items():
            if name is not None:
                by_width[width].append(name)
        widths = sorted(by_width, reverse=True)
        counts = [sum(capacities[group] for group in by_width[width]) for width in widths]
        prefix = 0
        choices = []
        for index, (width, count) in enumerate(zip(widths, counts, strict=True)):
            choices.append((prefix + width * arena_capacity, index))
            prefix += width * count
        choices.append((prefix, len(widths)))
        self.pairs, split = min(choices)
        self.pairs += self.static
        self.pools: dict[str, _OwnerPool] = {}
        start = self.static
        for index, width in enumerate(widths):
            if index <= split:
                pool = _OwnerPool(start, width, arena_capacity if index == split else counts[index])
                start = pool.stop
            for group in by_width[width]:
                self.pools[group] = pool

    def shape(self, *, worlds: int) -> tuple[int, int, int]:
        """Return the checked [world, reference or owner, pair] tensor shape."""
        elements = worlds * self.pairs * 2
        if elements > MAX_TENSOR_ELEMENTS:
            raise ValueError(
                f"Collection storage for {worlds} worlds, {self.static} static slots and {self.pairs - self.static} "
                f"item-owned pairs per world needs {elements} elements (max {MAX_TENSOR_ELEMENTS}). "
                "Reduce the world batch, eligible owner count or collection capacities."
            )
        return worlds, self.pairs, 2


class CollectionStore:
    """Fixed slots storing (instance id, group index) pairs on the environment device.

    The agent and each affordance own separate columns. An item owning
    collections reserves one block, whose first pair identifies its live
    instance. Other arena rows need no storage for that group's members.
    The group index lets filtered counts run without walking the host item graph.
    """

    def __init__(self, manager: ItemManager, specs: tuple[CollectionSpec, ...], context: VFSWorldContext) -> None:
        self._manager = manager
        self._context = context
        self.num_worlds = manager.num_worlds
        self.device = manager.device
        self.specs = specs
        self._groups = {item.id: index for index, item in enumerate(manager.catalog.item_types)}
        for spec in specs:
            if spec.kind == "item" and spec.owner not in self._groups:
                raise ValueError(f"Unknown item collection owner {spec.owner!r}")
            if not spec.holds or not set(spec.holds) <= self._groups.keys():
                raise ValueError(f"Invalid target groups for collection {spec.path!r}")

        self._rows = manager.items_per_world
        layout = CollectionLayout(
            specs, capacities={item.id: item.capacity for item in manager.catalog.item_types}, arena_capacity=self._rows
        )
        self._bindings = layout.bindings
        self._widths = layout.widths
        self._pools = layout.pools
        self._cells = torch.full(layout.shape(worlds=self.num_worlds), -1, dtype=torch.long, device=self.device)
        self._static = self._cells[:, : layout.static]
        self._indices: dict[int, int] = {}
        self._free: dict[tuple[int, int], list[int]] = {}
        self._projections: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _index(self, pool: _OwnerPool, row: int) -> int:
        return row % self._rows if pool.count == self._rows else self._indices[row]

    def _block(self, pool: _OwnerPool, row: int) -> torch.Tensor:
        start = pool.start + self._index(pool, row) * pool.width
        return self._cells[row // self._rows, start : start + pool.width]

    def _binding(self, path: str, owner_group: str | None) -> _Binding:
        key = (owner_group, path)
        if key not in self._bindings:
            raise ValueError(f"Unknown collection {path!r} for owner {owner_group!r}")
        return self._bindings[key]

    def is_live(self, world: int, item: ItemInstance) -> bool:
        """Check exact identity in both indexes, including after reset or a rolled-back spawn."""
        state = self._manager.world_state(world)
        return self._manager.live_items.get(item.instance_id) is item and state.by_row.get(item.vfs_index) is item

    def _row(self, world: int, path: str, owner: ItemInstance | None) -> tuple[CollectionSpec, torch.Tensor]:
        self._manager.world_state(world)
        if owner is None:
            binding = self._binding(path, None)
            return binding.spec, self._static[world, binding.columns]
        if not self.is_live(world, owner):
            raise ValueError(f"Collection {path!r} requires a live owner in world {world}")
        binding = self._binding(path, owner.item_type)
        return binding.spec, self._block(self._pools[owner.item_type], owner.vfs_index)[binding.columns]

    def spec(self, world: int, path: str, *, owner: ItemInstance | None) -> CollectionSpec:
        spec, _ = self._row(world, path, owner)
        return spec

    def capacity(self, world: int, path: str, *, owner: ItemInstance | None) -> int:
        return self.spec(world, path, owner=owner).capacity

    @staticmethod
    def _check_slot(spec: CollectionSpec, slot: int) -> None:
        if type(slot) is not int or not 0 <= slot < spec.capacity:
            raise ValueError(f"Collection {spec.path!r} slot {slot} is outside [0, {spec.capacity})")

    def _resolve(self, world: int, spec: CollectionSpec, instance: int, group: int) -> ItemInstance:
        item = self._manager.live_items.get(instance)
        if item is None or not self.is_live(world, item) or item.item_type not in spec.holds or self._groups[item.item_type] != group:
            raise ValueError(f"Invalid reference to instance {instance} in world {world} collection {spec.path!r}")
        return item

    def get(self, world: int, path: str, slot: int, *, owner: ItemInstance | None) -> ItemInstance | None:
        spec, row = self._row(world, path, owner)
        self._check_slot(spec, slot)
        instance, group = row[slot].tolist()
        return None if instance == -1 else self._resolve(world, spec, instance, group)

    def items(self, world: int, path: str, *, owner: ItemInstance | None) -> tuple[ItemInstance, ...]:
        """Capture the live instances in slot order before a command body can edit the list."""
        spec, row = self._row(world, path, owner)
        return tuple(self._resolve(world, spec, instance, group) for instance, group in row.tolist() if instance != -1)

    def first_empty(self, world: int, path: str, *, owner: ItemInstance | None) -> int | None:
        _, row = self._row(world, path, owner)
        slots = torch.where(row[:, 0] == -1)[0]
        return int(slots[0].item()) if slots.numel() else None

    def slot_of(self, world: int, path: str, item: ItemInstance, *, owner: ItemInstance | None) -> int | None:
        _, row = self._row(world, path, owner)
        if not self.is_live(world, item):
            return None
        slots = torch.where(row[:, 0] == item.instance_id)[0]
        return int(slots[0].item()) if slots.numel() else None

    def contains(self, world: int, path: str, item: ItemInstance, *, owner: ItemInstance | None) -> bool:
        return self.slot_of(world, path, item, owner=owner) is not None

    def accepts(self, world: int, path: str, item: ItemInstance, *, owner: ItemInstance | None) -> bool:
        """Whether inserting the item in the first free slot can succeed."""
        spec, row = self._row(world, path, owner)
        return (
            item.item_type in spec.holds
            and self.is_live(world, item)
            and bool((row[:, 0] == -1).any() & (row[:, 0] != item.instance_id).all())
        )

    def add(self, world: int, path: str, item: ItemInstance, *, slot: int | None, owner: ItemInstance | None) -> bool:
        """Insert once, leaving occupied slots and all other collections unchanged."""
        spec, row = self._row(world, path, owner)
        if slot is not None:
            self._check_slot(spec, slot)
        if not self.accepts(world, path, item, owner=owner):
            return False
        if slot is None:
            slot = self.first_empty(world, path, owner=owner)
            assert slot is not None
        elif row[slot, 0].item() != -1:
            return False
        row[slot, 0] = item.instance_id
        row[slot, 1] = self._groups[item.item_type]
        return True

    def remove(self, world: int, path: str, item: ItemInstance, *, owner: ItemInstance | None) -> bool:
        slot = self.slot_of(world, path, item, owner=owner)
        if slot is None:
            return False
        _, row = self._row(world, path, owner)
        row[slot].fill_(-1)
        return True

    def remove_at(self, world: int, path: str, slot: int, *, owner: ItemInstance | None) -> ItemInstance | None:
        item = self.get(world=world, path=path, slot=slot, owner=owner)
        _, row = self._row(world, path, owner)
        row[slot].fill_(-1)
        return item

    def _project(self, binding: _Binding, values: torch.Tensor, missing: int | bool) -> torch.Tensor:
        """Publish reduced values in arena order. Keep wide slot payloads compact until requested."""
        spec = binding.spec
        if spec.kind != "item":
            return values
        pool = self._pools[spec.owner]
        if pool.count == self._rows:
            ids = self._cells[:, pool.start : pool.stop : pool.width, 1]
            return values.masked_fill((ids != self._groups[spec.owner]).view(*ids.shape, *(1,) * (values.ndim - 2)), missing)
        result = values.new_full((self.num_worlds, self._rows, *values.shape[2:]), missing)
        if spec.owner not in self._projections:
            indices = [
                (row // self._rows, row % self._rows, index)
                for row, index in self._indices.items()
                if self._manager.worlds[row // self._rows].by_row[row].item_type == spec.owner
            ]
            worlds, rows, blocks = torch.tensor(indices, dtype=torch.long, device=self.device).view(-1, 3).unbind(1)
            self._projections[spec.owner] = worlds, rows, blocks
        worlds, rows, blocks = self._projections[spec.owner]
        result[worlds, rows] = values[worlds, blocks]
        return result

    def _members(self, binding: _Binding) -> torch.Tensor:
        if binding.spec.kind != "item":
            return self._static[:, binding.columns]
        pool = self._pools[binding.spec.owner]
        blocks = self._cells[:, pool.start : pool.stop].view(self.num_worlds, pool.count, pool.width, 2)
        return blocks[:, :, binding.columns]

    def slots(self, path: str, *, owner_group: str | None) -> torch.Tensor:
        """Independent instance ids in declaration slots, with -1 for empty or inapplicable slots."""
        binding = self._binding(path, owner_group)
        values = self._members(binding)[..., 0]
        return values.clone() if owner_group is None else self._project(binding, values, -1)

    def occupied(self, path: str, slot: int, *, owner_group: str | None) -> torch.Tensor:
        binding = self._binding(path, owner_group)
        self._check_slot(binding.spec, slot)
        return self._project(binding, self._members(binding)[..., slot, 0] != -1, False)

    def capacities(self, path: str, *, owner_group: str | None) -> torch.Tensor:
        binding = self._binding(path, owner_group)
        members = self._members(binding)
        return self._project(binding, members.new_full(members.shape[:-2], binding.spec.capacity), 0)

    def _counts(self, spec: CollectionSpec, rows: torch.Tensor, group: str | None) -> torch.Tensor:
        if group is None:
            return (rows[..., 0] != -1).sum(dim=-1)
        if group not in spec.holds:
            raise ValueError(f"Collection {spec.path!r} does not accept group {group!r}")
        return (rows[..., 1] == self._groups[group]).sum(dim=-1)

    def count(self, world: int, path: str, group: str | None, *, owner: ItemInstance | None) -> int:
        spec, row = self._row(world, path, owner)
        return int(self._counts(spec, row, group).item())

    def counts(self, path: str, group: str | None, *, owner_group: str | None) -> torch.Tensor:
        binding = self._binding(path, owner_group)
        return self._project(binding, self._counts(binding.spec, self._members(binding), group), 0)

    def register(self, item: ItemInstance) -> None:
        """Bind the empty slice of a newly allocated dynamic owner."""
        if item.item_type in self._widths:
            world = item.vfs_index // self._rows
            if not self.is_live(world, item):
                raise ValueError("Only live instances can own a collection")
            pool = self._pools[item.item_type]
            if pool.count != self._rows:
                key = (world, pool.start)
                if key not in self._free:
                    self._free[key] = list(range(pool.count))
                if not self._free[key] or item.vfs_index in self._indices:
                    raise ValueError(f"No free owner block for {item.item_type!r} in world {world}")
                self._indices[item.vfs_index] = heappop(self._free[key])
                self._projections.pop(item.item_type, None)
            owner = self._block(pool, item.vfs_index)[0]
            owner[0] = item.instance_id
            owner[1] = self._groups[item.item_type]

    def purge(self, item: ItemInstance) -> None:
        """Drop references to this item and its own lists, leaving their targets alive."""
        world = item.vfs_index // self._rows
        if not self.is_live(world, item):
            raise ValueError("Only live instances can purge collection references")
        cells = self._cells[world]
        cells.masked_fill_((cells[:, 0] == item.instance_id).unsqueeze(1), -1)
        if item.item_type in self._widths:
            pool = self._pools[item.item_type]
            self._block(pool, item.vfs_index).fill_(-1)
            if pool.count != self._rows:
                heappush(self._free[world, pool.start], self._indices.pop(item.vfs_index))
                self._projections.pop(item.item_type, None)

    def reset(self, context: VFSWorldContext) -> None:
        self._context = context
        self._cells.fill_(-1)
        self._indices.clear()
        self._free.clear()
        self._projections.clear()

    def snapshot(self) -> CollectionSnapshot:
        return CollectionSnapshot(self.specs, self._context, self._cells.clone())

    def restore(self, snapshot: CollectionSnapshot) -> None:
        """Validate against the restored live graph before changing any world."""
        cells = snapshot._cells
        if snapshot.context != self._context:
            raise ValueError("Collection snapshot belongs to another world roster or episode")
        if snapshot.specs != self.specs or cells.shape != self._cells.shape or cells.dtype != torch.long:
            raise ValueError("Collection snapshot has a different layout or dtype")
        indices: dict[int, int] = {}
        free: dict[tuple[int, int], list[int]] = {}
        for world, entries in enumerate(cells.tolist()):
            self._validate_owner(world, None, entries[: self._static.shape[1]])
            live = {i.instance_id: i for i in self._manager.worlds[world].by_row.values() if i.item_type in self._pools}
            for pool in dict.fromkeys(self._pools.values()):
                available = []
                for index in range(pool.count):
                    start = pool.start + index * pool.width
                    block = entries[start : start + pool.width]
                    if block[0] == [-1, -1]:
                        if any(cell != [-1, -1] for cell in block[1:]):
                            raise ValueError("A collection snapshot names a missing owner")
                        available.append(index)
                        continue
                    owner = live.pop(block[0][0], None)
                    if owner is None or self._pools[owner.item_type] != pool or block[0][1] != self._groups[owner.item_type]:
                        raise ValueError("Collection snapshot owner does not match the live item or names a missing owner")
                    if not self.is_live(world, owner) or (pool.count == self._rows and owner.vfs_index % self._rows != index):
                        raise ValueError("Collection snapshot owner does not match the live item")
                    if pool.count != self._rows:
                        indices[owner.vfs_index] = index
                    self._validate_owner(world, owner.item_type, block)
                if pool.count != self._rows:
                    free[world, pool.start] = available
            if live:
                raise ValueError("Collection snapshot owner does not match the live item")
        self._cells.copy_(cells)
        self._indices, self._free = indices, free
        self._projections.clear()

    def _validate_owner(self, world: int, owner: str | None, entries: list[list[int]]) -> None:
        if any(cell != [-1, -1] for cell in entries[self._widths[owner] :]):
            raise ValueError("Collection snapshot has entries outside its owner's members")
        for (group, _), binding in self._bindings.items():
            if owner != group:
                continue
            seen: set[int] = set()
            for instance, code in entries[binding.columns]:
                if instance == code == -1:
                    continue
                self._resolve(world, binding.spec, instance, code)
                if instance in seen:
                    raise ValueError(f"Duplicate instance {instance} in collection {binding.spec.path!r}")
                seen.add(instance)
