"""Fixed-slot collections of live object references, scoped to an owning group instance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from townlet.vfs.limits import MAX_TENSOR_ELEMENTS

MAX_COLLECTION_SIZE = 256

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


class CollectionLayout:
    """Column bindings and allocation size shared by the compiler and the runtime."""

    def __init__(self, specs: tuple[CollectionSpec, ...]) -> None:
        self.bindings: dict[tuple[str | None, str], _Binding] = {}
        self.widths: dict[str | None, int] = {None: 0}
        self.dynamic = 0
        for spec in specs:
            owner = None
            if spec.kind == "item":
                owner = spec.owner
            key = (owner, spec.path)
            if key in self.bindings or not 1 <= spec.capacity <= MAX_COLLECTION_SIZE:
                raise ValueError(f"Invalid collection binding {spec.owner}.{spec.name}")
            if owner not in self.widths:
                self.widths[owner] = 1  # only dynamic owners need an identity pair
            start = self.widths[owner]
            self.widths[owner] += spec.capacity
            self.bindings[key] = _Binding(spec, slice(start, self.widths[owner]))
            if owner is not None:
                self.dynamic = max(self.dynamic, self.widths[owner])
        self.static = self.widths[None]

    def shape(self, *, worlds: int, arena_capacity: int) -> tuple[int, int, int]:
        """Return a checked [world, reference or owner, pair] tensor shape."""
        pairs = self.static + arena_capacity * self.dynamic
        elements = worlds * pairs * 2
        if elements > MAX_TENSOR_ELEMENTS:
            raise ValueError(
                f"Collection storage for {worlds} worlds, {self.static} static slots and {arena_capacity} arena rows "
                f"of {self.dynamic} pairs needs {elements} elements (max {MAX_TENSOR_ELEMENTS}). "
                "Reduce the world batch, arena size or collection capacities."
            )
        return worlds, pairs, 2


class CollectionStore:
    """Fixed slots storing (instance id, group index) pairs on the environment device.

    The agent and each affordance own separate columns. Each item arena row has
    room for the widest item's members. Its first pair identifies the live owner
    so a snapshot cannot transfer membership to another occupant of the row.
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

        layout = CollectionLayout(specs)
        self._bindings = layout.bindings
        self._widths = layout.widths
        rows = manager.items_per_world
        shape = layout.shape(worlds=self.num_worlds, arena_capacity=rows)
        self._cells = torch.full(shape, -1, dtype=torch.long, device=self.device)
        self._static = self._cells[:, : layout.static]
        self._dynamic = self._cells[:, layout.static :].view(self.num_worlds, rows, layout.dynamic, 2)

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
        local_row = owner.vfs_index - world * self._manager.items_per_world
        return binding.spec, self._dynamic[world, local_row, binding.columns]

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

    def _batch(self, binding: _Binding) -> torch.Tensor:
        """Return [world, slot, pair] or [world, item row, slot, pair] with other owners masked out."""
        spec = binding.spec
        if spec.kind != "item":
            return self._static[:, binding.columns]
        matches = self._dynamic[:, :, 0, 1] == self._groups[spec.owner]
        return self._dynamic[:, :, binding.columns].masked_fill(~matches[:, :, None, None], -1)

    def slots(self, path: str, *, owner_group: str | None) -> torch.Tensor:
        """Independent instance ids in declaration slots, with -1 for empty or inapplicable slots."""
        return self._batch(self._binding(path, owner_group))[..., 0].clone()

    def occupied(self, path: str, slot: int, *, owner_group: str | None) -> torch.Tensor:
        binding = self._binding(path, owner_group)
        self._check_slot(binding.spec, slot)
        return self._batch(binding)[..., slot, 0] != -1

    def capacities(self, path: str, *, owner_group: str | None) -> torch.Tensor:
        spec = self._binding(path, owner_group).spec
        if spec.kind == "item":
            return (self._dynamic[:, :, 0, 1] == self._groups[spec.owner]).to(torch.long) * spec.capacity
        return torch.full((self.num_worlds,), spec.capacity, dtype=torch.long, device=self.device)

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
        return self._counts(binding.spec, self._batch(binding), group)

    def register(self, item: ItemInstance) -> None:
        """Bind the empty slice of a newly allocated dynamic owner."""
        if item.item_type in self._widths:
            world, local = divmod(item.vfs_index, self._manager.items_per_world)
            if not self.is_live(world, item):
                raise ValueError("Only live instances can own a collection")
            owner = self._dynamic[world, local, 0]
            owner[0] = item.instance_id
            owner[1] = self._groups[item.item_type]

    def purge(self, item: ItemInstance) -> None:
        """Drop references to this item and its own lists, leaving their targets alive."""
        world, local = divmod(item.vfs_index, self._manager.items_per_world)
        if not self.is_live(world, item):
            raise ValueError("Only live instances can purge collection references")
        cells = self._cells[world]
        cells.masked_fill_((cells[:, 0] == item.instance_id).unsqueeze(1), -1)
        if item.item_type in self._widths:
            self._dynamic[world, local].fill_(-1)

    def reset(self, context: VFSWorldContext) -> None:
        self._context = context
        self._cells.fill_(-1)

    def snapshot(self) -> CollectionSnapshot:
        return CollectionSnapshot(self.specs, self._context, self._cells.clone())

    def restore(self, snapshot: CollectionSnapshot) -> None:
        """Validate against the restored live graph before changing any world."""
        cells = snapshot._cells
        if snapshot.context != self._context:
            raise ValueError("Collection snapshot belongs to another world roster or episode")
        if snapshot.specs != self.specs or cells.shape != self._cells.shape or cells.dtype != torch.long:
            raise ValueError("Collection snapshot has a different layout or dtype")
        width = self._dynamic.shape[2]
        for world, entries in enumerate(cells.tolist()):
            self._validate_owner(world, None, entries[: self._static.shape[1]])
            if not width:
                continue
            for row in range(self._manager.items_per_world):
                start = self._static.shape[1] + row * width
                owner = self._manager.worlds[world].by_row.get(world * self._manager.items_per_world + row)
                block = entries[start : start + width]
                if owner is None or owner.item_type not in self._widths:
                    if any(cell != [-1, -1] for cell in block):
                        raise ValueError("A collection snapshot names a missing owner")
                elif not self.is_live(world, owner) or block[0] != [owner.instance_id, self._groups[owner.item_type]]:
                    raise ValueError("Collection snapshot owner does not match the live item")
                else:
                    self._validate_owner(world, owner.item_type, block)
        self._cells.copy_(cells)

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
