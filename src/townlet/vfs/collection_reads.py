"""Expression adapters for named collections in an entire frame or one selected world."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from townlet.world.expression.references import ENTITY_SELF, ITEM_PREDICATES, ITEM_ROOT, split_collection_path

if TYPE_CHECKING:
    from townlet.items.instance import ItemInstance
    from townlet.items.manager import ItemManager
    from townlet.vfs.registry import VariableRegistry
    from townlet.world.expression.context import CollectionRead

_REQUIRES_ITEM = ITEM_PREDICATES | {"contains"}


def resolve_collection_path(path: str, *, item: ItemInstance | None, self_item: ItemInstance | None) -> tuple[str, ItemInstance | None]:
    """Resolve a command or read to its storage path and captured owner instance."""
    role, storage_path = split_collection_path(path)
    if role is None:
        return storage_path, None
    if role == ENTITY_SELF:
        if self_item is None:
            raise ValueError(f"Collection {path!r} requires an original item owner")
        return storage_path, self_item
    if item is None:
        raise ValueError(f"Collection {path!r} requires a bound item")
    return storage_path, item


def batch_collection_read(manager: ItemManager | None) -> CollectionRead | None:
    """Serve agent expressions and legality predicates without a bound item."""
    if manager is None:
        return None
    store = manager.collections

    def read(operation: str, path: str, argument: str | int | None) -> torch.Tensor:
        if split_collection_path(path)[0] is not None or operation in _REQUIRES_ITEM:
            raise ValueError(f"{operation}({path}) requires a bound item")
        if operation == "count" and (argument is None or isinstance(argument, str)):
            return store.counts(path, argument, owner_group=None)
        if operation == "capacity" and argument is None:
            return store.capacities(path, owner_group=None)
        if operation == "occupied" and type(argument) is int:
            return store.occupied(path, argument, owner_group=None)
        raise ValueError(f"Invalid collection read {operation}({path}, {argument!r})")

    return read


class CandidateCollectionReads:
    """Read one unchanged selection snapshot, including across bounded candidate batches.

    Static reads use the usual world tensors. Membership uses one index per requested
    world and path, so looking up K candidates in S slots costs O(K + S).
    """

    def __init__(self, manager: ItemManager, slots: Mapping[str, list[list[int]]] | None) -> None:
        self._manager = manager
        self.store = manager.collections
        self.source_slots = slots
        batch = batch_collection_read(manager)
        assert batch is not None
        self._batch = batch
        self._values: dict[tuple[str, str, str | int | None], torch.Tensor] = {}
        self._slots: dict[str, list[list[int]]] = {}
        if slots is not None:
            self._slots.update(slots)
        self._members: dict[tuple[str, int], set[int]] = {}
        self._variables: dict[str, torch.Tensor] = {}

    def world_values(self, registry: VariableRegistry, name: str, indices: torch.Tensor) -> torch.Tensor:
        """An authorized read returns a full copy. Share it only within this selection."""
        if name not in self._variables:
            self._variables[name] = registry.get(name, reader="engine")
        return self._variables[name].index_select(0, indices)

    def _contains(self, path: str, world: int, instance: int) -> bool:
        key = path, world
        if key not in self._members:
            if path not in self._slots:
                self._slots[path] = self.store.slots(path, owner_group=None).tolist()
            self._members[key] = set(self._slots[path][world])
        return instance in self._members[key]

    def bind(self, candidates: tuple[tuple[int, ItemInstance], ...], indices: torch.Tensor | None) -> CollectionRead:
        """Each row gathers its own world's data. A world can supply several candidates."""
        for world, item in candidates:
            if type(world) is not int or not 0 <= world < self.store.num_worlds:
                raise ValueError(f"Invalid collection world {world!r}")
            if not self.store.is_live(world, item):
                raise ValueError(f"Collection predicate requires a live bound item in world {world}")

        def read(operation: str, path: str, argument: str | int | None) -> torch.Tensor:
            nonlocal indices
            if operation in ITEM_PREDICATES or split_collection_path(path)[0] is not None:
                # A candidate is both the original owner and the current binding.
                # An item-owned member can be a different collection in every row.
                values = []
                for world, item in candidates:
                    local = world_collection_read(self._manager, world=world, item=item, self_item=item)
                    assert local is not None
                    values.append(local(operation, path, argument))
                return torch.cat(values)
            if operation == "contains" and argument == ITEM_ROOT:
                return torch.tensor(
                    [self._contains(path, world, item.instance_id) for world, item in candidates],
                    dtype=torch.bool,
                    device=self.store.device,
                )
            key = operation, path, argument
            if key not in self._values:
                self._values[key] = self._batch(operation, path, argument)
            if indices is None:
                indices = torch.tensor([world for world, _ in candidates], dtype=torch.long, device=self.store.device)
            return self._values[key].index_select(0, indices)

        return read


def world_collection_read(
    manager: ItemManager | None, *, world: int, item: ItemInstance | None, self_item: ItemInstance | None
) -> CollectionRead | None:
    """Bind one command or candidate. Preserve the world axis, including for a scalar result.

    Resolve membership at each read. A later command can change a collection or
    replace a row's occupant after the original item was bound.
    """
    if manager is None:
        return None
    store = manager.collections
    if type(world) is not int or not 0 <= world < store.num_worlds:
        raise ValueError(f"Invalid collection world {world!r}")

    def read(operation: str, path: str, argument: str | int | None) -> torch.Tensor:
        path, owner = resolve_collection_path(path, item=item, self_item=self_item)
        # A candidate may be gated only by a static collection, such as a
        # capacity check. That predicate still belongs to the candidate's world.
        if (item is not None and not store.is_live(world, item)) or (operation in _REQUIRES_ITEM and item is None):
            raise ValueError(f"{operation}({path}) requires a live bound item in world {world}")
        value: int | bool
        if operation == "count" and (argument is None or isinstance(argument, str)):
            value = store.count(world, path, argument, owner=owner)
        elif operation == "capacity" and argument is None:
            value = store.capacity(world, path, owner=owner)
        elif operation == "occupied" and type(argument) is int:
            value = store.get(world=world, path=path, slot=argument, owner=owner) is not None
        elif operation == "contains" and argument == ITEM_ROOT and item is not None:
            value = store.contains(world, path, item, owner=owner)
        elif operation in ITEM_PREDICATES and path == ITEM_ROOT and argument is None and item is not None:
            if operation == "placed":
                value = manager.is_placed(item)
            else:
                value = manager.spatial_origin(item) is not None
        else:
            raise ValueError(f"Invalid collection read {operation}({path}, {argument!r})")
        return torch.tensor([value], device=store.device)

    return read
