"""Named object references share a world's live item arena without owning its objects."""

from dataclasses import FrozenInstanceError, replace

import pytest
import torch

from tests.test_townlet.helpers.item_catalog import COLLECTION_WORLDS, collection_manager
from townlet.effects.admission import _ItemSpawnState
from townlet.items.instance import ItemInstance
from townlet.items.manager import ItemManager
from townlet.vfs.collections import CollectionSpec


def test_collection_paths_depend_on_owner_kind_and_keep_the_group_binding() -> None:
    tickets = CollectionSpec("counter", "agent", "tickets", 2, ("pass",))
    queue = CollectionSpec("Desk", "affordance", "queue", 3, ("pass",))
    first = CollectionSpec("binder", "item", "contents", 4, ("pass",))
    second = CollectionSpec("box", "item", "contents", 1, ("binder",))
    assert tickets.path == "tickets"
    assert queue.path == "Desk.queue"
    assert first.path == second.path == "item.contents"
    assert first != second
    with pytest.raises(FrozenInstanceError):
        setattr(first, "capacity", 20)


SPECS = (
    CollectionSpec("reader", "agent", "tickets", 2, ("pass", "box")),
    CollectionSpec("reader", "agent", "watchlist", 3, ("pass", "binder")),
    CollectionSpec("Desk", "affordance", "queue", 1, ("pass",)),
    CollectionSpec("Desk", "affordance", "history", 2, ("pass",)),
    CollectionSpec("Office", "affordance", "queue", 2, ("binder",)),
    CollectionSpec("binder", "item", "contents", 2, ("pass",)),
    CollectionSpec("binder", "item", "related", 1, ("binder",)),
    CollectionSpec("box", "item", "contents", 1, ("binder",)),
)


def _manager(*, specs: tuple[CollectionSpec, ...] = SPECS, projection: str | None = "tickets") -> ItemManager:
    return collection_manager(specs=specs, projection=projection)


def _spawn(manager: ItemManager, kind: str = "pass", world: int = 1) -> ItemInstance:
    item = manager.spawn_item(world, kind, (0, 0), current_tick=0)
    assert item is not None
    return item


def test_membership_is_independent_of_placement_and_other_lists() -> None:
    manager = _manager()
    lists = manager.collections
    first = _spawn(manager)
    second = _spawn(manager, "box")
    other = _spawn(manager, world=0)
    assert first.instance_id != first.vfs_index
    assert lists.add(1, "watchlist", first, slot=2, owner=None)
    assert manager.is_placed(first) and manager.projected_slot(first) is None
    assert not lists.add(1, "watchlist", second, slot=None, owner=None)
    assert not lists.add(1, "watchlist", first, slot=None, owner=None)
    assert not lists.add(1, "tickets", other, slot=None, owner=None)
    assert not lists.add(1, "tickets", replace(first), slot=None, owner=None)
    assert lists.add(1, "tickets", first, slot=1, owner=None)
    assert not lists.add(1, "tickets", second, slot=1, owner=None)
    assert lists.first_empty(1, "tickets", owner=None) == 0
    assert lists.accepts(1, "tickets", second, owner=None)
    assert lists.add(1, "tickets", second, slot=None, owner=None)
    assert manager.spatial_origin(first) == (0, 0) and manager.projected_slot(first) == 1
    assert manager.items_at(1, torch.tensor([0, 0])) == [first, second]
    assert lists.items(1, "tickets", owner=None) == (second, first)
    assert lists.first_empty(1, "tickets", owner=None) is None
    assert not lists.accepts(1, "tickets", _spawn(manager), owner=None)
    assert lists.remove_at(1, "tickets", 0, owner=None) is second
    assert lists.remove_at(1, "tickets", 0, owner=None) is None
    assert lists.get(1, "tickets", 1, owner=None) is first
    assert lists.remove(1, "tickets", first, owner=None)
    assert not lists.remove(1, "tickets", first, owner=None)
    assert lists.contains(1, "watchlist", first, owner=None) and manager.projected_slot(first) is None
    assert lists.slot_of(1, "watchlist", first, owner=None) == 2
    assert lists.add(0, "tickets", other, slot=None, owner=None)
    assert lists.counts("tickets", group=None, owner_group=None).tolist() == [1, 0]
    assert lists.counts("watchlist", "pass", owner_group=None).tolist() == [0, 1]
    assert lists.capacities("watchlist", owner_group=None).tolist() == [3, 3]
    assert lists.occupied("watchlist", 2, owner_group=None).tolist() == [False, True]
    assert lists.counts("watchlist", group=None, owner_group=None).dtype == torch.long
    assert lists.occupied("watchlist", 2, owner_group=None).dtype == torch.bool
    with pytest.raises(ValueError, match="group"):
        lists.counts("watchlist", "box", owner_group=None)
    with pytest.raises(ValueError, match="slot"):
        lists.remove_at(1, "watchlist", -1, owner=None)
    with pytest.raises(ValueError, match="slot"):
        lists.add(1, "watchlist", first, slot=3, owner=None)
    with pytest.raises(IndexError, match="World"):
        lists.get(-1, "tickets", 0, owner=None)


def test_multiple_owners_have_independent_typed_lists_even_at_the_same_path() -> None:
    manager = _manager()
    lists = manager.collections
    first, second = _spawn(manager, "binder"), _spawn(manager, "binder")
    box, ticket = _spawn(manager, "box"), _spawn(manager)
    foreign = _spawn(manager, "binder", world=0)
    assert lists.spec(1, "item.contents", owner=first) == SPECS[5]
    assert lists.capacity(1, "item.contents", owner=box) == 1
    assert lists.add(1, "item.contents", ticket, owner=first, slot=1)
    assert lists.add(1, "item.contents", first, owner=box, slot=None)
    assert lists.add(1, "item.related", second, owner=first, slot=None)
    assert not lists.add(1, "item.contents", first, owner=second, slot=None)
    assert lists.count(1, "item.contents", "pass", owner=first) == 1
    assert lists.count(1, "item.contents", owner=second, group=None) == 0
    assert lists.counts("item.contents", owner_group="binder", group=None).tolist() == [[0] * 8, [1, 0, 0, 0, 0, 0, 0, 0]]
    assert lists.counts("item.contents", "binder", owner_group="box").tolist() == [[0] * 8, [0, 0, 1, 0, 0, 0, 0, 0]]
    assert lists.capacities("item.contents", owner_group="binder")[1].tolist() == [2, 2, 0, 0, 0, 0, 0, 0]
    assert lists.add(1, "Desk.queue", ticket, slot=None, owner=None)
    assert lists.add(1, "Desk.history", ticket, slot=None, owner=None)
    assert not lists.add(1, "Office.queue", ticket, slot=None, owner=None)
    assert lists.add(1, "Office.queue", first, slot=None, owner=None)
    assert lists.items(0, "Desk.queue", owner=None) == ()
    assert lists.remove(1, "Desk.queue", ticket, owner=None)
    assert lists.items(1, "Desk.history", owner=None) == (ticket,)
    for owner in (None, ticket, foreign, replace(first)):
        with pytest.raises(ValueError, match="owner"):
            lists.items(1, "item.contents", owner=owner)
    assert lists.remove_at(1, "item.related", 0, owner=first) is second
    assert lists.remove(1, "item.contents", first, owner=box)


def test_expiry_and_owner_removal_purge_only_the_departing_identity() -> None:
    manager = _manager()
    lists = manager.collections
    owner, first, untouched = _spawn(manager, "binder"), _spawn(manager), _spawn(manager, world=0)
    for item, world in ((first, 1), (untouched, 0)):
        assert lists.add(world, "tickets", item, slot=None, owner=None)
        assert lists.add(world, "watchlist", item, slot=None, owner=None)
        assert manager.unplace(item.instance_id) is item
    assert lists.add(1, "item.contents", first, owner=owner, slot=None)
    assert lists.add(1, "Desk.history", first, slot=None, owner=None)
    for tick in (1, 2):
        manager.tick(tick, live=torch.tensor([False, True]))
    for path in ("tickets", "watchlist"):
        assert lists.counts(path, group=None, owner_group=None).tolist() == [1, 0]
    assert untouched.duration_remaining == 1
    assert lists.items(1, "item.contents", owner=owner) == ()
    assert lists.items(1, "Desk.history", owner=None) == ()
    replacement = _spawn(manager)
    assert replacement.vfs_index == first.vfs_index
    assert not lists.add(1, "tickets", first, slot=None, owner=None)
    assert lists.add(1, "item.contents", replacement, owner=owner, slot=None)
    assert lists.add(1, "watchlist", owner, slot=None, owner=None)
    before = lists.snapshot()
    manager.despawn_item(owner.instance_id, current_tick=3)
    next_owner = _spawn(manager, "binder")
    assert next_owner.vfs_index == owner.vfs_index
    assert lists.items(1, "item.contents", owner=next_owner) == ()
    assert lists.items(1, "watchlist", owner=None) == ()
    assert manager.live_items[replacement.instance_id] is replacement
    with pytest.raises(ValueError, match="owner"):
        lists.add(1, "item.contents", replacement, owner=owner, slot=None)
    with pytest.raises(ValueError):
        lists.restore(before)
    assert lists.items(1, "item.contents", owner=next_owner) == ()


def test_placement_is_idempotent_and_reinsertion_controls_ground_order() -> None:
    manager = _manager(specs=(), projection=None)
    a, b = _spawn(manager), _spawn(manager)
    origin = torch.tensor([0, 0])
    assert manager.items_at(1, origin) == [a, b]
    assert manager.unplace(a.instance_id) is manager.unplace(a.instance_id) is a
    assert not manager.is_placed(a)
    assert manager.items_at(1, origin) == [b]
    assert manager.item_at_row(a.vfs_index) is a
    assert manager.items_in_world(1) == [a, b]
    assert manager.place_item(a.instance_id, origin) is a
    assert manager.items_at(1, origin) == [b, a]
    assert manager.place_item(a.instance_id, (3, 2)) is a
    assert manager.worlds[1].position_index == {(0, 0): {b.instance_id}, (3, 2): {a.instance_id}}
    assert manager.projected_slot(a) is None
    assert manager.unplace(-1) is manager.place_item(-1, origin) is None


def test_snapshot_is_independent_and_an_episode_boundary_invalidates_it() -> None:
    manager = _manager()
    lists = manager.collections
    item = _spawn(manager)
    assert lists.add(1, "tickets", item, slot=None, owner=None)
    before = lists.snapshot()
    lists.slots("tickets", owner_group=None).fill_(-1)
    assert lists.get(1, "tickets", 0, owner=None) is item
    assert lists.remove(1, "tickets", item, owner=None)
    lists.restore(before)
    assert lists.get(1, "tickets", 0, owner=None) is item
    manager.reset_state(replace(COLLECTION_WORLDS, world_episode_seqs=(1, 1)))
    replacement = _spawn(manager)
    assert replacement.instance_id == item.instance_id
    assert lists.items(1, "tickets", owner=None) == ()
    assert not lists.add(1, "tickets", item, slot=None, owner=None)
    with pytest.raises(ValueError, match="episode"):
        lists.restore(before)
    assert lists.items(1, "tickets", owner=None) == ()


def test_admission_restores_positions_membership_order_and_live_aliases_in_place() -> None:
    manager = _manager()
    a, b, owner = _spawn(manager), _spawn(manager), _spawn(manager, "binder")
    lists = manager.collections
    assert lists.add(1, "tickets", a, slot=1, owner=None)
    assert lists.add(1, "item.contents", b, owner=owner, slot=None)
    assert manager.unplace(a.instance_id) is a
    state = manager.worlds[1]
    by_row, active, positions = state.by_row, state.active, state.position_index
    before = _ItemSpawnState.capture(manager)
    manager.place_item(a.instance_id, (2, 3))
    manager.place_item(b.instance_id, (4, 4))
    assert lists.remove(1, "tickets", a, owner=None)
    manager.despawn_item(owner.instance_id, current_tick=1)
    c = _spawn(manager, "box")
    assert c.vfs_index == owner.vfs_index
    assert lists.add(1, "tickets", c, slot=None, owner=None)
    before.restore()
    assert manager.worlds[1] is state and state.by_row is by_row and state.active is active and state.position_index is positions
    assert list(active.values()) == [b, owner]
    assert manager.items_in_world(1) == [a, b, owner]
    assert a.position == b.position == (0, 0)
    assert positions == {(0, 0): {b.instance_id, owner.instance_id}}
    assert manager.item_at_row(c.vfs_index) is owner
    assert manager.projected_slot(a) == 1
    assert lists.items(1, "tickets", owner=None) == (a,)
    assert lists.items(1, "item.contents", owner=owner) == (b,)
    assert not lists.is_live(1, c)


def test_snapshot_checks_dynamic_owner_identity_and_missing_owner_before_copying() -> None:
    manager = _manager(specs=(SPECS[5],), projection=None)
    lists = manager.collections
    binder, ticket = _spawn(manager, "binder"), _spawn(manager)
    assert lists.add(1, "item.contents", ticket, owner=binder, slot=None)
    before = lists.snapshot()
    manager.despawn_item(binder.instance_id, current_tick=1)
    with pytest.raises(ValueError, match="missing owner"):
        lists.restore(before)
    new_binder = _spawn(manager, "binder")
    assert new_binder.vfs_index == binder.vfs_index
    with pytest.raises(ValueError, match="owner does not match"):
        lists.restore(before)
    assert lists.items(1, "item.contents", owner=new_binder) == ()
    assert lists.add(1, "item.contents", ticket, owner=new_binder, slot=None)
    for operation in (lists.purge, lists.register):
        with pytest.raises(ValueError, match="live"):
            operation(binder)
    assert lists.items(1, "item.contents", owner=new_binder) == (ticket,)


@pytest.mark.parametrize("capacity", [0, -1, True])
def test_storage_refuses_a_nonpositive_or_noninteger_capacity(capacity: int) -> None:
    with pytest.raises(ValueError, match="Invalid collection binding"):
        _manager(specs=(replace(SPECS[0], capacity=capacity),), projection=None)


@pytest.mark.parametrize("capacity", [256, 257, 1024])
def test_last_declared_slot_is_available_in_one_world_only(capacity: int) -> None:
    manager = _manager(specs=(replace(SPECS[0], capacity=capacity),), projection=None)
    member = _spawn(manager)
    assert manager.collections.add(1, "tickets", member, slot=capacity - 1, owner=None)
    assert manager.collections.occupied("tickets", capacity - 1, owner_group=None).tolist() == [False, True]
    assert manager.collections.items(0, "tickets", owner=None) == ()
    assert manager.collections.items(1, "tickets", owner=None) == (member,)
    assert manager.collections.remove_at(1, "tickets", capacity - 1, owner=None) is member


def test_compact_owner_projection_is_rebuilt_after_restore_and_owner_reuse() -> None:
    # Two wide lists share blocks only among eligible owners. Pooled arena
    # order differs from block order, and one lane initially has no owners.
    spec = replace(SPECS[5], capacity=257)
    manager = _manager(specs=(spec, SPECS[7]), projection=None)
    lists = manager.collections
    target = _spawn(manager)
    owner = _spawn(manager, "binder")
    other = _spawn(manager, "binder")
    assert lists.add(1, "item.contents", target, slot=256, owner=other)
    assert lists.counts("item.contents", None, owner_group="binder").tolist() == [[0] * 8, [0, 0, 1, 0, 0, 0, 0, 0]]
    saved = lists.snapshot()
    assert lists.remove(1, "item.contents", target, owner=other)
    lists.restore(saved)
    assert lists.get(1, "item.contents", 256, owner=other) is target
    manager.despawn_item(owner.instance_id, current_tick=1)
    box = _spawn(manager, "box")
    assert box.vfs_index == owner.vfs_index
    newcomer = _spawn(manager, "binder")
    assert lists.add(1, "item.contents", target, slot=0, owner=newcomer)
    expected = [[0] * 8, [0, 0, 1, 1, 0, 0, 0, 0]]
    assert lists.counts("item.contents", None, owner_group="binder").tolist() == expected
    assert lists.occupied("item.contents", 0, owner_group="binder").nonzero().tolist() == [[1, 3]]
    assert lists.capacities("item.contents", owner_group="box").nonzero().tolist() == [[1, 1]]
    with pytest.raises(ValueError, match="owner"):
        lists.restore(saved)
    assert lists.counts("item.contents", None, owner_group="binder").tolist() == expected
