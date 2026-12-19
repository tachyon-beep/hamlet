"""The bag holds per-world instance IDs, including IDs outside that world's arena rows."""

from dataclasses import replace

import pytest
import torch

from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.helpers.item_catalog import smoke_item_catalog
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.items.instance import ItemInstance
from townlet.items.manager import ItemManager


@pytest.fixture
def manager() -> ItemManager:
    catalog = smoke_item_catalog()
    return make_item_manager(
        catalog=catalog,
        world_context=item_world_context(4),
        substrate=make_grid2d_substrate(),
        items_per_world=catalog.arena_capacity,
        device="cpu",
    )


def _spawn(manager: ItemManager, world: int, kind: str = "apple") -> ItemInstance:
    item = manager.spawn_item(world, kind, (0, 0), current_tick=0)
    assert item is not None
    return item


def test_item_instance_has_no_single_holder_compatibility_property() -> None:
    assert "holder_agent_id" not in ItemInstance.__dict__
    assert "holder_agent_ids" not in ItemInstance.__dataclass_fields__
    assert "exclusive" not in ItemInstance.__dataclass_fields__


def test_inventory_initialization(manager: ItemManager) -> None:
    slots = manager.collections.slots("bag", owner_group=None)
    assert slots.shape == (4, 3)
    assert slots.dtype == torch.long
    assert torch.all(slots == -1)
    assert manager.collections.items(0, "bag", owner=None) == ()


def test_a_spawn_in_world_zero_cannot_change_raw_references_in_other_worlds(manager: ItemManager) -> None:
    def run(*, perturb: bool) -> tuple[torch.Tensor, list[dict[int, object]]]:
        manager.reset_state(item_world_context(4))
        for world in range(1, 4):
            first = _spawn(manager, world)
            assert manager.collections.add(world, "bag", first, slot=None, owner=None)
            if perturb:
                _spawn(manager, 0, "coin" if world == 2 else "apple")
            second = _spawn(manager, world, "coin")
            assert manager.collections.add(world, "bag", second, slot=None, owner=None)
            assert manager.attach_item(second.instance_id, index=first.vfs_index, is_item=True) is second
        assert len(manager.live_items) == (9 if perturb else 6)
        return manager.collections.slots("bag", owner_group=None)[1:], [dict(world.attachments) for world in manager.worlds[1:]]

    control, parents = run(perturb=False)
    changed, changed_parents = run(perturb=True)
    assert torch.equal(control, changed)
    assert parents == changed_parents


def test_bag_counts_filter_by_group_and_follow_holder_changes_across_worlds(manager: ItemManager) -> None:
    bag = manager.collections
    for world, kind in ((0, "apple"), (0, "coin"), (0, "apple"), (2, "coin")):
        assert bag.add(world, "bag", _spawn(manager, world, kind), slot=None, owner=None)
    assert bag.counts("bag", None, owner_group=None).tolist() == [3, 0, 1, 0]
    assert bag.counts("bag", "apple", owner_group=None).tolist() == [2, 0, 0, 0]
    assert bag.counts("bag", "coin", owner_group=None).tolist() == [1, 0, 1, 0]
    assert bag.counts("bag", "medkit", owner_group=None).tolist() == [0, 0, 0, 0]
    for kind in (None, "apple"):
        counts = bag.counts("bag", kind, owner_group=None)
        assert counts.dtype == torch.long and counts.device == bag.slots("bag", owner_group=None).device
    with pytest.raises(ValueError, match="does not accept group"):
        bag.counts("bag", "unknown", owner_group=None)
    dropped = bag.remove_at(0, "bag", 0, owner=None)
    assert dropped is not None
    assert manager.place_item(dropped.instance_id, position=(0, 0)) is not None
    manager.despawn_item(bag.get(2, "bag", 0, owner=None).instance_id, current_tick=1)
    assert bag.counts("bag", None, owner_group=None).tolist() == [2, 0, 0, 0]
    assert bag.counts("bag", "apple", owner_group=None).tolist() == [1, 0, 0, 0]
    assert bag.counts("bag", "coin", owner_group=None).tolist() == [1, 0, 0, 0]
    manager.reset_state(item_world_context(4))
    for kind in (None, "apple", "coin"):
        assert bag.counts("bag", kind, owner_group=None).tolist() == [0, 0, 0, 0]


def test_no_declared_collection_or_projection_creates_no_implicit_slots(manager: ItemManager) -> None:
    empty = ItemManager(
        catalog=replace(manager.catalog, collections=(), projection=None, actions=()),
        world_context=item_world_context(1),
        substrate=manager.substrate,
        items_per_world=manager.items_per_world,
        device="cpu",
        scheduler=manager.scheduler,
    )
    item = _spawn(empty, 0)
    with pytest.raises(ValueError, match="Unknown collection"):
        empty.collections.add(0, "bag", item, slot=None, owner=None)
    assert empty.projected_slot(item) is None
    assert empty.worlds[0].active[item.instance_id] is item


def test_first_empty_add_remove_and_full_trace(manager: ItemManager) -> None:
    bag = manager.collections
    a, b, c, d = (_spawn(manager, 0, kind) for kind in ("apple", "medkit", "coin", "apple"))

    def check(ordinals: list[int]) -> None:
        expected = [(a, b, c, d)[n].instance_id if n >= 0 else -1 for n in ordinals]
        assert bag.slots("bag", owner_group=None)[0].tolist() == expected
        assert bag.count(0, "bag", group=None, owner=None) == len(expected) - expected.count(-1)
        assert (bag.first_empty(0, "bag", owner=None) is None) == (-1 not in expected)
        assert torch.all(bag.slots("bag", owner_group=None)[1:] == -1)
        for item in (a, b, c, d):
            held = item.instance_id in expected
            assert manager.projected_slot(item) == (expected.index(item.instance_id) if held else None)
            assert bag.contains(0, "bag", item, owner=None) == held

    check([-1, -1, -1])
    assert bag.remove_at(0, "bag", 0, owner=None) is None
    assert bag.add(0, "bag", a, slot=None, owner=None)
    check([0, -1, -1])
    assert not bag.add(0, "bag", a, slot=None, owner=None)
    assert bag.add(0, "bag", b, slot=None, owner=None)
    check([0, 1, -1])
    assert bag.add(0, "bag", c, slot=None, owner=None)
    check([0, 1, 2])
    assert not bag.add(0, "bag", d, slot=None, owner=None)
    assert manager.worlds[0].active[d.instance_id] is d
    assert bag.get(0, "bag", 1, owner=None) is b
    check([0, 1, 2])
    assert bag.remove_at(0, "bag", 1, owner=None) is b
    assert manager.place_item(b.instance_id, position=(2, 3)) is b
    check([0, -1, 2])
    assert bag.add(0, "bag", d, slot=None, owner=None)
    check([0, 3, 2])
    manager.despawn_item(c.instance_id, current_tick=3)
    check([0, 3, -1])
    assert c not in bag.items(0, "bag", owner=None)


def test_bag_checks_instance_membership_even_when_id_looks_like_a_local_arena_row(manager: ItemManager) -> None:
    bag = manager.collections
    # World 1's first ID is in world 0's arena range, but the object is not.
    item = _spawn(manager, 1)
    assert 0 <= item.instance_id < manager.items_per_world and item.vfs_index == manager.items_per_world
    assert not bag.add(0, "bag", item, slot=None, owner=None)
    assert manager.worlds[1].active == {item.instance_id: item}
    assert manager.projected_slot(item) is None
    assert torch.all(bag.slots("bag", owner_group=None) == -1)
    assert bag.add(1, "bag", item, slot=None, owner=None)
    assert bag.get(1, "bag", 0, owner=None) is item
    assert manager.place_item(item.instance_id, (5, 5)) is item
    assert manager.projected_slot(item) == 0 and manager.spatial_origin(item) == (5, 5)
    assert manager.worlds[1].active[item.instance_id] is item


def test_cross_world_held_item_and_stale_instance_are_refused(manager: ItemManager) -> None:
    bag = manager.collections
    item = _spawn(manager, 0)
    assert manager.unplace(item.instance_id) is item
    assert not bag.add(1, "bag", item, slot=None, owner=None)
    assert bag.add(0, "bag", item, slot=None, owner=None)
    manager.reset_state(item_world_context(4, episode=1))
    replacement = _spawn(manager, 0)
    assert item.instance_id == replacement.instance_id
    assert not bag.add(0, "bag", item, slot=None, owner=None)
    assert manager.worlds[0].active == {0: replacement}
    assert bag.add(0, "bag", replacement, slot=None, owner=None)
    assert bag.get(0, "bag", 0, owner=None) is replacement


def test_restoring_a_foreign_id_is_refused_before_any_slot_changes(manager: ItemManager) -> None:
    bag = manager.collections
    item = _spawn(manager, 0)
    assert bag.add(0, "bag", item, slot=None, owner=None)
    before = bag.slots("bag", owner_group=None)
    published = bag.slots("bag", owner_group=None)
    published.fill_(-1)
    assert torch.equal(bag.slots("bag", owner_group=None), before)

    foreign = bag.snapshot()
    foreign._cells[1, 0] = foreign._cells[0, 0]
    foreign._cells[0, 0].fill_(-1)
    with pytest.raises(ValueError, match="Invalid reference"):
        bag.restore(foreign)
    assert torch.equal(bag.slots("bag", owner_group=None), before)

    duplicate = bag.snapshot()
    duplicate._cells[0, 1] = duplicate._cells[0, 0]
    with pytest.raises(ValueError, match="Duplicate"):
        bag.restore(duplicate)

    wrong_group = bag.snapshot()
    wrong_group._cells[0, 0, 1] = -1
    with pytest.raises(ValueError, match="Invalid reference"):
        bag.restore(wrong_group)
    assert torch.equal(bag.slots("bag", owner_group=None), before)
    valid = bag.snapshot()
    assert bag.remove(0, "bag", item, owner=None)
    bag.restore(valid)
    assert bag.get(0, "bag", 0, owner=None) is item


def test_negative_agent_index_does_not_wrap_to_another_world(manager: ItemManager) -> None:
    item = _spawn(manager, 3)
    with pytest.raises(IndexError):
        manager.collections.add(-1, "bag", item, slot=None, owner=None)
    assert torch.all(manager.collections.slots("bag", owner_group=None) == -1)
    assert manager.collections.add(3, "bag", item, slot=None, owner=None)
    with pytest.raises(IndexError):
        manager.collections.remove_at(-1, "bag", 0, owner=None)
    assert manager.collections.get(3, "bag", 0, owner=None) is item
