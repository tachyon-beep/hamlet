"""World and item bindings in expression reads survive movement and row reuse."""

import pytest
import torch

from tests.test_townlet.helpers.item_catalog import collection_manager
from townlet.vfs.collection_reads import batch_collection_read, world_collection_read
from townlet.vfs.collections import CollectionSpec


@pytest.fixture
def manager():
    return collection_manager(
        specs=(
            CollectionSpec("sender", "agent", "outbox", 3, ("box", "pass")),
            CollectionSpec("Desk", "affordance", "inbox", 1, ("pass",)),
            CollectionSpec("box", "item", "contents", 2, ("pass",)),
            CollectionSpec("binder", "item", "contents", 1, ("pass",)),
        ),
        projection=None,
    )


def test_batch_and_command_see_the_same_live_slice(manager):
    batch = batch_collection_read(manager)
    command = world_collection_read(manager, world=1, item=None, self_item=None)
    assert batch is not None and command is not None
    east = manager.spawn_item(1, "pass", (0, 0), current_tick=0)
    west = manager.spawn_item(0, "box", (0, 0), current_tick=0)
    assert east is not None and west is not None
    assert manager.collections.add(0, "outbox", west, slot=2, owner=None)
    assert manager.collections.add(1, "Desk.inbox", east, slot=None, owner=None)
    for operation, path, argument, expected in (
        ("count", "outbox", None, [1, 0]),
        ("count", "outbox", "box", [1, 0]),
        ("count", "outbox", "pass", [0, 0]),
        ("count", "Desk.inbox", "pass", [0, 1]),
        ("capacity", "outbox", None, [3, 3]),
        ("capacity", "Desk.inbox", None, [1, 1]),
        ("occupied", "outbox", 2, [True, False]),
        ("occupied", "Desk.inbox", 0, [False, True]),
    ):
        actual = batch(operation, path, argument)
        assert actual.dtype == torch.tensor(expected).dtype
        assert actual.tolist() == expected
        assert torch.equal(command(operation, path, argument), actual[1:])
    assert manager.collections.remove(1, "Desk.inbox", east, owner=None)
    assert command("count", "Desk.inbox", None).tolist() == [0]
    assert batch("occupied", "Desk.inbox", 0).tolist() == [False, False]


def test_bound_membership_and_relative_owner_are_specific_to_the_instance(manager):
    first, second, other, ticket = (manager.spawn_item(1, kind, (0, 0), current_tick=0) for kind in ("box", "box", "binder", "pass"))
    assert first is not None and second is not None and other is not None and ticket is not None
    assert manager.collections.add(1, "outbox", first, slot=None, owner=None)
    assert manager.collections.add(1, "item.contents", ticket, owner=second, slot=1)
    read_first, read_second, read_other = (
        world_collection_read(manager, world=1, item=item, self_item=item) for item in (first, second, other)
    )
    assert read_first is not None and read_second is not None and read_other is not None
    assert read_first("contains", "outbox", "item").tolist() == [True]
    assert read_second("contains", "outbox", "item").tolist() == [False]
    assert read_other("contains", "outbox", "item").tolist() == [False]
    assert read_first("count", "item.contents", None).tolist() == [0]
    assert read_second("count", "item.contents", "pass").tolist() == [1]
    assert read_second("occupied", "item.contents", 1).tolist() == [True]
    assert read_second("capacity", "item.contents", None).tolist() == [2]
    assert read_other("capacity", "item.contents", None).tolist() == [1]

    manager.despawn_item(second.instance_id, 1)
    replacement = manager.spawn_item(1, "box", (0, 0), current_tick=1)
    assert replacement is not None and replacement.vfs_index == second.vfs_index
    assert manager.collections.add(1, "outbox", replacement, slot=None, owner=None)
    with pytest.raises(ValueError, match="live bound item"):
        read_second("contains", "outbox", "item")
    with pytest.raises(ValueError, match="live bound item"):
        read_second("count", "item.contents", None)


@pytest.mark.parametrize(
    "operation,path,argument",
    [("contains", "outbox", "item"), ("count", "item.contents", None), ("placed", "item", None), ("located", "item", None)],
)
def test_an_item_read_rejects_foreign_or_absent_bindings(manager, operation, path, argument):
    east = manager.spawn_item(1, "box", (0, 0), current_tick=0)
    assert east is not None and manager.collections.add(1, "outbox", east, slot=None, owner=None)
    for read in (
        batch_collection_read(manager),
        world_collection_read(manager, world=0, item=None, self_item=None),
        world_collection_read(manager, world=0, item=east, self_item=east),
    ):
        assert read is not None
        with pytest.raises(ValueError, match="bound item"):
            read(operation, path, argument)


def test_the_single_world_adapter_requires_a_valid_world_even_without_an_item(manager):
    for world in (-1, 2, True):
        with pytest.raises(ValueError, match="world"):
            world_collection_read(manager, world=world, item=None, self_item=None)


def test_a_foreign_candidate_cannot_evaluate_even_a_static_collection_condition(manager):
    east = manager.spawn_item(1, "pass", (0, 0), current_tick=0)
    assert east is not None and manager.collections.add(1, "Desk.inbox", east, slot=None, owner=None)
    read = world_collection_read(manager, world=0, item=east, self_item=east)
    assert read is not None
    with pytest.raises(ValueError, match="bound item in world 0"):
        read("count", "Desk.inbox", None)


def test_missing_manager_cannot_supply_a_read_service():
    assert batch_collection_read(None) is None
    assert world_collection_read(None, world=0, item=None, self_item=None) is None


def test_placement_operands_follow_the_current_live_candidate_and_ignore_membership(manager):
    candidate = manager.spawn_item(1, "box", (2, 3), current_tick=0)
    owner = manager.spawn_item(1, "binder", (2, 3), current_tick=0)
    assert candidate is not None and owner is not None
    read = world_collection_read(manager, world=1, item=candidate, self_item=owner)
    assert read is not None

    def locations():
        return read("placed", "item", None).tolist(), read("located", "item", None).tolist()

    assert locations() == ([True], [True])
    assert manager.collections.add(1, "outbox", candidate, slot=None, owner=None)
    assert locations() == ([True], [True])
    assert manager.unplace(candidate.instance_id) is candidate
    assert locations() == ([False], [False])
    assert manager.attach_item(candidate.instance_id, index=owner.vfs_index, is_item=True) is candidate
    assert locations() == ([False], [True])
    assert manager.unplace(owner.instance_id) is owner
    assert locations() == ([False], [False])
    assert manager.attach_item(owner.instance_id, index=1, is_item=False) is owner
    assert locations() == ([False], [True])
    assert manager.collections.remove(1, "outbox", candidate, owner=None)
    assert locations() == ([False], [True])
    manager.despawn_item(candidate.instance_id, 1)
    replacement = manager.spawn_item(1, "box", (2, 3), current_tick=1)
    assert replacement is not None and replacement.vfs_index == candidate.vfs_index
    for operation in ("placed", "located"):
        with pytest.raises(ValueError, match="live bound item"):
            read(operation, "item", None)


def test_an_attachment_to_world_zero_has_an_origin(manager):
    candidate = manager.spawn_item(0, "box", (0, 0), current_tick=0)
    assert candidate is not None
    assert manager.attach_item(candidate.instance_id, index=0, is_item=False) is candidate
    read = world_collection_read(manager, world=0, item=candidate, self_item=candidate)
    assert read is not None
    assert read("located", "item", None).tolist() == [True]
    assert read("placed", "item", None).tolist() == [False]


def test_a_loop_reads_its_original_owner_and_its_current_target_independently(manager):
    box = manager.spawn_item(1, "box", (0, 0), current_tick=0)
    ticket = manager.spawn_item(1, "pass", (0, 0), current_tick=0)
    assert box is not None and ticket is not None
    assert manager.collections.add(1, "item.contents", ticket, owner=box, slot=None)
    assert manager.collections.add(1, "outbox", ticket, slot=None, owner=None)
    read = world_collection_read(manager, world=1, item=ticket, self_item=box)
    assert read is not None
    assert read("contains", "self.contents", "item").tolist() == [True]
    assert read("count", "self.contents", "pass").tolist() == [1]
    with pytest.raises(ValueError, match="Unknown collection"):
        read("count", "item.contents", None)
    manager.despawn_item(box.instance_id, 1)
    replacement = manager.spawn_item(1, "box", (0, 0), current_tick=1)
    assert replacement is not None and replacement.vfs_index == box.vfs_index
    with pytest.raises(ValueError, match="live owner"):
        read("count", "self.contents", None)
    assert read("contains", "outbox", "item").tolist() == [True]
    with pytest.raises(ValueError, match="live owner"):
        world_collection_read(manager, world=0, item=None, self_item=replacement)("capacity", "self.contents", None)
