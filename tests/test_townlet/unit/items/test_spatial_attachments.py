"""A live object's spatial parent is independent of its membership and projection."""

from dataclasses import replace

import torch

from tests.test_townlet.helpers.item_catalog import COLLECTION_WORLDS, collection_manager
from townlet.effects.admission import _ItemSpawnState
from townlet.items.instance import ItemInstance
from townlet.items.manager import ItemManager
from townlet.vfs.collections import CollectionSpec


def _manager() -> ItemManager:
    return collection_manager(
        specs=(
            CollectionSpec("reader", "agent", "selected", 2, ("box",)),
            CollectionSpec("reader", "agent", "watchlist", 2, ("box",)),
        ),
        projection="selected",
    )


def _spawn(manager: ItemManager, kind: str, world: int = 1) -> ItemInstance:
    item = manager.spawn_item(world, kind, (2, 3), current_tick=0)
    assert item is not None
    return item


def test_attachment_changes_only_the_spatial_origin() -> None:
    manager = _manager()
    item = _spawn(manager, "box")
    here = torch.tensor([2, 3])
    assert manager.collections.add(1, "selected", item, slot=1, owner=None)
    assert manager.spatial_origin(item) == (2, 3)
    assert manager.items_at(1, here) == [item]
    assert manager.attach_item(item.instance_id, index=1, is_item=False) is item
    assert manager.spatial_origin(item) == 1 and item.position == (2, 3)
    assert manager.projected_slot(item) == 1
    assert not manager.is_placed(item) and manager.items_at(1, here) == []
    assert manager.worlds[1].position_index == {}
    assert manager.collections.remove(1, "selected", item, owner=None)
    assert manager.collections.add(1, "watchlist", item, slot=0, owner=None)
    assert manager.projected_slot(item) is None and manager.spatial_origin(item) == 1
    assert manager.unplace(item.instance_id) is item
    assert manager.spatial_origin(item) is None
    assert manager.attach_item(item.instance_id, index=1, is_item=False) is item
    assert manager.place_item(item.instance_id, (4, 5)) is item
    assert manager.spatial_origin(item) == (4, 5)
    assert manager.collections.items(1, "watchlist", owner=None) == (item,)
    assert not manager.worlds[1].attachments


def test_chains_follow_parent_motion_and_reject_cycles_without_mutation() -> None:
    manager = _manager()
    child, parent, root = _spawn(manager, "box"), _spawn(manager, "binder"), _spawn(manager, "binder")
    assert manager.attach_item(child.instance_id, index=parent.vfs_index, is_item=True) is child
    assert manager.attach_item(parent.instance_id, index=root.vfs_index, is_item=True) is parent
    assert manager.spatial_origin(child) == (2, 3)
    assert manager.attach_item(root.instance_id, index=child.vfs_index, is_item=True) is None
    assert manager.attach_item(root.instance_id, index=root.vfs_index, is_item=True) is None
    assert manager.items_at(1, torch.tensor([2, 3])) == [root]
    manager.place_item(root.instance_id, (4, 4))
    assert manager.spatial_origin(child) == (4, 4)
    manager.unplace(root.instance_id)
    assert manager.spatial_origin(child) is None
    assert manager.attach_item(root.instance_id, index=1, is_item=False) is root
    assert manager.spatial_origin(child) == 1
    assert manager.attach_item(parent.instance_id, index=child.vfs_index, is_item=True) is None
    assert manager.spatial_origin(parent) == 1
    manager.place_item(parent.instance_id, (1, 2))
    assert manager.spatial_origin(child) == (1, 2)
    assert manager.spatial_origin(root) == 1


def test_foreign_missing_and_stale_parents_cannot_capture_a_live_child() -> None:
    manager = _manager()
    child, other = _spawn(manager, "box"), _spawn(manager, "binder", world=0)
    assert manager.attach_item(child.instance_id, index=1, is_item=False) is child
    for index, is_item in [(other.vfs_index, True), (0, False), (-1, False), (2, False), (-1, True), (15, True), (16, True)]:
        assert manager.attach_item(child.instance_id, index=index, is_item=is_item) is None
        assert manager.spatial_origin(child) == 1
    assert manager.attach_item(-1, index=1, is_item=False) is None
    assert manager.spatial_origin(replace(child)) is None
    assert manager.spatial_origin(other) == (2, 3)
    manager.reset_state(replace(COLLECTION_WORLDS, world_episode_seqs=(1, 1)))
    replacement = _spawn(manager, "box")
    assert replacement.instance_id == child.instance_id and replacement.vfs_index == child.vfs_index
    assert manager.spatial_origin(child) is None
    assert manager.spatial_origin(replacement) == (2, 3)
    assert not manager.worlds[1].attachments


def test_expired_parents_detach_children_without_rebinding_reused_rows_or_deleting_contents() -> None:
    manager = _manager()
    child, parent, root = _spawn(manager, "box"), _spawn(manager, "binder"), _spawn(manager, "pass")
    assert manager.collections.add(1, "selected", child, slot=0, owner=None)
    assert manager.attach_item(child.instance_id, index=parent.vfs_index, is_item=True)
    assert manager.attach_item(parent.instance_id, index=root.vfs_index, is_item=True)
    assert manager.attach_item(root.instance_id, index=1, is_item=False)
    for tick in (1, 2):
        manager.tick(tick, live=torch.tensor([False, True]))
    assert manager.spatial_origin(child) is manager.spatial_origin(parent) is None
    assert manager.items_in_world(1) == [child, parent]
    assert manager.projected_slot(child) == 0
    replacement = _spawn(manager, "binder")
    assert replacement.vfs_index == root.vfs_index
    assert manager.spatial_origin(parent) is None and manager.spatial_origin(child) is None
    manager.place_item(parent.instance_id, (4, 3))
    assert manager.spatial_origin(child) == (4, 3)


def test_admission_restores_attachment_graph_and_placement_after_reparenting_and_row_reuse() -> None:
    manager = _manager()
    child, parent, ground = _spawn(manager, "box"), _spawn(manager, "binder"), _spawn(manager, "binder")
    assert manager.attach_item(child.instance_id, index=parent.vfs_index, is_item=True)
    assert manager.attach_item(parent.instance_id, index=1, is_item=False)
    links = manager.worlds[1].attachments
    snapshot = _ItemSpawnState.capture(manager)
    assert manager.attach_item(ground.instance_id, index=child.vfs_index, is_item=True)
    manager.despawn_item(parent.instance_id, current_tick=0)
    replacement = _spawn(manager, "binder")
    assert replacement.vfs_index == parent.vfs_index
    assert manager.attach_item(child.instance_id, index=replacement.vfs_index, is_item=True)
    manager.place_item(replacement.instance_id, (7, 6))
    assert manager.spatial_origin(ground) == (7, 6)
    snapshot.restore()
    assert manager.worlds[1].attachments is links
    assert manager.spatial_origin(ground) == (2, 3)
    assert manager.spatial_origin(parent) == manager.spatial_origin(child) == 1
    assert manager.spatial_origin(replacement) is None
    manager.place_item(parent.instance_id, (5, 5))
    assert manager.spatial_origin(child) == (5, 5)
