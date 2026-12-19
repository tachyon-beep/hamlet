"""Tests for item lifecycle and persistence."""

import torch

from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.helpers.item_catalog import smoke_item_catalog
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate


def test_item_preserves_identity_when_lifted_and_placed():
    """Items retain instance_id and VFS state when lifted/placed."""
    catalog = smoke_item_catalog()

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(),
        items_per_world=catalog.arena_capacity,
        device="cpu",
    )

    # Spawn apple at (2, 2)
    item = manager.spawn_item(0, "apple", position=(2, 2), current_tick=0)
    assert item is not None
    original_id = item.instance_id

    assert manager.unplace(original_id) is item
    assert original_id not in manager.worlds[0].active
    assert manager.worlds[0].by_row[item.vfs_index] is item
    assert manager.spatial_origin(item) is None
    assert manager.place_item(original_id, position=(5, 5)) is item
    assert manager.worlds[0].active[original_id] is item
    assert item.position == (5, 5)
    assert manager.worlds[0].by_row[item.vfs_index] is item


def test_held_items_continue_ticking():
    """Items in inventory continue to age/spoil."""
    catalog = smoke_item_catalog()

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(),
        items_per_world=catalog.arena_capacity,
        device="cpu",
    )

    # Spawn medkit with duration=100 (unlike apple which is permanent)
    item = manager.spawn_item(0, "medkit", position=(0, 0), current_tick=0)
    initial_duration = item.duration_remaining
    assert manager.collections.add(0, "bag", item, slot=None, owner=None)
    assert manager.unplace(item.instance_id) is item

    # Tick 50 times
    for tick in range(1, 51):
        manager.tick(tick, live=torch.ones(manager.num_worlds, dtype=torch.bool))

    # Verify item aged (duration_remaining decreased)
    assert manager.collections.get(0, "bag", 0, owner=None) is item
    assert item.duration_remaining == initial_duration - 50
