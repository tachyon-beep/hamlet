"""Tests for item lifecycle and persistence."""

from pathlib import Path

import torch

from tests.test_townlet._fixtures.declaration_docs import yaml_document
from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.config.items_config import ItemsCatalogConfig


def test_item_preserves_identity_when_lifted_and_placed():
    """Items retain instance_id and VFS state when lifted/placed."""
    config_path = Path("configs/test/items_smoke/items.yaml")
    catalog = ItemsCatalogConfig.model_validate(yaml_document(config_path)["items"])

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(),
        items_per_world=10,
        device="cpu",
    )

    # Spawn apple at (2, 2)
    item = manager.spawn_item(0, "apple", position=(2, 2), current_tick=0)
    assert item is not None
    original_id = item.instance_id

    # Lift item (pickup) - moves to held_items
    manager.lift_item(original_id)

    # Verify NOT in active_items
    assert original_id not in manager.worlds[0].active

    # Verify IN held_items
    assert original_id in manager.worlds[0].held
    held_item = manager.worlds[0].held[original_id]
    assert held_item.instance_id == original_id
    assert held_item.item_type == "apple"

    # Place item back at (5, 5) (drop)
    manager.place_item(original_id, position=(5, 5))

    # Verify back in active_items with SAME ID
    assert original_id in manager.worlds[0].active
    placed_item = manager.worlds[0].active[original_id]
    assert placed_item.instance_id == original_id
    assert placed_item.position == (5, 5)

    # Verify NOT in held_items
    assert original_id not in manager.worlds[0].held


def test_held_items_continue_ticking():
    """Items in inventory continue to age/spoil."""
    config_path = Path("configs/test/items_smoke/items.yaml")
    catalog = ItemsCatalogConfig.model_validate(yaml_document(config_path)["items"])

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(),
        items_per_world=10,
        device="cpu",
    )

    # Spawn medkit with duration=100 (unlike apple which is permanent)
    item = manager.spawn_item(0, "medkit", position=(0, 0), current_tick=0)
    initial_duration = item.duration_remaining
    manager.lift_item(item.instance_id)

    # Tick 50 times
    for tick in range(1, 51):
        manager.tick(tick, live=torch.ones(manager.num_worlds, dtype=torch.bool))

    # Verify item aged (duration_remaining decreased)
    held_item = manager.worlds[0].held[item.instance_id]
    assert held_item.duration_remaining == initial_duration - 50, "Held items must age"
