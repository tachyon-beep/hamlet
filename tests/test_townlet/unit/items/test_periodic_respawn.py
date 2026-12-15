"""Tests for periodic item respawning."""

from pathlib import Path

import torch

from tests.test_townlet._fixtures.declaration_docs import yaml_document
from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.config.items_config import ItemsAppearanceConfig, ItemsCatalogConfig


def test_respawn_timer_initialized_on_despawn():
    """When an item has a periodic schedule, despawning sets its respawn timer."""
    config_path = Path("configs/test/items_smoke/items.yaml")
    catalog = ItemsCatalogConfig.model_validate(yaml_document(config_path)["items"])

    # Load appearance config with a periodic schedule.
    appearance_config = ItemsAppearanceConfig(
        version="1.0",
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "max_total": None,
                "when": None,
                "schedule": {"type": "periodic", "period": 100},
            }
        ],
    )

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=7, height=7),
        items_per_world=10,
        device="cpu",
    )

    # Set appearance config
    manager.set_appearance_config(appearance_config)

    # Spawn apple
    item = manager.spawn_item(0, "apple", position=(0, 0), current_tick=0)
    assert item is not None

    # Despawn it (item expires)
    manager.despawn_item(item.instance_id, current_tick=50)

    # Verify respawn timer set
    assert "apple" in manager.worlds[0].respawn_timers
    assert manager.worlds[0].respawn_timers["apple"] == 50 + 100  # current_tick + schedule period


def test_respawn_timer_not_set_without_periodic_schedule():
    """Items without a periodic schedule don't get respawn timers."""
    config_path = Path("configs/test/items_smoke/items.yaml")
    catalog = ItemsCatalogConfig.model_validate(yaml_document(config_path)["items"])

    appearance_config = ItemsAppearanceConfig(
        version="1.0",
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "max_total": None,
                "when": None,
                "schedule": None,  # No periodic respawn
            }
        ],
    )

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=7, height=7),
        items_per_world=10,
        device="cpu",
    )

    manager.set_appearance_config(appearance_config)

    # Spawn and despawn
    item = manager.spawn_item(0, "apple", position=(0, 0), current_tick=0)
    manager.despawn_item(item.instance_id, current_tick=50)

    # No respawn timer
    assert "apple" not in manager.worlds[0].respawn_timers


def test_process_respawns_spawns_item_when_timer_expires():
    """process_respawns spawns item when timer expires."""
    config_path = Path("configs/test/items_smoke/items.yaml")
    catalog = ItemsCatalogConfig.model_validate(yaml_document(config_path)["items"])

    appearance_config = ItemsAppearanceConfig(
        version="1.0",
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "max_total": None,
                "when": None,
                "schedule": {"type": "periodic", "period": 100},
            }
        ],
    )

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=7, height=7),
        items_per_world=10,
        device="cpu",
    )

    manager.set_appearance_config(appearance_config)

    # Spawn and despawn apple at tick 0
    item = manager.spawn_item(0, "apple", position=(0, 0), current_tick=0)
    manager.despawn_item(item.instance_id, current_tick=0)

    # Timer should be at tick 100
    assert manager.worlds[0].respawn_timers["apple"] == 100

    # Process respawns at tick 99 (not yet)
    manager.process_respawns(current_tick=99, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    assert len(manager.worlds[0].active) == 0

    # Process respawns at tick 100 (timer expires)
    manager.process_respawns(current_tick=100, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    assert len(manager.worlds[0].active) == 1

    # Verify apple spawned
    spawned_items = list(manager.worlds[0].active.values())
    assert spawned_items[0].item_type == "apple"

    # Timer should be cleared
    assert "apple" not in manager.worlds[0].respawn_timers


def test_process_respawns_respects_max_items_capacity():
    """process_respawns doesn't spawn if at max capacity."""
    config_path = Path("configs/test/items_smoke/items.yaml")
    catalog = ItemsCatalogConfig.model_validate(yaml_document(config_path)["items"])

    appearance_config = ItemsAppearanceConfig(
        version="1.0",
        items=[
            {
                "item_type": "apple",
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "max_total": None,
                "when": None,
                "schedule": {"type": "periodic", "period": 10},
            }
        ],
    )

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=7, height=7),
        items_per_world=2,  # Small capacity
        device="cpu",
    )

    manager.set_appearance_config(appearance_config)

    # Fill manager to capacity with coins
    manager.spawn_item(0, "coin", position=(0, 0), current_tick=0)
    manager.spawn_item(0, "coin", position=(1, 1), current_tick=0)
    assert len(manager.worlds[0].active) == 2

    # Set respawn timer for apple
    manager.worlds[0].respawn_timers["apple"] = 10

    # Try to respawn apple
    manager.process_respawns(current_tick=10, live=torch.ones(manager.num_worlds, dtype=torch.bool))

    # Apple should NOT spawn (at capacity)
    assert len(manager.worlds[0].active) == 2  # Still just 2 coins

    # Timer should remain (will retry next tick)
    assert "apple" in manager.worlds[0].respawn_timers
