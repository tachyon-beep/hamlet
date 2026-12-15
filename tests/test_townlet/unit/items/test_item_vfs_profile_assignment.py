"""Tests for ItemManager VFS profile assignment."""

import torch

from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.config.items_config import (
    ItemInteractionsConfig,
    ItemsCatalogConfig,
    ItemTypeConfig,
)
from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable
from townlet.vfs.registry import VariableRegistry


def _catalog(item_types):
    return ItemsCatalogConfig(
        version="1.0",
        item_types=item_types,
        max_items_per_agent=3,
        max_items_in_world=10,
    )


def test_item_manager_assigns_vfs_profile_on_spawn():
    """ItemManager should assign item_profile from item type on spawn."""
    # Setup: Catalog with item types that have item_profile
    catalog = _catalog(
        [
            ItemTypeConfig(
                exclusive=True,
                id="apple",
                name="Apple",
                icon="🍎",
                item_profile="food_stats",
                duration=None,
                cooldown=None,
                interactions=ItemInteractionsConfig(
                    local_commands=[],
                    inventory_commands=[],
                    on_pickup=[],
                    on_use=[],
                    on_drop=[],
                ),
            ),
            ItemTypeConfig(
                exclusive=True,
                id="sword",
                name="Sword",
                icon="🗡️",
                item_profile="weapon_stats",
                duration=None,
                cooldown=None,
                interactions=ItemInteractionsConfig(
                    local_commands=[],
                    inventory_commands=[],
                    on_pickup=[],
                    on_use=[],
                    on_drop=[],
                ),
            ),
        ]
    )

    # Create compiled item profiles
    food_profile = CompiledItemProfile(
        profile_name="food_stats",
        variables=[
            CompiledVariable(
                bounds=None,
                readable_by=("engine", "agent"),
                writable_by=("engine",),
                name="calories",
                lifetime="episode",
                type="float",
                ast=None,
                initial_value=100,
                result_type="int",
                exposed_to=("agent",),
            ),
            CompiledVariable(
                bounds=None,
                readable_by=("engine", "agent"),
                writable_by=("engine",),
                name="freshness",
                lifetime="episode",
                type="float",
                ast=None,
                initial_value=1.0,
                result_type="float",
                exposed_to=("agent",),
            ),
        ],
    )

    weapon_profile = CompiledItemProfile(
        profile_name="weapon_stats",
        variables=[
            CompiledVariable(
                bounds=None,
                readable_by=("engine", "agent"),
                writable_by=("engine",),
                name="damage",
                lifetime="episode",
                type="float",
                ast=None,
                initial_value=50,
                result_type="int",
                exposed_to=("agent",),
            ),
            CompiledVariable(
                bounds=None,
                readable_by=("engine", "agent"),
                writable_by=("engine",),
                name="durability",
                lifetime="episode",
                type="float",
                ast=None,
                initial_value=1.0,
                result_type="float",
                exposed_to=("agent",),
            ),
        ],
    )

    item_profiles = {"food_stats": food_profile, "weapon_stats": weapon_profile}

    # Create registry with item profiles
    registry = VariableRegistry(
        variables=[],
        num_agents=1,
        items_per_world=10,
        device=torch.device("cpu"),
        item_profiles=item_profiles,
    )

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(registry.num_worlds),
        substrate=make_grid2d_substrate(),
        items_per_world=10,
        device=torch.device("cpu"),
        symbols=None,
        vfs_registry=registry,
    )

    # Exercise: Spawn an apple
    apple_instance = manager.spawn_item(
        0,
        item_type="apple",
        position=(0, 0),
        current_tick=0,
    )

    # Verify: Instance has item_profile assigned
    assert apple_instance is not None
    assert hasattr(apple_instance, "item_profile")
    assert apple_instance.item_profile == "food_stats"

    # Exercise: Spawn a sword
    sword_instance = manager.spawn_item(
        0,
        item_type="sword",
        position=(1, 1),
        current_tick=0,
    )

    # Verify: Different profile assigned
    assert sword_instance is not None
    assert hasattr(sword_instance, "item_profile")
    assert sword_instance.item_profile == "weapon_stats"


def test_item_manager_preserves_vfs_profile_across_operations():
    """VFS profile should be preserved when item is lifted/placed."""
    # Setup
    catalog = _catalog(
        [
            ItemTypeConfig(
                exclusive=True,
                id="potion",
                name="Potion",
                icon="🧪",
                item_profile="consumable_stats",
                duration=None,
                cooldown=None,
                interactions=ItemInteractionsConfig(
                    local_commands=[],
                    inventory_commands=[],
                    on_pickup=[],
                    on_use=[],
                    on_drop=[],
                ),
            )
        ]
    )

    # Create compiled item profiles
    consumable_profile = CompiledItemProfile(
        profile_name="consumable_stats",
        variables=[
            CompiledVariable(
                bounds=None,
                readable_by=("engine", "agent"),
                writable_by=("engine",),
                name="charges",
                lifetime="episode",
                type="float",
                ast=None,
                initial_value=3,
                result_type="int",
                exposed_to=("agent",),
            ),
            CompiledVariable(
                bounds=None,
                readable_by=("engine", "agent"),
                writable_by=("engine",),
                name="potency",
                lifetime="episode",
                type="float",
                ast=None,
                initial_value=1.0,
                result_type="float",
                exposed_to=("agent",),
            ),
        ],
    )

    item_profiles = {"consumable_stats": consumable_profile}

    registry = VariableRegistry(
        variables=[],
        num_agents=1,
        items_per_world=10,
        device=torch.device("cpu"),
        item_profiles=item_profiles,
    )

    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(registry.num_worlds),
        substrate=make_grid2d_substrate(),
        items_per_world=10,
        device=torch.device("cpu"),
        symbols=None,
        vfs_registry=registry,
    )

    # Spawn item
    item = manager.spawn_item(
        0,
        item_type="potion",
        position=(2, 3),
        current_tick=0,
    )

    assert item is not None
    original_profile = item.item_profile
    assert original_profile == "consumable_stats"

    # Lift item (pickup)
    lifted = manager.lift_item(item.instance_id)
    assert lifted is not None
    assert lifted.item_profile == original_profile

    # Place item (drop)
    placed = manager.place_item(item.instance_id, position=(4, 5))
    assert placed is not None
    assert placed.item_profile == original_profile
