"""Tests for item VFS state initialization."""

import torch

from tests.test_townlet._fixtures.declaration_docs import yaml_document
from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.config.items_config import ItemsCatalogConfig
from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable
from townlet.vfs.registry import VariableRegistry


def test_spawn_item_initializes_vfs_state():
    """Spawning item should allocate VFS profile storage (profile-driven)."""
    # Create item profile with durability variable
    food_profile = CompiledItemProfile(
        profile_name="food",
        variables=[
            CompiledVariable(
                bounds=None,
                readable_by=("engine", "agent"),
                writable_by=("engine",),
                name="durability",
                lifetime="episode",
                type="float",
                ast=None,
                initial_value=100.0,
                result_type="float",
                exposed_to=("agent",),
            ),
        ],
    )

    # Create VFS registry with item profiles
    vfs_registry = VariableRegistry(
        variables=[],  # No agent-scoped variables
        num_agents=4,
        items_per_world=10,
        device=torch.device("cpu"),
        item_profiles={"food": food_profile},
    )

    # Create ItemManager with VFS registry
    catalog = ItemsCatalogConfig.model_validate(yaml_document("configs/test/items_smoke/items.yaml")["items"])
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(vfs_registry.num_worlds),
        substrate=make_grid2d_substrate(),
        items_per_world=10,
        device="cpu",
        symbols=None,  # Skip compilation - we're only testing VFS initialization
        vfs_registry=vfs_registry,
    )

    # Spawn item
    item = manager.spawn_item(0, "apple", (3, 4), current_tick=0)

    assert item is not None
    assert item.vfs_index == 0  # First VFS slot
    assert item.item_profile == "food"  # Profile from config

    # Verify VFS profile mapping was created during initialization
    assert "food" in vfs_registry.item_profile_map
    assert "durability" in vfs_registry.item_profile_map["food"]

    # Verify VFS tensor was allocated (unified storage)
    assert vfs_registry.item_vfs is not None
    assert vfs_registry.item_vfs.shape == (40, 1)  # (4 worlds x 10 rows per world, max_vars_across_profiles)


def test_despawn_item_does_not_clear_vfs_state():
    """Despawning item should free VFS slot but not clear profile storage."""
    # Create item profile with durability variable
    food_profile = CompiledItemProfile(
        profile_name="food",
        variables=[
            CompiledVariable(
                bounds=None,
                readable_by=("engine", "agent"),
                writable_by=("engine",),
                name="durability",
                lifetime="episode",
                type="float",
                ast=None,
                initial_value=100.0,
                result_type="float",
                exposed_to=("agent",),
            ),
        ],
    )

    # Create VFS registry with item profiles
    vfs_registry = VariableRegistry(
        variables=[],  # No agent-scoped variables
        num_agents=4,
        items_per_world=10,
        device=torch.device("cpu"),
        item_profiles={"food": food_profile},
    )

    catalog = ItemsCatalogConfig.model_validate(yaml_document("configs/test/items_smoke/items.yaml")["items"])
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(vfs_registry.num_worlds),
        substrate=make_grid2d_substrate(),
        items_per_world=10,
        device="cpu",
        symbols=None,  # Skip compilation - we're only testing VFS state persistence
        vfs_registry=vfs_registry,
    )

    # Spawn item
    item = manager.spawn_item(0, "apple", (3, 4), current_tick=0)
    assert item is not None
    vfs_index = item.vfs_index

    # Despawn
    manager.despawn_item(item.instance_id, current_tick=10)

    # VFS slot should be freed for reuse
    assert vfs_index in manager.worlds[0].free_rows

    # VFS profile mapping should still exist (not cleared on despawn)
    assert "food" in vfs_registry.item_profile_map
    assert "durability" in vfs_registry.item_profile_map["food"]

    # VFS tensor should still be allocated (batch storage persists)
    assert vfs_registry.item_vfs is not None
    assert vfs_registry.item_vfs.shape == (40, 1)  # (4 worlds x 10 rows per world, max_vars), unchanged
