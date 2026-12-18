"""Tests for profile-driven item VFS storage."""

import pytest
import torch

from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable
from townlet.vfs.registry import VariableRegistry


def test_registry_initializes_item_storage_from_profiles():
    """VariableRegistry should allocate item VFS storage from compiled profiles."""
    # Setup: Create compiled item profiles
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

    # Exercise: Initialize registry with profiles
    registry = VariableRegistry(
        variables=[],  # No global/agent vars for this test
        num_agents=4,
        device=torch.device("cpu"),
        items_per_world=10,
        item_profiles=item_profiles,  # NEW parameter
    )

    # Verify: Profile map exists
    assert hasattr(registry, "item_profile_map")
    assert "food_stats" in registry.item_profile_map
    assert "weapon_stats" in registry.item_profile_map

    # Verify: Map contains variable indices
    assert "calories" in registry.item_profile_map["food_stats"]
    assert "freshness" in registry.item_profile_map["food_stats"]
    assert registry.item_profile_map["food_stats"]["calories"] == 0
    assert registry.item_profile_map["food_stats"]["freshness"] == 1


def test_registry_item_storage_has_correct_shape():
    """Item VFS storage should have shape [max_items, max_profile_vars]."""
    # Setup: Profiles with different variable counts
    profile1 = CompiledItemProfile(
        profile_name="profile1",
        variables=[
            CompiledVariable(
                bounds=None,
                readable_by=("engine", "agent"),
                writable_by=("engine",),
                name="var1",
                lifetime="episode",
                type="float",
                ast=None,
                initial_value=0,
                result_type="int",
                exposed_to=("agent",),
            ),
            CompiledVariable(
                bounds=None,
                readable_by=("engine", "agent"),
                writable_by=("engine",),
                name="var2",
                lifetime="episode",
                type="float",
                ast=None,
                initial_value=0,
                result_type="int",
                exposed_to=("agent",),
            ),
        ],
    )

    profile2 = CompiledItemProfile(
        profile_name="profile2",
        variables=[
            CompiledVariable(
                bounds=None,
                readable_by=("engine", "agent"),
                writable_by=("engine",),
                name="var1",
                lifetime="episode",
                type="float",
                ast=None,
                initial_value=0,
                result_type="int",
                exposed_to=("agent",),
            ),
        ],
    )

    # Exercise
    registry = VariableRegistry(
        variables=[],
        num_agents=4,
        device=torch.device("cpu"),
        items_per_world=10,
        item_profiles={"profile1": profile1, "profile2": profile2},
    )

    # Verify: Storage tensor shape
    # Shape should be [num_worlds * items_per_world, max_vars_across_all_profiles]
    assert registry.item_vfs is not None
    assert registry.item_vfs.shape == (40, 2)  # 4 worlds x 10 rows, 2 vars (max across profiles)
    assert registry.max_items == 40
    assert [registry.item_world(row) for row in (0, 9, 10, 39)] == [0, 0, 1, 3]


@pytest.mark.parametrize("item_profiles", [None, {}], ids=["none", "empty"])
def test_registry_refuses_an_item_arena_without_item_profiles(item_profiles):
    """Arena rows need a profile to give their columns a meaning."""
    with pytest.raises(ValueError, match=r"Item VFS requested \(max_items>0\) but no item_profiles were provided\."):
        VariableRegistry(variables=[], num_agents=2, device=torch.device("cpu"), items_per_world=3, item_profiles=item_profiles)
