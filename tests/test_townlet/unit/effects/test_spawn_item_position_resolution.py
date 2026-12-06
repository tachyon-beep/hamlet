"""Test spawn_item position resolution with real ItemManager."""

import pytest
import torch

from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.config.items_config import (
    ItemInteractionsConfig,
    ItemsCatalogConfig,
    ItemTypeConfig,
)
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.schema import CommandNode, CommandType
from townlet.vfs.registry import VariableRegistry


class DummyEffectManager:
    def spawn_effect(self, *args, **kwargs):
        raise RuntimeError("spawn_effect not supported in DummyEffectManager")


def _catalog(item_types):
    return ItemsCatalogConfig(
        version="1.0",
        item_types=item_types,
        max_items_per_agent=3,
        max_items_in_world=10,
    )


def test_spawn_item_resolves_self_position():
    """spawn_item with position='self' should use self agent position."""
    # Create ItemManager with minimal catalog
    catalog = _catalog(
        [
            ItemTypeConfig(
                exclusive=True,
                id="health_potion",
                name="Health Potion",
                icon="🧪",
                tags=["consumable"],
                vfs_profile="consumable",
                duration=None,
                cooldown=None,
                interactions=ItemInteractionsConfig(
                    on_pickup=[],
                    on_use=[],
                    on_drop=[],
                ),
            )
        ]
    )

    item_manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(3),
        substrate=make_grid2d_substrate(),
        items_per_world=10,
        device="cpu",
        symbols=None,
        vfs_registry=None,
    )

    # Create agent positions tensor [batch=3, dims=2]
    agent_positions = torch.tensor(
        [
            [1.0, 2.0],  # Agent 0 at (1, 2)
            [5.0, 7.0],  # Agent 1 at (5, 7)
            [3.0, 4.0],  # Agent 2 at (3, 4)
        ]
    )

    # Create ExecutionContext with self_index=1
    context = ExecutionContext(
        bars={"energy": torch.tensor([1.0, 1.0, 1.0])},
        vfs_registry=None,
        self_index=1,  # Agent 1
        target_index=None,
        item_manager=item_manager,
        effect_manager=DummyEffectManager(),
        agent_positions=agent_positions,
        current_tick=0,
    )

    # Create spawn_item command with position="self"
    command = CommandNode(
        type=CommandType.SPAWN_ITEM,
        item_type="health_potion",
        position="self",
        quantity=1,
        initial_state=None,
    )

    executor = CommandExecutor()
    executor.execute(command, context)

    # Verify item spawned at agent 1's position
    # Spawned into agent 1's world (S1), at its position
    assert item_manager.items_in_world(0) == [] and item_manager.items_in_world(2) == []
    items = item_manager.items_in_world(1)
    assert len(items) == 1
    assert items[0].position == (5, 7)  # Agent 1's position (rounded)


def test_spawn_item_resolves_target_position():
    """spawn_item with position='target' should use target agent position."""
    catalog = _catalog(
        [
            ItemTypeConfig(
                exclusive=True,
                id="loot_drop",
                name="Loot Drop",
                icon="🎁",
                tags=["loot"],
                vfs_profile="loot",
                duration=100,
                cooldown=None,
                interactions=ItemInteractionsConfig(
                    on_pickup=[],
                    on_use=[],
                    on_drop=[],
                ),
            )
        ]
    )

    item_manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(3),
        substrate=make_grid2d_substrate(),
        items_per_world=10,
        device="cpu",
        symbols=None,
        vfs_registry=None,
    )

    agent_positions = torch.tensor(
        [
            [1.0, 2.0],
            [5.0, 7.0],
            [3.0, 4.0],
        ]
    )

    context = ExecutionContext(
        bars={"energy": torch.tensor([1.0, 1.0, 1.0])},
        vfs_registry=None,
        self_index=0,
        target_index=2,  # Target agent 2
        item_manager=item_manager,
        effect_manager=DummyEffectManager(),
        agent_positions=agent_positions,
        current_tick=0,
    )

    command = CommandNode(
        type=CommandType.SPAWN_ITEM,
        item_type="loot_drop",
        position="target",
        quantity=1,
        initial_state=None,
    )

    executor = CommandExecutor()
    executor.execute(command, context)

    # The context addresses agent 2 (its target), so the item lives in world 2
    items = item_manager.items_in_world(2)
    assert len(items) == 1
    assert items[0].position == (3, 4)  # Target agent position


def test_spawn_item_with_explicit_position():
    """spawn_item with explicit coordinates should use those coords."""
    catalog = _catalog(
        [
            ItemTypeConfig(
                exclusive=True,
                id="treasure",
                name="Treasure",
                icon="💰",
                tags=["loot"],
                vfs_profile="rare",
                duration=None,
                cooldown=None,
                interactions=ItemInteractionsConfig(
                    on_pickup=[],
                    on_use=[],
                    on_drop=[],
                ),
            )
        ]
    )

    item_manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(),
        items_per_world=10,
        device="cpu",
        symbols=None,
        vfs_registry=None,
    )

    context = ExecutionContext(
        bars={"energy": torch.tensor([1.0])},
        vfs_registry=None,
        self_index=0,
        target_index=None,
        item_manager=item_manager,
        effect_manager=DummyEffectManager(),
        agent_positions=torch.tensor([[1.0, 2.0]]),
        current_tick=0,
    )

    # Explicit coordinates
    command = CommandNode(
        type=CommandType.SPAWN_ITEM,
        item_type="treasure",
        position=[10, 15],  # Explicit (x, y)
        quantity=1,
        initial_state=None,
    )

    executor = CommandExecutor()
    executor.execute(command, context)

    items = item_manager.items_in_world(0)
    assert len(items) == 1
    assert items[0].position == (10, 15)


def test_spawn_item_with_initial_state():
    """spawn_item should pass initial_state to ItemManager."""
    from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable

    # Create VFS registry using compiled item profiles.
    item_profiles = {
        "weapon": CompiledItemProfile(
            profile_name="weapon",
            variables=[
                CompiledVariable(
                    readable_by=("engine", "agent"),
                    writable_by=("engine",),
                    name="durability",
                    lifetime="episode",
                    type="float",
                    expression=None,
                    ast=None,
                    initial_value=100.0,
                    result_type="float",
                    exposed_to=("agent",),
                )
            ],
        )
    }

    vfs_registry = VariableRegistry(
        variables=[],
        num_agents=1,
        items_per_world=10,
        device="cpu",
        item_profiles=item_profiles,
    )

    catalog = _catalog(
        [
            ItemTypeConfig(
                exclusive=True,
                id="damaged_sword",
                name="Damaged Sword",
                icon="🗡️",
                tags=["weapon"],
                vfs_profile="weapon",
                duration=None,
                cooldown=None,
                interactions=ItemInteractionsConfig(
                    on_pickup=[],
                    on_use=[],
                    on_drop=[],
                ),
            )
        ]
    )

    item_manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(vfs_registry.num_worlds),
        substrate=make_grid2d_substrate(),
        items_per_world=10,
        device="cpu",
        symbols=None,
        vfs_registry=vfs_registry,
    )

    context = ExecutionContext(
        bars={"energy": torch.tensor([1.0])},
        vfs_registry=vfs_registry,
        self_index=0,
        target_index=None,
        item_manager=item_manager,
        effect_manager=DummyEffectManager(),
        agent_positions=torch.tensor([[5.0, 5.0]]),
        current_tick=0,
    )

    command = CommandNode(
        type=CommandType.SPAWN_ITEM,
        item_type="damaged_sword",
        position="self",
        quantity=1,
        initial_state={"durability": 25.0},  # Damaged item
    )

    executor = CommandExecutor()
    executor.execute(command, context)

    items = item_manager.items_in_world(0)
    assert len(items) == 1

    # Verify custom initial_state applied
    item = items[0]
    durability = vfs_registry.read_item(item.vfs_profile, "durability", item.vfs_index, reader="engine")
    assert durability == 25.0


def test_spawn_item_random_fails_when_blocked():
    """spawn_item with position='random' should fail when no free cell after retries."""
    catalog = _catalog(
        [
            ItemTypeConfig(
                exclusive=True,
                id="blocked_item",
                name="Blocked Item",
                icon="🚫",
                tags=["blocked"],
                vfs_profile="loot",
                duration=None,
                cooldown=None,
                interactions=ItemInteractionsConfig(on_pickup=[], on_use=[], on_drop=[]),
            )
        ]
    )

    item_manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(),
        items_per_world=20,
        device="cpu",
        symbols=None,
        vfs_registry=None,
    )

    # Occupy every cell a unit step from origin (0,0) can reach on the clamped grid
    for idx, pos in enumerate([(x, y) for x in (0, 1) for y in (0, 1)]):
        item_manager.worlds[0].position_index[pos] = {idx}

    agent_positions = torch.tensor([[0.0, 0.0]])
    context = ExecutionContext(
        bars={"energy": torch.tensor([1.0])},
        vfs_registry=None,
        self_index=0,
        target_index=None,
        item_manager=item_manager,
        effect_manager=DummyEffectManager(),
        agent_positions=agent_positions,
        current_tick=0,
    )

    command = CommandNode(
        type=CommandType.SPAWN_ITEM,
        item_type="blocked_item",
        position="random",
        quantity=1,
        initial_state=None,
    )

    executor = CommandExecutor()
    with pytest.raises(RuntimeError):
        executor.execute(command, context)
