"""End-to-end integration test for spawn_item with real ItemManager."""

import torch

from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.config.items_config import (
    ItemInteractionsConfig,
    ItemsCatalogConfig,
    ItemTypeConfig,
)
from townlet.effects.catalog import CompiledEffect, EffectCatalog
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.manager import EffectManager
from townlet.effects.scheduler import Scheduler
from townlet.effects.schema import CommandNode, CommandType
from townlet.effects.streams import CommandStreams
from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable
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


def test_effect_on_despawn_spawns_item_with_real_itemmanager():
    """Effect on_despawn should spawn item using real ItemManager."""
    # Create VFS registry with compiled item profiles (no legacy item variables)
    item_profiles = {
        "currency": CompiledItemProfile(profile_name="currency", variables=[]),
        "treasure": CompiledItemProfile(
            profile_name="treasure",
            variables=[
                CompiledVariable(
                    bounds=None,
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
                ),
                CompiledVariable(
                    bounds=None,
                    readable_by=("engine", "agent"),
                    writable_by=("engine",),
                    name="quality",
                    lifetime="episode",
                    type="float",
                    expression=None,
                    ast=None,
                    initial_value=1.0,
                    result_type="float",
                    exposed_to=("agent",),
                ),
            ],
        ),
    }

    vfs_registry = VariableRegistry(
        variables=[],
        num_agents=3,
        items_per_world=10,
        device=torch.device("cpu"),
        item_profiles=item_profiles,
    )

    # Create ItemManager with loot catalog
    items_catalog = _catalog(
        [
            ItemTypeConfig(
                exclusive=True,
                id="gold_coin",
                name="Gold Coin",
                icon="🪙",
                item_profile="currency",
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
                id="rare_gem",
                name="Rare Gem",
                icon="💎",
                item_profile="treasure",
                duration=200,
                cooldown=50,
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

    item_manager = make_item_manager(
        catalog=items_catalog,
        world_context=item_world_context(vfs_registry.num_worlds),
        substrate=make_grid2d_substrate(),
        items_per_world=10,
        device="cpu",
        symbols=None,
        vfs_registry=vfs_registry,
    )

    # Create effect that spawns loot on despawn (using explicit position to avoid agent_positions requirement)
    compiled_effect = CompiledEffect(
        id="loot_drop_effect",
        scope="agent",
        duration=1,
        reapply_policy="stack",
        observable=True,
        on_spawn=[],
        on_tick=[],
        on_despawn=[
            CommandNode(
                type=CommandType.SPAWN_ITEM,
                item_type="gold_coin",
                position=[5, 7],  # Explicit position instead of "self"
                quantity=3,
                initial_state=None,
            ),
            CommandNode(
                type=CommandType.SPAWN_ITEM,
                item_type="rare_gem",
                position=[5, 7],  # Explicit position instead of "self"
                quantity=1,
                initial_state={"durability": 80.0, "quality": 0.9},
            ),
        ],
        on_interrupt=[],
    )

    # Create EffectCatalog and EffectManager
    catalog = EffectCatalog(
        effects={"loot_drop_effect": compiled_effect},
        max_active_effects={"global": 8, "agent": 8, "item": 8, "affordance": 8},
    )

    executor = CommandExecutor()

    effect_manager = EffectManager(
        catalog=catalog,
        device="cpu",
        command_executor=executor,
        streams=CommandStreams(world_ids=("first", "second"), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )

    # Spawn effect on agent 1
    effect_manager.spawn_effect(
        effect_id="loot_drop_effect",
        target_entity_id=1,
        intensity=1.0,
        current_step=0,
        vfs_registry=vfs_registry,
    )

    # Verify effect is active
    assert len(effect_manager.agent_effects[1]) == 1

    # Tick once to expire effect (should trigger on_despawn and spawn loot)
    effect_manager.tick(
        vfs_registry=vfs_registry,
        current_step=1,
        item_manager=item_manager,
    )

    # Effect should be gone now
    assert 1 not in effect_manager.agent_effects or len(effect_manager.agent_effects[1]) == 0

    # Verify loot spawned at agent 1 position, in agent 1's world (items are per world, S1)
    assert item_manager.items_in_world(0) == [] and item_manager.items_in_world(2) == []
    items = item_manager.items_in_world(1)
    assert len(items) == 4  # 3 gold coins + 1 rare gem

    # All items at agent 1 position (5, 7)
    for item in items:
        assert item.position == (5, 7)

    # Check item types
    gold_coins = [i for i in items if i.item_type == "gold_coin"]
    rare_gems = [i for i in items if i.item_type == "rare_gem"]

    assert len(gold_coins) == 3
    assert len(rare_gems) == 1

    # Verify rare gem has custom initial_state
    gem = rare_gems[0]
    durability = vfs_registry.read_item(gem.item_profile, "durability", gem.vfs_index, reader="engine")
    quality = vfs_registry.read_item(gem.item_profile, "quality", gem.vfs_index, reader="engine")

    assert abs(durability - 80.0) < 0.01
    assert abs(quality - 0.9) < 0.01


def test_spawn_item_respects_itemmanager_capacity():
    """spawn_item should respect ItemManager max_items capacity."""
    catalog = _catalog(
        [
            ItemTypeConfig(
                exclusive=True,
                id="trash",
                name="Trash",
                icon="🗑️",
                item_profile="junk",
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

    # Very small capacity
    item_manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(),
        items_per_world=2,  # Only 2 items max
        device="cpu",
        symbols=None,
        vfs_registry=None,
    )

    context = ExecutionContext(
        vfs_registry=None,
        self_index=0,
        target_index=None,
        item_manager=item_manager,
        effect_manager=DummyEffectManager(),
        agent_positions=torch.tensor([[3.0, 3.0]]),
        current_tick=0,
    )

    from townlet.effects.schema import CommandNode, CommandType

    # Spawn 5 items (should only spawn 2 due to capacity)
    command = CommandNode(
        type=CommandType.SPAWN_ITEM,
        item_type="trash",
        position="self",
        quantity=5,
        initial_state=None,
    )

    executor = CommandExecutor()
    executor.execute(command, context)

    # Only 2 items spawned
    items = item_manager.items_in_world(0)
    assert len(items) == 2


def test_spawn_item_respects_cooldown():
    """spawn_item should respect ItemManager cooldown."""
    catalog = _catalog(
        [
            ItemTypeConfig(
                exclusive=True,
                id="rare_item",
                name="Rare Item",
                icon="✨",
                item_profile="rare",
                duration=None,
                cooldown=10,  # 10 tick cooldown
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

    item_manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(),
        items_per_world=10,
        device="cpu",
        symbols=None,
        vfs_registry=None,
    )

    # Spawn first item at tick 0
    item1 = item_manager.spawn_item(0, "rare_item", (3, 3), current_tick=0)
    assert item1 is not None

    # Despawn to trigger cooldown
    item_manager.despawn_item(item1.instance_id, current_tick=0)

    # Try to spawn again at tick 5 (should fail - cooldown not expired)
    context = ExecutionContext(
        vfs_registry=None,
        self_index=0,
        target_index=None,
        item_manager=item_manager,
        effect_manager=DummyEffectManager(),
        agent_positions=torch.tensor([[3.0, 3.0]]),
        current_tick=5,  # Still on cooldown
    )

    from townlet.effects.schema import CommandNode, CommandType

    command = CommandNode(
        type=CommandType.SPAWN_ITEM,
        item_type="rare_item",
        position="self",
        quantity=1,
        initial_state=None,
    )

    executor = CommandExecutor()
    executor.execute(command, context)

    # No new items (cooldown blocked spawn)
    items = item_manager.items_in_world(0)
    assert len(items) == 0

    # Try again at tick 11 (cooldown expired)
    context.current_tick = 11
    executor.execute(command, context)

    # Now item spawned
    items = item_manager.items_in_world(0)
    assert len(items) == 1
