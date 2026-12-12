"""Unit tests for EffectManager runtime."""

import pytest
import torch

from tests.test_townlet._fixtures.delayed_ticks import delayed_for, tick_with_delays
from tests.test_townlet._fixtures.lifecycle_programs import compile_effect_catalog
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.config.effects_config import CommandConfig, EffectDefinitionConfig, EffectsConfig, EffectScope, ReapplyPolicy
from townlet.effects.catalog import CompiledEffect, EffectCatalog
from townlet.effects.executor import CommandExecutor
from townlet.effects.manager import ActiveEffect, EffectManager
from townlet.effects.scheduler import Scheduler
from townlet.effects.schema import CommandNode, CommandType
from townlet.effects.streams import CommandStreams
from townlet.vfs.random_draws import VFSWorldContext


def test_active_effect_initialization():
    """ActiveEffect stores lifecycle state."""
    effect = ActiveEffect(
        effect_id="regen",
        instance_id=("agent-3", 42),
        target_entity_id=3,
        scope=EffectScope.AGENT,
        world=3,
        intensity=1.5,
        duration_total=100,
        duration_remaining=100,
        elapsed_ticks=0,
        spawn_step=1000,
        observable=True,
    )

    assert effect.effect_id == "regen"
    assert effect.instance_id == ("agent-3", 42)
    assert effect.target_entity_id == 3
    assert effect.intensity == 1.5
    assert effect.duration_remaining == 100
    assert effect.elapsed_ticks == 0


def test_active_effect_tracks_multiple_targets():
    """Multiple agents can have same effect type."""
    effect1 = ActiveEffect(
        effect_id="regen",
        instance_id=("agent-0", 1),
        target_entity_id=0,
        scope=EffectScope.AGENT,
        world=0,
        intensity=1.0,
        duration_total=50,
        duration_remaining=50,
        elapsed_ticks=0,
        spawn_step=100,
        observable=True,
    )

    effect2 = ActiveEffect(
        effect_id="regen",
        instance_id=("agent-5", 2),
        target_entity_id=5,
        scope=EffectScope.AGENT,
        world=5,
        intensity=2.0,
        duration_total=50,
        duration_remaining=30,
        elapsed_ticks=20,
        spawn_step=100,
        observable=True,
    )

    assert effect1.target_entity_id != effect2.target_entity_id
    assert effect1.instance_id != effect2.instance_id
    assert effect1.intensity != effect2.intensity


@pytest.fixture
def catalog_fixture():
    """Create a catalog with 'regen' effect."""
    config = EffectsConfig(
        max_active_effects={"global": 8, "agent": 8, "item": 8, "affordance": 8},
        version="1.0",
        traits={},
        effect_definitions=[
            EffectDefinitionConfig(
                id="regen",
                scope=EffectScope.AGENT,
                duration=100,
                reapply_policy=ReapplyPolicy.STACK,
                observable=True,
                on_spawn=[],
                on_tick=[],
                on_despawn=[],
                on_interrupt=[],
            )
        ],
    )
    return compile_effect_catalog(config)


def test_spawn_effect_creates_active_instance(catalog_fixture):
    """EffectManager.spawn_effect() creates ActiveEffect."""
    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )

    effect = manager.spawn_effect(
        effect_id="regen",
        target_entity_id=5,
        intensity=1.0,
        current_step=1000,
    )

    assert effect.effect_id == "regen"
    assert effect.target_entity_id == 5
    assert effect.duration_total == 100
    assert effect.intensity == 1.0
    assert effect.spawn_step == 1000
    assert effect.instance_id == (manager.world_ids[5], 0)  # First instance in world 5

    # Check stored in scoped collection
    assert 5 in manager.agent_effects
    assert effect in manager.agent_effects[5]


def test_spawn_effect_derives_scope_and_duration_only_from_catalog(catalog_fixture):
    catalog_fixture.effects["item_decay"] = CompiledEffect(
        id="item_decay",
        scope="item",
        duration=7,
        reapply_policy="stack",
        observable=True,
        on_spawn=[],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )
    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )

    effect = manager.spawn_effect("item_decay", 42, intensity=2.0, current_step=3, world=0)

    assert effect.scope == EffectScope.ITEM
    assert effect.duration_total == 7
    assert effect.duration_remaining == 7
    assert effect in manager.item_effects[42]


def test_spawn_effect_stack_policy_allows_multiple(catalog_fixture):
    """Stack policy allows multiple instances of same effect."""
    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )

    effect1 = manager.spawn_effect("regen", 3, 1.0, 100)
    effect2 = manager.spawn_effect("regen", 3, 1.5, 110)

    assert len(manager.agent_effects[3]) == 2
    assert effect1.instance_id != effect2.instance_id
    assert effect1.intensity == 1.0
    assert effect2.intensity == 1.5


def test_tick_updates_elapsed_and_remaining(catalog_fixture):
    """tick() advances lifecycle counters."""

    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )
    effect = manager.spawn_effect("regen", 1, 1.0, 500)

    # Initial state
    assert effect.elapsed_ticks == 0
    assert effect.duration_remaining == 100

    # Tick once
    manager.tick(vfs_registry=None, current_step=501)

    assert effect.elapsed_ticks == 1
    assert effect.duration_remaining == 99


def test_tick_despawns_expired_effects(catalog_fixture):
    """tick() removes effects when duration_remaining reaches 0."""

    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )
    catalog_fixture.effects["regen"].duration = 3
    _ = manager.spawn_effect("regen", 2, 1.0, 100)

    manager.tick(vfs_registry=None, current_step=101)  # remaining=2
    manager.tick(vfs_registry=None, current_step=102)  # remaining=1
    assert len(manager.agent_effects[2]) == 1

    manager.tick(vfs_registry=None, current_step=103)  # remaining=0, despawn

    assert 2 not in manager.agent_effects or len(manager.agent_effects[2]) == 0


def test_tick_and_natural_despawn_execute_for_all_effect_scopes():
    """Every admitted effect scope owns the same executable lifecycle."""

    class RecordingExecutor(CommandExecutor):
        def __init__(self) -> None:
            self.calls: list[tuple[object, ...]] = []

        def execute_commands(self, commands, context) -> None:
            self.calls.extend((command.path, context.self_index, context.target_index, context.self_is_item) for command in commands)

    effects = {}
    for scope in EffectScope:
        effects[scope.value] = catalog_effect = CompiledEffect(
            id=scope.value,
            scope=scope.value,
            duration=1,
            reapply_policy="stack",
            observable=True,
            on_spawn=[],
            on_tick=[CommandNode(type=CommandType.MODIFY, path=f"tick.{scope.value}", value_expr="0")],
            on_despawn=[CommandNode(type=CommandType.MODIFY, path=f"despawn.{scope.value}", value_expr="0")],
            on_interrupt=[],
        )
        assert catalog_effect.scope == scope.value
    executor = RecordingExecutor()
    manager = EffectManager(
        catalog=EffectCatalog(
            effects=effects,
            max_active_effects={"global": 8, "agent": 8, "item": 8, "affordance": 8},
        ),
        device="cpu",
        command_executor=executor,
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(12)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )
    entity_ids = {
        EffectScope.GLOBAL: 10,
        EffectScope.AGENT: 11,
        EffectScope.ITEM: 12,
        EffectScope.AFFORDANCE: 13,
    }
    for scope, entity_id in entity_ids.items():
        manager.spawn_effect(scope.value, entity_id, 1.0, 0, world=entity_id if scope is EffectScope.AGENT else 0)

    manager.tick(vfs_registry=None, current_step=1)

    # An agent- or item-scoped effect's self and target are its entity; a global or
    # affordance effect has no agent (it addresses its world's agents with all_agents).
    expected = []
    for scope, entity_id in entity_ids.items():
        entity = entity_id if scope in {EffectScope.AGENT, EffectScope.ITEM} else None
        is_item = scope == EffectScope.ITEM
        expected.extend(
            (
                (f"tick.{scope.value}", entity, entity, is_item),
                (f"despawn.{scope.value}", entity, entity, is_item),
            )
        )
    assert sorted(executor.calls) == sorted(expected)
    assert manager.get_all_active_effects() == []


def test_item_scope_context_is_authoritative_across_spawn_merge_and_cancel():
    class RecordingExecutor(CommandExecutor):
        def __init__(self) -> None:
            self.calls: list[tuple[object, ...]] = []

        def preflight_commands(self, commands, context) -> None:
            """This executor records contexts and writes nothing: there is no registry to authorize."""

        def execute_commands(self, commands, context) -> None:
            self.calls.extend(
                (
                    command.path,
                    context.self_index,
                    context.target_index,
                    context.self_is_item,
                    context.target_is_item,
                )
                for command in commands
            )

    effect = CompiledEffect(
        id="item_effect",
        scope="item",
        duration=3,
        reapply_policy="merge",
        observable=True,
        on_spawn=[CommandNode(type=CommandType.MODIFY, path="spawn", value_expr="0")],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[CommandNode(type=CommandType.MODIFY, path="interrupt", value_expr="0")],
    )
    executor = RecordingExecutor()
    manager = EffectManager(
        catalog=EffectCatalog(
            effects={effect.id: effect},
            max_active_effects={"global": 0, "agent": 0, "item": 1, "affordance": 0},
        ),
        command_executor=executor,  # type: ignore[arg-type]
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )

    active = manager.spawn_effect("item_effect", 42, 1.0, 0, world=0)
    manager.spawn_effect("item_effect", 42, 0.5, 1, world=0)
    manager.cancel_effect(active.instance_id, vfs_registry=None, current_step=2)

    assert executor.calls == [
        ("spawn", 42, 42, True, True),
        ("interrupt", 42, 42, True, True),
        ("interrupt", 42, 42, True, True),
    ]


def test_tick_handles_multiple_scopes(catalog_fixture):
    """tick() processes effects from all scopes."""

    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )

    # Add a global effect to the catalog
    catalog_fixture.effects["day_cycle"] = catalog_fixture.effects["regen"].__class__(
        id="day_cycle",
        scope=EffectScope.GLOBAL,
        duration=200,
        reapply_policy=ReapplyPolicy.STACK,
        observable=True,
        on_spawn=[],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )

    global_effect = manager.spawn_effect("day_cycle", 0, 1.0, 10, world=0)
    agent_effect = manager.spawn_effect("regen", 5, 1.0, 10)

    manager.tick(vfs_registry=None, current_step=11)

    assert global_effect.elapsed_ticks == 1
    assert agent_effect.elapsed_ticks == 1


# Step 5: Command Execution Integration Tests


class MockCommandExecutor(CommandExecutor):
    """Mock CommandExecutor for testing command execution integration."""

    def __init__(self):
        self.execute_commands_called = False
        self.on_tick_call_count = 0
        self.on_despawn_called = False
        self.last_commands = None
        self.last_context = None

    def execute(self, command, context):
        """Mock execute method (single command)."""
        self.execute_commands_called = True
        self.last_context = context
        self.on_tick_call_count += 1

    def execute_commands(self, commands, context):
        """Mock execute_commands method."""
        self.execute_commands_called = True
        self.last_commands = commands
        self.last_context = context

        # Track on_tick vs on_despawn by checking command list content
        if commands:  # If there are commands
            self.on_tick_call_count += 1


@pytest.fixture
def catalog_with_commands():
    """Create a catalog with effects that have on_tick and on_despawn commands."""
    config = EffectsConfig(
        max_active_effects={"global": 8, "agent": 8, "item": 8, "affordance": 8},
        version="1.0",
        traits={},
        effect_definitions=[
            EffectDefinitionConfig(
                id="regen",
                scope=EffectScope.AGENT,
                duration=50,
                reapply_policy=ReapplyPolicy.STACK,
                observable=True,
                on_spawn=[],
                on_tick=[CommandConfig(modify="energy", value="energy + 0.1")],
                on_despawn=[CommandConfig(modify="energy", value="energy + 5.0")],
                on_interrupt=[],
            ),
            EffectDefinitionConfig(
                id="buff",
                scope=EffectScope.AGENT,
                duration=2,
                reapply_policy=ReapplyPolicy.STACK,
                observable=True,
                on_spawn=[],
                on_tick=[CommandConfig(modify="health", value="health + 0.5")],
                on_despawn=[CommandConfig(modify="health", value="health + 10.0")],
                on_interrupt=[],
            ),
        ],
    )
    return compile_effect_catalog(config)


@pytest.fixture
def mock_executor():
    """Create a mock command executor."""
    return MockCommandExecutor()


def test_tick_executes_on_tick_commands(catalog_with_commands, mock_executor):
    """tick() executes on_tick commands for each active effect."""

    manager = EffectManager(
        catalog=catalog_with_commands,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )
    manager.command_executor = mock_executor  # Inject mock

    _ = manager.spawn_effect("regen", 3, 1.0, 100)

    manager.tick(vfs_registry=None, current_step=101)

    # Verify command executor called
    assert mock_executor.execute_commands_called
    assert mock_executor.on_tick_call_count > 0


def test_tick_executes_on_despawn_before_removal(catalog_with_commands, mock_executor):
    """on_despawn commands execute before effect removed."""

    manager = EffectManager(
        catalog=catalog_with_commands,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )
    manager.command_executor = mock_executor

    _ = manager.spawn_effect("buff", 5, 1.0, 200)

    manager.tick(vfs_registry=None, current_step=201)  # remaining=1
    initial_call_count = mock_executor.on_tick_call_count

    manager.tick(vfs_registry=None, current_step=202)  # remaining=0, despawn

    # Verify on_despawn executed (call count increased again)
    assert mock_executor.on_tick_call_count > initial_call_count
    # Verify effect removed
    assert 5 not in manager.agent_effects or len(manager.agent_effects[5]) == 0


def test_spawn_effect_executes_on_spawn():
    """spawn_effect() executes on_spawn commands when spawning effects."""

    # Create catalog with effect that has on_spawn commands
    config = EffectsConfig(
        max_active_effects={"global": 8, "agent": 8, "item": 8, "affordance": 8},
        version="1.0",
        traits={},
        effect_definitions=[
            EffectDefinitionConfig(
                id="poisoned",
                scope=EffectScope.AGENT,
                duration=30,
                reapply_policy=ReapplyPolicy.STACK,
                observable=True,
                on_spawn=[CommandConfig(modify="health", value="health - 5.0")],
                on_tick=[],
                on_despawn=[],
                on_interrupt=[],
            )
        ],
    )
    catalog = compile_effect_catalog(config)

    # Create mock executor to track command execution
    mock_executor = MockCommandExecutor()
    manager = EffectManager(
        catalog=catalog,
        device="cpu",
        command_executor=mock_executor,
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )

    # Spawn effect
    store, _ = meter_registry({"health": torch.tensor([100.0, 95.0, 80.0])})
    effect = manager.spawn_effect(
        effect_id="poisoned",
        target_entity_id=1,
        intensity=1.0,
        current_step=100,
        vfs_registry=store,
        spawn_depth=0,
    )

    # Verify effect created
    assert effect.effect_id == "poisoned"
    assert effect.target_entity_id == 1

    # Verify on_spawn commands executed
    assert mock_executor.execute_commands_called
    assert mock_executor.last_context is not None
    assert mock_executor.last_context.self_index == 1
    assert mock_executor.last_context.effect == effect
    assert mock_executor.last_context.spawn_depth == 1  # Incremented from 0


# --- NullItemManager tests ---


def test_null_item_manager_spawn_item_raises():
    """NullItemManager.spawn_item() raises RuntimeError."""
    from townlet.effects.manager import NullItemManager

    manager = NullItemManager()

    with pytest.raises(RuntimeError, match="ItemManager is not configured"):
        manager.spawn_item(0, "item_type")


def test_null_item_manager_tick_returns_none():
    """NullItemManager.tick() returns None."""
    from townlet.effects.manager import NullItemManager

    manager = NullItemManager()
    result = manager.tick()

    assert result is None


def test_null_item_manager_process_respawns_returns_none():
    """NullItemManager.process_respawns() returns None."""
    from townlet.effects.manager import NullItemManager

    manager = NullItemManager()
    result = manager.process_respawns()

    assert result is None


# --- Item and affordance scope tests ---


def test_spawn_effect_item_scope(catalog_fixture):
    """EffectManager handles ITEM scope effects."""
    # Add item-scoped effect to catalog
    catalog_fixture.effects["item_decay"] = catalog_fixture.effects["regen"].__class__(
        id="item_decay",
        scope=EffectScope.ITEM,
        duration=100,
        reapply_policy="stack",
        observable=True,
        on_spawn=[],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )

    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )

    effect = manager.spawn_effect(
        effect_id="item_decay",
        target_entity_id=42,  # Item ID
        intensity=1.0,
        current_step=0,
        world=0,
    )

    assert effect.scope == EffectScope.ITEM
    assert 42 in manager.item_effects
    assert effect in manager.item_effects[42]


def test_spawn_effect_affordance_scope(catalog_fixture):
    """EffectManager handles AFFORDANCE scope effects."""
    # Add affordance-scoped effect to catalog
    catalog_fixture.effects["depleted"] = catalog_fixture.effects["regen"].__class__(
        id="depleted",
        scope=EffectScope.AFFORDANCE,
        duration=100,
        reapply_policy="stack",
        observable=True,
        on_spawn=[],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )

    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )

    effect = manager.spawn_effect(
        effect_id="depleted",
        target_entity_id=7,  # Affordance index
        intensity=1.0,
        current_step=0,
        world=2,
    )

    assert effect.scope == EffectScope.AFFORDANCE
    assert effect.world == 2
    assert effect in manager.affordance_effects[(2, 7)]  # keyed by (world, entity)


def test_get_all_active_effects_includes_all_scopes(catalog_fixture):
    """get_all_active_effects() returns effects from all scopes."""
    # Add effects for different scopes
    catalog_fixture.effects["item_decay"] = catalog_fixture.effects["regen"].__class__(
        id="item_decay",
        scope=EffectScope.ITEM,
        duration=100,
        reapply_policy="stack",
        observable=True,
        on_spawn=[],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )
    catalog_fixture.effects["depleted"] = catalog_fixture.effects["regen"].__class__(
        id="depleted",
        scope=EffectScope.AFFORDANCE,
        duration=100,
        reapply_policy="stack",
        observable=True,
        on_spawn=[],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )
    catalog_fixture.effects["global_buff"] = catalog_fixture.effects["regen"].__class__(
        id="global_buff",
        scope=EffectScope.GLOBAL,
        duration=100,
        reapply_policy="stack",
        observable=True,
        on_spawn=[],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )

    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )

    # Spawn effects in different scopes
    global_eff = manager.spawn_effect("global_buff", 0, 1.0, 0, world=0)
    agent_eff = manager.spawn_effect("regen", 1, 1.0, 0)
    item_eff = manager.spawn_effect("item_decay", 42, 1.0, 0, world=0)
    aff_eff = manager.spawn_effect("depleted", 7, 1.0, 0, world=0)

    all_effects = manager.get_all_active_effects()

    assert len(all_effects) == 4
    assert global_eff in all_effects
    assert agent_eff in all_effects
    assert item_eff in all_effects
    assert aff_eff in all_effects


# --- cancel_effect tests ---


def test_cancel_effect_agent_scope(catalog_fixture):
    """cancel_effect() removes agent-scoped effect."""

    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )
    effect = manager.spawn_effect("regen", 3, 1.0, 0)

    manager.cancel_effect(effect.instance_id, None, current_step=10)

    assert 3 not in manager.agent_effects or effect not in manager.agent_effects.get(3, [])


def test_cancel_effect_global_scope(catalog_fixture):
    """cancel_effect() removes global-scoped effect."""

    # Add global effect to catalog
    catalog_fixture.effects["global_buff"] = catalog_fixture.effects["regen"].__class__(
        id="global_buff",
        scope=EffectScope.GLOBAL,
        duration=100,
        reapply_policy="stack",
        observable=True,
        on_spawn=[],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )

    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )
    effect = manager.spawn_effect("global_buff", 0, 1.0, 0, world=0)

    manager.cancel_effect(effect.instance_id, None, current_step=10)

    assert effect not in manager.global_effects.get(0, [])


def test_cancel_effect_item_scope(catalog_fixture):
    """cancel_effect() removes item-scoped effect."""

    # Add item effect to catalog
    catalog_fixture.effects["item_decay"] = catalog_fixture.effects["regen"].__class__(
        id="item_decay",
        scope=EffectScope.ITEM,
        duration=100,
        reapply_policy="stack",
        observable=True,
        on_spawn=[],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )

    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )
    effect = manager.spawn_effect("item_decay", 42, 1.0, 0, world=0)

    manager.cancel_effect(effect.instance_id, None, current_step=10)

    assert 42 not in manager.item_effects or effect not in manager.item_effects.get(42, [])


def test_cancel_effect_affordance_scope(catalog_fixture):
    """cancel_effect() removes affordance-scoped effect."""

    # Add affordance effect to catalog
    catalog_fixture.effects["depleted"] = catalog_fixture.effects["regen"].__class__(
        id="depleted",
        scope=EffectScope.AFFORDANCE,
        duration=100,
        reapply_policy="stack",
        observable=True,
        on_spawn=[],
        on_tick=[],
        on_despawn=[],
        on_interrupt=[],
    )

    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )
    effect = manager.spawn_effect("depleted", 7, 1.0, 0, world=0)

    manager.cancel_effect(effect.instance_id, None, current_step=10)

    assert effect not in manager.affordance_effects.get((0, 7), [])


def test_cancel_effect_not_found_raises(catalog_fixture):
    """cancel_effect() raises when effect not found."""

    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )

    with pytest.raises(ValueError, match="not found"):
        manager.cancel_effect(instance_id=("agent-0", 99999), vfs_registry=None, current_step=10)


# --- Scheduler tests ---


def _one_effect_per_scope_catalog() -> EffectCatalog:
    """Catalog with one effect per scope, each carrying non-empty exit hooks."""
    hook = [CommandConfig.model_validate({"modify": "health", "value": "health + 1.0"})]
    return compile_effect_catalog(
        EffectsConfig(
            max_active_effects={"global": 8, "agent": 8, "item": 8, "affordance": 8},
            version="1.0",
            traits={},
            effect_definitions=[
                EffectDefinitionConfig(
                    id=f"{scope.value}_probe",
                    scope=scope,
                    duration=10,
                    reapply_policy=ReapplyPolicy.STACK,
                    observable=True,
                    on_spawn=[],
                    on_tick=[],
                    on_despawn=hook,
                    on_interrupt=hook,
                )
                for scope in (EffectScope.GLOBAL, EffectScope.AGENT, EffectScope.ITEM, EffectScope.AFFORDANCE)
            ],
        )
    )


def test_reset_clears_every_store_scheduler_and_counter():
    """The episode boundary (``reset()`` and the delayed-work owner's reset, as the environment
    runs them) leaves nothing of the previous episode: stores, delayed work, ids, clock."""
    from unittest.mock import Mock

    executor = Mock(spec=CommandExecutor)
    manager = EffectManager(
        catalog=_one_effect_per_scope_catalog(),
        device="cpu",
        command_executor=executor,
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )
    for target, scope in enumerate(("global", "agent", "item", "affordance")):
        manager.spawn_effect(f"{scope}_probe", target, 1.0, current_step=0, world=target if scope == "agent" else 0)
    tick_with_delays(manager, vfs_registry=None, current_step=5)
    manager.scheduler.schedule(commands=[], delay_ticks=3, scope="agent", entity_id=1)
    manager.scheduler.schedule(commands=[], delay_ticks=7, scope=None, entity_id=None)
    assert len(manager.get_all_active_effects()) == 4
    assert manager.next_instance_ids == [3, 1, 0, 0, 0, 0, 0, 0]
    executor.reset_mock()

    manager.reset(VFSWorldContext(training_seed=16, world_ids=tuple(f"agent-{i}" for i in range(8)), world_episode_seqs=(1,) * 8))
    delayed_for(manager).reset()

    assert manager.global_effects == {}
    assert manager.agent_effects == {}
    assert manager.item_effects == {}
    assert manager.affordance_effects == {}
    assert manager.scheduler.pending == {}
    assert manager.scheduler.current_tick == 0
    assert manager.current_step == 0
    assert manager.next_instance_ids == [0] * 8
    # A hard clear: no on_despawn / on_interrupt runs into the next episode.
    executor.execute.assert_not_called()
    executor.preflight_commands.assert_not_called()

    respawned = manager.spawn_effect("agent_probe", 1, 1.0, current_step=0)
    assert respawned.instance_id == ("agent-1", 0)
    assert respawned.elapsed_ticks == 0
    assert respawned.duration_remaining == respawned.duration_total == 10
    assert manager.get_all_active_effects() == [respawned]


def test_reset_keeps_store_identities(catalog_fixture):
    """reset() clears in place; holders of the store objects see the cleared state."""
    manager = EffectManager(
        catalog=catalog_fixture,
        device="cpu",
        streams=CommandStreams(world_ids=tuple(f"agent-{i}" for i in range(8)), training_seed=16),
        scheduler=Scheduler(time_enabled=True),
    )
    stores = (manager.global_effects, manager.agent_effects, manager.item_effects, manager.affordance_effects)
    pending = manager.scheduler.pending
    manager.spawn_effect("regen", 2, 1.0, current_step=0)

    manager.reset(VFSWorldContext(training_seed=16, world_ids=tuple(f"agent-{i}" for i in range(8)), world_episode_seqs=(1,) * 8))

    assert all(
        a is b for a, b in zip(stores, (manager.global_effects, manager.agent_effects, manager.item_effects, manager.affordance_effects))
    )
    assert manager.scheduler.pending is pending
    assert manager.agent_effects == {}


def test_command_stream_uses_run_seed_world_episode_and_exact_world_id(catalog_fixture):
    import torch

    def states(worlds, seed, ambient, sequences=((1, 1), (2, 2))):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(ambient)
            streams = CommandStreams(world_ids=worlds, training_seed=seed)
            result = []
            for sequence in sequences:
                streams.reset(VFSWorldContext(training_seed=seed, world_ids=worlds, world_episode_seqs=sequence))
                row = worlds.index("λ")
                g = streams.world_rng(row, torch.device("cpu"))
                result.append((g.initial_seed(), torch.rand(4, generator=g).tolist()))
                assert g is streams.world_rng(row, torch.device("cpu"))
            streams.reset(VFSWorldContext(training_seed=seed, world_ids=worlds, world_episode_seqs=sequences[0]))
            for invalid in (-1, 2, True):
                with pytest.raises(ValueError, match="bound world"):
                    streams.world_rng(invalid, torch.device("cpu"))
            assert not streams.world_rngs
            return result

    base = states(("λ", "other"), 7, 8)
    assert base[0] != base[1]
    assert base == states(("other", "λ"), 7, 937)
    assert base != states(("λ", "other"), 8, 8)
    # The stream is keyed by the accepted episode sequence, not by how many resets this process has seen.
    assert states(("λ", "other"), 7, 8, sequences=((2, 1),)) == base[1:]
    streams = CommandStreams(world_ids=("λ", "other"), training_seed=7)
    manager = EffectManager(catalog=catalog_fixture, streams=streams, scheduler=Scheduler(time_enabled=True))
    for context in (
        VFSWorldContext(training_seed=8, world_ids=("λ", "other"), world_episode_seqs=(1, 1)),
        VFSWorldContext(training_seed=7, world_ids=("other", "λ"), world_episode_seqs=(1, 1)),
    ):
        with pytest.raises(ValueError, match="world context"):
            streams.reset(context)
        with pytest.raises(ValueError, match="world context"):
            manager.reset(context)
