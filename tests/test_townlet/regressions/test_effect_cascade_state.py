"""An immediate descendant refusal cannot commit its parent's earlier work."""

import pytest
import torch

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.helpers.execution_limits import declared_limits
from tests.test_townlet.helpers.meter_registry import meter_registry
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.config.items_config import ItemsCatalogConfig, ItemTypeConfig
from townlet.effects.catalog import CompiledEffect, EffectCatalog
from townlet.effects.compiler import CommandCompiler
from townlet.effects.executor import CommandExecutor
from townlet.effects.manager import EffectManager
from townlet.effects.scheduler import Scheduler
from townlet.effects.schema import CommandNode, CommandType
from townlet.effects.streams import CommandStreams
from townlet.items.instance import ItemInstance
from townlet.items.manager import ItemManager
from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableDef


def _services(
    max_items: int,
) -> tuple[EffectManager, VariableRegistry, ItemManager, ItemInstance, dict[str, torch.Tensor], CommandCompiler]:
    profiles = {
        name: CompiledItemProfile(
            profile_name=name,
            variables=[
                CompiledVariable(
                    bounds=None,
                    name="charge",
                    type="float",
                    exposed_to=(),
                    lifetime="episode",
                    readable_by=("engine",),
                    writable_by=writers,
                    initial_value=2.0,
                )
            ],
        )
        for name, writers in [("writable", ("engine",)), ("sealed", ())]
    }
    # Each world's agent carries an energy meter as registry state; `bars` holds its live view.
    registry, bars = meter_registry(
        {"energy": torch.full((2,), 3.0)},
        variables=[
            VariableDef(
                computed=False,
                bounds=None,
                id=name,
                scope=scope,
                type="scalar",
                lifetime="episode",
                default=2.0,
                readable_by=["engine"],
                writable_by=["engine"],
            )
            for name, scope in [("global_state", "global"), ("agent_state", "agent")]
        ]
        # Bool storage stays outside the float32 arenas, so an ordinary write rebinds it.
        + [
            VariableDef(
                computed=False,
                bounds=None,
                id="standalone_flag",
                scope="global",
                type="bool",
                lifetime="episode",
                default=True,
                readable_by=["engine"],
                writable_by=["engine"],
            )
        ],
        items_per_world=max_items,
        item_profiles=profiles,
    )
    compiler = command_compiler(
        {
            "energy": "float",
            "item.charge": "float",
            "global_state": "float",
            "agent_state": "float",
            "standalone_flag": "bool",
        },
        item=True,
        scopes={"global_state": "global", "standalone_flag": "global"},
    )
    effects = {
        "parent": CompiledEffect(
            id="parent",
            scope="agent",
            duration=5,
            reapply_policy="stack",
            observable=True,
            subject_disclosure=None,
            on_spawn=[],
            on_tick=compiler.compile_commands([CommandNode(type=CommandType.MODIFY, path="energy", value_expr="energy + 1.0")]),
            on_despawn=[],
            on_interrupt=[],
        ),
        "child": CompiledEffect(
            id="child",
            scope="item",
            duration=5,
            reapply_policy="stack",
            observable=True,
            subject_disclosure="hidden",
            on_spawn=compiler.compile_commands([CommandNode(type=CommandType.MODIFY, path="item.charge", value_expr="4.0")]),
            on_tick=[],
            on_despawn=[],
            on_interrupt=[],
        ),
    }
    manager = EffectManager(
        catalog=EffectCatalog(effects=effects, max_active_effects={"global": 0, "agent": 2, "item": 2, "affordance": 0}),
        command_executor=CommandExecutor(),
        streams=CommandStreams(world_ids=("first", "second"), training_seed=16),
        scheduler=Scheduler(time_enabled=True, limits=declared_limits()),
    )
    catalog = ItemsCatalogConfig(
        version="1.0",
        item_types=[
            ItemTypeConfig(
                id=name,
                name=name,
                icon="x",
                item_profile=name,
                capacity=max_items,
                duration=None,
                cooldown=None,
                programs={},
            )
            for name in profiles
        ],
        arena_capacity=max_items,
        projection=None,
        collections=(),
        actions=[],
        max_items_in_world=max_items,
    )
    items = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(registry.num_worlds),
        substrate=make_grid2d_substrate(),
        items_per_world=max_items,
        device="cpu",
        symbols=None,
        vfs_registry=registry,
        effect_manager=manager,
    )
    sealed = items.spawn_item(0, "sealed", (0, 0), 0)
    assert sealed is not None
    return manager, registry, items, sealed, bars, compiler


def test_fresh_parent_denial_releases_items_positions_and_profile_rows() -> None:
    manager, registry, items, sealed, bars, compiler = _services(3)
    manager.catalog.effects["parent"].on_spawn = compiler.compile_commands(
        [
            CommandNode(type=CommandType.SPAWN_ITEM, item_type="writable", position="self", quantity=1, initial_state={"charge": 7.0}),
        ]
    ) + [
        # Engine-built: an authored constant spawn target is refused at compile (S1).
        CommandNode(type=CommandType.SPAWN_EFFECT, effect_id="child", target=sealed.vfs_index, intensity=1.0)
    ]
    assert registry.item_vfs is not None
    arena = registry.item_vfs
    before_arena = arena.clone()
    before_profiles = registry.item_vfs_index_to_profile.copy()
    before_ordinals = [world.next_instance_ordinal for world in items.worlds]
    assert before_ordinals == [1, 0]
    with pytest.raises(PermissionError, match="sealed"):
        manager.spawn_effect(
            "parent",
            0,
            1.0,
            0,
            vfs_registry=registry,
            item_manager=items,
            agent_positions=torch.tensor([[4, 5], [6, 7]]),
        )
    assert items.items_in_world(0) == [sealed]
    assert items.items_in_world(0)[0] is sealed
    assert not items._position_occupied(0, (4, 5))
    assert registry.item_vfs is arena
    assert torch.equal(arena, before_arena)
    assert registry.item_vfs_index_to_profile == before_profiles
    assert [world.next_instance_ordinal for world in items.worlds] == before_ordinals
    assert manager.get_all_active_effects() == []
    manager.tick(registry, current_step=1, item_manager=items)
    assert torch.equal(bars["energy"], torch.full((2,), 3.0))
    # A failed cascade must leave both free rows and the next public item ID
    # available. No hidden item can consume capacity or retain its profile.
    first = items.spawn_item(0, "writable", (4, 5), 1, initial_state={"charge": 6.0})
    second = items.spawn_item(0, "writable", (6, 7), 1)
    assert first is not None and second is not None
    # Each world draws its own disjoint sequence. World 0's next two
    # successful allocations follow the original sealed object with no gap.
    assert (first.instance_id, second.instance_id) == (items.num_worlds, 2 * items.num_worlds)
    assert [world.next_instance_ordinal for world in items.worlds] == [3, 0]
    assert first.vfs_index != second.vfs_index
    assert registry.read_item("writable", "charge", first.vfs_index, reader="engine") == 6.0
    assert registry.read_item("sealed", "charge", sealed.vfs_index, reader="engine") == 2.0


def test_descendant_denial_restores_published_arenas_and_standalone_aliases() -> None:
    manager, registry, items, sealed, bars, compiler = _services(3)
    # Hold the views used by runtime publishers, and the original standalone tensor
    # which ordinary registry writes replace. The rollback must repair both.
    original = {name: tensor for name, tensor in registry._storage.items()}
    original_values = {name: tensor.clone() for name, tensor in registry._storage.items()}
    published_global = registry._scope_arenas["global"].tensor
    published_agents = registry._scope_arenas["agent"].tensor
    global_values = published_global.clone()
    agent_values = published_agents.clone()
    manager.catalog.effects["parent"].on_spawn = compiler.compile_commands(
        [
            CommandNode(type=CommandType.MODIFY, path="global_state", value_expr="9.0"),
            CommandNode(type=CommandType.MODIFY, path="agent_state", value_expr="8.0"),
            CommandNode(type=CommandType.MODIFY, path="standalone_flag", value_expr="false"),
        ]
    ) + [
        # Engine-built: an authored constant spawn target is refused at compile (S1).
        CommandNode(type=CommandType.SPAWN_EFFECT, effect_id="child", target=sealed.vfs_index, intensity=1.0),
    ]
    with pytest.raises(PermissionError, match="sealed"):
        manager.spawn_effect("parent", 0, 1.0, 0, vfs_registry=registry, item_manager=items)
    for name, tensor in original.items():
        assert registry._storage[name] is tensor
        assert torch.equal(tensor, original_values[name])
        assert torch.equal(registry.get(name, reader="engine"), tensor)
    assert registry._scope_arenas["global"].tensor is published_global
    assert registry._scope_arenas["agent"].tensor is published_agents
    assert torch.equal(published_global, global_values)
    assert torch.equal(published_agents, agent_values)
    assert manager.get_all_active_effects() == []


def test_refused_cascade_preserves_next_item_row_after_allocation_and_reuse() -> None:
    control = _services(4)
    rejected = _services(4)
    targets = []
    for _, registry, items, initial, _, _ in [control, rejected]:
        sealed = items.spawn_item(0, "sealed", (1, 0), 0)
        writable = items.spawn_item(0, "writable", (2, 0), 0)
        assert sealed is not None and writable is not None
        assert [initial.vfs_index, sealed.vfs_index, writable.vfs_index] == [0, 1, 2]
        items.despawn_item(initial.instance_id, current_tick=1)
        assert registry.get_item_profile_for_index(initial.vfs_index) is None
        targets.append(sealed)

    manager, registry, items, _, bars, compiler = rejected
    manager.catalog.effects["parent"].on_spawn = compiler.compile_commands(
        [
            CommandNode(type=CommandType.SPAWN_ITEM, item_type="writable", position="self", quantity=1, initial_state={"charge": 7.0}),
        ]
    ) + [
        # Engine-built: an authored constant spawn target is refused at compile (S1).
        CommandNode(type=CommandType.SPAWN_EFFECT, effect_id="child", target=targets[1].vfs_index, intensity=1.0)
    ]
    with pytest.raises(PermissionError, match="sealed"):
        manager.spawn_effect(
            "parent",
            0,
            1.0,
            2,
            vfs_registry=registry,
            item_manager=items,
            agent_positions=torch.tensor([[4, 5], [6, 7]]),
        )
    expected = control[2].spawn_item(0, "writable", (4, 5), 2, initial_state={"charge": 6.0})
    actual = items.spawn_item(0, "writable", (4, 5), 2, initial_state={"charge": 6.0})
    assert expected is not None and actual is not None
    assert actual.vfs_index == expected.vfs_index
    # Allocation is determined by the available rows, including reused lower
    # rows, rather than by a set.pop() cursor that survives membership changes.
    assert actual.vfs_index == 0
    assert actual.instance_id == expected.instance_id == 3 * items.num_worlds
    assert [world.next_instance_ordinal for world in items.worlds] == [world.next_instance_ordinal for world in control[2].worlds] == [4, 0]
    assert actual.position == expected.position == (4, 5)
    assert actual.item_type == expected.item_type == "writable"
    assert len(items.items_in_world(0)) == len(control[2].items_in_world(0)) == 3
    assert registry.read_item("writable", "charge", actual.vfs_index, reader="engine") == 6.0
    assert registry.read_item("sealed", "charge", targets[1].vfs_index, reader="engine") == 2.0
