"""Tests for for_each command."""

import pytest
import torch

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet.helpers.item_catalog import collection_manager
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.effects.collections import MAX_COLLECTION_SIZE
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.schema import CommandNode, CommandType
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable
from townlet.world.expression import ExpressionParser


class DummyEffectManager:
    def spawn_effect(self, *args, **kwargs):
        raise RuntimeError("spawn_effect not supported in DummyEffectManager")


class DummyItemManager:
    def spawn_item(self, *args, **kwargs):
        raise RuntimeError("spawn_item not supported in DummyItemManager")


SHELF = CollectionSpec("agent", "agent", "shelf", 3, ("binder",))


def test_for_each_all_agents():
    """Test for_each with all_agents collection."""
    executor = CommandExecutor()

    command = CommandNode(
        type=CommandType.FOR_EACH,
        collection="all_agents",
        body=[
            CommandNode(
                type=CommandType.MODIFY,
                path="energy",
                value_expr="energy + 0.1",
            )
        ],
    )

    # Compile nested modify command
    schema = {"energy": "float"}
    compiler = command_compiler(schema)
    command = compiler.compile_command(command)

    bars = {"energy": torch.tensor([0.2, 0.3, 0.4])}
    meter_store, bars = meter_registry(bars)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=0,
        target_index=None,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    executor.execute(command, context)

    # S1: the pipeline runs in agent 0's world, whose only agent is agent 0.
    assert bars["energy"].tolist() == pytest.approx([0.3, 0.3, 0.4])

    with pytest.raises(ValueError, match="no bound world"):
        executor.execute(command, context.copy(self_index=None))


def test_for_each_unknown_collection_raises():
    """Unknown collection should raise immediately."""
    executor = CommandExecutor()
    command = CommandNode(
        type=CommandType.FOR_EACH,
        collection="not_a_collection",
        body=[],
    )
    bars = {"energy": torch.tensor([0.2])}
    meter_store, bars = meter_registry(bars)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=0,
        target_index=None,
        effect_manager=DummyEffectManager(),
        item_manager=collection_manager(specs=(SHELF,), projection=None),
    )
    with pytest.raises(ValueError, match="Unknown collection 'not_a_collection'"):
        executor.execute(command, context)


def test_for_each_collection_expression_executes():
    """Expression-based collection should be evaluated at runtime."""
    executor = CommandExecutor()
    parser = ExpressionParser()
    coll_ast = parser.parse("0")
    command = CommandNode(
        type=CommandType.FOR_EACH,
        collection=None,
        collection_expr="0",
        collection_ast=coll_ast,
        body=[
            CommandNode(
                type=CommandType.MODIFY,
                path="energy",
                value_expr="energy + 1",
            )
        ],
    )

    # Compile nested modify command
    schema = {"energy": "float"}
    compiler = command_compiler(schema)
    command = compiler.compile_command(command)

    bars = {"energy": torch.tensor([0.0, 5.0])}
    meter_store, bars = meter_registry(bars)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=0,
        target_index=None,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    executor.execute(command, context)

    assert torch.allclose(bars["energy"], torch.tensor([1.0, 5.0]))


def test_for_each_empty_collection_noop():
    """A for_each over an empty collection runs its body for no one."""
    executor = CommandExecutor()

    command = CommandNode(
        type=CommandType.FOR_EACH,
        collection="shelf",
        body=[CommandNode(type=CommandType.MODIFY, path="health", value_expr="0.0")],
    )
    command = command_compiler({"health": "float"}, collections=(SHELF,)).compile_command(command)

    bars = {"health": torch.tensor([0.5, 0.6])}
    meter_store, bars = meter_registry(bars)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=0,
        target_index=None,
        effect_manager=DummyEffectManager(),
        item_manager=collection_manager(specs=(SHELF,), projection=None),
    )

    executor.execute(command, context)

    assert bars["health"].tolist() == pytest.approx([0.5, 0.6])


def test_for_each_iteration_cap_raises():
    """for_each enforces collection size cap to prevent runaway iteration."""
    from townlet.world.expression.ast_nodes import Constant

    executor = CommandExecutor()

    command = CommandNode(
        type=CommandType.FOR_EACH,
        collection_ast=Constant(value=1),
        body=[],
    )

    bars = {"energy": torch.zeros(MAX_COLLECTION_SIZE + 1)}  # exceed collection cap
    meter_store, bars = meter_registry(bars)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=0,
        target_index=None,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    from unittest.mock import patch

    with patch("townlet.effects.collections.MAX_COLLECTION_SIZE", 0):
        with pytest.raises(RuntimeError, match="exceeds cap"):
            executor.execute(command, context)


def test_nested_collections_skip_empty_slots_and_select_only_the_linked_item_in_this_world():
    specs = (SHELF, CollectionSpec("binder", "item", "links", 2, ("box",)))
    manager = collection_manager(specs=specs, projection=None)
    profiles = {
        name: CompiledItemProfile(
            profile_name=name,
            variables=[
                CompiledVariable(
                    bounds=None,
                    name="durability",
                    type="float",
                    exposed_to=(),
                    lifetime="episode",
                    readable_by=("engine",),
                    writable_by=("engine",),
                    initial_value=7.0,
                )
            ],
        )
        for name in ("binder", "box")
    }
    registry, _ = meter_registry({"energy": torch.zeros(2)}, items_per_world=manager.items_per_world, item_profiles=profiles)
    manager.vfs_registry = registry
    instances = []
    for world in range(2):
        binder = manager.spawn_item(world, "binder", (0, 0), current_tick=0)
        loose = manager.spawn_item(world, "box", (0, 0), current_tick=0)
        linked = manager.spawn_item(world, "box", (0, 0), current_tick=0)
        assert binder is not None and loose is not None and linked is not None
        assert manager.collections.add(world, "shelf", binder, owner=None, slot=2)
        assert manager.collections.add(world, "item.links", linked, owner=binder, slot=1)
        instances.extend((binder, loose, linked))
    update = CommandNode(type=CommandType.MODIFY, path="item.durability", value_expr="item.durability + 1.0")
    inner = CommandNode(type=CommandType.FOR_EACH, collection="item.links", body=[update])
    outer = CommandNode(type=CommandType.FOR_EACH, collection="shelf", body=[inner])
    command = command_compiler({"item.durability": "float"}, collections=specs).compile_command(outer)
    context = ExecutionContext(vfs_registry=registry, self_index=1, item_manager=manager)
    CommandExecutor().execute(command, context)
    after = [float(registry.read_item(item.item_type, "durability", item.vfs_index, reader="engine")) for item in instances]
    assert after == [7.0, 7.0, 7.0, 7.0, 7.0, 8.0]
