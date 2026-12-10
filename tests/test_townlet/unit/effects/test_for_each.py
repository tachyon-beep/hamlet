"""Tests for for_each command."""

from types import SimpleNamespace

import pytest
import torch

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.effects.collections import MAX_COLLECTION_SIZE
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.schema import CommandNode, CommandType
from townlet.world.expression import ExpressionParser


class DummyEffectManager:
    def spawn_effect(self, *args, **kwargs):
        raise RuntimeError("spawn_effect not supported in DummyEffectManager")


class DummyItemManager:
    def spawn_item(self, *args, **kwargs):
        raise RuntimeError("spawn_item not supported in DummyItemManager")


class DummyInventory:
    """Minimal inventory stub with slots tensor."""

    def __init__(self, slots: torch.Tensor):
        self.slots = slots
        self.items = {}


def test_for_each_all_agents():
    """Test for_each with all_agents collection."""
    executor = CommandExecutor()

    command = CommandNode(
        type=CommandType.FOR_EACH,
        collection="all_agents",
        iterator="agent",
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
        iterator="x",
        body=[],
    )
    bars = {"energy": torch.tensor([0.2])}
    meter_store, bars = meter_registry(bars)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=0,
        target_index=None,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )
    with pytest.raises(ValueError):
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
        iterator="idx",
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
    """A for_each over an empty collection (an empty inventory) runs its body for no one."""
    executor = CommandExecutor()

    command = CommandNode(
        type=CommandType.FOR_EACH,
        collection="inventory_items",
        iterator="item",
        body=[CommandNode(type=CommandType.MODIFY, path="health", value_expr="0.0")],
    )
    command = command_compiler({"health": "float"}).compile_command(command)

    bars = {"health": torch.tensor([0.5, 0.6])}
    meter_store, bars = meter_registry(bars)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=0,
        target_index=None,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
        inventory=DummyInventory(torch.full((2, 2), -1)),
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
        iterator="agent",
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


def test_for_each_inventory_items_skips_empty_and_uses_ints():
    """inventory_items should skip empty slots and provide int instance ids."""
    executor = CommandExecutor()
    command = CommandNode(
        type=CommandType.FOR_EACH,
        collection="inventory_items",
        iterator="item",
        body=[
            CommandNode(
                type=CommandType.MODIFY,
                path="item.durability",
                value_expr="item.durability + 1.0",
            )
        ],
    )

    schema = {"item.durability": "float"}
    compiler = command_compiler(schema, item=True)
    command = compiler.compile_command(command)

    # Inventory slots: agent 0 has items 2 and -1 (empty)
    inventory = DummyInventory(slots=torch.tensor([[2, -1], [-1, -1]], dtype=torch.long))

    # Minimal item metadata mapping instance_id -> ItemInstance-like with vfs_index
    class DummyItem:
        def __init__(self, vfs_index):
            self.vfs_index = vfs_index

    inventory.items[2] = DummyItem(vfs_index=2)

    # Mock VFS registry for item durability values indexed by item_id
    class DummyVFS:
        device = torch.device("cpu")
        agent_state_names = ()  # no meters: the loop writes item state only

        def __init__(self):
            self.values = {"durability": torch.tensor([5.0, 6.0, 7.0])}
            self.variables = {}
            self.item_profiles = {"default": SimpleNamespace(variables=[SimpleNamespace(name="durability", type="scalar")])}
            self.item_profile_map = {"default": {"durability": 0}}
            self.variable_bounds = {}
            self.item_bounds = {"default": {}}

        def read_item(self, profile_name, name, vfs_index, *, reader):
            return self.values[name][vfs_index]

        def authorize_item_write(self, profile_name, var_name, *, writer):
            assert writer == "engine"
            assert profile_name == "default"

        def write_item(self, profile_name, name, value, vfs_index, *, writer):
            self.values[name][vfs_index] = value

        def get(self, name, *, reader):
            return self.values[name]

        def get_item_profile_for_index(self, vfs_index):
            return "default"

        def item_world(self, vfs_index):
            return 0  # one world: every item row belongs to agent 0's world

        def get_item_variable_type(self, profile_name, name):
            return "float"

    vfs = DummyVFS()

    context = ExecutionContext(
        vfs_registry=vfs,
        self_index=0,
        target_index=None,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )
    context.inventory = inventory

    executor.execute(command, context)

    # Only item id 2 should be touched (durability +1)
    assert vfs.values["durability"][2].item() == pytest.approx(8.0)
    assert vfs.values["durability"][0].item() == pytest.approx(5.0)
    assert vfs.values["durability"][1].item() == pytest.approx(6.0)
