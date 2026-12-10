"""Tests for command executor."""

import torch

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.schema import CommandNode, CommandType


class DummyEffectManager:
    def spawn_effect(self, *args, **kwargs):
        raise RuntimeError("spawn_effect not supported in DummyEffectManager")


class DummyItemManager:
    def spawn_item(self, *args, **kwargs):
        raise RuntimeError("spawn_item not supported in DummyItemManager")


def test_executor_modify_bar():
    """Executor modifies bar value via expression."""
    bar_storage = {"energy": torch.tensor([1.0, 0.5, 0.8])}

    meter_store, bar_storage = meter_registry(bar_storage)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=None,
        target_index=0,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    # Create and compile command
    command = CommandNode(type=CommandType.MODIFY, path="energy", value_expr="energy + 0.1")

    schema = {"energy": "float"}
    compiler = command_compiler(schema)
    command = compiler.compile_command(command)

    executor = CommandExecutor()
    executor.execute(command, context)

    # Energy should be increased by 0.1
    assert torch.allclose(bar_storage["energy"], torch.tensor([1.1, 0.5, 0.8]))


def test_executor_modify_with_target():
    """Executor modifies target-prefixed path."""
    bar_storage = {"energy": torch.tensor([1.0, 0.5, 0.8])}

    meter_store, bar_storage = meter_registry(bar_storage)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=None,
        target_index=1,  # Target agent 1
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    # Create and compile command
    command = CommandNode(type=CommandType.MODIFY, path="energy", value_expr="energy + 0.2")

    schema = {"energy": "float"}
    compiler = command_compiler(schema)
    command = compiler.compile_command(command)

    executor = CommandExecutor()
    executor.execute(command, context)

    # Only agent 1's energy should change
    assert torch.allclose(bar_storage["energy"], torch.tensor([1.0, 0.7, 0.8]))


def test_executor_modify_constant():
    """Executor can set constant values."""
    bar_storage = {"energy": torch.tensor([1.0, 0.5, 0.8])}

    meter_store, bar_storage = meter_registry(bar_storage)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=None,
        target_index=0,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    # Create and compile command
    command = CommandNode(type=CommandType.MODIFY, path="energy", value_expr="0.5")

    schema = {"energy": "float"}
    compiler = command_compiler(schema)
    command = compiler.compile_command(command)

    executor = CommandExecutor()
    executor.execute(command, context)

    # The bound world alone takes the constant.
    assert torch.equal(bar_storage["energy"], torch.tensor([0.5, 0.5, 0.8]))


def test_executor_if_then():
    """Executor executes then branch when condition true."""
    bar_storage = {"energy": torch.tensor([0.1, 0.5, 0.8])}

    from townlet.vfs.schema import VariableDef

    variables = [
        VariableDef(
            computed=False,
            bounds=None,
            id="is_crisis",
            scope="agent",
            type="bool",
            lifetime="episode",
            readable_by=["agent", "engine"],
            writable_by=["engine"],
            default=False,
        )
    ]
    registry, bar_storage = meter_registry(bar_storage, variables=variables)

    context = ExecutionContext(
        vfs_registry=registry,
        self_index=None,
        target_index=0,  # the interacting agent: a bare agent-scoped write is its row, never the batch
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    # Create and compile if command
    command = CommandNode(
        type=CommandType.IF,
        condition_expr="energy < 0.2",  # agent 0 has 0.1
        then_commands=[CommandNode(type=CommandType.MODIFY, path="is_crisis", value_expr="true")],
        else_commands=[],
    )

    # Compile the command and nested commands
    schema = {"energy": "float", "is_crisis": "bool"}
    compiler = command_compiler(schema)
    command = compiler.compile_command(command)
    assert command.then_commands[0].path == "is_crisis"

    executor = CommandExecutor()
    executor.execute(command, context)

    is_crisis = registry.get("is_crisis", reader="agent")
    assert is_crisis.tolist() == [True, False, False]


def test_executor_if_else():
    """Executor executes else branch when condition false."""
    bar_storage = {"energy": torch.tensor([0.9])}

    from townlet.vfs.schema import VariableDef

    variables = [
        VariableDef(
            computed=False,
            bounds=None,
            id="status",
            scope="agent",
            type="scalar",
            lifetime="episode",
            readable_by=["agent", "engine"],
            writable_by=["engine"],
            default=0.0,
        )
    ]
    registry, bar_storage = meter_registry(bar_storage, variables=variables)

    context = ExecutionContext(
        vfs_registry=registry,
        self_index=None,
        target_index=0,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    # Create and compile if command
    command = CommandNode(
        type=CommandType.IF,
        condition_expr="energy < 0.2",  # False
        then_commands=[CommandNode(type=CommandType.MODIFY, path="status", value_expr="1.0")],
        else_commands=[CommandNode(type=CommandType.MODIFY, path="status", value_expr="2.0")],
    )

    # Compile the command and nested commands
    schema = {"energy": "float", "status": "float"}
    compiler = command_compiler(schema)
    command = compiler.compile_command(command)

    executor = CommandExecutor()
    executor.execute(command, context)

    # Else branch should execute
    status = registry.get("status", reader="agent")
    assert torch.equal(status, torch.tensor([2.0]))
