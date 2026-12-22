"""Policy preflight must not execute collection selection or change command order."""

from dataclasses import replace

import pytest
import torch

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet.helpers.item_catalog import collection_manager
from tests.test_townlet.helpers.meter_registry import agent_ref_def, meter_registry
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.schema import CommandNode, CommandType
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableDef
from townlet.world.expression.ast_nodes import Constant

SCHEMA = {"energy": "float", "who": "agent_ref"}


def _registry(*variables: VariableDef) -> VariableRegistry:
    """Two worlds, in which ``who`` names each world's own agent."""
    registry, _ = meter_registry({"energy": torch.full((2,), 3.0)}, variables=[agent_ref_def("who"), *variables])
    registry.set("who", torch.tensor([0, 1]), writer="engine")
    return registry


def _random_loop(body: list[CommandNode]) -> CommandNode:
    """Half the draws select this world's agent and the rest select nobody."""
    return CommandNode(type=CommandType.FOR_EACH, collection_expr="where(uniform(0.0, 1.0) < 0.5, who, -1)", body=body)


def _selects(reference: torch.Generator) -> bool:
    return bool(torch.rand((), generator=reference) < 0.5)


def _energy_write() -> CommandNode:
    return CommandNode(type=CommandType.MODIFY, path="energy", value_expr="9.0")


def test_stochastic_loop_selects_once_and_reuses_the_exact_context() -> None:
    increment = CommandNode(type=CommandType.MODIFY, path="energy", value_expr="energy + 1.0")
    command = command_compiler(SCHEMA).compile_command(_random_loop([increment]))
    executor = CommandExecutor()
    reference = torch.Generator().manual_seed(1)
    ambient = torch.get_rng_state().clone()
    stream = torch.Generator().manual_seed(1)
    context = ExecutionContext(target_index=0, vfs_registry=_registry(), rng=stream)
    selections = []
    # Each invocation resolves again. No plan may persist on the executor.
    for _ in range(4):
        selections.append(_selects(reference))
        executor.execute(command, context)
        assert context.vfs_registry.get("energy", reader="engine").tolist() == [3.0 + sum(selections), 3.0]
        assert torch.equal(stream.get_state(), reference.get_state())
    assert set(selections) == {False, True}
    assert torch.equal(torch.get_rng_state(), ambient)  # the world stream only, never the process stream


@pytest.mark.parametrize(("seed", "selected"), [(0, True), (1, False)])
def test_loop_nested_under_compounds_evaluates_collection_once(seed: int, selected: bool) -> None:
    command = command_compiler(SCHEMA).compile_command(
        CommandNode(
            type=CommandType.PARALLEL,
            parallel_commands=[
                CommandNode(type=CommandType.IF, condition_expr="1 > 0", then_commands=[_random_loop([_energy_write()])], else_commands=[])
            ],
        )
    )
    reference = torch.Generator().manual_seed(seed)
    assert _selects(reference) == selected
    stream = torch.Generator().manual_seed(seed)
    context = ExecutionContext(target_index=0, vfs_registry=_registry(), rng=stream)
    CommandExecutor().execute(command, context)
    assert context.vfs_registry.get("energy", reader="engine").tolist() == [9.0 if selected else 3.0, 3.0]
    assert torch.equal(stream.get_state(), reference.get_state())


@pytest.mark.parametrize("kind", ["if", "switch"])
def test_unselected_branch_does_not_evaluate_stochastic_loop(kind: str) -> None:
    loop = _random_loop([_energy_write()])
    if kind == "if":
        command = CommandNode(type=CommandType.IF, condition_expr="0 > 1", then_commands=[loop], else_commands=[])
    else:
        command = CommandNode(type=CommandType.SWITCH, switch_expr="0", cases=[("1", [loop])], default_commands=[])
    command = command_compiler(SCHEMA).compile_command(command)
    torch.manual_seed(1)
    before_rng = torch.get_rng_state().clone()
    context = ExecutionContext(target_index=0, vfs_registry=_registry())
    CommandExecutor().execute(command, context)
    assert torch.equal(context.vfs_registry.get("energy", reader="engine"), torch.full((2,), 3.0))
    assert torch.equal(torch.get_rng_state(), before_rng)


def _clear_who() -> CommandNode:
    return CommandNode(type=CommandType.MODIFY, path="who", value_expr="where(true, -1, who)")


def _who_loop() -> CommandNode:
    return CommandNode(type=CommandType.FOR_EACH, collection_expr="who", body=[_energy_write()])


@pytest.mark.parametrize("order", ["write first", "loop first"])
def test_loop_in_a_parallel_branch_selects_from_the_entry_value(order: str) -> None:
    branches = [_clear_who(), _who_loop()]
    if order == "loop first":
        branches.reverse()
    command = command_compiler(SCHEMA).compile_command(CommandNode(type=CommandType.PARALLEL, parallel_commands=branches))
    registry = _registry()
    CommandExecutor().execute(command, ExecutionContext(target_index=1, vfs_registry=registry))
    # The loop visited the agent named on entry. The write lands in the bound world only.
    assert registry.get("energy", reader="engine").tolist() == [3.0, 9.0]
    assert registry.get("who", reader="engine").tolist() == [0, -1]


def test_loop_in_an_ordered_list_selects_from_the_earlier_write() -> None:
    compiler = command_compiler(SCHEMA)
    commands = [compiler.compile_command(node) for node in (_clear_who(), _who_loop())]
    registry = _registry()
    CommandExecutor().execute_commands(commands, ExecutionContext(target_index=1, vfs_registry=registry))
    # The loop reads the null just written, so it visits nobody.
    assert registry.get("energy", reader="engine").tolist() == [3.0, 3.0]
    assert registry.get("who", reader="engine").tolist() == [0, -1]


@pytest.mark.parametrize("row", [0, 2, -2])
def test_loop_refuses_any_other_row_before_its_body_writes(row: int) -> None:
    """No authored source can hold another world's row, so the guard is reached through a constructed operand."""
    command = replace(command_compiler(SCHEMA).compile_command(_who_loop()), collection_ast=Constant(row))
    registry = _registry()
    with pytest.raises(ValueError, match=rf"for_each element agent {row} is in world {row}, but this pipeline runs in world 1"):
        CommandExecutor().execute(command, ExecutionContext(target_index=1, vfs_registry=registry))
    assert registry.get("energy", reader="engine").tolist() == [3.0, 3.0]


def test_denied_stochastic_loop_body_precedes_compound_mutation_and_rng() -> None:
    registry = _registry(
        VariableDef(
            computed=False,
            bounds=None,
            id="constant",
            scope="agent",
            type="scalar",
            lifetime="episode",
            default=2.0,
            readable_by=["engine"],
            writable_by=[],
        ),
    )
    command = command_compiler({**SCHEMA, "constant": "float"}).compile_command(
        CommandNode(
            type=CommandType.PARALLEL,
            parallel_commands=[
                CommandNode(type=CommandType.MODIFY, path="energy", value_expr="9.0"),
                _random_loop([CommandNode(type=CommandType.MODIFY, path="constant", value_expr="2.0")]),
            ],
        )
    )
    torch.manual_seed(1)
    before_rng = torch.get_rng_state().clone()
    context = ExecutionContext(target_index=1, vfs_registry=registry)
    with pytest.raises(PermissionError, match="constant"):
        CommandExecutor().execute(command, context)
    assert torch.equal(context.vfs_registry.get("energy", reader="engine"), torch.full((2,), 3.0))
    assert torch.equal(registry.get("constant", reader="engine"), torch.full((2,), 2.0))
    assert torch.equal(torch.get_rng_state(), before_rng)


def test_collection_profile_denial_precedes_first_selected_item_mutation() -> None:
    profiles = {}
    for profile, writers in [("box", ("engine",)), ("binder", ())]:
        profiles[profile] = CompiledItemProfile(
            profile_name=profile,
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
    specs = (CollectionSpec("agent", "agent", "shelf", 3, tuple(profiles)),)
    manager = collection_manager(specs=specs, projection=None)
    registry, _ = meter_registry({"energy": torch.full((2,), 3.0)}, items_per_world=manager.items_per_world, item_profiles=profiles)
    manager.vfs_registry = registry
    for slot, profile in enumerate(profiles):
        item = manager.spawn_item(0, profile, (0, 0), current_tick=0)
        assert item is not None
        assert manager.collections.add(0, "shelf", item, owner=None, slot=slot)
    context = ExecutionContext(vfs_registry=registry, self_index=0, item_manager=manager)
    # The first item allows the write. The second denies the entire loop before it starts.
    command = command_compiler({"item.charge": "float"}, collections=specs).compile_command(
        CommandNode(
            type=CommandType.FOR_EACH,
            collection="shelf",
            body=[CommandNode(type=CommandType.MODIFY, path="item.charge", value_expr="9.0")],
        )
    )
    assert registry.item_vfs is not None
    before = registry.item_vfs.clone()
    with pytest.raises(PermissionError, match="binder"):
        CommandExecutor().execute(command, context)
    assert torch.equal(registry.item_vfs, before)
