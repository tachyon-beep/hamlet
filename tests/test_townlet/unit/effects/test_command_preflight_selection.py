"""Policy preflight must not execute collection selection or change command order."""

import pytest
import torch

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet.helpers.item_catalog import collection_manager
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.schema import CommandNode, CommandType
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableDef


def _random_loop(body: list[CommandNode]) -> CommandNode:
    return CommandNode(type=CommandType.FOR_EACH, collection_expr="uniform(0.0, 1.0)", body=body)


def _energy_write() -> CommandNode:
    return CommandNode(type=CommandType.MODIFY, path="energy", value_expr="9.0")


def test_stochastic_loop_selects_once_and_reuses_the_exact_context() -> None:
    command = command_compiler({"energy": "float"}).compile_command(_random_loop([_energy_write()]))
    executor = CommandExecutor()
    reference = torch.Generator().manual_seed(1)
    selected = int((torch.rand((), generator=reference) * 1).item())
    expected_rng = reference.get_state().clone()
    expected = torch.full((2,), 3.0)
    expected[selected] = 9.0
    ambient = torch.get_rng_state().clone()
    stream = torch.Generator().manual_seed(1)
    context = ExecutionContext(target_index=0, vfs_registry=meter_registry({"energy": torch.full((2,), 3.0)})[0], rng=stream)
    executor.execute(command, context)
    assert torch.equal(context.vfs_registry.get("energy", reader="engine"), expected)
    assert torch.equal(stream.get_state(), expected_rng)

    # A later invocation resolves again; no plan may persist on the executor.
    selected_next = int((torch.rand((), generator=reference) * 1).item())
    expected[selected_next] = 9.0
    executor.execute(command, context)
    assert torch.equal(context.vfs_registry.get("energy", reader="engine"), expected)
    assert torch.equal(stream.get_state(), reference.get_state())
    assert torch.equal(torch.get_rng_state(), ambient)  # the world stream only, never the process stream


def test_loop_nested_under_compounds_evaluates_collection_once() -> None:
    command = command_compiler({"energy": "float"}).compile_command(
        CommandNode(
            type=CommandType.PARALLEL,
            parallel_commands=[
                CommandNode(type=CommandType.IF, condition_expr="1 > 0", then_commands=[_random_loop([_energy_write()])], else_commands=[])
            ],
        )
    )
    reference = torch.Generator().manual_seed(1)
    target = int((torch.rand((), generator=reference) * 1).item())
    expected = torch.full((2,), 3.0)
    expected[target] = 9.0
    stream = torch.Generator().manual_seed(1)
    context = ExecutionContext(target_index=0, vfs_registry=meter_registry({"energy": torch.full((2,), 3.0)})[0], rng=stream)
    CommandExecutor().execute(command, context)
    assert torch.equal(context.vfs_registry.get("energy", reader="engine"), expected)
    assert torch.equal(stream.get_state(), reference.get_state())


@pytest.mark.parametrize("kind", ["if", "switch"])
def test_unselected_branch_does_not_evaluate_stochastic_loop(kind: str) -> None:
    loop = _random_loop([_energy_write()])
    if kind == "if":
        command = CommandNode(type=CommandType.IF, condition_expr="0 > 1", then_commands=[loop], else_commands=[])
    else:
        command = CommandNode(type=CommandType.SWITCH, switch_expr="0", cases=[("1", [loop])], default_commands=[])
    command = command_compiler({"energy": "float"}).compile_command(command)
    torch.manual_seed(1)
    before_rng = torch.get_rng_state().clone()
    context = ExecutionContext(target_index=0, vfs_registry=meter_registry({"energy": torch.full((2,), 3.0)})[0])
    CommandExecutor().execute(command, context)
    assert torch.equal(context.vfs_registry.get("energy", reader="engine"), torch.full((2,), 3.0))
    assert torch.equal(torch.get_rng_state(), before_rng)


def _selector_registry() -> VariableRegistry:
    """Two worlds. Each one's ``selector`` names agent row 1, which only world 1 may bind."""
    registry, _ = meter_registry(
        {"energy": torch.full((2,), 3.0)},
        variables=[
            VariableDef(
                computed=False,
                bounds=None,
                id="selector",
                scope="global",
                type="scalar",
                lifetime="episode",
                default=1.0,
                readable_by=["engine"],
                writable_by=["engine"],
            )
        ],
    )
    return registry


def _selector_write() -> CommandNode:
    return CommandNode(type=CommandType.MODIFY, path="selector", value_expr="0.0")


def _selector_loop() -> CommandNode:
    return CommandNode(type=CommandType.FOR_EACH, collection_expr="selector", body=[_energy_write()])


@pytest.mark.parametrize("order", ["write first", "loop first"])
def test_loop_in_a_parallel_branch_selects_from_the_entry_value(order: str) -> None:
    branches = [_selector_write(), _selector_loop()]
    if order == "loop first":
        branches.reverse()
    command = command_compiler({"selector": "float", "energy": "float"}).compile_command(
        CommandNode(type=CommandType.PARALLEL, parallel_commands=branches)
    )
    registry = _selector_registry()
    CommandExecutor().execute(command, ExecutionContext(target_index=1, vfs_registry=registry))
    # The loop chose row 1, the entry value. The write lands in the bound world only.
    assert registry.get("energy", reader="engine").tolist() == [3.0, 9.0]
    assert registry.get("selector", reader="engine").tolist() == [1.0, 0.0]


def test_loop_in_an_ordered_list_selects_from_the_earlier_write() -> None:
    compiler = command_compiler({"selector": "float", "energy": "float"})
    commands = [compiler.compile_command(node) for node in (_selector_write(), _selector_loop())]
    registry = _selector_registry()
    # The loop reads the 0 just written. Row 0 is world 0's agent, so the world guard refuses it.
    with pytest.raises(ValueError, match=r"for_each element agent 0 is in world 0, but this pipeline runs in world 1"):
        CommandExecutor().execute_commands(commands, ExecutionContext(target_index=1, vfs_registry=registry))
    assert registry.get("energy", reader="engine").tolist() == [3.0, 3.0]
    assert registry.get("selector", reader="engine").tolist() == [1.0, 0.0]


def test_denied_stochastic_loop_body_precedes_compound_mutation_and_rng() -> None:
    registry, _ = meter_registry(
        {"energy": torch.full((2,), 3.0)},
        variables=[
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
            )
        ],
    )
    command = command_compiler({"energy": "float", "constant": "float"}).compile_command(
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
