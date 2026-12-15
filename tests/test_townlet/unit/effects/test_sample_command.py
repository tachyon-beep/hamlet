"""Tests for SAMPLE command compilation and execution."""

from __future__ import annotations

import pytest
import torch

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.schema import CommandNode, CommandType
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableDef
from townlet.world.expression.type_checker import TypeCheckError


def _compile(cmd: CommandNode, schema: dict[str, str]) -> CommandNode:
    return command_compiler(schema).compile_command(cmd)


def test_sample_uniform_compiles_and_executes_deterministically(cpu_device):
    cmd = CommandNode(
        type=CommandType.SAMPLE,
        sample_distribution="uniform",
        sample_params={"min": 0.0, "max": 1.0},
        sample_store_path="energy",
    )
    compiled = _compile(cmd, schema={"energy": "float"})

    store_a, bars_a = meter_registry({"energy": torch.zeros(3, device=cpu_device)})
    store_b, bars_b = meter_registry({"energy": torch.zeros(3, device=cpu_device)})

    ctx_a = ExecutionContext(vfs_registry=store_a, rng=torch.Generator().manual_seed(123))
    ctx_b = ExecutionContext(vfs_registry=store_b, rng=torch.Generator().manual_seed(123))

    executor = CommandExecutor()
    for world in range(len(bars_a["energy"])):
        executor.execute(compiled, ctx_a.copy(target_index=world))
    for world in range(len(bars_b["energy"])):
        executor.execute(compiled, ctx_b.copy(target_index=world))

    assert torch.all((bars_a["energy"] >= 0.0) & (bars_a["energy"] <= 1.0))
    # Identically seeded world streams yield identical samples
    assert torch.allclose(bars_a["energy"], bars_b["energy"])


def test_sample_bernoulli_respects_probability(cpu_device):
    cmd = CommandNode(
        type=CommandType.SAMPLE,
        sample_distribution="bernoulli",
        sample_params={"p": 1.0},
        sample_store_path="flag",
    )
    compiled = _compile(cmd, schema={"flag": "float"})

    store, bars = meter_registry({"flag": torch.zeros(2, device=cpu_device)})
    ctx = ExecutionContext(vfs_registry=store, rng=torch.Generator().manual_seed(1))
    for world in range(len(bars["flag"])):
        CommandExecutor().execute(compiled, ctx.copy(target_index=world))

    assert torch.allclose(bars["flag"], torch.ones_like(bars["flag"]))


def test_sample_categorical_returns_int_indices(cpu_device):
    cmd = CommandNode(
        type=CommandType.SAMPLE,
        sample_distribution="categorical",
        sample_params={"probs": [0.1, 0.9]},
        sample_store_path="class_id",
    )
    compiled = _compile(cmd, schema={"class_id": "int"})

    # A meter is a float32 registry row: the sampled index is cast to the store's dtype and stays a whole index.
    store, bars = meter_registry({"class_id": torch.zeros(1, device=cpu_device)})
    ctx = ExecutionContext(vfs_registry=store, rng=torch.Generator().manual_seed(7))
    for world in range(len(bars["class_id"])):
        CommandExecutor().execute(compiled, ctx.copy(target_index=world))

    assert bars["class_id"].dtype == torch.float32
    assert bars["class_id"].item() in (0.0, 1.0)


@pytest.mark.parametrize("kind,read_type,initial,dtype", [("scalar", "float", -1.0, torch.float32), ("int", "int", -1, torch.int64)])
def test_sample_categorical_into_a_registry_variable_stores_a_whole_index(cpu_device, kind, read_type, initial, dtype):
    """Each world stores a whole category index, using the declared destination's dtype."""
    cmd = CommandNode(
        type=CommandType.SAMPLE,
        sample_distribution="categorical",
        sample_params={"probs": [0.25, 0.0, 0.25, 0.5]},
        sample_store_path="choice",
    )
    compiled = _compile(cmd, schema={"choice": read_type})
    choice = VariableDef(
        computed=False,
        id="choice",
        scope="agent",
        type=kind,
        lifetime="episode",
        default=initial,
        readable_by=["engine"],
        writable_by=["engine"],
        bounds=None,
    )
    registry = VariableRegistry([choice], 64, cpu_device)
    ctx = ExecutionContext(vfs_registry=registry, rng=torch.Generator().manual_seed(11))
    for world in range(64):
        CommandExecutor().execute(compiled, ctx.copy(target_index=world))

    stored = registry.get("choice", reader="engine")
    assert stored.dtype == dtype
    assert set(stored.tolist()) <= {0.0, 2.0, 3.0} and len(set(stored.tolist())) > 1  # category 1 has probability 0
    assert torch.equal(stored, stored.round())


def test_sample_missing_param_rejected():
    cmd = CommandNode(
        type=CommandType.SAMPLE,
        sample_distribution="uniform",
        sample_params={"min": 0.0},  # missing max
        sample_store_path="energy",
    )
    compiler = command_compiler({"energy": "float"})
    with pytest.raises(TypeCheckError):
        compiler.compile_command(cmd)


def test_sample_requires_distribution_parameters_before_compilation():
    command = CommandNode(type=CommandType.SAMPLE, sample_distribution="uniform", sample_store_path="energy")
    with pytest.raises(TypeCheckError, match="sample_params"):
        _compile(command, {"energy": "float"})


def test_sample_refuses_uncompiled_parameters_before_reading_state_or_drawing():
    command = CommandNode(
        type=CommandType.SAMPLE, sample_distribution="uniform", sample_store_path="energy", sample_params={"min": 0.0, "max": 1.0}
    )
    store, bars = meter_registry({"energy": torch.ones(1)})
    generator = torch.Generator().manual_seed(77)
    before = generator.get_state()
    context = ExecutionContext(vfs_registry=store, rng=generator, target_index=0)
    with pytest.raises(ValueError, match="compiled sample parameters"):
        CommandExecutor().execute(command, context)
    assert bars["energy"].item() == 1
    assert torch.equal(before, generator.get_state())
