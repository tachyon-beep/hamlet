"""Tests for effect execution context."""

import torch

from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.effects.context import ExecutionContext
from townlet.vfs.registry import VariableRegistry
from townlet.vfs.schema import VariableDef


class DummyEffectManager:
    def spawn_effect(self, *args, **kwargs):
        raise RuntimeError("spawn_effect not supported in DummyEffectManager")


class DummyItemManager:
    def spawn_item(self, *args, **kwargs):
        raise RuntimeError("spawn_item not supported in DummyItemManager")


def test_execution_context_bar_access():
    """ExecutionContext provides access to bar tensors."""
    bar_storage = {
        "energy": torch.tensor([1.0, 0.5, 0.8]),
        "health": torch.tensor([0.9, 0.7, 1.0]),
    }

    meter_store, bar_storage = meter_registry(bar_storage)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=None,
        target_index=0,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    energy = context.get_path("energy")
    assert energy.item() == 1.0


def test_execution_context_vfs_access():
    """ExecutionContext provides access to VFS variables."""
    variables = [
        VariableDef(
            computed=False,
            bounds=None,
            id="day_count",
            scope="global",
            type="scalar",
            lifetime="episode",
            readable_by=["agent", "engine"],
            writable_by=["engine"],
            default=0.0,
        ),
        VariableDef(
            computed=False,
            bounds=None,
            id="motivation",
            scope="agent",
            type="scalar",
            lifetime="episode",
            readable_by=["agent", "engine"],
            writable_by=["engine"],
            default=1.0,
        ),
    ]
    registry = VariableRegistry(variables=variables, num_agents=3, device=torch.device("cpu"))

    # Set initial values
    registry.set("day_count", torch.tensor([42.0, 7.0, 3.0]), writer="engine")  # one row per world
    registry.set("motivation", torch.tensor([1.0, 0.8, 1.2]), writer="engine")

    context = ExecutionContext(
        vfs_registry=registry,
        self_index=None,
        target_index=0,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    day_count = context.get_path("day_count")
    assert day_count.item() == 42.0
    # Bound to agent 1, the context reads its own world's row.
    assert torch.equal(context.copy(target_index=1).get_path("day_count"), torch.tensor(7.0))

    motivation = context.get_path("motivation")
    assert motivation.item() == 1.0


def test_execution_context_target_prefix():
    """ExecutionContext resolves 'target.' prefix."""
    bar_storage = {"energy": torch.tensor([1.0, 0.5, 0.8])}

    meter_store, bar_storage = meter_registry(bar_storage)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=None,
        target_index=1,  # Target is agent index 1
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    # target.bar.energy should resolve to energy[1]
    target_energy = context.get_path("energy")
    assert target_energy.item() == 0.5


def test_execution_context_set_path():
    """ExecutionContext can mutate bar/VFS values."""
    bar_storage = {"energy": torch.tensor([1.0, 0.5, 0.8])}

    meter_store, bar_storage = meter_registry(bar_storage)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=None,
        target_index=0,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    # Mutate energy
    context.set_path("energy", torch.tensor(0.9))

    assert torch.equal(bar_storage["energy"], torch.tensor([0.9, 0.5, 0.8]))


# --- Self prefix tests ---


def test_execution_context_self_prefix_bar():
    """ExecutionContext resolves 'self.' prefix for bars."""
    import pytest

    bar_storage = {"energy": torch.tensor([1.0, 0.5, 0.8])}

    meter_store, bar_storage = meter_registry(bar_storage)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=2,
        target_index=None,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    # self.bar.energy should resolve to energy[2]
    self_energy = context.get_path("energy")
    assert self_energy.item() == pytest.approx(0.8)


def test_execution_context_self_prefix_vfs():
    """A bare agent variable is the addressed agent's row (``self`` here, S1)."""
    import pytest

    variables = [
        VariableDef(
            computed=False,
            bounds=None,
            id="motivation",
            scope="agent",
            type="scalar",
            lifetime="episode",
            readable_by=["agent", "engine"],
            writable_by=["engine"],
            default=1.0,
        ),
    ]
    registry = VariableRegistry(variables=variables, num_agents=3, device=torch.device("cpu"))
    registry.set("motivation", torch.tensor([1.0, 0.8, 1.2]), writer="engine")

    context = ExecutionContext(
        vfs_registry=registry,
        self_index=1,
        target_index=None,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    self_motivation = context.get_path("motivation")
    assert self_motivation.item() == pytest.approx(0.8)


# --- Affordance availability tests ---


# --- Target VFS tests ---


def test_execution_context_target_vfs():
    """ExecutionContext resolves '' for agent VFS variables."""
    import pytest

    variables = [
        VariableDef(
            computed=False,
            bounds=None,
            id="motivation",
            scope="agent",
            type="scalar",
            lifetime="episode",
            readable_by=["agent", "engine"],
            writable_by=["engine"],
            default=1.0,
        ),
    ]
    registry = VariableRegistry(variables=variables, num_agents=3, device=torch.device("cpu"))
    registry.set("motivation", torch.tensor([1.0, 0.8, 1.2]), writer="engine")

    context = ExecutionContext(
        vfs_registry=registry,
        self_index=0,
        target_index=2,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    # target.vfs.motivation should resolve to motivation[2]
    target_motivation = context.get_path("motivation")
    assert target_motivation.item() == pytest.approx(1.2)


def test_execution_context_set_target_vfs():
    """ExecutionContext can set '' for agent VFS variables."""
    variables = [
        VariableDef(
            computed=False,
            bounds=None,
            id="motivation",
            scope="agent",
            type="scalar",
            lifetime="episode",
            readable_by=["agent", "engine"],
            writable_by=["engine"],
            default=1.0,
        ),
    ]
    registry = VariableRegistry(variables=variables, num_agents=3, device=torch.device("cpu"))
    registry.set("motivation", torch.tensor([1.0, 0.8, 1.2]), writer="engine")

    context = ExecutionContext(
        vfs_registry=registry,
        self_index=0,
        target_index=1,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    # Set target.vfs.motivation
    context.set_path("motivation", torch.tensor(0.5))

    # Verify it was set
    all_motivation = registry.get("motivation", reader="engine")
    assert all_motivation[1].item() == 0.5


# --- Error path tests ---


def test_execution_context_item_state_without_a_bound_item_raises():
    """``item.<x>`` names the bound item; a context bound to none refuses it."""
    import pytest

    context = ExecutionContext(
        vfs_registry=None,
        self_index=0,
        target_index=None,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    with pytest.raises(ValueError, match="bound to no item"):
        context.get_path("item.durability")


def test_execution_context_bar_not_found_raises():
    """ExecutionContext raises KeyError for unknown bar."""
    import pytest

    bar_storage = {"energy": torch.tensor([1.0, 0.5, 0.8])}

    meter_store, bar_storage = meter_registry(bar_storage)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=0,
        target_index=1,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    with pytest.raises(KeyError, match="unknown_bar"):
        context.get_path("unknown_bar")


def test_execution_context_vfs_registry_not_set_raises():
    """ExecutionContext raises when VFS registry not set for vfs. paths."""
    import pytest

    context = ExecutionContext(
        vfs_registry=None,  # Not set!
        self_index=0,
        target_index=0,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    with pytest.raises(ValueError, match="VFS registry not set"):
        context.get_path("some_var")


def test_execution_context_invalid_path_raises():
    """ExecutionContext raises for invalid paths."""
    import pytest

    context = ExecutionContext(
        vfs_registry=None,
        self_index=0,
        target_index=0,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    with pytest.raises(ValueError, match="not a reference spelling"):
        context.get_path("invalid.path.here")


# --- Copy/override tests ---


def test_execution_context_copy():
    """ExecutionContext.copy() creates shallow copy with overrides."""
    bar_storage = {"energy": torch.tensor([1.0, 0.5, 0.8])}

    meter_store, bar_storage = meter_registry(bar_storage)
    context = ExecutionContext(
        vfs_registry=meter_store,
        self_index=0,
        target_index=1,
        effect_manager=DummyEffectManager(),
        item_manager=DummyItemManager(),
    )

    # Copy with override
    copied = context.copy(self_index=2, target_index=0)

    assert copied.self_index == 2
    assert copied.target_index == 0
    # Original unchanged
    assert context.self_index == 0
    assert context.target_index == 1
    # Shared reference to the registry (the one store, meters included)
    assert copied.vfs_registry is meter_store
