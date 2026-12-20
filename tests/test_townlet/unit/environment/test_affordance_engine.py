"""Unit tests for AffordanceEngine.

This file tests the core affordance engine API and mechanics that operate
independently of the environment.

Coverage focus:
- Edge cases (affordance not found, invalid inputs)
- Duration queries (get_duration_ticks)
- Multi-tick vs instant interaction semantics

Note: Full interaction flows and action masking are tested via
VectorizedHamletEnv in test_affordances.py and test_vectorized_env.py.
"""

import pytest
import torch

from tests.test_townlet._fixtures.command_namespace import command_symbols
from tests.test_townlet._fixtures.lifecycle_programs import make_affordance_engine
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.config.affordances_config import AffordanceParamConfig
from townlet.effects.executor import CommandExecutor


def _store_kwargs(meter_name_to_idx, device=None, *, num_agents):
    """A registry holding unit-interval meters, the engine's one store.

    The engine reads and writes meters (and their declared bounds) in the registry. These
    fixtures all use unit-interval meters; a test that needs a different ceiling (e.g. a
    money-like meter) should build its own registry rather than widen this helper.
    """
    resolved = device or torch.device("cpu")
    names = sorted(meter_name_to_idx, key=meter_name_to_idx.__getitem__)
    registry, _ = meter_registry(
        {name: torch.zeros(num_agents) for name in names},
        bounds=dict.fromkeys(names, (0.0, 1.0)),
        device=resolved,
    )
    return {"vfs_registry": registry}


def _affordance(
    name: str,
    *,
    interaction_type: str,
    duration_ticks: int | None = None,
) -> AffordanceParamConfig:
    return AffordanceParamConfig(
        name=name,
        interaction_type=interaction_type,
        duration_ticks=duration_ticks,
        interactions={},
        available_when="true",
        requires="true",
    )


@pytest.fixture
def affordance_engine_components(cpu_device):
    """Provide a synthetic meter map and affordance set for AffordanceEngine tests.

    This fixture is intentionally decoupled from on-disk config packs so the
    engine can be tested in isolation.
    """

    # Stable meter ordering used in tests
    meter_columns = {
        "energy": 0,
        "hygiene": 1,
        "satiation": 2,
        "money": 3,
        "mood": 4,
        "social": 5,
        "health": 6,
        "fitness": 7,
    }

    affordances = (
        _affordance("Bed", interaction_type="multi_tick", duration_ticks=5),
        _affordance("Shower", interaction_type="instant"),
        _affordance("FastFood", interaction_type="instant"),
        _affordance("Job", interaction_type="multi_tick", duration_ticks=4),
        _affordance("Hospital", interaction_type="instant"),
        _affordance("Bar", interaction_type="instant"),
        _affordance("Park", interaction_type="instant"),
    )

    return meter_columns, affordances


class TestAffordanceQueries:
    """Test affordance lookup and query methods."""

    def test_engine_refuses_noncanonical_affordance_shapes(self, cpu_device, affordance_engine_components):
        meter_columns, _ = affordance_engine_components

        with pytest.raises(TypeError, match="AffordanceParamConfig"):
            make_affordance_engine(
                (object(),),  # type: ignore[arg-type]
                num_agents=1,
                device=cpu_device,
                **_store_kwargs(meter_columns, cpu_device, num_agents=1),
            )

    def test_get_num_affordances(self, cpu_device, affordance_engine_components):
        """Get number of affordances should return correct count."""
        meter_columns, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=1,
            device=cpu_device,
            **_store_kwargs(meter_columns, cpu_device, num_agents=1),
        )

        # Synthetic fixture defines 7 affordances
        assert engine.get_num_affordances() == 7

    def test_get_affordance_action_map(self, cpu_device, affordance_engine_components):
        """Get affordance action map should return name-to-index mapping."""
        meter_columns, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=1,
            device=cpu_device,
            **_store_kwargs(meter_columns, cpu_device, num_agents=1),
        )

        action_map = engine.get_affordance_action_map()

        # Should be a dict
        assert isinstance(action_map, dict)

        # Synthetic fixture defines 7 affordances
        assert len(action_map) == 7

        # Should contain expected affordances from synthetic fixture
        assert "Bed" in action_map
        assert "Hospital" in action_map
        assert "Job" in action_map

        # Indices should be integers
        assert all(isinstance(idx, int) for idx in action_map.values())


class TestDurationQueries:
    """Test tick requirement queries."""

    def test_get_duration_ticks_instant(self, cpu_device, affordance_engine_components):
        """Instant affordances always resolve in one tick."""
        meter_columns, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=1,
            device=cpu_device,
            **_store_kwargs(meter_columns, cpu_device, num_agents=1),
        )

        # Shower and FastFood are instant affordances.
        ticks = engine.get_duration_ticks("Shower")
        assert ticks == 1

        ticks = engine.get_duration_ticks("FastFood")
        assert ticks == 1

    def test_get_duration_ticks_multi_tick(self, cpu_device, affordance_engine_components):
        """Get required ticks for multi-tick affordance should return correct value."""
        meter_columns, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=1,
            device=cpu_device,
            **_store_kwargs(meter_columns, cpu_device, num_agents=1),
        )

        # Bed requires 5 ticks
        ticks = engine.get_duration_ticks("Bed")
        assert ticks == 5

        # Job requires 4 ticks
        ticks = engine.get_duration_ticks("Job")
        assert ticks == 4

    def test_get_duration_ticks_invalid_affordance(self, cpu_device, affordance_engine_components):
        """Unknown affordances fail instead of inheriting instant semantics."""
        meter_columns, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=1,
            device=cpu_device,
            **_store_kwargs(meter_columns, cpu_device, num_agents=1),
        )

        with pytest.raises(ValueError, match="Unknown affordance"):
            engine.get_duration_ticks("InvalidAffordance")


def test_affordance_engine_executes_effects_commands():
    """Affordances with interactions field execute Effects commands."""
    # This test verifies that AffordanceEngine can compile and execute Effects commands
    # from the interactions field. It tests the basic integration without needing
    # a full VectorizedHamletEnv setup.

    from unittest.mock import Mock

    from townlet.config.affordances_config import AffordanceParamConfig

    # Create affordance with interactions (Effects commands)
    affordance = AffordanceParamConfig(
        name="TEST_AFFORDANCE",
        interaction_type="instant",
        interactions={
            "on_start": [{"modify": "energy", "value": "energy + 0.5"}],
            "per_tick": [],
            "on_completion": [],
        },
        available_when="true",
        requires="true",
    )

    # Create mock VFS registry and effects schema
    mock_registry = Mock()
    mock_registry.storage = {"energy": torch.tensor([0.2, 0.3])}

    # Effects schema is dict[str, str] mapping paths to types
    schema = {
        "energy": "float",
        "health": "float",
    }

    # Create mock command executor
    mock_executor = Mock(spec=CommandExecutor)

    # Create affordance engine - should compile Effects at init
    engine = make_affordance_engine(
        affordance_config=(affordance,),
        num_agents=2,
        device=torch.device("cpu"),
        vfs_registry=mock_registry,
        command_symbols=command_symbols(schema),
        command_executor=mock_executor,
    )

    # Verify compilation happened
    assert "TEST_AFFORDANCE" in engine.compiled_affordances
    compiled = engine.compiled_affordances["TEST_AFFORDANCE"]

    # Verify on_start commands were compiled
    assert len(compiled.on_start) > 0

    # Verify other stages are empty
    assert len(compiled.per_tick) == 0
    assert len(compiled.on_completion) == 0


def test_vtc_multi_tick_effects_apply_completion_commands_only_for_completion_mask():
    """VTC completion masks should be the only trigger for on_completion commands."""
    from townlet.config.affordances_config import AffordanceParamConfig

    affordance = AffordanceParamConfig(
        name="REST",
        interaction_type="multi_tick",
        duration_ticks=2,
        interactions={
            "on_start": [],
            "per_tick": [{"modify": "energy", "value": "energy + 0.1"}],
            "on_completion": [{"modify": "health", "value": "health + 0.2"}],
        },
        available_when="true",
        requires="true",
    )

    engine = make_affordance_engine(
        affordance_config=(affordance,),
        num_agents=1,
        device=torch.device("cpu"),
        **_store_kwargs({"energy": 0, "health": 1}, torch.device("cpu"), num_agents=1),
        command_symbols=command_symbols({"energy": "float", "health": "float"}),
        command_executor=CommandExecutor(),
    )

    engine.vfs_registry.agent_state().copy_(torch.tensor([[0.0, 0.0]], dtype=torch.float32))
    mask = torch.tensor([True])
    not_complete = torch.tensor([False])
    complete = torch.tensor([True])

    engine.apply_vtc_multi_tick_effects(
        affordance_name="REST",
        current_tick=0,
        agent_mask=mask,
        start_mask=mask,
        completion_mask=not_complete,
    )
    first_tick = engine.vfs_registry.agent_state().clone()
    assert first_tick[0, 0].item() == pytest.approx(0.1)
    assert first_tick[0, 1].item() == pytest.approx(0.0)

    engine.apply_vtc_multi_tick_effects(
        affordance_name="REST",
        current_tick=1,
        agent_mask=mask,
        start_mask=not_complete,
        completion_mask=complete,
    )
    final_tick = engine.vfs_registry.agent_state()
    assert final_tick[0, 0].item() == pytest.approx(0.2)
    assert final_tick[0, 1].item() == pytest.approx(0.2)
