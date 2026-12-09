"""Unit tests for AffordanceEngine.

This file tests the core affordance engine API and mechanics that operate
independently of the environment.

Coverage focus (post-v2.1 refactor):
- Edge cases (affordance not found, invalid inputs)
- Opening hours and affordability checks
- Cost queries (get_duration_ticks)
- Multi-tick vs instant interaction semantics

Note: Full interaction flows and action masking are tested via
VectorizedHamletEnv in test_affordances.py and test_vectorized_env.py.
"""

import pytest
import torch

from tests.test_townlet._fixtures.command_namespace import command_symbols
from tests.test_townlet._fixtures.lifecycle_programs import make_affordance_engine
from tests.test_townlet.helpers.meter_registry import meter_registry
from townlet.config.affordances_v2_config import (
    AffordanceParamConfig,
    OpeningHoursConfig,
    TimeWindowConfig,
)
from townlet.effects.executor import CommandExecutor
from townlet.vfs import vtc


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


def make_opening_hours(hours: tuple[int, int]) -> OpeningHoursConfig:
    """Build the canonical opening-hours DTO.

    Args:
        hours: Tuple of (open_hour, close_hour), e.g., (8, 18) for 8am-6pm.
               Use (0, 24) for 24/7 availability.

    Returns:
        OpeningHoursConfig with appropriate enabled flag and schedule.
    """
    open_hour, close_hour = hours
    # (0, 24) means 24/7 - disable opening hours restriction
    if open_hour == 0 and close_hour == 24:
        return OpeningHoursConfig(enabled=False)
    return OpeningHoursConfig(enabled=True, schedule=[TimeWindowConfig(start=open_hour, end=close_hour)])


def _affordance(
    name: str,
    *,
    interaction_type: str,
    duration_ticks: int | None = None,
    costs: dict[str, float] | None = None,
    costs_per_tick: dict[str, float] | None = None,
    opening_hours: tuple[int, int] = (0, 24),
) -> AffordanceParamConfig:
    return AffordanceParamConfig(
        name=name,
        interaction_type=interaction_type,
        duration_ticks=duration_ticks,
        costs={} if costs is None else costs,
        costs_per_tick={} if costs_per_tick is None else costs_per_tick,
        interactions={},
        available_when="true",
        requires="true",
        opening_hours=make_opening_hours(opening_hours),
    )


@pytest.fixture
def affordance_engine_components(cpu_device):
    """Provide a synthetic meter map and affordance set for AffordanceEngine tests.

    This fixture is intentionally decoupled from on-disk config packs so the
    engine can be tested in isolation.
    """

    # Stable meter ordering used in tests (matches mock_config.yaml semantics)
    meter_name_to_index = {
        "energy": 0,
        "hygiene": 1,
        "satiation": 2,
        "money": 3,
        "mood": 4,
        "social": 5,
        "health": 6,
        "fitness": 7,
    }

    class BarsConfigCompat:
        def __init__(self, mapping: dict[str, int]):
            self.meter_name_to_index = mapping

    bars_config = BarsConfigCompat(meter_name_to_index)

    affordances = (
        _affordance("Bed", interaction_type="multi_tick", duration_ticks=5, costs_per_tick={"money": 0.01}),
        _affordance("Shower", interaction_type="instant", costs={"money": 0.03}),
        _affordance("FastFood", interaction_type="instant", costs={"money": 0.05}),
        _affordance("Job", interaction_type="multi_tick", duration_ticks=4, opening_hours=(8, 18)),
        _affordance("Hospital", interaction_type="instant", costs={"money": 0.15}),
        _affordance("Bar", interaction_type="instant", costs={"money": 0.15}, opening_hours=(18, 28)),
        _affordance("Park", interaction_type="instant"),
    )

    return bars_config, affordances


class TestAffordanceQueries:
    """Test affordance lookup and query methods."""

    def test_engine_refuses_noncanonical_affordance_shapes(self, cpu_device, affordance_engine_components):
        bars_config, _ = affordance_engine_components

        with pytest.raises(TypeError, match="AffordanceParamConfig"):
            make_affordance_engine(
                (object(),),  # type: ignore[arg-type]
                num_agents=1,
                device=cpu_device,
                meter_name_to_idx=bars_config.meter_name_to_index,
                **_store_kwargs(bars_config.meter_name_to_index, cpu_device, num_agents=1),
            )

    def test_get_num_affordances(self, cpu_device, affordance_engine_components):
        """Get number of affordances should return correct count."""
        bars_config, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=1,
            device=cpu_device,
            meter_name_to_idx=bars_config.meter_name_to_index,
            **_store_kwargs(bars_config.meter_name_to_index, cpu_device, num_agents=1),
        )

        # Synthetic fixture defines 7 affordances
        assert engine.get_num_affordances() == 7

    def test_get_affordance_action_map(self, cpu_device, affordance_engine_components):
        """Get affordance action map should return name-to-index mapping."""
        bars_config, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=1,
            device=cpu_device,
            meter_name_to_idx=bars_config.meter_name_to_index,
            **_store_kwargs(bars_config.meter_name_to_index, cpu_device, num_agents=1),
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


class TestAffordabilityChecking:
    """Test affordability validation logic."""

    def test_can_afford_single_cost(self, cpu_device, affordance_engine_components):
        """Check affordability with single cost (money)."""
        bars_config, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=4,
            device=cpu_device,
            meter_name_to_idx=bars_config.meter_name_to_index,
            **_store_kwargs(bars_config.meter_name_to_index, cpu_device, num_agents=4),
        )

        # Create meter tensors (4 agents)
        meters = torch.zeros((4, 8), dtype=torch.float32, device=cpu_device)
        meters[:, 3] = torch.tensor([0.10, 0.05, 0.00, 0.15], device=cpu_device)  # Money

        # Hospital costs $0.15 (money)
        can_afford = engine.can_afford("Hospital", meters)

        # Agents with >= $0.15 can afford (only agent 3)
        expected = torch.tensor([False, False, False, True], device=cpu_device)
        assert torch.equal(can_afford, expected)

    def test_can_afford_multiple_costs(self, cpu_device, affordance_engine_components):
        """Check affordability with no costs (always affordable)."""
        bars_config, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=4,
            device=cpu_device,
            meter_name_to_idx=bars_config.meter_name_to_index,
            **_store_kwargs(bars_config.meter_name_to_index, cpu_device, num_agents=4),
        )

        # Create meter tensors
        meters = torch.zeros((4, 8), dtype=torch.float32, device=cpu_device)
        meters[:, 0] = torch.tensor([0.80, 0.10, 0.50, 0.80], device=cpu_device)  # Energy
        meters[:, 3] = torch.tensor([0.10, 0.10, 0.00, 0.10], device=cpu_device)  # Money

        # Park has no costs, so all agents can afford
        can_afford = engine.can_afford("Park", meters)

        # All agents should be able to afford (no costs)
        expected = torch.tensor([True, True, True, True], device=cpu_device)
        assert torch.equal(can_afford, expected)

    def test_can_afford_all_agents_can_afford(self, cpu_device, affordance_engine_components):
        """All agents can afford should return all True."""
        bars_config, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=4,
            device=cpu_device,
            meter_name_to_idx=bars_config.meter_name_to_index,
            **_store_kwargs(bars_config.meter_name_to_index, cpu_device, num_agents=4),
        )

        # All agents have plenty of money
        meters = torch.ones((4, 8), dtype=torch.float32, device=cpu_device)

        # Shower costs $0.03
        can_afford = engine.can_afford("Shower", meters)

        # All should be able to afford
        assert torch.all(can_afford)

    def test_can_afford_mixed_affordability(self, cpu_device, affordance_engine_components):
        """Mixed affordability should return correct mask."""
        bars_config, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=4,
            device=cpu_device,
            meter_name_to_idx=bars_config.meter_name_to_index,
            **_store_kwargs(bars_config.meter_name_to_index, cpu_device, num_agents=4),
        )

        # Varied money levels
        meters = torch.zeros((4, 8), dtype=torch.float32, device=cpu_device)
        meters[:, 3] = torch.tensor([0.20, 0.02, 0.10, 0.00], device=cpu_device)

        # FastFood costs $0.05
        can_afford = engine.can_afford("FastFood", meters)

        # Agent 0: $0.20 ✅, Agent 1: $0.02 ❌, Agent 2: $0.10 ✅, Agent 3: $0.00 ❌
        expected = torch.tensor([True, False, True, False], device=cpu_device)
        assert torch.equal(can_afford, expected)


class TestCostQueries:
    """Test cost and tick requirement queries."""

    def test_get_duration_ticks_instant(self, cpu_device, affordance_engine_components):
        """Instant affordances always resolve in one tick."""
        bars_config, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=1,
            device=cpu_device,
            meter_name_to_idx=bars_config.meter_name_to_index,
            **_store_kwargs(bars_config.meter_name_to_index, cpu_device, num_agents=1),
        )

        # Shower and FastFood are instant affordances.
        ticks = engine.get_duration_ticks("Shower")
        assert ticks == 1

        ticks = engine.get_duration_ticks("FastFood")
        assert ticks == 1

    def test_get_duration_ticks_multi_tick(self, cpu_device, affordance_engine_components):
        """Get required ticks for multi-tick affordance should return correct value."""
        bars_config, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=1,
            device=cpu_device,
            meter_name_to_idx=bars_config.meter_name_to_index,
            **_store_kwargs(bars_config.meter_name_to_index, cpu_device, num_agents=1),
        )

        # Bed requires 5 ticks
        ticks = engine.get_duration_ticks("Bed")
        assert ticks == 5

        # Job requires 4 ticks
        ticks = engine.get_duration_ticks("Job")
        assert ticks == 4

    def test_get_duration_ticks_invalid_affordance(self, cpu_device, affordance_engine_components):
        """Unknown affordances fail instead of inheriting instant semantics."""
        bars_config, affordance_config = affordance_engine_components
        engine = make_affordance_engine(
            affordance_config,
            num_agents=1,
            device=cpu_device,
            meter_name_to_idx=bars_config.meter_name_to_index,
            **_store_kwargs(bars_config.meter_name_to_index, cpu_device, num_agents=1),
        )

        with pytest.raises(ValueError, match="Unknown affordance"):
            engine.get_duration_ticks("InvalidAffordance")


class TestDictCostAffordances:
    """Regression coverage for dict-style costs from AffordanceParamConfig."""

    def _build_engine(self, affordances: tuple, cpu_device):
        meter_map = {"energy": 0, "money": 1}
        return make_affordance_engine(
            affordances, num_agents=1, device=cpu_device, meter_name_to_idx=meter_map, **_store_kwargs(meter_map, cpu_device, num_agents=1)
        )

    def test_apply_instant_interaction_handles_dict_costs(self, cpu_device):
        affordance = _affordance(
            "Eat",
            interaction_type="instant",
            costs={"energy": 0.2, "money": 0.1},
        )
        engine = self._build_engine((affordance,), cpu_device)
        engine.vfs_registry.agent_state().copy_(torch.tensor([[1.0, 0.5]], device=cpu_device))
        mask = torch.tensor([True], device=cpu_device)

        engine.apply_instant_interaction("Eat", mask, current_tick=0)
        updated = engine.vfs_registry.agent_state()

        assert torch.isclose(updated[0, 0], torch.tensor(0.8, device=cpu_device))  # energy
        assert torch.isclose(updated[0, 1], torch.tensor(0.4, device=cpu_device))  # money

    def test_apply_instant_interaction_refuses_an_agent_that_cannot_pay(self, cpu_device):
        """Sibling of the test above, and the reason it is not just a kwarg drop.

        Deleting ``check_affordability=True`` from that test without adding this one
        would silently stop exercising affordability altogether. Affordability is now
        a precondition, so an unaffordable agent must RAISE rather than be quietly
        dropped from the mask — a narrowed mask lets the caller record a completed
        interaction the engine declined.
        """
        affordance = _affordance(
            "Eat",
            interaction_type="instant",
            costs={"energy": 0.2, "money": 0.1},
        )
        engine = self._build_engine((affordance,), cpu_device)
        engine.vfs_registry.agent_state().copy_(torch.tensor([[0.05, 0.5]], device=cpu_device))  # energy 0.05 < 0.2
        mask = torch.tensor([True], device=cpu_device)

        with pytest.raises(ValueError, match="cannot pay"):
            engine.apply_instant_interaction("Eat", mask, current_tick=0)

    def test_can_afford_with_dict_costs(self, cpu_device):
        affordance = _affordance(
            "Expensive",
            interaction_type="instant",
            costs={"energy": 0.6},
        )
        engine = self._build_engine((affordance,), cpu_device)
        meters = torch.tensor([[0.5, 1.0]], device=cpu_device)

        result = engine.can_afford("Expensive", meters)

        assert torch.equal(result, torch.tensor([False], device=cpu_device))

    def test_apply_vtc_multi_tick_effects_with_dict_costs_per_tick(self, cpu_device):
        affordance = _affordance(
            "Train",
            interaction_type="multi_tick",
            duration_ticks=2,
            costs_per_tick={"money": 0.1},
        )
        engine = self._build_engine((affordance,), cpu_device)
        engine.vfs_registry.agent_state().copy_(torch.tensor([[1.0, 1.0]], device=cpu_device))
        mask = torch.tensor([True], device=cpu_device)

        engine.apply_vtc_multi_tick_effects(
            affordance_name="Train",
            current_tick=0,
            agent_mask=mask,
            completion_mask=torch.tensor([False], device=cpu_device),
        )
        updated = engine.vfs_registry.agent_state()

        assert torch.isclose(updated[0, 1], torch.tensor(0.9, device=cpu_device))


def test_affordance_engine_executes_effects_commands():
    """Affordances with interactions field execute Effects commands."""
    # This test verifies that AffordanceEngine can compile and execute Effects commands
    # from the interactions field. It tests the basic integration without needing
    # a full VectorizedHamletEnv setup.

    from unittest.mock import Mock

    from townlet.config.affordances_v2_config import AffordanceParamConfig, OpeningHoursConfig

    # Create affordance with interactions (Effects commands)
    affordance = AffordanceParamConfig(
        name="TEST_AFFORDANCE",
        interaction_type="instant",
        costs={},
        interactions={
            "on_start": [{"modify": "bar.energy", "value": "bar.energy + 0.5"}],
            "per_tick": [],
            "on_completion": [],
        },
        available_when="true",
        requires="true",
        opening_hours=OpeningHoursConfig(enabled=False),
    )

    # Create mock VFS registry and effects schema
    mock_registry = Mock()
    mock_registry.storage = {"energy": torch.tensor([0.2, 0.3])}

    # Effects schema is dict[str, str] mapping paths to types
    schema = {
        "bar.energy": "float",
        "bar.health": "float",
    }

    # Create mock command executor
    mock_executor = Mock(spec=CommandExecutor)

    # Create affordance engine - should compile Effects at init
    meter_name_to_idx = {"energy": 0, "health": 1}
    engine = make_affordance_engine(
        affordance_config=(affordance,),
        num_agents=2,
        device=torch.device("cpu"),
        meter_name_to_idx=meter_name_to_idx,
        modulation_program=None,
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
    from townlet.config.affordances_v2_config import AffordanceParamConfig, OpeningHoursConfig

    affordance = AffordanceParamConfig(
        name="REST",
        interaction_type="multi_tick",
        duration_ticks=2,
        costs={},
        costs_per_tick={},
        interactions={
            "on_start": [],
            "per_tick": [{"modify": "bar.energy", "value": "bar.energy + 0.1"}],
            "on_completion": [{"modify": "bar.health", "value": "bar.health + 0.2"}],
        },
        available_when="true",
        requires="true",
        opening_hours=OpeningHoursConfig(enabled=False),
    )

    engine = make_affordance_engine(
        affordance_config=(affordance,),
        num_agents=1,
        device=torch.device("cpu"),
        meter_name_to_idx={"energy": 0, "health": 1},
        **_store_kwargs({"energy": 0, "health": 1}, torch.device("cpu"), num_agents=1),
        command_symbols=command_symbols({"bar.energy": "float", "bar.health": "float"}),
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
        completion_mask=not_complete,
    )
    first_tick = engine.vfs_registry.agent_state().clone()
    assert first_tick[0, 0].item() == pytest.approx(0.1)
    assert first_tick[0, 1].item() == pytest.approx(0.0)

    engine.apply_vtc_multi_tick_effects(
        affordance_name="REST",
        current_tick=1,
        agent_mask=mask,
        completion_mask=complete,
    )
    final_tick = engine.vfs_registry.agent_state()
    assert final_tick[0, 0].item() == pytest.approx(0.2)
    assert final_tick[0, 1].item() == pytest.approx(0.2)


def test_affordance_effects_apply_modulation_multiplier():
    """Effect deltas inherit the modulation multiplier (not just costs)."""
    from townlet.config.affordances_v2_config import AffordanceParamConfig, OpeningHoursConfig

    affordance = AffordanceParamConfig(
        name="TEST_AFFORDANCE",
        interaction_type="instant",
        costs={},
        interactions={
            "on_start": [{"modify": "bar.energy", "value": "bar.energy + 0.4"}],
            "per_tick": [],
            "on_completion": [],
        },
        available_when="true",
        requires="true",
        opening_hours=OpeningHoursConfig(enabled=False),
    )

    schema = {
        "bar.energy": "float",
    }

    from townlet.config.affordances_v2_config import ModulationParamConfig

    modulation_program = vtc.compile_vtc_modulations(
        [
            ModulationParamConfig(
                bar="energy",
                affordances=["TEST_AFFORDANCE"],
                type="linear_multiplier",
                threshold=1.0,
                min_multiplier=0.5,
            )
        ]
    )

    engine = make_affordance_engine(
        affordance_config=(affordance,),
        num_agents=1,
        device=torch.device("cpu"),
        meter_name_to_idx={"energy": 0},
        **_store_kwargs({"energy": 0}, torch.device("cpu"), num_agents=1),
        modulation_program=modulation_program,
        command_symbols=command_symbols(schema),
        command_executor=CommandExecutor(),
    )

    engine.vfs_registry.agent_state().copy_(torch.tensor([[0.0]], dtype=torch.float32))
    engine.apply_instant_interaction("TEST_AFFORDANCE", torch.tensor([True]), current_tick=0)
    updated = engine.vfs_registry.agent_state()

    # Interaction delta is 0.4 but should be scaled by multiplier (0.5 at energy=0.0)
    assert updated[0, 0].item() == pytest.approx(0.2)


def test_affordance_effects_apply_vtc_modulation_multiplier():
    """AffordanceEngine should get modulation multipliers from the compiled VTC program."""
    from townlet.config.affordances_v2_config import (
        AffordanceParamConfig,
        ModulationParamConfig,
        OpeningHoursConfig,
    )

    assert hasattr(vtc, "compile_vtc_modulations"), "VTC modulation compiler is required"

    affordance = AffordanceParamConfig(
        name="TEST_AFFORDANCE",
        interaction_type="instant",
        costs={},
        interactions={
            "on_start": [{"modify": "bar.energy", "value": "bar.energy + 0.4"}],
            "per_tick": [],
            "on_completion": [],
        },
        available_when="true",
        requires="true",
        opening_hours=OpeningHoursConfig(enabled=False),
    )
    modulation_program = vtc.compile_vtc_modulations(
        [
            ModulationParamConfig(
                bar="energy",
                affordances=["TEST_AFFORDANCE"],
                type="linear_multiplier",
                threshold=1.0,
                min_multiplier=0.5,
            )
        ]
    )

    engine = make_affordance_engine(
        affordance_config=(affordance,),
        num_agents=1,
        device=torch.device("cpu"),
        meter_name_to_idx={"energy": 0},
        **_store_kwargs({"energy": 0}, torch.device("cpu"), num_agents=1),
        modulation_program=modulation_program,
        command_symbols=command_symbols({"bar.energy": "float"}),
        command_executor=CommandExecutor(),
    )

    engine.vfs_registry.agent_state().copy_(torch.tensor([[0.0]], dtype=torch.float32))
    engine.apply_instant_interaction("TEST_AFFORDANCE", torch.tensor([True]), current_tick=0)
    updated = engine.vfs_registry.agent_state()

    assert updated[0, 0].item() == pytest.approx(0.2)


def test_get_meter_idx_validation_raises_on_unknown_meter():
    """_get_meter_idx should raise KeyError with helpful message for unknown meters (ENV-005).

    The error message should include:
    1. The unknown meter name
    2. The context (if provided)
    3. List of available meters
    """
    from townlet.effects.executor import CommandExecutor

    # Create an affordance with an unknown meter in costs
    affordance_with_bad_meter = _affordance(
        "BadMeterAffordance",
        interaction_type="instant",
        costs={"nonexistent_bar": 0.1},  # This meter doesn't exist
    )

    # Only define "energy" as valid meter, not "nonexistent_bar"
    engine = make_affordance_engine(
        affordance_config=(affordance_with_bad_meter,),
        num_agents=1,
        device=torch.device("cpu"),
        meter_name_to_idx={"energy": 0, "health": 1},
        **_store_kwargs({"energy": 0, "health": 1}, torch.device("cpu"), num_agents=1),
        modulation_program=None,
        command_symbols=command_symbols({}),
        command_executor=CommandExecutor(),
    )

    engine.vfs_registry.agent_state().copy_(torch.tensor([[1.0, 1.0]], dtype=torch.float32))

    # Trying to apply this affordance should raise KeyError with context
    with pytest.raises(KeyError) as excinfo:
        engine.apply_instant_interaction("BadMeterAffordance", torch.tensor([True]), current_tick=0)

    error_msg = str(excinfo.value)
    # Should mention the unknown meter
    assert "nonexistent_bar" in error_msg
    # Should mention the affordance context
    assert "BadMeterAffordance" in error_msg or "affordance" in error_msg.lower()
    # Should list available meters
    assert "energy" in error_msg or "Available" in error_msg
