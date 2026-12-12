"""Consolidated tests for meter dynamics and cascade effects (v2.1 configs)."""

import shutil

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.helpers.meter_variables import declared_meters, edit_meter_variable, meter_columns, tick_drain

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def cpu_env_factory(env_factory, cpu_device):
    """Convenience builder for CPU-bound VectorizedHamletEnv instances."""

    def _build(num_agents: int = 1):
        return env_factory(num_agents=num_agents, device_override=cpu_device)

    return _build


def _meter_view(env) -> torch.Tensor:
    """The meters, a live view: this pack declares its meters first, so they lead the agent state roster
    (every stored agent scalar, in declaration order)."""
    columns = meter_columns(env)
    assert list(columns.values()) == list(range(len(columns)))
    return env.vfs_registry.agent_state()[:, : len(columns)]


# =============================================================================
# Base Depletion Tests
# =============================================================================


class TestBaseDepletion:
    """Test per-step meter depletion mechanics."""

    def test_base_depletion_rates(self, cpu_env_factory):
        """Base depletion rates applied correctly by the authored tick rules."""
        env = cpu_env_factory()
        start_manual_episode(env)

        # Set all meters to 1.0
        _meter_view(env).copy_(torch.ones(1, 8))

        # Run one depletion cycle
        env._run_tick_phase(~env.dones)

        # Expected after depletion (configs/default_curriculum v2.1, L0_0_minimal):
        # energy:   1.0 - 0.010 = 0.990
        # health:   1.0 - 0.005 + 0.001 = 0.996
        # satiation:1.0 - 0.008 = 0.992
        # hygiene:  1.0 - 0.003 = 0.997
        # money:    1.0 - 0.000 = 1.000
        # fitness:  1.0 - 0.002 = 0.998
        # mood:     1.0 - 0.004 = 0.996
        # social:   1.0 - 0.006 = 0.994
        expected = torch.tensor([[0.99, 0.996, 0.992, 0.997, 1.0, 0.998, 0.996, 0.994]])
        assert torch.allclose(_meter_view(env), expected, atol=1e-4)

    def test_depletion_uses_the_mask_step_captured_at_entry(self, cpu_env_factory):
        """The phase helpers take the step-entry active mask; they never re-derive it from
        ``dones``, so an agent outside the mask is untouched even while ``dones`` says live."""
        env = cpu_env_factory(num_agents=2)
        start_manual_episode(env)
        _meter_view(env).copy_(torch.ones(2, 8))
        assert not env.dones.any()

        env._run_tick_phase(torch.tensor([True, False]))

        assert _meter_view(env)[0, env.vfs_registry.agent_state_columns["energy"]].item() < 1.0
        assert torch.equal(_meter_view(env)[1], torch.ones(8))

    def test_clamping_at_zero(self, cpu_env_factory):
        """Meters clamped at 0.0 (no negative values)."""
        env = cpu_env_factory()
        start_manual_episode(env)

        # Set all meters very low
        _meter_view(env).copy_(torch.full((1, 8), 0.001))

        # Run depletion (should clamp at 0.0)
        env._run_tick_phase(~env.dones)

        # All should be 0.0 or near-zero (except money which doesn't deplete)
        assert torch.all(_meter_view(env)[:, [0, 1, 2, 4, 5, 6, 7]] >= 0.0)
        assert torch.all(_meter_view(env)[:, [0, 1, 2, 4, 5, 6, 7]] <= 0.001)

    def test_step_drains_through_the_authored_tick_rule(self, cpu_env_factory):
        """The environment step drains a meter through the level's authored ``tick`` rule."""
        env = cpu_env_factory()
        _, step = start_manual_episode(env)
        assert tick_drain(env.level, "energy") > 0.0
        assert not hasattr(env, "meter_dynamics")
        initial_energy = _meter_view(env)[0, env.vfs_registry.agent_state_columns["energy"]].item()

        step(torch.tensor([env.action_ids["WAIT"]], device=env.device))

        assert _meter_view(env)[0, env.vfs_registry.agent_state_columns["energy"]].item() < initial_energy


class TestCascadeEffects:
    """Test meter cascade relationships."""

    # Secondary → Primary Cascades

    def test_low_satiation_affects_both_primaries(self, cpu_env_factory):
        """Low satiation damages both health AND energy (fundamental need)."""
        env = cpu_env_factory()
        start_manual_episode(env)

        energy_idx = env.vfs_registry.agent_state_columns["energy"]
        health_idx = env.vfs_registry.agent_state_columns["health"]
        satiation_idx = env.vfs_registry.agent_state_columns["satiation"]

        # Set satiation below threshold (0.3), primaries at 1.0
        _meter_view(env).copy_(torch.ones(1, 8))
        _meter_view(env)[0, satiation_idx] = 0.2  # satiation at 20% (below 30% threshold)
        initial_health = _meter_view(env)[0, health_idx].item()
        initial_energy = _meter_view(env)[0, energy_idx].item()

        # Apply cascade
        env._run_after_tick_phase(~env.dones)

        # Both should decrease
        assert _meter_view(env)[0, health_idx] < initial_health  # health decreased
        assert _meter_view(env)[0, energy_idx] < initial_energy  # energy decreased

        # Deficit = (0.3 - 0.2) / 0.3 = 0.333...
        # Health penalty = 0.004 * 0.333 = 0.00133...
        # Energy penalty = 0.006 * 0.333 = 0.002
        expected_health = 1.0 - (0.004 * (0.3 - 0.2) / 0.3)
        expected_energy = 1.0 - (0.006 * (0.3 - 0.2) / 0.3)

        assert torch.isclose(_meter_view(env)[0, health_idx], torch.tensor(expected_health), atol=1e-4)
        assert torch.isclose(_meter_view(env)[0, energy_idx], torch.tensor(expected_energy), atol=1e-4)

    def test_low_mood_affects_energy(self, cpu_env_factory):
        """Low mood damages energy (depressed → exhausted)."""
        env = cpu_env_factory()
        start_manual_episode(env)

        energy_idx = env.vfs_registry.agent_state_columns["energy"]
        mood_idx = env.vfs_registry.agent_state_columns["mood"]

        # Set mood below threshold, energy at 1.0
        _meter_view(env).copy_(torch.ones(1, 8))
        _meter_view(env)[0, mood_idx] = 0.1  # mood at 10%
        initial_energy = _meter_view(env)[0, energy_idx].item()

        # Apply cascade
        env._run_after_tick_phase(~env.dones)

        # Energy should decrease
        assert _meter_view(env)[0, energy_idx] < initial_energy

        # Deficit = (0.2 - 0.1) / 0.2 = 0.5
        # Energy penalty = 0.001 * 0.5 = 0.0005
        expected_energy = 1.0 - (0.001 * (0.2 - 0.1) / 0.2)
        assert torch.isclose(_meter_view(env)[0, energy_idx], torch.tensor(expected_energy), atol=1e-4)

    def test_high_satiation_no_penalty(self, cpu_env_factory):
        """Satiation above threshold → no penalties."""
        env = cpu_env_factory()
        start_manual_episode(env)

        energy_idx = env.vfs_registry.agent_state_columns["energy"]
        health_idx = env.vfs_registry.agent_state_columns["health"]
        satiation_idx = env.vfs_registry.agent_state_columns["satiation"]

        _meter_view(env).copy_(torch.ones(1, 8))
        _meter_view(env)[0, satiation_idx] = 0.8  # satiation at 80% (above threshold)

        initial_health = _meter_view(env)[0, health_idx].item()
        initial_energy = _meter_view(env)[0, energy_idx].item()

        env._run_after_tick_phase(~env.dones)

        # No change
        assert _meter_view(env)[0, health_idx] == initial_health
        assert _meter_view(env)[0, energy_idx] == initial_energy

    def test_cascades_sum_target_penalties_from_the_phase_entry_snapshot(self, cpu_env_factory):
        """Every ``after_tick`` cascade rule reads the phase-entry values; the penalties on one target
        sum, and a world outside the active mask is untouched."""
        env = cpu_env_factory(num_agents=2)
        start_manual_episode(env)
        index = meter_columns(env)
        _meter_view(env).copy_(torch.ones(2, 8))
        for name, value in (("satiation", 0.15), ("mood", 0.1), ("hygiene", 0.0)):
            _meter_view(env)[:, index[name]] = value

        env._run_after_tick_phase(torch.tensor([True, False]))

        expected_energy = 1.0 - (0.006 * ((0.3 - 0.15) / 0.3)) - (0.001 * ((0.2 - 0.1) / 0.2))
        expected_mood = 0.1 - (0.003 * ((0.4 - 0.0) / 0.4))
        assert torch.isclose(_meter_view(env)[0, index["energy"]], torch.tensor(expected_energy), atol=1e-7)
        assert torch.isclose(_meter_view(env)[0, index["mood"]], torch.tensor(expected_mood), atol=1e-7)
        assert _meter_view(env)[1, index["energy"]].item() == 1.0
        assert torch.isclose(_meter_view(env)[1, index["mood"]], torch.tensor(0.1))

    def test_step_applies_threshold_cascades_through_vtc_rules(self, tmp_path, test_config_pack_path, compile_universe, env_factory):
        """The step path applies the threshold cascades through the authored after_tick rules."""
        pack = tmp_path / "low_satiation"
        shutil.copytree(test_config_pack_path, pack, ignore=shutil.ignore_patterns(".compiled"))
        for meter in declared_meters(pack):
            edit_meter_variable(pack, meter, initial_value=0.2 if meter == "satiation" else 1.0)
        env = env_factory(universe=compile_universe(pack), level_name="L0_test", num_agents=1, device_override="cpu")
        _, step = start_manual_episode(env)
        energy_idx = env.vfs_registry.agent_state_columns["energy"]
        step(torch.tensor([env.action_ids["WAIT"]], device=env.device))

        passive_energy = 1.0 - tick_drain(env.level, "energy")
        passive_satiation = 0.2 - tick_drain(env.level, "satiation")
        expected_cascade_penalty = 0.006 * ((0.3 - passive_satiation) / 0.3)

        assert torch.isclose(
            _meter_view(env)[0, energy_idx],
            torch.tensor(passive_energy - expected_cascade_penalty, device=env.device),
            atol=1e-5,
        )

    # Note: the default curriculum expresses cascades as authored after_tick rules,
    # a small set of meter-to-meter edges (satiation→health/energy,
    # mood→energy, hygiene→mood/social). Legacy tertiary cascade patterns
    # (e.g., hygiene→fitness, social→energy) are no longer present in the
    # active configuration, so the corresponding tests have been removed
    # rather than asserting on behavior the runtime no longer implements.


def _terminal_dones(env):
    decision = env.level.terminal_program.apply(registry=env.vfs_registry, active=~env.dones, literals=env._terminal_literals)
    return env.dones | (decision.winner >= 0)


class TestTerminalConditions:
    """Test death conditions (energy ≤ 0, health ≤ 0)."""

    def test_health_zero_death(self, cpu_env_factory):
        """Health at 0 → death."""
        env = cpu_env_factory()
        start_manual_episode(env)

        health_idx = env.vfs_registry.agent_state_columns["health"]

        _meter_view(env).copy_(torch.ones(1, 8))
        _meter_view(env)[0, health_idx] = 0.0  # health at 0
        env.dones = torch.tensor([False])

        assert _terminal_dones(env)[0]

    def test_energy_zero_death(self, cpu_env_factory):
        """Energy at 0 → death."""
        env = cpu_env_factory()
        start_manual_episode(env)

        energy_idx = env.vfs_registry.agent_state_columns["energy"]

        _meter_view(env).copy_(torch.ones(1, 8))
        _meter_view(env)[0, energy_idx] = 0.0  # energy at 0
        env.dones = torch.tensor([False])

        assert _terminal_dones(env)[0]

    def test_both_primaries_above_zero_alive(self, cpu_env_factory):
        """Both primaries > 0 → alive."""
        env = cpu_env_factory()
        start_manual_episode(env)

        energy_idx = env.vfs_registry.agent_state_columns["energy"]
        health_idx = env.vfs_registry.agent_state_columns["health"]

        _meter_view(env).copy_(torch.ones(1, 8))
        _meter_view(env)[0, energy_idx] = 0.5  # energy at 50%
        _meter_view(env)[0, health_idx] = 0.5  # health at 50%
        env.dones = torch.tensor([False])

        assert not _terminal_dones(env)[0]


class TestMeterClamping:
    """Test that meters stay within [0, 1] bounds."""

    def test_no_negative_values_after_depletion(self, cpu_env_factory):
        """Meters don't go negative after depletion."""
        env = cpu_env_factory()
        start_manual_episode(env)

        # Set all meters very low
        _meter_view(env).copy_(torch.full((1, 8), 0.001))

        # Run multiple depletion cycles
        for _ in range(5):
            env._run_tick_phase(~env.dones)

        # All should be >= 0.0
        assert torch.all(_meter_view(env) >= 0.0)

    def test_no_overflow_above_one(self, cpu_env_factory):
        """Meters don't overflow above 1.0."""
        env = cpu_env_factory()
        start_manual_episode(env)

        # Set all meters to 1.0
        _meter_view(env).copy_(torch.ones(1, 8))

        # Meters should stay at or below 1.0
        assert torch.all(_meter_view(env) <= 1.0)


class TestMultiAgentMeters:
    """Test that agents have independent meter states."""

    def test_multi_agent_selective_death(self, cpu_env_factory):
        """Multiple agents: only those with primary=0 die."""
        env = cpu_env_factory(num_agents=3)
        start_manual_episode(env)

        energy_idx = env.vfs_registry.agent_state_columns["energy"]
        health_idx = env.vfs_registry.agent_state_columns["health"]

        _meter_view(env).copy_(torch.ones(3, 8))
        _meter_view(env)[0, health_idx] = 0.0  # Agent 0: health=0 → dead
        _meter_view(env)[1, energy_idx] = 0.0  # Agent 1: energy=0 → dead
        # Agent 2: both primaries > 0 → alive
        env.dones = torch.tensor([False, False, False])

        assert _terminal_dones(env).tolist() == [True, True, False]

    def test_agents_have_independent_meters(self, multi_agent_env):
        """Different agents have independent meter states."""
        start_manual_episode(multi_agent_env)

        energy_idx = multi_agent_env.vfs_registry.agent_state_columns["energy"]
        satiation_idx = multi_agent_env.vfs_registry.agent_state_columns["satiation"]

        # Modify one agent's meters
        _meter_view(multi_agent_env)[0, energy_idx] = 0.5  # Agent 0 energy = 50%
        _meter_view(multi_agent_env)[0, satiation_idx] = 0.3  # Agent 0 satiation = 30%

        # Other agents should be unaffected
        assert _meter_view(multi_agent_env)[1, energy_idx] != 0.5
        assert _meter_view(multi_agent_env)[2, energy_idx] != 0.5
        assert _meter_view(multi_agent_env)[3, energy_idx] != 0.5


# =============================================================================
# Full Cascade Integration Tests
# =============================================================================


class TestCascadeIntegration:
    """Test full cascade sequence (as called in step())."""

    def test_full_cascade_sequence(self, cpu_env_factory):
        """Test complete cascade: deplete → secondary → tertiary → check_dones."""
        env = cpu_env_factory()
        start_manual_episode(env)

        energy_idx = env.vfs_registry.agent_state_columns["energy"]
        health_idx = env.vfs_registry.agent_state_columns["health"]
        hygiene_idx = env.vfs_registry.agent_state_columns["hygiene"]
        satiation_idx = env.vfs_registry.agent_state_columns["satiation"]

        # Set meters to trigger cascades (hygiene + satiation)
        _meter_view(env).copy_(torch.ones(1, 8))
        _meter_view(env)[0, hygiene_idx] = 0.1  # hygiene at 10% (will cascade)
        _meter_view(env)[0, satiation_idx] = 0.2  # satiation at 20% (will cascade)

        initial_health = _meter_view(env)[0, health_idx].item()
        initial_energy = _meter_view(env)[0, energy_idx].item()

        # Run full cascade as in step()
        env._run_tick_phase(~env.dones)
        env._run_after_tick_phase(~env.dones)
        dones = _terminal_dones(env)

        # Health and energy should be reduced (cascade effects accumulate)
        assert _meter_view(env)[0, health_idx] < initial_health  # health decreased
        assert _meter_view(env)[0, energy_idx] < initial_energy  # energy decreased

        # Agent should still be alive (primaries not at 0 yet)
        assert not dones[0]
