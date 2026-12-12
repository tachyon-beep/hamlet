"""Test environment substrate integration (core functionality)."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tests.test_townlet.helpers.manual_episode import start_manual_episode, start_vector_action_episode
from tests.test_townlet.helpers.meter_variables import meter_columns
from tests.test_townlet.regressions.fixtures.episode_lanes import build_compiled_parent, step_named_actions
from townlet.substrate.grid2d import Grid2DSubstrate

L0_DRIVES = [
    ("L0_0_minimal", 0.5, 0.5),
    ("L0_5_dual_resource", 0.0, 0.1),
]


@pytest.mark.parametrize("level,low_weight,normal_weight", L0_DRIVES)
def test_l0_energy_crisis_changes_the_published_intrinsic_component(compile_universe, level, low_weight, normal_weight):
    universe = compile_universe(Path("configs/default_curriculum"), primary_level=level)
    worlds = tuple(f"reward-{i}" for i in range(universe.get_level(level).run.identity.worlds))
    parent = build_compiled_parent(universe, worlds)
    env = parent.env
    energy = env.vfs_registry.agent_state_columns["energy"]
    evaluate_profiles = env._evaluate_vfs_profiles

    def force_energy():
        env.vfs_registry.agent_state()[:, energy] = 0.5
        env.vfs_registry.agent_state()[0, energy] = 0.15
        evaluate_profiles()

    with patch.object(env, "_evaluate_vfs_profiles", side_effect=force_energy):
        parent.enter()
    state = step_named_actions(parent, ("WAIT",) * len(worlds))
    assert not env.dones.any()
    assert env.vfs_registry.agent_state()[:2, energy].tolist() == pytest.approx([0.14, 0.49])

    components = state.info["reward_components"]
    raw = components["provider_intrinsic_raw"][:2]
    scale = components["runtime_intrinsic_scale"][:2]
    assert (raw > 0).all()
    assert scale.tolist() == [1.0, 1.0]
    assert components["intrinsic"][:2].tolist() == pytest.approx((raw * scale * raw.new_tensor([low_weight, normal_weight])).tolist())


NEEDS_WORLDS = 8


@pytest.mark.parametrize("level", ["L0_0_minimal", "L0_5_dual_resource"])
def test_l0_needs_policy_survives_the_horizon_where_wait_only_dies(compile_universe, level):
    """Feasibility, not strategy: a scripted needs policy lives to the time limit in every world; WAIT-only dies.

    World 0 waits; the others each get their own affordance layout and run a needs policy over whichever of
    SLEEP, DOCTOR, EAT and WORK the level deploys. A level whose meters kill at a fixed tick whatever the
    policy, or whose survival hangs on one lucky layout, fails here.
    """
    universe = compile_universe(Path("configs/default_curriculum"), primary_level=level)
    worlds = ("wait",) + tuple(f"needs-{index}" for index in range(NEEDS_WORLDS))
    env, step = start_vector_action_episode(universe, level=level, worlds=worlds)
    wait, interact = env.action_ids["WAIT"], env.action_ids["INTERACT"]
    moves = {tuple(action.delta): action.id for action in env.action_space.actions if action.type == "movement"}
    meter = meter_columns(env)
    deployed = set(env.affordance_layout.slots)
    # Commit to a need until it is met. Low energy pre-empts everything, since every action spends it,
    # and WORK ends after one paid shift.
    current: list[str | None] = [None] * len(worlds)
    shift_start: list[float] = [0.0] * len(worlds)

    def met(world: int, need: str, value: dict[str, float]) -> bool:
        if need == "SLEEP":
            return value["energy"] >= 0.95
        if need == "DOCTOR":
            return value["health"] >= 0.8 or value["money"] < 20
        if need == "EAT":
            return value["satiation"] >= 0.8 or value["money"] < 5
        return value["money"] > shift_start[world]

    def goal(world: int) -> str | None:
        value = {name: env.vfs_registry.agent_state()[world, index].item() for name, index in meter.items()}
        if value["energy"] < 0.5:
            current[world] = "SLEEP"
        need = current[world]
        if need is not None and not met(world, need, value):
            return need
        current[world] = None
        if value["energy"] < 0.7 or value["mood"] < 0.3:
            current[world] = "SLEEP"
        elif "DOCTOR" in deployed and value["health"] < 0.5 and value["money"] >= 20:
            current[world] = "DOCTOR"
        elif "EAT" in deployed and value["satiation"] < 0.5 and value["money"] >= 5:
            current[world] = "EAT"
        elif "WORK" in deployed and value["money"] < 30 and value["energy"] >= 0.85:
            current[world] = "WORK"
            shift_start[world] = value["money"]
        return current[world]

    def toward(world: int, name: str) -> int:
        dx, dy = (env.affordance_layout[name][world] - env.positions[world]).sign().tolist()
        return moves[(dx, 0)] if dx else moves[(0, dy)] if dy else interact

    time_limit = env.level.curriculum.curriculum.episode.time_limit
    wait_death = None
    for tick in range(1, time_limit):
        actions = [wait]
        for world in range(1, len(worlds)):
            need = goal(world)
            actions.append(wait if need is None else toward(world, need))
        result = step(torch.tensor(actions))
        dead = [world for world in range(1, len(worlds)) if result.dones[world]]
        assert not dead, f"needs policy died at tick {tick} in worlds {dead}"
        if wait_death is None and result.dones[0]:
            wait_death = tick

    assert wait_death is not None, "WAIT-only never died within the level time limit"


def test_env_loads_substrate_config(cpu_env_factory):
    """Environment should load substrate.yaml and create substrate instance."""
    # Use canonical v2.1 test config pack via cpu_env_factory default
    env = cpu_env_factory(num_agents=1)

    # Verify substrate loaded
    assert not hasattr(env, "grid_size")
    assert env.substrate.width == 8
    assert env.substrate.height == 8


def test_env_substrate_accessible(cpu_env_factory):
    """Environment should expose substrate for inspection."""
    env = cpu_env_factory(num_agents=1)

    # Verify substrate is accessible and correct type
    assert hasattr(env, "substrate")
    assert isinstance(env.substrate, Grid2DSubstrate)
    assert env.substrate.width == 8


def test_env_initializes_positions_within_arena(cpu_env_factory):
    """Reset places all worlds within the compiled substrate."""
    env = cpu_env_factory(num_agents=5)

    # Reset environment
    start_manual_episode(env)

    # Spawn positions use the compiled substrate rank and dtype.
    assert env.positions.shape == (5, 2)  # [num_agents, position_dim]
    assert env.positions.dtype == torch.long
    assert env.positions.device == torch.device("cpu")

    # Positions should be within grid bounds
    assert (env.positions >= 0).all()
    assert (env.positions < 8).all()


def test_env_applies_movement_via_substrate(cpu_env_factory):
    """Environment should use substrate.apply_movement() for boundary handling."""
    env = cpu_env_factory(num_agents=1)

    _, step = start_manual_episode(env)
    up = env.action_ids["UP"]
    action = torch.tensor([up], dtype=torch.long, device=env.device)
    x, y = env.positions[0].tolist()
    for expected_y in range(y - 1, -1, -1):
        step(action)
        assert env.positions[0].tolist() == [x, expected_y]

    assert not env.get_action_masks()[0, up]
    with pytest.raises(ValueError, match="legal in the actual predecessor"):
        step(action)
    assert env.positions[0].tolist() == [x, 0]


def test_env_randomizes_affordances_within_arena(cpu_env_factory):
    """Randomized affordances occupy distinct cells within the arena."""
    env = cpu_env_factory(num_agents=1)

    # The episode's reset draws its layout.
    start_manual_episode(env)

    # All affordances should have valid positions within grid
    for affordance_name, position in env.affordance_layout.items():
        assert position.shape == (1, 2)  # [x, y]
        assert (position >= 0).all()
        assert (position < 8).all()

    # Affordances should not overlap (each at unique position)
    positions_list = [tuple(pos[0].tolist()) for _, pos in env.affordance_layout.items()]
    assert len(positions_list) == len(set(positions_list))  # All unique


# =============================================================================
# INTEGRATION TESTS (from TASK-002A)
# =============================================================================
# Phase 4 complete - integration tests enabled
# pytestmark = pytest.mark.skip(reason="Phase 4 (Environment Integration) not yet complete")


@pytest.mark.parametrize(
    "config_name",
    [
        "L0_0_minimal",
        "L0_5_dual_resource",
        "L1_full_observability",
        "L2_partial_observability",
        "L3_temporal_mechanics",
    ],
)
def test_env_observation_dim_unchanged(cpu_env_factory, config_name):
    """Environment observation_dim should match compiled universe metadata (BUG-43)."""
    pack_root = Path("configs/default_curriculum")
    env = cpu_env_factory(config_dir=pack_root, level_name=config_name, num_agents=1)

    # BUG-43: After curriculum masking fix, obs_dim comes from compiled universe metadata
    # The environment should use the obs_dim from the compiled universe, not calculate it
    # This obs_dim is constant across curriculum levels (e.g., L1 and L2 both have 121)
    # because both spatial views (grid_encoding and local_window) are always present (one masked)

    # Environment obs_dim should match universe metadata
    assert env.observation_dim == env.universe.metadata.observation_dim

    # Observation shape should match obs_dim
    obs, _ = start_manual_episode(env)
    assert obs.shape[1] == env.observation_dim

    # Verify substrate loaded correctly
    assert env.substrate is not None
    assert env.substrate.position_dim == 2  # 2D grid


@pytest.mark.parametrize(
    "config_name,expected_grid_size",
    [
        ("L0_0_minimal", 3),
        ("L0_5_dual_resource", 7),
        ("L1_full_observability", 8),
        ("L2_partial_observability", 8),
        ("L3_temporal_mechanics", 8),
    ],
)
def test_env_substrate_dimensions(cpu_env_factory, config_name, expected_grid_size):
    """Environment substrate should have correct grid dimensions."""
    pack_root = Path("configs/default_curriculum")
    env = cpu_env_factory(config_dir=pack_root, level_name=config_name, num_agents=1)

    # Substrate should be Grid2D with correct dimensions
    assert env.substrate.width == expected_grid_size
    assert env.substrate.height == expected_grid_size
    assert env.substrate.width == env.substrate.height  # Square grid


def test_env_substrate_boundary_behavior(cpu_env_factory):
    """Environment substrate should use clamp boundary (legacy behavior)."""
    env = cpu_env_factory(num_agents=1)

    # Test boundary clamping (agent at edge trying to move out of bounds)
    positions = torch.tensor([[0, 0]], dtype=torch.long, device="cpu")  # Top-left corner
    action_deltas = torch.tensor([[-1, -1]], dtype=torch.long, device="cpu")  # Try to move up-left

    new_positions = env.substrate.apply_movement(positions, action_deltas)

    # Should clamp to [0, 0] (not wrap or bounce)
    assert (new_positions == torch.tensor([[0, 0]], dtype=torch.long)).all()


def test_env_substrate_distance_metric(cpu_env_factory):
    """Environment substrate should use manhattan distance (legacy behavior)."""
    env = cpu_env_factory(num_agents=1)

    # Test manhattan distance calculation
    pos1 = torch.tensor([[0, 0]], dtype=torch.long, device="cpu")
    pos2 = torch.tensor([[3, 4]], dtype=torch.long, device="cpu")

    distance = env.substrate.compute_distance(pos1, pos2)

    # Manhattan distance: |3-0| + |4-0| = 7
    assert distance.item() == 7.0


# =============================================================================
# BACKWARD COMPATIBILITY TESTS (from TASK-002A)
# =============================================================================
# REMOVED: test_grid_size_overridden_by_substrate
# REMOVED: test_aspatial_preserves_grid_size_parameter
#
# These backward compatibility tests validated legacy parameter override behavior
# where grid_size in training.yaml could conflict with substrate.yaml dimensions.
#
# Current behavior (Universe Compiler): substrate.yaml is single source of truth.
# grid_size parameter in training.yaml is strictly forbidden (extra="forbid").
#
# Rationale: Pre-release (0 users) = no backwards compatibility needed.
# =============================================================================


# =============================================================================
# ACTION SPACE BUILDER INTEGRATION (TASK-002B Phase 4)
# =============================================================================


def test_vectorized_env_loads_composed_action_space(cpu_env_factory):
    """VectorizedHamletEnv should load the compiled action space.

    Verifies the environment exposes the compiled runtime action artifact.
    """
    env = cpu_env_factory(num_agents=1)

    # Should have composed action space (substrate + custom)
    assert hasattr(env, "action_space"), "Environment should have action_space attribute"
    assert env.action_space.action_dim >= 6  # At least substrate actions

    # action_dim should match action_space
    assert env.action_dim == env.action_space.action_dim

    # Should expose action name→id mapping (no hardcoded formulas)
    assert "INTERACT" in env.action_ids
    assert "WAIT" in env.action_ids

    # Indices should be valid (within action space bounds)
    assert 0 <= env.action_ids["INTERACT"] < env.action_dim
    assert 0 <= env.action_ids["WAIT"] < env.action_dim


def test_action_masks_include_base_masking(cpu_env_factory):
    """Action masks should start with base mask from ActionSpace.

    TDD Test (RED phase): Verifies get_action_masks() uses
    action_space.get_base_action_mask() for disabled action masking.

    This test verifies integration between get_action_masks() and ActionSpace,
    even though all actions are currently enabled (enabled_actions loading is future task).
    """
    from unittest.mock import patch

    env = cpu_env_factory(num_agents=2)

    start_manual_episode(env)

    # Mock the get_base_action_mask to verify it's being called
    with patch.object(env.action_space, "get_base_action_mask", wraps=env.action_space.get_base_action_mask) as mock_base_mask:
        # Call get_action_masks
        masks = env.get_action_masks()

        # Verify get_base_action_mask was called
        mock_base_mask.assert_called_once()

        # Verify it was called with correct arguments
        call_args = mock_base_mask.call_args
        assert call_args.kwargs["num_agents"] == 2
        assert call_args.kwargs["device"] == torch.device("cpu")

    # Verify shape and dtype
    assert masks.shape == (2, env.action_dim), f"Mask shape should be (2, {env.action_dim}), got {masks.shape}"
    assert masks.dtype == torch.bool, "Masks should be bool tensor"
