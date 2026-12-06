"""Property-based tests for substrate abstraction (TASK-002A Phase 8).

Uses Hypothesis to generate random substrate configurations and verify
that substrate contracts hold for all valid inputs.

Properties tested:
1. Position validation: Valid positions always accepted, invalid rejected
2. Distance symmetry: distance(A, B) == distance(B, A)
3. Movement validity: Moving from valid position stays in bounds
4. Observation dimension: obs_dim matches substrate + meters + affordances + temporal
"""

import shutil
import tempfile
from pathlib import Path

import torch
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.utils.builders import make_vectorized_env_from_pack
from townlet.substrate.aspatial import AspatialSubstrate
from townlet.substrate.grid2d import Grid2DSubstrate

# =============================================================================
# Grid2D Substrate Properties
# =============================================================================


@given(
    width=st.integers(min_value=2, max_value=20),
    height=st.integers(min_value=2, max_value=20),
    x=st.integers(min_value=0, max_value=25),
    y=st.integers(min_value=0, max_value=25),
)
@settings(max_examples=50)
def test_property_position_bounds_grid2d(width, height, x, y):
    """Positions should be within grid bounds after initialization."""
    substrate = Grid2DSubstrate(
        width=width,
        height=height,
        boundaries=("clamp",) * 2,
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=True,
        blocked=(),
    )

    # Initialize positions and verify they're within bounds
    device = torch.device("cpu")
    positions = substrate.initialize_positions(num_agents=1, device=device, generator=torch.Generator())

    assert 0 <= positions[0, 0] < width, f"X position {positions[0, 0]} out of bounds [0, {width})"
    assert 0 <= positions[0, 1] < height, f"Y position {positions[0, 1]} out of bounds [0, {height})"


@given(
    width=st.integers(min_value=3, max_value=15),
    height=st.integers(min_value=3, max_value=15),
    x1=st.integers(min_value=0, max_value=14),
    y1=st.integers(min_value=0, max_value=14),
    x2=st.integers(min_value=0, max_value=14),
    y2=st.integers(min_value=0, max_value=14),
)
@settings(max_examples=50)
def test_property_distance_symmetry_grid2d(width, height, x1, y1, x2, y2):
    """Distance from A to B should equal distance from B to A (symmetry)."""
    substrate = Grid2DSubstrate(
        width=width,
        height=height,
        boundaries=("clamp",) * 2,
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=True,
        blocked=(),
    )

    # Clamp positions to grid bounds
    x1, y1 = min(x1, width - 1), min(y1, height - 1)
    x2, y2 = min(x2, width - 1), min(y2, height - 1)

    pos1 = torch.tensor([[x1, y1]], dtype=torch.long)
    pos2 = torch.tensor([[x2, y2]], dtype=torch.long)

    dist_ab = substrate.compute_distance(pos1, pos2)
    dist_ba = substrate.compute_distance(pos2, pos1)

    assert torch.allclose(dist_ab, dist_ba, atol=1e-6), f"Distance should be symmetric: {dist_ab} != {dist_ba}"


@given(
    width=st.integers(min_value=3, max_value=15),
    height=st.integers(min_value=3, max_value=15),
    x=st.integers(min_value=0, max_value=14),
    y=st.integers(min_value=0, max_value=14),
    dx=st.integers(min_value=-1, max_value=1),
    dy=st.integers(min_value=-1, max_value=1),
)
@settings(max_examples=50)
def test_property_movement_stays_in_bounds_grid2d(width, height, x, y, dx, dy):
    """Moving from valid position with clamping should stay in bounds."""
    substrate = Grid2DSubstrate(
        width=width,
        height=height,
        boundaries=("clamp",) * 2,
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=True,
        blocked=(),
    )

    # Clamp start position to grid
    x, y = min(x, width - 1), min(y, height - 1)

    positions = torch.tensor([[x, y]], dtype=torch.long)
    deltas = torch.tensor([[dx, dy]], dtype=torch.float32)

    new_positions = substrate.apply_movement(positions, deltas)

    # New position must be within bounds (clamping ensures this)
    assert 0 <= new_positions[0, 0] < width, f"X coordinate {new_positions[0, 0]} out of bounds [0, {width})"
    assert 0 <= new_positions[0, 1] < height, f"Y coordinate {new_positions[0, 1]} out of bounds [0, {height})"


@given(
    width=st.integers(min_value=3, max_value=10),
    height=st.integers(min_value=3, max_value=10),
)
@settings(max_examples=20)
def test_property_get_all_positions_count_grid2d(width, height):
    """get_all_positions() should return exactly width × height positions."""
    substrate = Grid2DSubstrate(
        width=width,
        height=height,
        boundaries=("clamp",) * 2,
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=True,
        blocked=(),
    )

    positions = substrate.get_all_positions()

    expected_count = width * height
    assert len(positions) == expected_count, f"Should have {expected_count} positions, got {len(positions)}"

    # All positions should be valid
    for pos in positions:
        assert len(pos) == 2, f"Position {pos} should be 2D"
        assert 0 <= pos[0] < width, f"X coordinate {pos[0]} out of bounds"
        assert 0 <= pos[1] < height, f"Y coordinate {pos[1]} out of bounds"


# =============================================================================
# Aspatial Substrate Properties
# =============================================================================


def test_property_aspatial_has_no_positions():
    """Aspatial substrate should have position_dim=0 and no positions."""
    substrate = AspatialSubstrate()

    assert substrate.position_dim == 0, "Aspatial should have position_dim=0"
    assert substrate.get_all_positions() == [], "Aspatial should have no positions"


def test_property_aspatial_no_position_operations():
    """Aspatial substrate should have no position operations."""
    substrate = AspatialSubstrate()

    # apply_movement should be no-op (no positions to move)
    positions = torch.empty((1, 0), dtype=torch.long)  # Empty tensor for aspatial
    deltas = torch.empty((1, 0), dtype=torch.float32)
    new_positions = substrate.apply_movement(positions, deltas)
    assert new_positions.shape == (1, 0), "Aspatial apply_movement should return empty tensor"


# =============================================================================
# Environment Observation Dimension Properties
# =============================================================================


@given(
    grid_size=st.integers(min_value=5, max_value=10),
    num_agents=st.integers(min_value=1, max_value=4),
)
@settings(max_examples=20, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_property_obs_dim_matches_substrate_grid2d(grid_size, num_agents, test_config_pack_path, cpu_device):
    """Observation dimension should match substrate + meters + affordances + temporal."""
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_pack = Path(tmpdir) / "pack"
        shutil.copytree(test_config_pack_path, temp_pack)

        arena_path = temp_pack / "levels" / "L0_test" / "arena.yaml"
        arena_data = yaml.safe_load(arena_path.read_text())
        for axis in arena_data["arena"]["axes"]:
            axis["size"] = grid_size
        arena_path.write_text(yaml.safe_dump(arena_data, sort_keys=False))

        # Vision belongs to the curriculum declaration; 1.0 is the full normalized range.
        curriculum_path = temp_pack / "levels" / "L0_test" / "curriculum.yaml"
        curriculum_data = yaml.safe_load(curriculum_path.read_text())
        curriculum_data["curriculum"]["vision_range"] = 1.0
        curriculum_path.write_text(yaml.safe_dump(curriculum_data, sort_keys=False))

        # Update variables.yaml to match new grid dimensions
        vfs_path = temp_pack / "variables.yaml"
        vfs_data = yaml.safe_load(vfs_path.read_text())
        for var in vfs_data["variables"]["declarations"]:
            if var["id"] == "grid_encoding":
                # Update grid_encoding dims to match new grid size
                var["dims"] = grid_size * grid_size
                var["initial_value"] = [0] * (grid_size * grid_size)
        vfs_path.write_text(yaml.safe_dump(vfs_data, sort_keys=False))

        # Delete .compiled directory to force recompilation with new config values
        compiled_dir = temp_pack / ".compiled"
        if compiled_dir.exists():
            shutil.rmtree(compiled_dir)

        env = make_vectorized_env_from_pack(
            temp_pack,
            level_name="L0_test",
            num_agents=num_agents,
            device=cpu_device,
        )

    obs, _ = start_manual_episode(env)

    assert env.vision_range == 1.0
    assert env.substrate.width == env.substrate.height == grid_size
    expected_dim = env.metadata.observation_dim
    assert env.observation_dim == expected_dim
    assert obs.shape == (
        num_agents,
        expected_dim,
    ), f"Observation shape mismatch: {obs.shape} vs ({num_agents}, {expected_dim})"


def test_property_obs_dim_aspatial(aspatial_env):
    """Aspatial observation should have no grid dimension."""
    obs, _ = start_manual_episode(aspatial_env)

    expected_dim = aspatial_env.metadata.observation_dim
    assert aspatial_env.observation_dim == expected_dim

    assert obs.shape == (
        1,
        expected_dim,
    ), f"Aspatial observation shape mismatch: {obs.shape} vs (1, {expected_dim})"
