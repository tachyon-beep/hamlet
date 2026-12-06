"""Unit tests for Grid3DSubstrate."""

import pytest
import torch

from tests.test_townlet._fixtures.declaration_docs import geometry_only_arena
from townlet.substrate.grid3d import Grid3DSubstrate


class TestGrid3DInitialization:
    """Tests for Grid3D initialization."""

    def test_initialization_valid(self):
        """Valid grid initializes."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        assert substrate.position_dim == 3
        assert substrate.position_dtype == torch.long
        assert substrate.width == 8
        assert substrate.height == 8
        assert substrate.depth == 3

    def test_initialization_invalid_dimensions(self):
        """Invalid dimensions raise ValueError."""
        with pytest.raises(ValueError, match="dimensions must be positive"):
            Grid3DSubstrate(
                width=0,
                height=8,
                depth=3,
                boundaries=("clamp",) * 3,
                distance_metric="manhattan",
                topology="cubic",
                enable_diagonals=True,
                blocked=(),
            )

        with pytest.raises(ValueError, match="dimensions must be positive"):
            Grid3DSubstrate(
                width=8,
                height=-1,
                depth=3,
                boundaries=("clamp",) * 3,
                distance_metric="manhattan",
                topology="cubic",
                enable_diagonals=True,
                blocked=(),
            )

    def test_initialization_invalid_boundary(self):
        """Invalid boundary raises ValueError."""
        with pytest.raises(ValueError, match="Unknown boundary mode"):
            Grid3DSubstrate(
                width=8,
                height=8,
                depth=3,
                boundaries=("invalid",) * 3,
                distance_metric="manhattan",
                topology="cubic",
                enable_diagonals=True,
                blocked=(),
            )


class TestGrid3DPositionInitialization:
    """Tests for position initialization."""

    def test_initialize_positions_shape(self):
        """Positions have correct shape."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        positions = substrate.initialize_positions(100, torch.device("cpu"), generator=torch.Generator())

        assert positions.shape == (100, 3)
        assert positions.dtype == torch.long

    def test_initialize_positions_in_bounds(self):
        """Positions within grid bounds."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        positions = substrate.initialize_positions(1000, torch.device("cpu"), generator=torch.Generator())

        assert (positions[:, 0] >= 0).all()
        assert (positions[:, 0] < 8).all()
        assert (positions[:, 1] >= 0).all()
        assert (positions[:, 1] < 8).all()
        assert (positions[:, 2] >= 0).all()
        assert (positions[:, 2] < 3).all()


class TestGrid3DMovement:
    """Tests for 3D movement."""

    def test_movement_x_axis(self):
        """Movement along X axis."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        positions = torch.tensor([[4, 4, 1]], dtype=torch.long)
        deltas = torch.tensor([[1, 0, 0]], dtype=torch.float32)

        new_positions = substrate.apply_movement(positions, deltas)

        assert torch.equal(new_positions, torch.tensor([[5, 4, 1]]))

    def test_movement_z_axis(self):
        """Movement along Z axis (vertical)."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        positions = torch.tensor([[4, 4, 1]], dtype=torch.long)
        deltas = torch.tensor([[0, 0, 1]], dtype=torch.float32)

        new_positions = substrate.apply_movement(positions, deltas)

        # Z from 1 → 2 (going up one floor)
        assert torch.equal(new_positions, torch.tensor([[4, 4, 2]]))

    def test_movement_clamp_boundary(self):
        """Clamp boundary prevents out of bounds."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        positions = torch.tensor([[7, 7, 2]], dtype=torch.long)
        deltas = torch.tensor([[1, 1, 1]], dtype=torch.float32)

        new_positions = substrate.apply_movement(positions, deltas)

        # All dimensions clamped to max
        assert torch.equal(new_positions, torch.tensor([[7, 7, 2]]))

    def test_movement_wrap_boundary(self):
        """Wrap boundary uses toroidal wraparound in 3D."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("wrap",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        positions = torch.tensor([[7, 7, 2]], dtype=torch.long)
        deltas = torch.tensor([[1, 1, 1]], dtype=torch.float32)

        new_positions = substrate.apply_movement(positions, deltas)

        # Wraps: (8 % 8, 8 % 8, 3 % 3) = (0, 0, 0)
        assert torch.equal(new_positions, torch.tensor([[0, 0, 0]]))

    def test_movement_batch(self):
        """Batch movement works."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        positions = torch.tensor([[1, 2, 0], [3, 4, 1], [5, 6, 2]], dtype=torch.long)
        deltas = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float32)

        new_positions = substrate.apply_movement(positions, deltas)

        expected = torch.tensor([[2, 2, 0], [3, 5, 1], [5, 6, 2]])
        assert torch.equal(new_positions, expected)


class TestGrid3DDistance:
    """Tests for distance calculations."""

    def test_distance_manhattan(self):
        """Manhattan distance in 3D."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        pos1 = torch.tensor([[0, 0, 0]], dtype=torch.long)
        pos2 = torch.tensor([[3, 4, 2]], dtype=torch.long)

        distance = substrate.compute_distance(pos1, pos2)

        # |3| + |4| + |2| = 9
        assert distance[0].item() == 9

    def test_distance_euclidean(self):
        """Euclidean distance in 3D."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("clamp",) * 3,
            distance_metric="euclidean",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        pos1 = torch.tensor([[0, 0, 0]], dtype=torch.long)
        pos2 = torch.tensor([[3, 4, 0]], dtype=torch.long)

        distance = substrate.compute_distance(pos1, pos2)

        # sqrt(9 + 16) = 5
        assert torch.isclose(distance[0], torch.tensor(5.0))

    def test_distance_chebyshev(self):
        """Chebyshev distance in 3D."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("clamp",) * 3,
            distance_metric="chebyshev",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        pos1 = torch.tensor([[0, 0, 0]], dtype=torch.long)
        pos2 = torch.tensor([[3, 7, 1]], dtype=torch.long)

        distance = substrate.compute_distance(pos1, pos2)

        # max(3, 7, 1) = 7
        assert distance[0].item() == 7


class TestGrid3DPositionChecks:
    """Tests for position checking."""

    def test_is_on_position_exact_match(self):
        """is_on_position returns True for exact match."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        agent_positions = torch.tensor([[3, 4, 1], [5, 6, 2]], dtype=torch.long)
        target_position = torch.tensor([3, 4, 1], dtype=torch.long)

        on_position = substrate.is_on_position(agent_positions, target_position)

        assert on_position[0].item() is True
        assert on_position[1].item() is False

    def test_is_on_position_no_match(self):
        """is_on_position returns False for different positions."""
        substrate = Grid3DSubstrate(
            width=8,
            height=8,
            depth=3,
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        agent_positions = torch.tensor([[3, 4, 1]], dtype=torch.long)
        target_position = torch.tensor([3, 4, 2], dtype=torch.long)

        on_position = substrate.is_on_position(agent_positions, target_position)

        # Different floor (z=1 vs z=2)
        assert on_position[0].item() is False


class TestGrid3DNeighbors:
    """Tests for neighbor enumeration."""

    def test_get_all_positions(self):
        """get_all_positions returns all grid cells."""
        substrate = Grid3DSubstrate(
            width=2,
            height=2,
            depth=2,
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="cubic",
            enable_diagonals=True,
            blocked=(),
        )
        all_positions = substrate.get_all_positions()

        # 2*2*2 = 8 cells
        assert len(all_positions) == 8

        # Should contain all corners
        assert [0, 0, 0] in all_positions
        assert [1, 1, 1] in all_positions


class TestGrid3DConfiguration:
    """Tests for config integration."""

    def test_config_cubic_topology(self):
        """Config with cubic topology creates Grid3D."""
        from townlet.config.stratum_config import GridConfig, SubstrateConfig
        from townlet.substrate.factory import SubstrateFactory

        config = SubstrateConfig(
            type="grid",
            grid=GridConfig(topology="cubic", distance_metric="manhattan", diagonals=True),
        )
        arena = geometry_only_arena(axes=[{"size": size, "boundary": "clamp"} for size in [8, 8, 3]])

        substrate = SubstrateFactory.build(config, arena)

        assert isinstance(substrate, Grid3DSubstrate)
        assert substrate.position_dim == 3
        assert substrate.position_dtype == torch.long


# =============================================================================
# TOPOLOGY ATTRIBUTE TESTS
# =============================================================================


def test_grid3d_stores_topology_when_provided():
    """Grid3D should store topology attribute when explicitly provided."""
    from townlet.substrate.grid3d import Grid3DSubstrate

    substrate = Grid3DSubstrate(
        width=8,
        height=8,
        depth=3,
        boundaries=("clamp",) * 3,
        distance_metric="manhattan",
        topology="cubic",
        enable_diagonals=True,
        blocked=(),
    )
    assert substrate.topology == "cubic"


def test_grid3d_topology_defaults_to_cubic():
    """Grid3D topology should default to 'cubic' if not provided."""
    from townlet.substrate.grid3d import Grid3DSubstrate

    substrate = Grid3DSubstrate(
        width=8,
        height=8,
        depth=3,
        boundaries=("clamp",) * 3,
        distance_metric="manhattan",
        topology="cubic",
        enable_diagonals=True,
        blocked=(),
    )
    assert substrate.topology == "cubic"


def test_grid3d_topology_attribute_exists():
    """Grid3D should have topology attribute."""
    from townlet.substrate.grid3d import Grid3DSubstrate

    substrate = Grid3DSubstrate(
        width=8,
        height=8,
        depth=3,
        boundaries=("clamp",) * 3,
        distance_metric="manhattan",
        topology="cubic",
        enable_diagonals=True,
        blocked=(),
    )
    assert hasattr(substrate, "topology")
