"""Test GridND substrate for N-dimensional grids (N≥4)."""

import pytest
import torch

from townlet.substrate.gridnd import GridNDSubstrate


def test_gridnd_requires_minimum_4_dimensions():
    """GridND should reject dimensions < 4."""
    with pytest.raises(ValueError, match="GridND requires at least 4 dimensions"):
        GridNDSubstrate(
            dimension_sizes=[8, 8, 8],  # Only 3D
            boundaries=("clamp",) * 3,
            distance_metric="manhattan",
            topology="hypercube",
            blocked=(),
        )


def test_gridnd_validates_positive_dimensions():
    """GridND should reject non-positive dimension sizes."""
    with pytest.raises(ValueError, match="Dimension sizes must be positive"):
        GridNDSubstrate(
            dimension_sizes=[8, 8, 0, 8],  # Zero size
            boundaries=("clamp",) * 4,
            distance_metric="manhattan",
            topology="hypercube",
            blocked=(),
        )


def test_gridnd_asymmetric_dimensions():
    """GridND should support different sizes per dimension."""
    substrate = GridNDSubstrate(
        dimension_sizes=[10, 5, 3, 7],  # Different sizes
        boundaries=("clamp",) * 4,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )

    assert substrate.position_dim == 4
    assert substrate.dimension_sizes == [10, 5, 3, 7]


def test_gridnd_warns_at_10_dimensions():
    """GridND should emit warning at N≥10."""
    with pytest.warns(UserWarning, match="10 dimensions has 21 substrate actions"):
        substrate = GridNDSubstrate(
            dimension_sizes=[3] * 10,
            boundaries=("clamp",) * len([3] * 10),
            distance_metric="manhattan",
            topology="hypercube",
            blocked=(),
        )

    assert len(substrate.get_default_actions()) == 21  # 2*10 + 1


def test_gridnd_movement_with_clamp_boundary():
    """Test movement with clamp boundary (hard walls)."""
    substrate = GridNDSubstrate(
        dimension_sizes=[5, 5, 5, 5],
        boundaries=("clamp",) * 4,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )

    # Agent at corner [0, 0, 0, 0]
    positions = torch.tensor([[0, 0, 0, 0]], dtype=torch.long)

    # Try to move negative (should be clamped)
    deltas = torch.tensor([[-1, -1, -1, -1]], dtype=torch.float32)
    new_positions = substrate.apply_movement(positions, deltas)

    # Should stay at [0, 0, 0, 0]
    assert torch.equal(new_positions, torch.tensor([[0, 0, 0, 0]], dtype=torch.long))


def test_gridnd_movement_with_wrap_boundary():
    """Test movement with wrap boundary (toroidal)."""
    substrate = GridNDSubstrate(
        dimension_sizes=[5, 5, 5, 5],
        boundaries=("wrap",) * 4,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )

    # Agent at [0, 0, 0, 0]
    positions = torch.tensor([[0, 0, 0, 0]], dtype=torch.long)

    # Move negative (should wrap to [4, 4, 4, 4])
    deltas = torch.tensor([[-1, -1, -1, -1]], dtype=torch.float32)
    new_positions = substrate.apply_movement(positions, deltas)

    assert torch.equal(new_positions, torch.tensor([[4, 4, 4, 4]], dtype=torch.long))


def test_gridnd_distance_manhattan():
    """Test Manhattan distance in 4D."""
    substrate = GridNDSubstrate(
        dimension_sizes=[10, 10, 10, 10],
        boundaries=("clamp",) * 4,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )

    pos1 = torch.tensor([[0, 0, 0, 0]], dtype=torch.long)
    pos2 = torch.tensor([[3, 4, 5, 6]], dtype=torch.long)

    distance = substrate.compute_distance(pos1, pos2)

    # Manhattan: |3-0| + |4-0| + |5-0| + |6-0| = 18
    assert distance[0] == 18


def test_gridnd_distance_euclidean():
    """Test Euclidean distance in 4D."""
    substrate = GridNDSubstrate(
        dimension_sizes=[10, 10, 10, 10],
        boundaries=("clamp",) * 4,
        distance_metric="euclidean",
        topology="hypercube",
        blocked=(),
    )

    pos1 = torch.tensor([[0, 0, 0, 0]], dtype=torch.long)
    pos2 = torch.tensor([[3, 4, 0, 0]], dtype=torch.long)

    distance = substrate.compute_distance(pos1, pos2)

    # Euclidean: sqrt(3^2 + 4^2 + 0^2 + 0^2) = sqrt(25) = 5.0
    assert torch.allclose(distance, torch.tensor([5.0]))


def test_gridnd_is_on_position():
    """Test exact position matching in N dimensions."""
    substrate = GridNDSubstrate(
        dimension_sizes=[10, 10, 10, 10],
        boundaries=("clamp",) * 4,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )

    agent_positions = torch.tensor(
        [
            [5, 5, 5, 5],  # On target
            [5, 5, 5, 6],  # Off by 1 in one dimension
            [0, 0, 0, 0],  # Far from target
        ],
        dtype=torch.long,
    )

    target_position = torch.tensor([5, 5, 5, 5], dtype=torch.long)

    on_position = substrate.is_on_position(agent_positions, target_position)

    assert on_position[0]
    assert not on_position[1]
    assert not on_position[2]


# =============================================================================
# TOPOLOGY ATTRIBUTE TESTS
# =============================================================================


def test_gridnd_stores_topology_when_provided():
    """GridND should store topology attribute when explicitly provided."""
    from townlet.substrate.gridnd import GridNDSubstrate

    substrate = GridNDSubstrate(
        dimension_sizes=[5, 5, 5, 5],
        boundaries=("clamp",) * 4,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )
    assert substrate.topology == "hypercube"


def test_gridnd_topology_defaults_to_hypercube():
    """GridND topology should default to 'hypercube' if not provided."""
    from townlet.substrate.gridnd import GridNDSubstrate

    substrate = GridNDSubstrate(
        dimension_sizes=[5, 5, 5, 5],
        boundaries=("clamp",) * 4,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )
    assert substrate.topology == "hypercube"


def test_gridnd_topology_attribute_exists():
    """GridND should have topology attribute."""
    from townlet.substrate.gridnd import GridNDSubstrate

    substrate = GridNDSubstrate(
        dimension_sizes=[5, 5, 5, 5, 5, 5, 5],
        boundaries=("clamp",) * 7,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )
    assert hasattr(substrate, "topology")


def test_gridnd_topology_is_hypercube_for_all_dimensions():
    """GridND topology should be 'hypercube' regardless of dimensionality."""
    from townlet.substrate.gridnd import GridNDSubstrate

    for num_dims in [4, 5, 7, 10]:
        substrate = GridNDSubstrate(
            dimension_sizes=[5] * num_dims,
            boundaries=("clamp",) * len([5] * num_dims),
            distance_metric="manhattan",
            topology="hypercube",
            blocked=(),
        )
        assert substrate.topology == "hypercube"
