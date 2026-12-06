"""Tests for SpatialSubstrate base class contracts."""

from townlet.substrate.aspatial import AspatialSubstrate
from townlet.substrate.continuous import Continuous1DSubstrate
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.substrate.grid3d import Grid3DSubstrate


class TestActionSpaceSizeProperty:
    """Test that all substrates implement action_space_size property."""

    def test_grid2d_action_space_size(self, grid2d_diagonals):
        """Grid2D has 9 actions when diagonals are enabled (no WAIT)."""
        # 4 cardinal + 4 diagonals + INTERACT
        assert len(grid2d_diagonals.get_default_actions()) == 9

    def test_grid3d_action_space_size(self, grid3d_diagonals):
        """Grid3D has 11 actions when diagonals are enabled (no WAIT)."""
        # 4 cardinal (XY) + 4 diagonals (XY) + 2 vertical (±Z) + INTERACT
        assert len(grid3d_diagonals.get_default_actions()) == 11

    def test_continuous1d_action_space_size(self, cont1d):
        """Continuous1D has 3 actions (±X/INTERACT)."""
        s = cont1d
        assert len(s.get_default_actions()) == 3
        assert len(s.get_default_actions()) == 2 * s.position_dim + 1

    def test_continuous2d_action_space_size(self, cont2d):
        """Continuous2D uses discretized moves (2*num_directions) + INTERACT."""
        s = cont2d
        # With num_directions=8 and magnitudes=3 → 16 movement actions + INTERACT
        assert len(s.get_default_actions()) == 17
        assert len(s.get_default_actions()) == (2 * s.action_discretization["num_directions"]) + 1

    def test_continuous3d_action_space_size(self, cont3d):
        """Continuous3D has 6 moves (±X/±Y/±Z) + INTERACT."""
        s = cont3d
        assert len(s.get_default_actions()) == 7
        assert len(s.get_default_actions()) == 2 * s.position_dim + 1

    def test_aspatial_action_space_size(self):
        """Aspatial has a single action (INTERACT only)."""
        substrate = AspatialSubstrate()
        assert len(substrate.get_default_actions()) == 1

    def test_action_space_formula_consistency(self):
        """Verify action counts match configured movement schemas."""
        test_cases = [
            # Grid substrates with diagonals disabled fall back to 2N+1 actions (no WAIT)
            (Grid2DSubstrate(8, 8, ("clamp",) * 2, "manhattan", enable_diagonals=False, topology="square", blocked=()), 2, 5),
            (Grid3DSubstrate(8, 8, 3, ("clamp",) * 3, "manhattan", enable_diagonals=False, topology="cubic", blocked=()), 3, 7),
            # Continuous substrates use discretized actions; minimal expectations remain 2N+1 (no WAIT)
            (
                Continuous1DSubstrate(
                    min_x=0.0,
                    max_x=10.0,
                    boundary="clamp",
                    movement_delta=0.5,
                    interaction_radius=1.0,
                    distance_metric="manhattan",
                ),
                1,
                3,
            ),
        ]

        for substrate, expected_dim, expected_actions in test_cases:
            assert substrate.position_dim == expected_dim
            assert len(substrate.get_default_actions()) == expected_actions
            assert len(substrate.get_default_actions()) == (2 * substrate.position_dim) + 1
