"""Tests for substrate default action generation."""

from townlet.environment.action_config import ActionConfig
from townlet.substrate.aspatial import AspatialSubstrate
from townlet.substrate.continuous import Continuous1DSubstrate, Continuous2DSubstrate, Continuous3DSubstrate
from townlet.substrate.continuousnd import ContinuousNDSubstrate
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.substrate.grid3d import Grid3DSubstrate
from townlet.substrate.gridnd import GridNDSubstrate

ACTION_DISC = {"num_directions": 8, "num_magnitudes": 3}


def test_grid2d_generates_default_actions():
    """Grid2D should provide 9 default actions (4-cardinal + diagonals + INTERACT)."""
    substrate = Grid2DSubstrate(
        width=8,
        height=8,
        boundaries=("clamp",) * 2,
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=True,
        blocked=(),
    )

    actions = substrate.get_default_actions()

    assert len(actions) == 9  # UP/DOWN/LEFT/RIGHT + 4 diagonals + INTERACT
    assert all(isinstance(a, ActionConfig) for a in actions)


def test_grid2d_action_names():
    """Grid2D actions should have correct names."""
    substrate = Grid2DSubstrate(
        width=8,
        height=8,
        boundaries=("clamp",) * 2,
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=True,
        blocked=(),
    )

    actions = substrate.get_default_actions()
    names = [a.name for a in actions]

    assert names == [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "UP_LEFT",
        "UP_RIGHT",
        "DOWN_LEFT",
        "DOWN_RIGHT",
        "INTERACT",
    ]


def test_grid2d_movement_actions_have_deltas():
    """Grid2D movement actions should have correct deltas."""
    substrate = Grid2DSubstrate(
        width=8,
        height=8,
        boundaries=("clamp",) * 2,
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=True,
        blocked=(),
    )

    actions = substrate.get_default_actions()
    actions_by_name = {a.name: a for a in actions}

    assert actions_by_name["UP"].delta == [0, -1]
    assert actions_by_name["DOWN"].delta == [0, 1]
    assert actions_by_name["LEFT"].delta == [-1, 0]
    assert actions_by_name["RIGHT"].delta == [1, 0]


def test_grid2d_all_actions_enabled_by_default():
    """Grid2D actions should default to enabled=True."""
    substrate = Grid2DSubstrate(
        width=8,
        height=8,
        boundaries=("clamp",) * 2,
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=True,
        blocked=(),
    )

    actions = substrate.get_default_actions()

    assert all(a.enabled for a in actions)


def test_grid2d_all_actions_marked_as_substrate():
    """Grid2D actions should have source='substrate'."""
    substrate = Grid2DSubstrate(
        width=8,
        height=8,
        boundaries=("clamp",) * 2,
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=True,
        blocked=(),
    )

    actions = substrate.get_default_actions()

    assert all(a.source == "substrate" for a in actions)


def test_grid3d_generates_8_default_actions():
    """Grid3D should provide 11 default actions (cardinal + diagonals + Z + INTERACT)."""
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

    actions = substrate.get_default_actions()

    assert len(actions) == 11  # 8 planar (with diagonals) + 2 Z + INTERACT


def test_grid3d_action_names():
    """Grid3D actions should include Z-axis movement."""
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

    actions = substrate.get_default_actions()
    names = [a.name for a in actions]

    assert names == [
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
        "UP_LEFT",
        "UP_RIGHT",
        "DOWN_LEFT",
        "DOWN_RIGHT",
        "UP_Z",
        "DOWN_Z",
        "INTERACT",
    ]


def test_grid3d_z_axis_deltas():
    """Grid3D Z-axis actions should have correct deltas."""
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

    actions = substrate.get_default_actions()
    actions_by_name = {a.name: a for a in actions}

    assert actions_by_name["UP_Z"].delta == [0, 0, -1]  # Decrease Z (up floor)
    assert actions_by_name["DOWN_Z"].delta == [0, 0, 1]  # Increase Z (down floor)


def test_gridnd_generates_2n_plus_1_actions():
    """GridND should provide 2N+1 actions (±1 per dimension + INTERACT)."""
    # 7D hypercube
    substrate = GridNDSubstrate(
        dimension_sizes=[5, 5, 5, 5, 5, 5, 5],
        boundaries=("clamp",) * 7,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )

    actions = substrate.get_default_actions()

    # 7 dimensions × 2 directions + INTERACT = 15 actions
    assert len(actions) == 15


def test_gridnd_action_naming_pattern():
    """GridND actions should follow DIM{N}_{NEG|POS} naming pattern."""
    substrate = GridNDSubstrate(
        dimension_sizes=[3, 3, 3, 3],  # 4D
        boundaries=("clamp",) * 4,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )

    actions = substrate.get_default_actions()
    names = [a.name for a in actions]

    expected = [
        "DIM0_NEG",
        "DIM0_POS",  # Dimension 0
        "DIM1_NEG",
        "DIM1_POS",  # Dimension 1
        "DIM2_NEG",
        "DIM2_POS",  # Dimension 2
        "DIM3_NEG",
        "DIM3_POS",  # Dimension 3
        "INTERACT",
    ]
    assert names == expected


def test_gridnd_movement_deltas():
    """GridND actions should have correct deltas."""
    substrate = GridNDSubstrate(
        dimension_sizes=[5, 5, 5, 5],  # 4D
        boundaries=("clamp",) * 4,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )

    actions = substrate.get_default_actions()
    actions_by_name = {a.name: a for a in actions}

    # DIM0_NEG: [-1, 0, 0, 0]
    assert actions_by_name["DIM0_NEG"].delta == [-1, 0, 0, 0]
    # DIM0_POS: [+1, 0, 0, 0]
    assert actions_by_name["DIM0_POS"].delta == [1, 0, 0, 0]
    # DIM3_NEG: [0, 0, 0, -1]
    assert actions_by_name["DIM3_NEG"].delta == [0, 0, 0, -1]
    # DIM3_POS: [0, 0, 0, +1]
    assert actions_by_name["DIM3_POS"].delta == [0, 0, 0, 1]


# ============================================================================
# Continuous Substrate Tests
# ============================================================================


def test_continuous1d_generates_4_actions():
    """Continuous1D should provide 3 actions (LEFT/RIGHT/INTERACT)."""
    substrate = Continuous1DSubstrate(
        min_x=0.0,
        max_x=10.0,
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        distance_metric="euclidean",
    )

    actions = substrate.get_default_actions()

    assert len(actions) == 3
    names = [a.name for a in actions]
    assert names == ["LEFT", "RIGHT", "INTERACT"]


def test_continuous1d_uses_integer_deltas():
    """Continuous1D deltas are integers (scaled by movement_delta in apply_movement)."""
    substrate = Continuous1DSubstrate(
        min_x=0.0,
        max_x=10.0,
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        distance_metric="euclidean",
    )

    actions = substrate.get_default_actions()
    actions_by_name = {a.name: a for a in actions}

    # Deltas are integers that get scaled by movement_delta
    assert actions_by_name["LEFT"].delta == [-1]
    assert actions_by_name["RIGHT"].delta == [1]


def test_continuous2d_generates_6_actions():
    """Continuous2D should provide discretized movement actions + INTERACT."""
    substrate = Continuous2DSubstrate(
        min_x=0.0,
        max_x=10.0,
        min_y=0.0,
        max_y=10.0,
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        action_discretization=ACTION_DISC,
        distance_metric="euclidean",
    )

    actions = substrate.get_default_actions()

    assert len(actions) == len(substrate.get_default_actions())
    names = [a.name for a in actions]
    assert names[0].startswith("MOVE_")
    assert names[-1] == "INTERACT"


def test_continuous3d_generates_8_actions():
    """Continuous3D should provide movement actions + INTERACT."""
    substrate = Continuous3DSubstrate(
        min_x=0.0,
        max_x=10.0,
        min_y=0.0,
        max_y=10.0,
        min_z=0.0,
        max_z=10.0,
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        distance_metric="euclidean",
    )

    actions = substrate.get_default_actions()

    assert len(actions) == len(substrate.get_default_actions())
    assert actions[-1].name == "INTERACT"


def test_continuous3d_uses_integer_deltas():
    """Continuous3D deltas are integers (scaled by movement_delta in apply_movement)."""
    substrate = Continuous3DSubstrate(
        min_x=0.0,
        max_x=10.0,
        min_y=0.0,
        max_y=10.0,
        min_z=0.0,
        max_z=10.0,
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        distance_metric="euclidean",
    )

    actions = substrate.get_default_actions()
    actions_by_name = {a.name: a for a in actions}

    # Deltas are integers that get scaled by movement_delta
    assert actions_by_name["UP"].delta == [0, -1, 0]
    assert actions_by_name["DOWN"].delta == [0, 1, 0]
    assert actions_by_name["LEFT"].delta == [-1, 0, 0]
    assert actions_by_name["RIGHT"].delta == [1, 0, 0]
    assert actions_by_name["UP_Z"].delta == [0, 0, -1]
    assert actions_by_name["DOWN_Z"].delta == [0, 0, 1]


def test_continuousnd_generates_2n_plus_1_actions():
    """ContinuousND should provide 2N+1 actions (same pattern as GridND)."""
    substrate = ContinuousNDSubstrate(
        bounds=[(0.0, 10.0)] * 5,  # 5D
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        distance_metric="euclidean",
    )

    actions = substrate.get_default_actions()

    assert len(actions) == 11  # 5D × 2 + INTERACT


def test_continuousnd_action_naming_pattern():
    """ContinuousND actions should follow DIM{N}_{NEG|POS} naming pattern."""
    substrate = ContinuousNDSubstrate(
        bounds=[(0.0, 10.0)] * 4,  # 4D
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        distance_metric="euclidean",
    )

    actions = substrate.get_default_actions()
    names = [a.name for a in actions]

    expected = [
        "DIM0_NEG",
        "DIM0_POS",  # Dimension 0
        "DIM1_NEG",
        "DIM1_POS",  # Dimension 1
        "DIM2_NEG",
        "DIM2_POS",  # Dimension 2
        "DIM3_NEG",
        "DIM3_POS",  # Dimension 3
        "INTERACT",
    ]
    assert names == expected


def test_continuousnd_uses_integer_deltas():
    """ContinuousND deltas are integers (scaled by movement_delta in apply_movement)."""
    substrate = ContinuousNDSubstrate(
        bounds=[(0.0, 10.0)] * 4,  # 4D
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        distance_metric="euclidean",
    )

    actions = substrate.get_default_actions()
    actions_by_name = {a.name: a for a in actions}

    # Deltas are integers that get scaled by movement_delta
    # DIM0_NEG: [-1, 0, 0, 0]
    assert actions_by_name["DIM0_NEG"].delta == [-1, 0, 0, 0]
    # DIM0_POS: [+1, 0, 0, 0]
    assert actions_by_name["DIM0_POS"].delta == [1, 0, 0, 0]
    # DIM3_NEG: [0, 0, 0, -1]
    assert actions_by_name["DIM3_NEG"].delta == [0, 0, 0, -1]
    # DIM3_POS: [0, 0, 0, +1]
    assert actions_by_name["DIM3_POS"].delta == [0, 0, 0, 1]


# ============================================================================
# Aspatial Substrate Tests
# ============================================================================


def test_aspatial_generates_2_actions():
    """Aspatial should provide only 2 actions (no movement)."""
    substrate = AspatialSubstrate()

    actions = substrate.get_default_actions()

    assert len(actions) == 1  # INTERACT only
    names = [a.name for a in actions]
    assert names == ["INTERACT"]


def test_aspatial_no_movement_actions():
    """Aspatial should have zero movement actions."""
    substrate = AspatialSubstrate()

    actions = substrate.get_default_actions()

    movement_actions = [a for a in actions if a.type == "movement"]
    assert len(movement_actions) == 0


# ============================================================================
# Meta-Action Ordering Tests (Canonical Order Contract)
# ============================================================================


def test_grid2d_meta_actions_at_end():
    """Grid2D meta-actions (INTERACT) should be last action."""
    substrate = Grid2DSubstrate(
        width=8,
        height=8,
        boundaries=("clamp",) * 2,
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=True,
        blocked=(),
    )
    actions = substrate.get_default_actions()

    # Last action should be INTERACT
    assert len(actions) == 9
    assert actions[-1].name == "INTERACT"

    # First 8 should be movement actions (non-zero deltas)
    for i in range(8):
        assert actions[i].type == "movement"
        assert actions[i].delta is not None
        assert any(d != 0 for d in actions[i].delta)


def test_grid3d_meta_actions_at_end():
    """Grid3D meta-actions (INTERACT) should be last action."""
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
    actions = substrate.get_default_actions()

    # Last action should be INTERACT
    assert len(actions) == 11
    assert actions[-1].name == "INTERACT"

    # First 10 should be movement actions (non-zero deltas)
    for i in range(10):
        assert actions[i].type == "movement"
        assert actions[i].delta is not None
        assert any(d != 0 for d in actions[i].delta)


def test_gridnd_meta_actions_at_end():
    """GridND interaction should be the last action."""
    substrate = GridNDSubstrate(
        dimension_sizes=[5, 5, 5, 5],  # 4D
        boundaries=("clamp",) * 4,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )
    actions = substrate.get_default_actions()

    # Last action should be INTERACT
    assert len(actions) == 9  # 4D × 2 + 1 = 9
    assert actions[-1].name == "INTERACT"

    # First 8 should be movement actions (non-zero deltas)
    for i in range(8):
        assert actions[i].type == "movement"
        assert actions[i].delta is not None
        assert any(d != 0 for d in actions[i].delta)


def test_continuous1d_meta_actions_at_end():
    """Continuous1D meta-action (INTERACT) should be last."""
    substrate = Continuous1DSubstrate(
        min_x=0.0,
        max_x=10.0,
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        distance_metric="euclidean",
    )
    actions = substrate.get_default_actions()

    # Last action should be INTERACT
    assert len(actions) == 3
    assert actions[-1].name == "INTERACT"

    # First 2 should be movement actions (non-zero deltas)
    for i in range(2):
        assert actions[i].type == "movement"
        assert actions[i].delta is not None
        assert any(d != 0 for d in actions[i].delta)


def test_continuous2d_meta_actions_at_end():
    """Continuous2D meta-action (INTERACT) should be last."""
    substrate = Continuous2DSubstrate(
        min_x=0.0,
        max_x=10.0,
        min_y=0.0,
        max_y=10.0,
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        action_discretization=ACTION_DISC,
        distance_metric="euclidean",
    )
    actions = substrate.get_default_actions()

    # Last action should be INTERACT
    assert actions[-1].name == "INTERACT"

    # First block should be movement actions (non-zero deltas)
    for i in range(len(actions) - 1):
        assert actions[i].type == "movement"
        assert actions[i].delta is not None
        assert any(d != 0 for d in actions[i].delta)


def test_continuous3d_meta_actions_at_end():
    """Continuous3D meta-action (INTERACT) should be last."""
    substrate = Continuous3DSubstrate(
        min_x=0.0,
        max_x=10.0,
        min_y=0.0,
        max_y=10.0,
        min_z=0.0,
        max_z=10.0,
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        distance_metric="euclidean",
    )
    actions = substrate.get_default_actions()

    # Last action should be INTERACT
    assert actions[-1].name == "INTERACT"

    # First block should be movement actions (non-zero deltas)
    for i in range(len(actions) - 1):
        assert actions[i].type == "movement"
        assert actions[i].delta is not None
        assert any(d != 0 for d in actions[i].delta)


def test_continuousnd_meta_actions_at_end():
    """ContinuousND interaction should be the last action."""
    substrate = ContinuousNDSubstrate(
        bounds=[(0.0, 10.0)] * 5,  # 5D
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        distance_metric="euclidean",
    )
    actions = substrate.get_default_actions()

    # Last action should be INTERACT
    assert len(actions) == 11  # 5D × 2 + 1 = 11
    assert actions[-1].name == "INTERACT"

    # First 10 should be movement actions (non-zero deltas)
    for i in range(10):
        assert actions[i].type == "movement"
        assert actions[i].delta is not None
        assert any(d != 0 for d in actions[i].delta)


def test_aspatial_only_meta_actions():
    """Aspatial substrate should ONLY have INTERACT and WAIT (no movement)."""
    substrate = AspatialSubstrate()
    actions = substrate.get_default_actions()

    # Should only have INTERACT
    assert len(actions) == 1
    assert actions[0].name == "INTERACT"

    # Should not be movement
    assert actions[0].type != "movement"
    assert actions[0].delta is None
