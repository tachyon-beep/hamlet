"""Preset vocabulary and its projection onto the compiled action order."""

from contextlib import nullcontext
from dataclasses import FrozenInstanceError

import pytest

from townlet.config.actions_config import ActionsConfig
from townlet.config.affordances_v2_config import AffordancesV2Config
from townlet.config.level_config import EnabledActionsConfig
from townlet.environment.action_labels import PRESET_LABELS, ActionLabels, CanonicalAction
from townlet.substrate.aspatial import AspatialSubstrate
from townlet.substrate.continuous import Continuous1DSubstrate, Continuous2DSubstrate, Continuous3DSubstrate
from townlet.substrate.continuousnd import ContinuousNDSubstrate
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.substrate.grid3d import Grid3DSubstrate
from townlet.substrate.gridnd import GridNDSubstrate
from townlet.universe.compilers.actions import ActionCompiler


class TestCanonicalAction:
    """Test canonical action enum."""

    def test_canonical_action_indices(self):
        """Canonical actions have correct integer indices."""
        assert CanonicalAction.MOVE_X_NEGATIVE == 0
        assert CanonicalAction.MOVE_X_POSITIVE == 1
        assert CanonicalAction.MOVE_Y_NEGATIVE == 2
        assert CanonicalAction.MOVE_Y_POSITIVE == 3
        assert CanonicalAction.INTERACT == 4
        assert CanonicalAction.WAIT == 5
        assert CanonicalAction.MOVE_Z_POSITIVE == 6
        assert CanonicalAction.MOVE_Z_NEGATIVE == 7


class TestPresetLabels:
    """Test preset label configurations."""

    def test_all_presets_exist(self):
        """All 4 preset label sets exist."""
        assert "gaming" in PRESET_LABELS
        assert "6dof" in PRESET_LABELS
        assert "cardinal" in PRESET_LABELS
        assert "math" in PRESET_LABELS

    def test_gaming_preset(self):
        """Gaming preset has correct labels."""
        labels = PRESET_LABELS["gaming"]
        assert labels.domain == "gaming"
        assert labels.labels[CanonicalAction.MOVE_X_NEGATIVE] == "LEFT"
        assert labels.labels[CanonicalAction.MOVE_X_POSITIVE] == "RIGHT"
        assert labels.labels[CanonicalAction.MOVE_Y_NEGATIVE] == "DOWN"
        assert labels.labels[CanonicalAction.MOVE_Y_POSITIVE] == "UP"
        assert labels.labels[CanonicalAction.INTERACT] == "INTERACT"
        assert labels.labels[CanonicalAction.WAIT] == "WAIT"
        assert labels.labels[CanonicalAction.MOVE_Z_POSITIVE] == "FORWARD"
        assert labels.labels[CanonicalAction.MOVE_Z_NEGATIVE] == "BACKWARD"

    def test_6dof_preset(self):
        """6-DoF preset has robotics terminology."""
        labels = PRESET_LABELS["6dof"]
        assert labels.domain == "robotics"
        assert labels.labels[CanonicalAction.MOVE_X_NEGATIVE] == "SWAY_LEFT"
        assert labels.labels[CanonicalAction.MOVE_X_POSITIVE] == "SWAY_RIGHT"
        assert labels.labels[CanonicalAction.MOVE_Y_NEGATIVE] == "HEAVE_DOWN"
        assert labels.labels[CanonicalAction.MOVE_Y_POSITIVE] == "HEAVE_UP"
        assert labels.labels[CanonicalAction.MOVE_Z_POSITIVE] == "SURGE_FORWARD"
        assert labels.labels[CanonicalAction.MOVE_Z_NEGATIVE] == "SURGE_BACKWARD"

    def test_cardinal_preset(self):
        """Cardinal preset has compass directions."""
        labels = PRESET_LABELS["cardinal"]
        assert labels.domain == "navigation"
        assert labels.labels[CanonicalAction.MOVE_X_NEGATIVE] == "WEST"
        assert labels.labels[CanonicalAction.MOVE_X_POSITIVE] == "EAST"
        assert labels.labels[CanonicalAction.MOVE_Y_NEGATIVE] == "SOUTH"
        assert labels.labels[CanonicalAction.MOVE_Y_POSITIVE] == "NORTH"
        assert labels.labels[CanonicalAction.MOVE_Z_POSITIVE] == "ASCEND"
        assert labels.labels[CanonicalAction.MOVE_Z_NEGATIVE] == "DESCEND"

    def test_math_preset(self):
        """Math preset has explicit axis notation."""
        labels = PRESET_LABELS["math"]
        assert labels.domain == "mathematics"
        assert labels.labels[CanonicalAction.MOVE_X_NEGATIVE] == "X_NEG"
        assert labels.labels[CanonicalAction.MOVE_X_POSITIVE] == "X_POS"
        assert labels.labels[CanonicalAction.MOVE_Y_NEGATIVE] == "Y_NEG"
        assert labels.labels[CanonicalAction.MOVE_Y_POSITIVE] == "Y_POS"
        assert labels.labels[CanonicalAction.MOVE_Z_POSITIVE] == "Z_POS"
        assert labels.labels[CanonicalAction.MOVE_Z_NEGATIVE] == "Z_NEG"


class TestActionLabelsDataclass:
    """Test ActionLabels dataclass."""

    def test_action_labels_immutable(self):
        """ActionLabels is immutable (frozen)."""
        labels = ActionLabels(labels={0: "TEST"}, description="Test labels", domain="test")

        with pytest.raises(FrozenInstanceError):
            labels.labels = {1: "MODIFIED"}

    def test_get_all_labels(self):
        """get_all_labels returns copy of labels dict."""
        labels = ActionLabels(labels={0: "LEFT", 1: "RIGHT"}, description="Test", domain="test")

        all_labels = labels.get_all_labels()
        assert all_labels == {0: "LEFT", 1: "RIGHT"}

        # Verify it's a copy (modifying returned dict doesn't affect original)
        all_labels[2] = "MODIFIED"
        assert 2 not in labels.labels


def _compile_labels(substrate, preset):
    actions = ActionsConfig.model_validate({"actions": {"version": "1.0", "custom_actions": [], "labels": {"preset": preset}}})
    return ActionCompiler().build_action_space_metadata(
        substrate,
        actions,
        EnabledActionsConfig(custom=[]),
        AffordancesV2Config(version="1.0", affordances=[], traits={}),
        items=None,
        action_label_overrides=None,
        source_map=None,
        level_name="L0",
    )


@pytest.mark.parametrize(
    ("preset", "xy", "z"),
    [
        ("gaming", ["UP", "DOWN", "LEFT", "RIGHT"], ["FORWARD", "BACKWARD"]),
        ("cardinal", ["NORTH", "SOUTH", "WEST", "EAST"], ["ASCEND", "DESCEND"]),
        ("6dof", ["HEAVE_UP", "HEAVE_DOWN", "SWAY_LEFT", "SWAY_RIGHT"], ["SURGE_FORWARD", "SURGE_BACKWARD"]),
        ("math", ["Y_NEG", "Y_POS", "X_NEG", "X_POS"], ["Z_NEG", "Z_POS"]),
    ],
)
def test_compiler_projects_controls_in_substrate_order(preset, xy, z):
    cases = [
        (AspatialSubstrate(), []),
        (Continuous1DSubstrate(0, 10, "clamp", 0.5, 0.5, "euclidean"), xy[2:]),
        (Grid2DSubstrate(3, 3, ("clamp",) * 2, "manhattan", "square", False, blocked=()), xy),
        (Grid3DSubstrate(3, 3, 3, ("clamp",) * 3, "manhattan", "cubic", False, blocked=()), xy + z),
        (Continuous3DSubstrate(0, 10, 0, 10, 0, 10, "clamp", 0.5, 0.5, "euclidean"), xy + z),
        (
            Continuous2DSubstrate(0, 10, 0, 10, "clamp", 0.5, 0.5, {"num_directions": 4, "num_magnitudes": 2}, "euclidean"),
            [f"MOVE_{i}_1" for i in range(4)],
        ),
    ]
    for substrate, expected in cases:
        metadata = _compile_labels(substrate, preset)
        assert metadata.labels == dict(enumerate([*expected, "INTERACT"])), type(substrate)
        assert metadata.total_actions == len(metadata.labels)
        assert metadata.label_domain == PRESET_LABELS[preset].domain
        assert metadata.label_description == PRESET_LABELS[preset].description


@pytest.mark.parametrize("rank", [4, 5, 7, 10])
@pytest.mark.parametrize("preset", ["gaming", "cardinal", "6dof", "math"])
def test_nd_labels_follow_each_negative_positive_pair_before_interact(rank, preset):
    names = [f"DIM{axis}_{sign}" for axis in range(rank) for sign in ("NEG", "POS")] + ["INTERACT"]
    with pytest.warns(UserWarning, match=f"{len(names)} substrate actions") if rank >= 10 else nullcontext():
        grid = GridNDSubstrate([3] * rank, ("clamp",) * rank, "manhattan", "hypercube", blocked=())
    with pytest.warns(UserWarning, match=f"{len(names)} substrate actions") if rank >= 10 else nullcontext():
        continuous = ContinuousNDSubstrate([(0.0, 10.0)] * rank, "clamp", 0.5, 0.5, "euclidean")
    for substrate in (grid, continuous):
        metadata = _compile_labels(substrate, preset)
        assert metadata.labels == dict(enumerate(names))
        assert [a.name for a in metadata.actions] == names
        assert metadata.total_actions == 2 * rank + 1
