"""Action vocabulary for the compiler's directional presets and runtime label maps."""

from dataclasses import dataclass
from enum import IntEnum


class CanonicalAction(IntEnum):
    """Keys in the directional presets.

    The action compiler assigns runtime IDs in substrate, custom and item order.
    WAIT, for instance, needs a declared custom action.
    """

    # 1D actions (X-axis)
    MOVE_X_NEGATIVE = 0  # Move left (-X direction)
    MOVE_X_POSITIVE = 1  # Move right (+X direction)

    # 2D actions (Y-axis) - added when substrate.position_dim >= 2
    MOVE_Y_NEGATIVE = 2  # Move down (-Y direction)
    MOVE_Y_POSITIVE = 3  # Move up (+Y direction)

    # Preset names for non-movement actions
    INTERACT = 4  # Interact with affordance (no movement)
    WAIT = 5  # No-op (still costs energy)

    # 3D actions (Z-axis) - added when substrate.position_dim == 3
    MOVE_Z_POSITIVE = 6  # Move forward/ascend (+Z direction)
    MOVE_Z_NEGATIVE = 7  # Move along the negative Z direction


@dataclass(frozen=True)
class ActionLabels:
    """Labels keyed by preset direction or by the compiled action ID."""

    labels: dict[int, str]
    description: str
    domain: str

    def get_all_labels(self) -> dict[int, str]:
        """Get all labels as dictionary."""
        return self.labels.copy()


# Preset label configurations

PRESET_LABELS: dict[str, ActionLabels] = {
    # Gaming preset: Standard gaming terminology (LEFT, RIGHT, UP, DOWN)
    # Use for: Gaming contexts, general education, intuitive controls
    "gaming": ActionLabels(
        labels={
            CanonicalAction.MOVE_X_NEGATIVE: "LEFT",
            CanonicalAction.MOVE_X_POSITIVE: "RIGHT",
            CanonicalAction.MOVE_Y_NEGATIVE: "DOWN",
            CanonicalAction.MOVE_Y_POSITIVE: "UP",
            CanonicalAction.INTERACT: "INTERACT",
            CanonicalAction.WAIT: "WAIT",
            CanonicalAction.MOVE_Z_POSITIVE: "FORWARD",
            CanonicalAction.MOVE_Z_NEGATIVE: "BACKWARD",
        },
        description="Standard gaming controls (LEFT/RIGHT/UP/DOWN/FORWARD/BACKWARD)",
        domain="gaming",
    ),
    # 6-DoF preset: Robotics six degrees of freedom (SWAY, HEAVE, SURGE)
    # Use for: Robotics, aerospace, underwater vehicles
    # Reference: https://en.wikipedia.org/wiki/Six_degrees_of_freedom
    "6dof": ActionLabels(
        labels={
            CanonicalAction.MOVE_X_NEGATIVE: "SWAY_LEFT",
            CanonicalAction.MOVE_X_POSITIVE: "SWAY_RIGHT",
            CanonicalAction.MOVE_Y_NEGATIVE: "HEAVE_DOWN",
            CanonicalAction.MOVE_Y_POSITIVE: "HEAVE_UP",
            CanonicalAction.INTERACT: "INTERACT",
            CanonicalAction.WAIT: "WAIT",
            CanonicalAction.MOVE_Z_POSITIVE: "SURGE_FORWARD",
            CanonicalAction.MOVE_Z_NEGATIVE: "SURGE_BACKWARD",
        },
        description="Robotics 6-DoF terminology (SWAY/HEAVE/SURGE for translation)",
        domain="robotics",
    ),
    # Cardinal preset: Compass directions (NORTH, SOUTH, EAST, WEST)
    # Use for: Navigation, geography, outdoor contexts
    "cardinal": ActionLabels(
        labels={
            CanonicalAction.MOVE_X_NEGATIVE: "WEST",
            CanonicalAction.MOVE_X_POSITIVE: "EAST",
            CanonicalAction.MOVE_Y_NEGATIVE: "SOUTH",
            CanonicalAction.MOVE_Y_POSITIVE: "NORTH",
            CanonicalAction.INTERACT: "INTERACT",
            CanonicalAction.WAIT: "WAIT",
            CanonicalAction.MOVE_Z_POSITIVE: "ASCEND",
            CanonicalAction.MOVE_Z_NEGATIVE: "DESCEND",
        },
        description="Cardinal directions (NORTH/SOUTH/EAST/WEST/ASCEND/DESCEND)",
        domain="navigation",
    ),
    # Math preset: Explicit axis notation (X_NEG, X_POS, Y_NEG, Y_POS, Z_POS, Z_NEG)
    # Use for: Mathematical contexts, explicit coordinate systems
    "math": ActionLabels(
        labels={
            CanonicalAction.MOVE_X_NEGATIVE: "X_NEG",
            CanonicalAction.MOVE_X_POSITIVE: "X_POS",
            CanonicalAction.MOVE_Y_NEGATIVE: "Y_NEG",
            CanonicalAction.MOVE_Y_POSITIVE: "Y_POS",
            CanonicalAction.INTERACT: "INTERACT",
            CanonicalAction.WAIT: "WAIT",
            CanonicalAction.MOVE_Z_POSITIVE: "Z_POS",
            CanonicalAction.MOVE_Z_NEGATIVE: "Z_NEG",
        },
        description="Mathematical axis notation (X_NEG/X_POS/Y_NEG/Y_POS/Z_POS/Z_NEG)",
        domain="mathematics",
    ),
}


def directional_preset_labels(preset: str) -> dict[int, str]:
    """Project preset labels onto control directions. Grid UP decreases the Y coordinate."""
    labels = PRESET_LABELS[preset].labels.copy()
    if preset == "math":
        up, down = CanonicalAction.MOVE_Y_POSITIVE, CanonicalAction.MOVE_Y_NEGATIVE
        labels[up], labels[down] = labels[down], labels[up]
    return labels
