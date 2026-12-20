"""Continuous space substrates with float-based positioning."""

import math
from typing import Literal

from townlet.environment.action_config import ActionConfig
from townlet.substrate.continuous_geometry import ContinuousGeometry
from townlet.substrate.description import ContinuousDescription


class ContinuousSubstrate(ContinuousGeometry):
    """Base class for continuous space substrates.

    Position representation: float coordinates in bounded space
    - 1D: [x] where x ∈ [min_x, max_x]
    - 2D: [x, y] where x ∈ [min_x, max_x], y ∈ [min_y, max_y]
    - 3D: [x, y, z] where x ∈ [min_x, max_x], y ∈ [min_y, max_y], z ∈ [min_z, max_z]

    Movement: Discrete actions move agent by fixed `movement_delta`
    - MOVE_X_NEGATIVE = delta = (-movement_delta, 0, 0)
    - MOVE_X_POSITIVE = delta = (+movement_delta, 0, 0)
    - etc.

    Interaction: Agent must be within `interaction_radius` of affordance
    - Uses distance metric (euclidean, manhattan, or chebyshev)
    - Proximity-based, not exact position match

    Observation encoding: Normalized coordinates [0, 1] per dimension
    - Same as Grid3D (consistent representation)
    - Constant size regardless of bounds
    """

    def __init__(
        self,
        dimensions: int,
        bounds: list[tuple[float, float]],
        boundary: Literal["clamp", "wrap", "bounce", "sticky"],
        movement_delta: float,
        interaction_radius: float,
        distance_metric: Literal["euclidean", "manhattan", "chebyshev"],
    ):
        """Initialize continuous substrate.

        Args:
            dimensions: Number of dimensions (1, 2, or 3)
            bounds: List of (min, max) tuples for each dimension
            boundary: Boundary handling mode
            movement_delta: Distance discrete actions move agent
            interaction_radius: Distance threshold for affordance interaction
            distance_metric: Distance calculation method (euclidean, manhattan, chebyshev). Required; no defaults are applied.
        """
        if dimensions not in (1, 2, 3):
            raise ValueError(f"Continuous substrates support 1-3 dimensions, got {dimensions}")

        if len(bounds) != dimensions:
            raise ValueError(
                f"Number of bounds ({len(bounds)}) must match dimensions ({dimensions}). Example for 2D: bounds=[(0.0, 10.0), (0.0, 10.0)]"
            )

        super().__init__(bounds, boundary, movement_delta, interaction_radius, distance_metric)
        self._cached_actions: list[ActionConfig] | None = None

    def get_all_positions(self) -> list[list[float]]:
        """Raise error - continuous space has infinite positions."""
        raise NotImplementedError(
            f"{self.__class__.__name__} has infinite positions (continuous space). "
            f"Use random sampling for affordance placement instead. "
            f"See the environment episode placement code."
        )

    def get_capacity(self) -> None:
        """Return None for infinite capacity (continuous space)."""
        return None

    def get_default_actions(self) -> list[ActionConfig]:
        """Base continuous substrate has no intrinsic action space.

        Subclasses (1D/2D/3D) must override this to emit their canonical moves.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not define default actions. "
            "Use a concrete continuous substrate (Continuous1D/2D/3D) or override get_default_actions()."
        )


class Continuous1DSubstrate(ContinuousSubstrate):
    """1D continuous line."""

    def __init__(
        self,
        min_x: float,
        max_x: float,
        boundary: Literal["clamp", "wrap", "bounce", "sticky"],
        movement_delta: float,
        interaction_radius: float,
        distance_metric: Literal["euclidean", "manhattan", "chebyshev"],
    ):
        super().__init__(
            dimensions=1,
            bounds=[(min_x, max_x)],
            boundary=boundary,
            movement_delta=movement_delta,
            interaction_radius=interaction_radius,
            distance_metric=distance_metric,
        )
        self.min_x = min_x
        self.max_x = max_x

    def get_default_actions(self) -> list[ActionConfig]:
        """Return Continuous1D's default actions (LEFT, RIGHT, INTERACT)."""
        return [
            ActionConfig(
                id=0,
                name="LEFT",
                type="movement",
                delta=[-1],  # Scaled by movement_delta in apply_movement()
                description=f"Move left by {self.movement_delta} units",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
            ActionConfig(
                id=1,
                name="RIGHT",
                type="movement",
                delta=[1],  # Scaled by movement_delta in apply_movement()
                description=f"Move right by {self.movement_delta} units",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
            ActionConfig(
                id=2,
                name="INTERACT",
                type="interaction",
                delta=None,
                description="Interact with affordance at current position",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
        ]


class Continuous2DSubstrate(ContinuousSubstrate):
    """2D continuous plane."""

    def __init__(
        self,
        min_x: float,
        max_x: float,
        min_y: float,
        max_y: float,
        boundary: Literal["clamp", "wrap", "bounce", "sticky"],
        movement_delta: float,
        interaction_radius: float,
        action_discretization: dict[str, int],
        distance_metric: Literal["euclidean", "manhattan", "chebyshev"],
    ):
        super().__init__(
            dimensions=2,
            bounds=[(min_x, max_x), (min_y, max_y)],
            boundary=boundary,
            movement_delta=movement_delta,
            interaction_radius=interaction_radius,
            distance_metric=distance_metric,
        )
        self.action_discretization = action_discretization
        self.min_x = min_x
        self.max_x = max_x
        self.min_y = min_y
        self.max_y = max_y

    def describe(self) -> ContinuousDescription:
        description = super().describe()
        description["action_discretization"] = {
            "num_directions": self.action_discretization["num_directions"],
            "num_magnitudes": self.action_discretization["num_magnitudes"],
        }
        return description

    def get_default_actions(self) -> list[ActionConfig]:
        """Return Continuous2D's default actions (cached).

        Requires explicit action_discretization; directional actions are
        derived from the configured discretization rather than any
        implicit defaults. Actions are cached after first generation.
        """
        # Use cache to avoid regenerating actions on every call
        if self._cached_actions is None:
            if self.action_discretization is None:
                raise ValueError(
                    "Continuous substrates require explicit action_discretization; " "no directional actions are generated without it."
                )
            self._cached_actions = self._generate_discretized_actions()
        return self._cached_actions

    def _generate_discretized_actions(self) -> list[ActionConfig]:
        """Generate discretized directional actions (Option A implementation).

        Generates actions with:
        - N directions (0°, 360°/N, ..., 360°*(N-1)/N)
        - M magnitudes (0.0, 1/(M-1), 2/(M-1), ..., 1.0)

        Example: 32 directions × (7 magnitudes − 1 stationary bin) = 192 directional actions
                 + INTERACT = 1 action
                 Total: 225 actions (STOP is custom-only; magnitudes start at >0)

        Returns:
            List of ActionConfig objects
        """
        if not self.action_discretization:
            raise ValueError(
                "Continuous2DSubstrate requires action_discretization with explicit "
                "num_directions and num_magnitudes (no defaults are applied)."
            )

        discretization = self.action_discretization
        num_directions = discretization.get("num_directions")
        num_magnitudes = discretization.get("num_magnitudes")
        if num_directions is None or num_magnitudes is None:
            raise ValueError(
                "action_discretization must include both 'num_directions' and " "'num_magnitudes' fields for continuous substrates."
            )

        actions = []
        action_id = 0

        # Magnitude bins: [0.0, 1/(M-1), 2/(M-1), ..., 1.0]
        magnitudes = [i / (num_magnitudes - 1) for i in range(num_magnitudes)]

        # Directional movement actions
        for dir_idx in range(num_directions):
            # Exact quarter turns have a zero component and can travel along a clamp wall.
            quarter, remainder = divmod(4 * dir_idx, num_directions)
            if remainder == 0:
                dx_unit, dy_unit = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[quarter]
            else:
                angle_rad = 2 * math.pi * dir_idx / num_directions
                dx_unit, dy_unit = math.cos(angle_rad), math.sin(angle_rad)

            # Generate actions for each magnitude (skip magnitude=0, already have STOP)
            for mag_idx in range(1, num_magnitudes):
                magnitude = magnitudes[mag_idx]

                # The executor applies movement_delta once to this fractional direction.
                delta_x = dx_unit * magnitude
                delta_y = dy_unit * magnitude

                # Action name: MOVE_<direction>_<magnitude>
                # Direction 0 = 0° (East), Direction 8 = 90° (North), etc.
                angle_deg = int(dir_idx * 360 / num_directions)

                actions.append(
                    ActionConfig(
                        id=action_id,
                        name=f"MOVE_{dir_idx}_{mag_idx}",
                        type="movement",
                        delta=[delta_x, delta_y],
                        description=f"Move {angle_deg}° at {magnitude:.1%} speed",
                        icon=None,
                        source="substrate",
                        source_affordance=None,
                        enabled=True,
                    )
                )
                action_id += 1

        # INTERACT action (only hard-coded non-movement)
        actions.append(
            ActionConfig(
                id=action_id,
                name="INTERACT",
                type="interaction",
                delta=None,
                description="Interact with affordance at current position",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            )
        )

        return actions


class Continuous3DSubstrate(ContinuousSubstrate):
    """3D continuous space."""

    def __init__(
        self,
        min_x: float,
        max_x: float,
        min_y: float,
        max_y: float,
        min_z: float,
        max_z: float,
        boundary: Literal["clamp", "wrap", "bounce", "sticky"],
        movement_delta: float,
        interaction_radius: float,
        distance_metric: Literal["euclidean", "manhattan", "chebyshev"],
    ):
        super().__init__(
            dimensions=3,
            bounds=[(min_x, max_x), (min_y, max_y), (min_z, max_z)],
            boundary=boundary,
            movement_delta=movement_delta,
            interaction_radius=interaction_radius,
            distance_metric=distance_metric,
        )
        self.min_x = min_x
        self.max_x = max_x
        self.min_y = min_y
        self.max_y = max_y
        self.min_z = min_z
        self.max_z = max_z

    def get_default_actions(self) -> list[ActionConfig]:
        """Return Continuous3D's default actions (6 movement + INTERACT)."""
        return [
            ActionConfig(
                id=0,
                name="UP",
                type="movement",
                delta=[0, -1, 0],  # Scaled by movement_delta in apply_movement()
                description=f"Move upward by {self.movement_delta} units",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
            ActionConfig(
                id=1,
                name="DOWN",
                type="movement",
                delta=[0, 1, 0],  # Scaled by movement_delta in apply_movement()
                description=f"Move downward by {self.movement_delta} units",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
            ActionConfig(
                id=2,
                name="LEFT",
                type="movement",
                delta=[-1, 0, 0],  # Scaled by movement_delta in apply_movement()
                description=f"Move left by {self.movement_delta} units",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
            ActionConfig(
                id=3,
                name="RIGHT",
                type="movement",
                delta=[1, 0, 0],  # Scaled by movement_delta in apply_movement()
                description=f"Move right by {self.movement_delta} units",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
            ActionConfig(
                id=4,
                name="UP_Z",
                type="movement",
                delta=[0, 0, -1],  # Scaled by movement_delta in apply_movement()
                description=f"Move up vertically by {self.movement_delta} units",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
            ActionConfig(
                id=5,
                name="DOWN_Z",
                type="movement",
                delta=[0, 0, 1],  # Scaled by movement_delta in apply_movement()
                description=f"Move down vertically by {self.movement_delta} units",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
            ActionConfig(
                id=6,
                name="INTERACT",
                type="interaction",
                delta=None,
                description="Interact with affordance at current position",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
        ]
