"""N-dimensional continuous substrate (N≥4 dimensions)."""

import warnings
from typing import Literal

from townlet.environment.action_config import ActionConfig
from townlet.substrate.continuous_geometry import ContinuousGeometry


class ContinuousNDSubstrate(ContinuousGeometry):
    """N-dimensional continuous space for abstract state spaces.

    ContinuousND supports four or more dimensions for continuous substrates with float coordinates.
    For 1D/2D/3D continuous spaces, use Continuous1D/2D/3DSubstrate for better ergonomics.

    Coordinate system:
    - positions: [d0, d1, d2, ..., dN] where d0 is dimension 0, etc.
    - Each dimension has configurable bounds: (min, max)
    - Coordinates are continuous floats, not discrete integers

    Movement:
    - Discrete actions move agent by fixed movement_delta
    - DIM0_NEG = delta = (-movement_delta, 0, 0, ...)
    - DIM0_POS = delta = (+movement_delta, 0, 0, ...)

    Interaction:
    - Agent must be within interaction_radius of affordance
    - Uses distance metric (euclidean, manhattan, chebyshev)
    - Proximity-based, not exact position match

    Positions are observed in the canonical normalized [0, 1] coordinate range.

    Use cases:
    - High-dimensional continuous control
    - Abstract state space experiments
    - Robotics simulation in high dimensions
    """

    def __init__(
        self,
        bounds: list[tuple[float, float]],
        boundary: Literal["clamp", "wrap", "bounce", "sticky"],
        movement_delta: float,
        interaction_radius: float,
        distance_metric: Literal["euclidean", "manhattan", "chebyshev"],
    ):
        """Initialize N-dimensional continuous substrate.

        Args:
            bounds: List of (min, max) tuples for each dimension
            boundary: Boundary mode ("clamp", "wrap", "bounce", "sticky")
            movement_delta: Distance discrete actions move agent
            interaction_radius: Distance threshold for affordance interaction
            distance_metric: Distance metric ("euclidean", "manhattan", "chebyshev")

        Raises:
            ValueError: If dimensions < 4 or bounds invalid

        Warnings:
            UserWarning: If dimensions >= 10 (action space size warning)
        """
        # Validate dimension count
        num_dims = len(bounds)
        if num_dims < 4:
            raise ValueError(
                f"ContinuousND requires at least 4 dimensions, got {num_dims}. "
                f"Use Continuous1DSubstrate (1D), Continuous2DSubstrate (2D), or "
                f"Continuous3DSubstrate (3D) instead."
            )

        # Warn at N≥10 (action space grows large)
        if num_dims >= 10:
            warnings.warn(
                f"ContinuousND with {num_dims} dimensions has {2 * num_dims + 1} substrate actions. "
                f"Large action spaces may be challenging to train. "
                f"Verify this is intentional for your research.",
                UserWarning,
            )

        super().__init__(bounds, boundary, movement_delta, interaction_radius, distance_metric)

    def get_all_positions(self) -> list[list[float]]:
        """Raise error - continuous space has infinite positions."""
        raise NotImplementedError(
            "ContinuousND has infinite positions (continuous space). "
            "Use random sampling for affordance placement instead. "
            "See the environment episode placement code."
        )

    def get_capacity(self) -> None:
        """Return None for infinite capacity (continuous space)."""
        return None

    def get_default_actions(self) -> list[ActionConfig]:
        """Return ContinuousND's 2N+1 default actions (same pattern as GridND).

        Note: Deltas are integers that get scaled by movement_delta in apply_movement().
        """
        actions = []
        action_id = 0
        n_dims = len(self.bounds)

        # Generate movement actions for each dimension
        for dim_idx in range(n_dims):
            # Negative direction
            delta: list[int | float] = [0] * n_dims
            delta[dim_idx] = -1  # Scaled by movement_delta in apply_movement()
            actions.append(
                ActionConfig(
                    id=action_id,
                    name=f"DIM{dim_idx}_NEG",
                    type="movement",
                    delta=delta,
                    description=f"Move -{self.movement_delta} along dimension {dim_idx}",
                    icon=None,
                    source="substrate",
                    source_affordance=None,
                    enabled=True,
                )
            )
            action_id += 1

            # Positive direction
            delta = [0] * n_dims
            delta[dim_idx] = 1  # Scaled by movement_delta in apply_movement()
            actions.append(
                ActionConfig(
                    id=action_id,
                    name=f"DIM{dim_idx}_POS",
                    type="movement",
                    delta=delta,
                    description=f"Move +{self.movement_delta} along dimension {dim_idx}",
                    icon=None,
                    source="substrate",
                    source_affordance=None,
                    enabled=True,
                )
            )
            action_id += 1

        # Core interactions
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
        action_id += 1

        return actions
