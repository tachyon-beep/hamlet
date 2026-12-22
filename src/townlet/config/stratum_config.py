"""Pack declaration for the kind of space, independent of level geometry."""

import math
from typing import Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, field_validator, model_validator

GRIDND_MIN_RANK = 4
CONTINUOUSND_MIN_RANK = 4
CONTINUOUS_MAX_RANK = 3

FLOAT32_MAX: Final[float] = float(np.finfo(np.float32).max)
"""The largest magnitude a float32 VFS reading can hold."""

BASE_POSITION_WIDTH: Final[int] = 8
"""Minimum coordinate width shared by ordinary networks. Wider worlds compile wider schemas."""


class GridConfig(BaseModel):
    """Grid substrate configuration."""

    topology: Literal["square", "cubic"] = Field(..., description="Grid cell topology (square=2D, cubic=3D)")
    distance_metric: Literal["manhattan", "euclidean", "chebyshev"] = Field(..., description="Distance calculation method")
    diagonals: bool = Field(..., description="Whether diagonal movement actions are enabled for grid substrates")

    model_config = ConfigDict(extra="forbid")


class GridNDConfig(BaseModel):
    """N-dimensional grid substrate configuration (4D+ discrete grids)."""

    rank: StrictInt = Field(ge=GRIDND_MIN_RANK)
    distance_metric: Literal["manhattan", "euclidean", "chebyshev"] = Field(..., description="Distance calculation method")
    topology: Literal["hypercube"] = Field(..., description="Grid topology (explicit to avoid hidden defaults)")

    model_config = ConfigDict(extra="forbid")


class ActionDiscretizationConfig(BaseModel):
    """Discretized action configuration for continuous substrates.

    All fields required (no implicit defaults). This controls how many
    discrete directions and magnitude bins are generated for movement.
    """

    num_directions: StrictInt = Field(
        ...,
        ge=1,
        description="Evenly spaced directions, counted from +x (1 moves only along +x, 8 gives 45° steps)",
    )
    num_magnitudes: StrictInt = Field(
        ...,
        description="Evenly spaced speeds from 0.0 to 1.0, both included. Speed 0.0 adds no action, so 2 gives one speed.",
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("num_magnitudes")
    @classmethod
    def _includes_a_moving_speed(cls, count: int) -> int:
        if count < 2:
            raise ValueError("must be at least 2. The count includes the stationary speed 0.0, so 1 would leave no move")
        return count


def validate_continuous_geometry(bounds: list[tuple[float, float]], movement_delta: float, interaction_radius: float) -> None:
    """Keep displacement representable in VFS after subtracting the binary64 origin."""
    for i, (low, high) in enumerate(bounds):
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError(f"bounds[{i}] invalid: both bounds must be finite numbers, got [{low}, {high}]")
        if low >= high:
            raise ValueError(f"bounds[{i}] invalid: min ({low}) must be < max ({high})")
        span = high - low
        if max(abs(low), abs(high), span) > FLOAT32_MAX:
            raise ValueError(f"bounds[{i}] invalid: float32 VFS coordinates and spans must be at most {FLOAT32_MAX:.4g}")
        if np.float32(span) == 0:
            raise ValueError(f"bounds[{i}] has no positive float32 displacement for VFS")
        # An interval may have distinct endpoints while movement or reach
        # rounds to a different distance even at VFS precision at both ends.
        for operation, distance in (("movement_delta", movement_delta), ("interaction_radius", interaction_radius)):
            recovered = ((low + distance) - low, high - (high - distance))
            if (
                not low <= 0 <= high
                and distance <= span
                and not any(math.isclose(step, distance, rel_tol=float(np.finfo(np.float32).eps)) for step in recovered)
            ):
                raise ValueError(
                    f"bounds[{i}] [{low}, {high}] cannot distinguish {operation}={distance} in float64 coordinates. "
                    "Move the origin closer to zero or increase that distance."
                )
    validate_float32_movement(movement_delta, interaction_radius)


def validate_float32_movement(movement_delta: float, interaction_radius: float) -> None:
    """Check distances at the precision of VFS scalar readings."""
    for name, scalar in (("movement_delta", movement_delta), ("interaction_radius", interaction_radius)):
        if not math.isfinite(scalar):
            raise ValueError(f"{name} must be a finite number, got {scalar}")
        if scalar > FLOAT32_MAX or np.float32(scalar) <= 0:
            raise ValueError(f"{name} must be representable as a positive finite float32")


class ContinuousConfig(BaseModel):
    """Continuous geometry. The selected substrate family determines the minimum rank."""

    dimensions: StrictInt = Field(..., ge=1, description="Number of continuous dimensions")
    movement_delta: StrictFloat = Field(..., gt=0, description="Discrete movement step for navigation")
    interaction_radius: StrictFloat = Field(..., gt=0, description="Distance threshold for affordance interaction")
    distance_metric: Literal["euclidean", "manhattan", "chebyshev"] = Field(..., description="Distance calculation method")
    action_discretization: ActionDiscretizationConfig | None = Field(None, description="Required direction and magnitude bins for 2D only.")

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def validate_movement(self) -> ContinuousConfig:
        validate_float32_movement(self.movement_delta, self.interaction_radius)
        if (self.dimensions == 2) != (self.action_discretization is not None):
            raise ValueError("action_discretization is required for 2D continuous space and must be omitted for axis-based movement")
        return self


class AspatialConfig(BaseModel):
    """Aspatial substrate marker (no positional fields)."""

    model_config = ConfigDict(extra="forbid")


class SubstrateConfig(BaseModel):
    """Substrate configuration (spatial or aspatial)."""

    # "grid3d" was deleted from this Literal: it never
    # had a SubstrateFactory branch, so it could only compile toward a
    # guaranteed factory crash. The working 3-D path is type: grid with
    # topology: cubic (Grid3DSubstrate).
    type: Literal["grid", "gridnd", "continuous", "continuousnd", "aspatial"] = Field(..., description="Substrate type")
    grid: GridConfig | None = Field(None, description="Grid substrate parameters (2D or 3D)")
    gridnd: GridNDConfig | None = Field(None, description="GridND substrate parameters (4D+)")
    continuous: ContinuousConfig | None = Field(None, description="Continuous substrate parameters (required for continuous/continuousnd)")
    aspatial: AspatialConfig | None = Field(None, description="Aspatial substrate parameters (required for aspatial)")

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def validate_substrate(self) -> SubstrateConfig:
        """Enforce type-specific config presence (no silent defaults)."""
        if self.type == "grid" and self.grid is None:
            raise ValueError("type='grid' requires a grid block.")
        if self.type == "gridnd" and self.gridnd is None:
            raise ValueError("type='gridnd' requires a gridnd block.")
        if self.type in {"continuous", "continuousnd"} and self.continuous is None:
            raise ValueError(f"type='{self.type}' requires a continuous block.")
        if self.type == "aspatial" and self.aspatial is None:
            raise ValueError("type='aspatial' requires an aspatial block.")
        # The rank each continuous family serves (`substrate/factory.py` dispatches on it).
        if self.type == "continuous" and self.continuous is not None and self.continuous.dimensions > CONTINUOUS_MAX_RANK:
            raise ValueError(
                f"type='continuous' serves 1 to {CONTINUOUS_MAX_RANK} dimensions, got continuous.dimensions="
                f"{self.continuous.dimensions}. Use type: continuousnd for {CONTINUOUSND_MIN_RANK} or more."
            )
        if self.type == "continuousnd" and self.continuous is not None and self.continuous.dimensions < CONTINUOUSND_MIN_RANK:
            raise ValueError(
                f"type='continuousnd' serves {CONTINUOUSND_MIN_RANK} or more dimensions, got "
                f"continuous.dimensions={self.continuous.dimensions}. Use type: continuous for 1 to {CONTINUOUS_MAX_RANK}."
            )

        provided = [
            cfg is not None
            for cfg in (
                self.grid,
                self.gridnd,
                self.continuous,
                self.aspatial,
            )
        ]
        if sum(provided) > 1:
            raise ValueError("Only one substrate configuration block may be specified.")

        return self

    @property
    def rank(self) -> int:
        if self.grid is not None:
            return 2 if self.grid.topology == "square" else 3
        if self.gridnd is not None:
            return self.gridnd.rank
        if self.continuous is not None:
            return self.continuous.dimensions
        return 0


class StratumConfigRoot(BaseModel):
    """Root structure for stratum.yaml file."""

    substrate: SubstrateConfig = Field(..., description="Substrate configuration")
    temporal_support: Literal["enabled", "disabled"] = Field(..., description="Whether temporal mechanics are supported")

    model_config = ConfigDict(extra="forbid")


class StratumConfig(BaseModel):
    """Top-level stratum configuration.

    This DTO wraps the 'stratum' key from stratum.yaml.
    """

    stratum: StratumConfigRoot = Field(..., description="Stratum configuration")

    model_config = ConfigDict(extra="forbid")
