"""Pack declaration for the kind of space, independent of level geometry."""

import math
from typing import Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

GRIDND_MIN_RANK = 4
CONTINUOUSND_MIN_RANK = 4
CONTINUOUS_MAX_RANK = 3

FLOAT32_MAX: Final[float] = float(np.finfo(np.float32).max)
"""The largest magnitude a float32 position can hold; continuous bounds and spans stay within it."""

MAX_POSITION_RANK: Final[int] = 8
"""The widest position a token carries (`universe/dto/token_spec.py` pads every position to
it, and the transfer contract `token_type_schema_hash` covers that width). A substrate's rank
cannot exceed it, so it is also the upper rank bound of `gridnd` and `continuousnd`."""


class GridConfig(BaseModel):
    """Grid substrate configuration."""

    topology: Literal["square", "cubic"] = Field(..., description="Grid cell topology (square=2D, cubic=3D)")
    distance_metric: Literal["manhattan", "euclidean", "chebyshev"] = Field(..., description="Distance calculation method")
    diagonals: bool = Field(..., description="Whether diagonal movement actions are enabled for grid substrates")

    model_config = ConfigDict(extra="forbid")


class GridNDConfig(BaseModel):
    """N-dimensional grid substrate configuration (4D+ discrete grids)."""

    rank: int = Field(ge=GRIDND_MIN_RANK, le=MAX_POSITION_RANK)
    distance_metric: Literal["manhattan", "euclidean", "chebyshev"] = Field(..., description="Distance calculation method")
    topology: Literal["hypercube"] = Field(..., description="Grid topology (explicit to avoid hidden defaults)")

    model_config = ConfigDict(extra="forbid")


class ActionDiscretizationConfig(BaseModel):
    """Discretized action configuration for continuous substrates.

    All fields required (no implicit defaults). This controls how many
    discrete directions and magnitude bins are generated for movement.
    """

    num_directions: int = Field(
        ...,
        ge=8,
        le=32,
        description="Number of discrete directions (e.g., 8 for 45° steps, up to 32)",
    )
    num_magnitudes: int = Field(
        ...,
        ge=3,
        le=7,
        description="Number of magnitude bins (>=3). Magnitudes span [0.0, 1.0] inclusively.",
    )

    model_config = ConfigDict(extra="forbid")


def validate_float32_geometry(bounds: list[tuple[float, float]], movement_delta: float, interaction_radius: float) -> None:
    """Check coordinates and scalar distances in the runtime position dtype."""
    for i, (low, high) in enumerate(bounds):
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError(f"bounds[{i}] invalid: both bounds must be finite numbers, got [{low}, {high}]")
        if low >= high:
            raise ValueError(f"bounds[{i}] invalid: min ({low}) must be < max ({high})")
        span = high - low
        if max(abs(low), abs(high), span) > FLOAT32_MAX:
            raise ValueError(f"bounds[{i}] invalid: positions are float32, so each bound and the span must be at most {FLOAT32_MAX:.4g}")
        if np.float32(low) == np.float32(high) or np.float32(span) == 0:
            raise ValueError(f"bounds[{i}] must span distinct float32 positions with positive representable extent")
    validate_float32_movement(movement_delta, interaction_radius)


def validate_float32_movement(movement_delta: float, interaction_radius: float) -> None:
    """Check scalar distances in the runtime position dtype."""
    for name, scalar in (("movement_delta", movement_delta), ("interaction_radius", interaction_radius)):
        if not math.isfinite(scalar):
            raise ValueError(f"{name} must be a finite number, got {scalar}")
        if scalar > FLOAT32_MAX or np.float32(scalar) <= 0:
            raise ValueError(f"{name} must be representable as a positive finite float32")


class ContinuousConfig(BaseModel):
    """Continuous substrate configuration (1 to MAX_POSITION_RANK dimensions)."""

    dimensions: int = Field(..., ge=1, le=MAX_POSITION_RANK, description="Number of continuous dimensions")
    movement_delta: float = Field(..., gt=0, description="Discrete movement step for navigation")
    interaction_radius: float = Field(..., gt=0, description="Distance threshold for affordance interaction")
    distance_metric: Literal["euclidean", "manhattan", "chebyshev"] = Field(..., description="Distance calculation method")
    action_discretization: ActionDiscretizationConfig | None = Field(None, description="Required direction and magnitude bins for 2D only.")

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def validate_movement(self) -> "ContinuousConfig":
        validate_float32_movement(self.movement_delta, self.interaction_radius)
        if (self.dimensions == 2) != (self.action_discretization is not None):
            raise ValueError("action_discretization is required for 2D continuous space and must be omitted for axis-based movement")
        return self


class AspatialConfig(BaseModel):
    """Aspatial substrate marker (no positional fields)."""

    model_config = ConfigDict(extra="forbid")


class SubstrateConfig(BaseModel):
    """Substrate configuration (spatial or aspatial)."""

    # "grid3d" was deleted from this Literal (WS-7 first knockdown): it never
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
    def validate_substrate(self) -> "SubstrateConfig":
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
                f"type='continuousnd' serves {CONTINUOUSND_MIN_RANK} to {MAX_POSITION_RANK} dimensions, got "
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
