"""VFS schema definitions using Pydantic.

Variable & Feature System (VFS) schemas for defining variables, observations,
and action effects. These schemas enable declarative configuration of the
environment's state space.

Supports typed variables, derivation graphs, complex types, and expression parsing
for the runtime VFS profile pipeline.
"""

import math
from collections.abc import Iterable
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "NormalizationSpec",
    "WriteSpec",
    "VariableDef",
    "VariableScope",
    "agent_state_roster",
    "variable_element_shape",
]


from townlet.vfs.access_policy import validate_static_access
from townlet.vfs.semantic_type import SemanticType


def variable_element_shape(variable: VariableDef) -> tuple[int, ...]:
    """Declared element axes, excluding storage-scope axes, for every token consumer."""
    if variable.shape:
        return tuple(variable.shape)
    fixed_widths = {"vec2i": 2, "vec3i": 3, "vec2f": 2, "vec3f": 3}
    if variable.type in fixed_widths:
        return (fixed_widths[variable.type],)
    if variable.type in {"vecNi", "vecNf"}:
        assert variable.dims is not None
        return (variable.dims,)
    return ()


class VariableScope(StrEnum):
    """Variable scope determines storage layout and access patterns.

    The batch is N independent single-agent worlds (owner ruling S1, 2026-10-25), so
    there is no scope relating two agents: a pair or a message would have no partner
    or addressee. Privacy is not a scope either; it is ``readable_by``/``exposed_to``.
    """

    GLOBAL = "global"  # World state
    AGENT = "agent"  # Per-agent state ([batch, ...])
    ITEM = "item"  # Per-item state ([max_items, ...])
    AFFORDANCE = "affordance"  # Per-affordance-instance state ([num_affordances, ...])


class NormalizationSpec(BaseModel):
    """Observation normalization specification.

    Supports normalization kinds from the VFS v1.1 observation ABI:
    - none: Pass-through
    - minmax: Linear scaling to [min, max] range
    - zscore: Z-score normalization (value - mean) / std
    - cyclical_sin_cos: Encode cyclical scalar values as sin/cos pairs
    - binary: Threshold values into 0/1
    - one_hot: Expand categorical integer ids into one-hot vectors
    - log_scaled: Scale non-negative values logarithmically
    - rank_scaled: Scale batch ranks to [0, 1]
    - masked_value: Replace sentinel values with a configured fill value

    Clamping is a PARAMETER (`clip`), not a kind. It is required on the two
    range-based kinds (`minmax`, `log_scaled`) and forbidden on the rest, which
    have no range to clamp against. Use `kind: log_scaled` with `clip: true` for
    a clamped logarithmic transform.

    Examples:
        # Scalar minmax, pure affine rescaling — out-of-range input stays out of range
        NormalizationSpec(kind="minmax", min=0.0, max=1.0, clip=False)

        # Vector minmax, clamped into the declared range first
        NormalizationSpec(kind="minmax", min=[0.0, 0.0], max=[7.0, 7.0], clip=True)

        # Scalar z-score (no range, so no clip)
        NormalizationSpec(kind="zscore", mean=0.5, std=0.2)
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal[
        "none",
        "minmax",
        "zscore",
        "cyclical_sin_cos",
        "one_hot",
        "binary",
        "log_scaled",
        "rank_scaled",
        "masked_value",
    ] = Field(description="Normalization method from the VFS v1.1 vocabulary")

    # MinMax parameters (can be scalar or list)
    min: float | list[float] | None = Field(
        default=None,
        description="Minimum value(s) for minmax/log-scaled normalization",
    )
    max: float | list[float] | None = Field(
        default=None,
        description="Maximum value(s) for minmax/log-scaled normalization",
    )

    # Z-score parameters (can be scalar or list)
    mean: float | list[float] | None = Field(
        default=None,
        description="Mean value(s) for zscore normalization",
    )
    std: float | list[float] | None = Field(
        default=None,
        description="Standard deviation(s) for zscore normalization",
    )

    period: float | None = Field(
        default=None,
        description="Positive period for cyclical_sin_cos normalization",
    )

    categories: int | None = Field(
        default=None,
        description="Category count for one_hot normalization",
    )

    threshold: float | None = Field(
        default=None,
        description="Threshold for binary normalization",
    )

    mask_value: float | None = Field(
        default=None,
        description="Sentinel value replaced by masked_value normalization",
    )

    fill_value: float | None = Field(
        default=None,
        description="Replacement value for masked_value normalization",
    )

    clip: bool | None = Field(
        default=None,
        description=(
            "Clamp the value into [min, max] before scaling. REQUIRED on the range-based "
            "kinds (minmax, log_scaled) and forbidden on the rest. `None` is not a default: "
            "the validator rejects it wherever the parameter applies (No-Defaults Principle)."
        ),
    )

    @model_validator(mode="after")
    def validate_normalization_params(self) -> NormalizationSpec:
        """Validate that required parameters are present for each kind."""
        range_based = self.kind in {"minmax", "log_scaled"}
        if range_based and self.clip is None:
            raise ValueError(
                f"{self.kind} normalization requires an explicit 'clip' parameter (true or false).\n"
                "  Rule: clamping is a declared choice, never inferred. Declare clip: false for pure\n"
                "  scaling, or clip: true to clamp into [min, max] first."
            )
        if not range_based and self.clip is not None:
            raise ValueError(
                f"{self.kind} normalization does not accept a 'clip' parameter — it has no range to clamp against.\n"
                "  Rule: clip applies only to minmax and log_scaled."
            )

        if self.kind == "minmax":
            if self.min is None:
                raise ValueError("minmax normalization requires 'min' parameter")
            if self.max is None:
                raise ValueError("minmax normalization requires 'max' parameter")
            if not self._bounds_are_ordered():
                raise ValueError("minmax normalization requires 'min' < 'max'")
        elif self.kind == "zscore":
            if self.mean is None:
                raise ValueError("zscore normalization requires 'mean' parameter")
            if self.std is None:
                raise ValueError("zscore normalization requires 'std' parameter")
            if self._contains_zero(self.std):
                raise ValueError("zscore normalization requires non-zero 'std'")
        elif self.kind == "cyclical_sin_cos":
            if self.period is None or self.period <= 0:
                raise ValueError("cyclical_sin_cos normalization requires positive 'period'")
        elif self.kind == "one_hot":
            if self.categories is None or self.categories < 2:
                raise ValueError("one_hot normalization requires at least 2 categories")
        elif self.kind == "binary":
            if self.threshold is None:
                raise ValueError("binary normalization requires 'threshold'")
        elif self.kind == "log_scaled":
            if self.min is None or self.max is None:
                raise ValueError(f"{self.kind} normalization requires 'min' and 'max' parameters")
            if not self._bounds_are_ordered():
                raise ValueError(f"{self.kind} normalization requires 'min' < 'max'")
        elif self.kind == "masked_value":
            if self.mask_value is None:
                raise ValueError("masked_value normalization requires 'mask_value'")
            if self.fill_value is None:
                raise ValueError("masked_value normalization requires 'fill_value'")
        return self

    def _bounds_are_ordered(self) -> bool:
        """Return whether min/max parameters are broadcast-compatible and ordered."""
        if self.min is None or self.max is None:
            return False
        min_values = self.min if isinstance(self.min, list) else [self.min]
        max_values = self.max if isinstance(self.max, list) else [self.max]
        if len(min_values) == 1 and len(max_values) > 1:
            min_values = min_values * len(max_values)
        if len(max_values) == 1 and len(min_values) > 1:
            max_values = max_values * len(min_values)
        if len(min_values) != len(max_values):
            return False
        return all(min_value < max_value for min_value, max_value in zip(min_values, max_values, strict=True))

    @staticmethod
    def _contains_zero(value: float | list[float]) -> bool:
        values = value if isinstance(value, list) else [value]
        return any(item == 0 for item in values)


class WriteSpec(BaseModel):
    """Action write specification (variable update).

    Defines how an action modifies a variable's value and how the transition
    compiler should schedule, compose, clamp, and audit the write.

    Expressions are parsed into ASTs during profile/effect compilation before
    runtime execution.

    Examples:
        # Simple constant
        WriteSpec(
            variable_id="bar.energy",
            expression="-0.005",
            condition=None,
            composition="additive_delta",
            phase="after_access",
            priority=10,
            clamp=(0.0, 1.0),
            telemetry_label="movement_energy_cost",
        )

        # Complex expression
        WriteSpec(
            variable_id="bar.money",
            expression="bar.money + 10.0",
            condition=None,
            composition="overwrite",
            phase="after_interactions",
            priority=0,
            clamp=None,
            telemetry_label="wage_credit",
        )
    """

    model_config = ConfigDict(extra="forbid")

    variable_id: str = Field(
        min_length=1,
        description="ID of the variable to write to",
    )

    expression: str = Field(
        min_length=1,
        description="Expression to parse, type-check, and evaluate through the expression runtime",
    )

    condition: str | None = Field(
        description="Optional mask or predicate expression that gates this write. Pass None for unconditional writes.",
    )

    composition: Literal[
        "overwrite",
        "additive_delta",
        "multiplicative_modifier",
        "min",
        "max",
        "clamp",
        "priority_write",
        "last_write_wins",
        "claim_if_free",
        "capacity_claim",
    ] = Field(
        description="How to compose this write with other writes targeting the same variable in the same phase",
    )

    phase: str = Field(
        min_length=1,
        description="Transition phase where this write is scheduled",
    )

    priority: int = Field(
        ge=0,
        description="Non-negative ordering key within the transition phase",
    )

    clamp: tuple[float, float] | None = Field(
        description="Optional inclusive post-write bounds. Pass None when no clamp applies.",
    )

    telemetry_label: str = Field(
        json_schema_extra={"identity": False},
        min_length=1,
        description="Human-readable audit label emitted with write telemetry",
    )

    @model_validator(mode="after")
    def validate_write_metadata(self) -> WriteSpec:
        """Validate explicit VFS v1.1 transition metadata."""
        if self.condition is not None and not self.condition.strip():
            raise ValueError("condition must be None or a non-empty expression")
        if not self.phase.strip():
            raise ValueError("phase must be a non-empty transition phase")
        if not self.telemetry_label.strip():
            raise ValueError("telemetry_label must be non-empty")
        if self.clamp is not None:
            low, high = self.clamp
            if low > high:
                raise ValueError("clamp lower bound must be <= upper bound")
        return self


class VariableDef(BaseModel):
    """Variable definition for VFS.

    Defines a single variable in the VFS state space with its type, scope,
    lifetime, and access control.

    Scope semantics:
    - global: One value per world (e.g., time_of_day)
    - agent: Per-agent value (e.g., energy, position); privacy is readable_by/exposed_to

    Type system (Phase 1):
    - scalar: Single float value
    - vec2i, vec3i: Fixed 2D/3D integer vectors
    - vecNi: N-dimensional integer vector (requires dims field)
    - vecNf: N-dimensional float vector (requires dims field)
    - bool: Boolean value

    Examples:
        # Scalar variable
        VariableDef(
    model_config = ConfigDict(extra="forbid")

    id="energy",
            scope="agent",
            type="scalar",
            lifetime="episode",
            readable_by=["agent", "engine"],
            writable_by=["engine"],
            default=1.0,
        )

        # Vector variable
        VariableDef(
            id="position",
            scope="agent",
            type="vecNf",
            dims=2,
            lifetime="episode",
            readable_by=["agent", "engine"],
            writable_by=["engine"],
            default=[0.0, 0.0],
        )
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(
        min_length=1,
        description="Unique identifier for this variable",
    )

    semantic_type: SemanticType | None = None

    exposed_to: list[str] = Field(
        json_schema_extra={"identity_unordered": True},
        default_factory=list,
        description="Direct policy exposure selection, independent of agent-read permission",
    )

    scope: VariableScope = Field(description="Scope: global (world state), agent (per agent), item (per item), or affordance")

    type: Literal[
        "scalar",
        "vec2i",
        "vec3i",
        "vec2f",
        "vec3f",
        "vecNi",
        "vecNf",
        "bool",
        "agent_ref",
        "item_ref",
        "affordance_ref",
        "effect_ref",
        "tensor1d",
        "tensor2d",
        "tensor3d",
        "tensorNd",
    ] = Field(description="Variable type (scalar, vector, bool, reference, or tensor)")

    dims: int | None = Field(
        default=None,
        ge=1,
        description="Number of dimensions for vecNi/vecNf types (required for those types)",
    )

    lifetime: Literal["tick", "episode", "persistent"] = Field(
        description="Lifetime: tick (recomputed each step), episode (persistent within episode), or persistent (survives episodes)",
    )

    readable_by: list[Literal["engine", "agent"]] = Field(
        json_schema_extra={"identity_unordered": True}, description="Static readers: engine is required; agent is optional"
    )

    writable_by: list[Literal["engine"]] = Field(
        json_schema_extra={"identity_unordered": True}, description="Static writers: engine, or explicit empty list for immutable state"
    )

    default: Any = Field(
        description="Default value (type depends on 'type' field)",
    )

    shape: list[int] | None = Field(
        default=None,
        description="Shape for tensor types (e.g., [10] for tensor1d, [4,4] for tensor2d)",
    )

    initial_value_mode: Literal["zeros", "ones", "eye", "random_normal", "random_uniform"] | None = Field(
        default=None,
        description="Initialization mode for tensor types (defaults to zeros when omitted)",
    )

    initial_value_params: dict[str, Any] | None = Field(
        default=None,
        description="Optional parameters for initialization (mean/std for random_normal, low/high for random_uniform)",
    )

    normalization: NormalizationSpec | None = Field(
        default=None,
        description="Normalization specification applied when exposing this variable",
    )

    bounds: tuple[float, float] | None = Field(
        description=(
            "Inclusive (low, high) value bounds of a numeric scalar, or None for an unbounded variable. "
            "Compiled, not authored: a meter's come from its bars declaration."
        ),
    )

    description: str | None = Field(
        json_schema_extra={"identity": False},
        default=None,
        description="Human-readable description of this variable",
    )

    @model_validator(mode="after")
    def validate_access_policy(self) -> VariableDef:
        validate_static_access(self.id, self.readable_by, self.writable_by, self.exposed_to)
        return self

    @model_validator(mode="after")
    def validate_bounds(self) -> VariableDef:
        """Bounds belong to a numeric scalar and are an ordered, finite pair."""
        if self.bounds is None:
            return self
        if self.type != "scalar":
            raise ValueError(f"Variable '{self.id}' of type '{self.type}' cannot carry bounds; only a scalar can")
        low, high = self.bounds
        if not (math.isfinite(low) and math.isfinite(high)) or low > high:
            raise ValueError(f"Variable '{self.id}' bounds {self.bounds} must be finite with low <= high")
        return self

    @model_validator(mode="after")
    def validate_vector_types(self) -> VariableDef:
        """Validate that vecNi/vecNf have dims field, scalar/bool do not."""
        if self.type in ("vecNi", "vecNf"):
            if self.dims is None:
                raise ValueError(f"Variable '{self.id}' with type '{self.type}' requires 'dims' field")
        elif self.type in ("scalar", "bool"):
            if self.dims is not None:
                raise ValueError(f"Variable '{self.id}' with type '{self.type}' should not have 'dims' field")
        # vec2i, vec3i, vec2f, vec3f have implicit dims (2, 3) - no dims field needed

        # Tensor types require explicit shape and do not use dims
        if self.type in {"tensor1d", "tensor2d", "tensor3d", "tensorNd"}:
            if not self.shape:
                raise ValueError(f"Variable '{self.id}' with type '{self.type}' requires a non-empty 'shape' list")
            if self.dims is not None:
                raise ValueError(f"Variable '{self.id}' with type '{self.type}' should not set 'dims'; use 'shape' instead")

            rank = len(self.shape)
            if self.type == "tensor1d" and rank != 1:
                raise ValueError(f"Variable '{self.id}' with type 'tensor1d' must have 1D shape, got rank {rank}")
            if self.type == "tensor2d" and rank != 2:
                raise ValueError(f"Variable '{self.id}' with type 'tensor2d' must have 2D shape, got rank {rank}")
            if self.type == "tensor3d" and rank != 3:
                raise ValueError(f"Variable '{self.id}' with type 'tensor3d' must have 3D shape, got rank {rank}")
            if self.type == "tensorNd" and rank < 1:
                raise ValueError(f"Variable '{self.id}' with type 'tensorNd' must have shape of rank ≥1")

        return self


def agent_state_roster(definitions: Iterable[VariableDef]) -> tuple[str, ...]:
    """The agent state roster: every bounded agent-scope scalar, in definition order.

    The registry stacks it as ``agent_state()``; a checkpoint records it as its state identity.
    """
    return tuple(
        definition.id
        for definition in definitions
        if definition.bounds is not None and VariableScope(definition.scope) == VariableScope.AGENT and definition.type == "scalar"
    )
