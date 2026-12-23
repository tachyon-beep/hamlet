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
from typing import Annotated, Any, Literal, Protocol

import numpy as np
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)

__all__ = [
    "NormalizationSpec",
    "WriteSpec",
    "WritePriority",
    "MAX_WRITE_PRIORITY",
    "VariableDef",
    "VariableShape",
    "VariableScope",
    "VariableType",
    "Bounds",
    "WriteClamp",
    "agent_state_roster",
    "check_bounds",
    "variable_element_shape",
]


from townlet.vfs.access_policy import validate_static_access
from townlet.vfs.semantic_type import SemanticType
from townlet.world.expression.types import is_int64_literal, static_vector_width

VariableType = Literal[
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
    "int",
]


class VariableShape(Protocol):
    """The element shape fields shared by authored variables and compiled registry variables."""

    @property
    def type(self) -> str: ...

    @property
    def shape(self) -> list[int] | None: ...

    @property
    def dims(self) -> int | None: ...


def variable_element_shape(variable: VariableShape) -> tuple[int, ...]:
    """Declared element axes, excluding storage-scope axes, for expressions and token consumers."""
    if variable.shape:
        return tuple(variable.shape)
    width = static_vector_width(variable.type)
    if width is not None:
        return (width,)
    if variable.type in {"vecNi", "vecNf"}:
        assert variable.dims is not None
        return (variable.dims,)
    return ()


class VariableScope(StrEnum):
    """Variable scope determines storage layout and access patterns.

    The batch is N independent single-agent worlds (S1), so
    there is no scope relating two agents: a pair or a message would have no partner
    or addressee. Privacy is not a scope either; it is ``readable_by``/``exposed_to``.
    """

    GLOBAL = "global"  # World state
    AGENT = "agent"  # Per-agent state ([batch, ...])
    ITEM = "item"  # Per-item state ([max_items, ...])
    AFFORDANCE = "affordance"  # Per-affordance-instance state ([num_affordances, ...])


_NORMALIZATION_PARAMETERS: dict[str, tuple[str, ...]] = {
    "none": (),
    "minmax": ("min", "max", "clip"),
    "zscore": ("mean", "std"),
    "cyclical_sin_cos": ("period",),
    "one_hot": ("categories",),
    "binary": ("threshold",),
    "log_scaled": ("min", "max", "clip"),
    "rank_scaled": (),
    "masked_value": ("mask_value", "fill_value"),
}
"""The parameters each normalization kind takes; any other parameter on it refuses."""


def _numeric_bound_pair(value: Any) -> Any:
    """Bounds are two numbers: a string or a bool in either place refuses rather than coercing."""
    if isinstance(value, list | tuple) and any(isinstance(bound, bool | str) for bound in value):
        raise ValueError(f"bounds {list(value)!r} must be two numbers [low, high]")
    return value


Bounds = Annotated[tuple[StrictFloat, StrictFloat], BeforeValidator(_numeric_bound_pair)]
"""An inclusive ``[low, high]`` pair of numbers; ``check_bounds`` holds the rest of the contract."""


def _exact_write_clamp_endpoints(value: Any) -> Any:
    """Prove integer endpoints survive conversion before Bounds stores the pair as binary64."""
    if isinstance(value, list | tuple):
        for endpoint in value:
            if type(endpoint) is not int:
                continue
            try:
                converted = float(endpoint)
            except OverflowError as error:
                raise ValueError("integer clamp endpoint exceeds the binary64 range") from error
            if converted != endpoint:
                raise ValueError(f"integer clamp endpoint {endpoint} cannot be represented exactly in binary64")
    return value


def _ordered_write_clamp(clamp: tuple[float, float]) -> tuple[float, float]:
    """Validate write metadata before it enters an action or rule identity."""
    low, high = clamp
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError("clamp endpoints must be finite numbers")
    if low > high:
        raise ValueError("clamp lower bound must be <= upper bound")
    return clamp


WriteClamp = Annotated[Bounds, BeforeValidator(_exact_write_clamp_endpoints), AfterValidator(_ordered_write_clamp)]


def check_bounds(var_id: str, bounds: tuple[float, float]) -> None:
    """The one bounds contract: an ordered pair that stays finite and distinct in float32 storage.

    A bounded variable is stored, clamped and scaled (``fraction``) in float32, so each bound and
    the span ``high - low`` must be finite there, and the two must not round to one value.
    """
    low, high = bounds
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(f"Variable '{var_id}' bounds [{low}, {high}] must be finite")
    if not low < high:
        raise ValueError(f"Variable '{var_id}' bounds [{low}, {high}] must be ordered, low < high")
    with np.errstate(over="ignore"):
        low32, high32 = np.float32(low), np.float32(high)
        span32 = high32 - low32
    if not (np.isfinite(low32) and np.isfinite(high32)):
        raise ValueError(
            f"Variable '{var_id}' bounds [{low}, {high}] overflow float32 storage; "
            f"each bound must lie within ±{float(np.finfo(np.float32).max):.4g}"
        )
    if not np.isfinite(span32):
        raise ValueError(f"Variable '{var_id}' bounds [{low}, {high}] span {high - low:.4g}, which overflows float32; narrow them")
    if not low32 < high32:
        raise ValueError(f"Variable '{var_id}' bounds [{low}, {high}] collapse to one value in float32 storage; widen them")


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
    min: StrictFloat | list[StrictFloat] | None = Field(
        default=None,
        description="Minimum value(s) for minmax/log-scaled normalization",
    )
    max: StrictFloat | list[StrictFloat] | None = Field(
        default=None,
        description="Maximum value(s) for minmax/log-scaled normalization",
    )

    # Z-score parameters (can be scalar or list)
    mean: StrictFloat | list[StrictFloat] | None = Field(
        default=None,
        description="Mean value(s) for zscore normalization",
    )
    std: StrictFloat | list[StrictFloat] | None = Field(
        default=None,
        description="Standard deviation(s) for zscore normalization",
    )

    period: StrictFloat | StrictInt | None = Field(
        default=None,
        description="Positive period for cyclical_sin_cos normalization",
    )

    categories: StrictInt | None = Field(
        default=None,
        description="Category count for one_hot normalization",
    )

    threshold: StrictFloat | None = Field(
        default=None,
        description="Threshold for binary normalization",
    )

    mask_value: StrictFloat | None = Field(
        default=None,
        description="Sentinel value replaced by masked_value normalization",
    )

    fill_value: StrictFloat | None = Field(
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

    @field_validator("period")
    @classmethod
    def _canonical_period(cls, period: float | int | None) -> float | int | None:
        """Keep the float identity of ordinary periods without rounding a linked clock."""
        if isinstance(period, int):
            try:
                as_float = float(period)
            except OverflowError as exc:
                raise ValueError("cyclical period exceeds the numeric range") from exc
            # Only a signed tick count can own a day. Larger scales can still
            # normalize an observation and must fit the artifact's wire types.
            if as_float == period or period >= 1 << 63:
                return as_float
        return period

    def integer_period(self) -> int:
        """Period needed for exact int64 reduction before a cyclical publication."""
        period = self.period
        if self.kind != "cyclical_sin_cos" or period is None or not 0 < period < 1 << 63 or int(period) != period:
            raise ValueError("An exposed int requires cyclical_sin_cos with a positive int64 period")
        return int(period)

    @model_validator(mode="after")
    def validate_normalization_params(self) -> NormalizationSpec:
        """Validate that each kind carries its own parameters, and only those."""
        allowed = _NORMALIZATION_PARAMETERS[self.kind]
        parameters = [name for name in type(self).model_fields if name != "kind"]
        stray = [name for name in parameters if name not in allowed and getattr(self, name) is not None]
        if stray:
            raise ValueError(
                f"{self.kind} normalization does not take {', '.join(repr(name) for name in stray)}; "
                f"{self.kind} accepts {', '.join(allowed) or 'no parameters'}. Remove the parameter(s) it does not take."
            )
        range_based = self.kind in {"minmax", "log_scaled"}
        if range_based and self.clip is None:
            raise ValueError(
                f"{self.kind} normalization requires an explicit 'clip' parameter (true or false).\n"
                "  Rule: clamping is a declared choice, never inferred. Declare clip: false for pure\n"
                "  scaling, or clip: true to clamp into [min, max] first."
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


# priority_write stores the ordering key in a signed torch.long tensor.
MAX_WRITE_PRIORITY = 2**63 - 1
WritePriority = Annotated[StrictInt, Field(ge=0, le=MAX_WRITE_PRIORITY)]


class WriteSpec(BaseModel):
    """Action write specification (variable update).

    Defines how an action modifies a variable's value and how the transition
    compiler should schedule, compose, clamp, and audit the write.

    Expressions are parsed into ASTs during profile/effect compilation before
    runtime execution.

    Examples:
        # Simple constant
        WriteSpec(
            variable_id="energy",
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
            variable_id="money",
            expression="money + 10.0",
            condition=None,
            composition="overwrite",
            phase="after_interactions",
            priority=0,
            clamp=None,
            telemetry_label="wage_credit",
        )
    """

    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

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
        "priority_write",
        "claim_if_free",
        "capacity_claim",
    ] = Field(
        description="How to compose this write with other writes targeting the same variable in the same phase",
    )

    phase: str = Field(
        min_length=1,
        description="Transition phase where this write is scheduled",
    )

    priority: WritePriority = Field(description="Non-negative ordering key within the transition phase")

    clamp: WriteClamp | None = Field(
        description=(
            "Inclusive post-write bounds, or null when unbounded. For capacity_claim the high endpoint instead "
            "declares a required integer slot count from zero through the target's first element dimension. "
            "claim_if_free requires null."
        ),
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
    - int: Single signed int64 value
    - vec2i, vec3i: Fixed 2D/3D integer vectors
    - vecNi: N-dimensional integer vector (requires dims field)
    - vecNf: N-dimensional float vector (requires dims field)
    - bool: Boolean value

    Examples:
        # Scalar variable
        VariableDef(
            id="energy",
            scope="agent",
            type="scalar",
            lifetime="episode",
            readable_by=["agent", "engine"],
            writable_by=["engine"],
            default=1.0,
            bounds=(0.0, 1.0),
            computed=False,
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
            bounds=None,
            computed=False,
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

    type: VariableType = Field(description="Variable type (scalar, int, vector, bool, reference, or tensor)")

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

    bounds: Bounds | None = Field(
        description=(
            "Inclusive (low, high) value bounds of a numeric scalar, or None for an unbounded variable, "
            "as the variable's declaration authors them."
        ),
    )

    computed: bool = Field(
        description=(
            "True when an expression recomputes the value every tick. A computed variable is never "
            "clamped and is not in the agent state roster; every other variable is stored."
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
    def validate_integer(self) -> VariableDef:
        """Keep a directly constructed registry definition as exact as an authored declaration."""
        if self.type != "int":
            return self
        if not is_int64_literal(self.default):
            raise ValueError(f"Variable '{self.id}' requires an int64 integer literal as its default")
        if self.scope == VariableScope.ITEM:
            raise ValueError(f"Variable '{self.id}' requires int64 storage. The item arena uses float32.")
        if self.exposed_to or self.normalization is not None:
            if not self.exposed_to or self.normalization is None or self.scope not in (VariableScope.AGENT, VariableScope.GLOBAL):
                raise ValueError(f"Variable '{self.id}' requires a global or agent int64 cyclical publication.")
            self.normalization.integer_period()
        if any(field is not None for field in (self.dims, self.shape, self.initial_value_mode, self.initial_value_params)):
            raise ValueError(f"Variable '{self.id}' stores one int64. It takes no dims, shape or initializer mode or parameters.")
        return self

    @model_validator(mode="after")
    def validate_bounds(self) -> VariableDef:
        """Bounds belong to a numeric scalar and are an ordered, finite pair."""
        if self.bounds is None:
            return self
        if self.type != "scalar":
            raise ValueError(f"Variable '{self.id}' of type '{self.type}' cannot carry bounds; only a scalar can")
        if self.computed:
            raise ValueError(f"Variable '{self.id}' is computed by an expression and cannot carry bounds; only stored state is clamped")
        check_bounds(self.id, self.bounds)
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
    """The agent state roster: every stored (not computed) agent-scope scalar, in declaration order.

    The registry stacks it as ``agent_state()``; recording and checkpoints record it as the state.
    Bounded or not makes no difference: an unbounded column clamps to (-inf, inf).
    """
    return tuple(
        definition.id
        for definition in definitions
        if not definition.computed and VariableScope(definition.scope) == VariableScope.AGENT and definition.type == "scalar"
    )
