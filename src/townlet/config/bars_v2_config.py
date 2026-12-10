"""Bars configuration DTO: per-level meter dynamics keyed by variable id.

Philosophy: All behavioral parameters must be explicitly specified.
No implicit defaults. Operator accountability.

A meter is a variable. Its storage, bounds and initial value are its declaration in the
pack's ``variables`` (an agent-scope scalar with ``bounds``); ``bars`` names that variable and
carries only its dynamics: the per-tick and per-action rates, the cascades between meters
and which declared bound is lethal. ``resolve_meters`` joins the two.

Structure:
    bars:
      version: "1.0"
      meters: [...]      # name (a variable id), depletion, recovery, bounds.lethal_min/max
      cascades: [...]    # How meter relationships behave
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

if TYPE_CHECKING:
    from townlet.config.variables_config import VariableDeclaration

__all__ = [
    "MeterDepletionConfig",
    "MeterRecoveryConfig",
    "MeterLethalityConfig",
    "MeterConfig",
    "CascadeParamConfig",
    "BarsV2Config",
    "MeterProblem",
    "ResolvedMeter",
    "meter_problems",
    "METER_NORMALIZATION_KINDS",
    "resolve_meters",
]


class MeterDepletionConfig(BaseModel):
    """Meter depletion rates configuration."""

    model_config = ConfigDict(extra="forbid")

    passive: float = Field(description="Passive drain per timestep")
    move: float = Field(description="Drain per movement action")
    interact: float = Field(description="Drain per INTERACT action")


class MeterRecoveryConfig(BaseModel):
    """Meter recovery rates configuration."""

    model_config = ConfigDict(extra="forbid")

    natural: float = Field(description="Natural recovery per timestep (usually 0)")


class MeterLethalityConfig(BaseModel):
    """Which of the variable's declared bounds is lethal: reaching it ends the episode."""

    model_config = ConfigDict(extra="forbid")

    lethal_min: bool = Field(description="Death if the variable reaches its declared low bound")
    lethal_max: bool = Field(description="Death if the variable reaches its declared high bound")

    @model_validator(mode="before")
    @classmethod
    def refuse_declared_range(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and ({"min", "max"} & data.keys()):
            raise ValueError(
                "bars meter bounds.min / bounds.max are deleted: a meter's range is its variable's declaration. "
                "Write `bounds: [min, max]` on the variable in the pack's variables declaration, and keep only "
                "bounds.lethal_min / bounds.lethal_max here."
            )
        return data


class MeterConfig(BaseModel):
    """One meter's dynamics, keyed by the id of the variable it drives.

    Example:
        >>> meter = MeterConfig(
        ...     name="energy",
        ...     depletion=MeterDepletionConfig(passive=0.01, move=0.02, interact=0.05),
        ...     recovery=MeterRecoveryConfig(natural=0.0),
        ...     bounds=MeterLethalityConfig(lethal_min=True, lethal_max=False),
        ... )
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, description="The id of the variable this meter drives (declared in `variables`)")
    depletion: MeterDepletionConfig = Field(description="Depletion rates")
    recovery: MeterRecoveryConfig = Field(description="Recovery rates")
    bounds: MeterLethalityConfig = Field(description="Which of the variable's declared bounds is lethal")

    @model_validator(mode="before")
    @classmethod
    def refuse_initial(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "initial" in data:
            raise ValueError(
                f"bars meter {data.get('name')!r} declares `initial`, which is deleted: a meter's initial value is its "
                "variable's `initial_value` in the pack's variables declaration."
            )
        return data


class CascadeParamConfig(BaseModel):
    """Cascade parameter configuration for curriculum level.

    Defines how a cascade behaves in this curriculum level.

    Example:
        >>> cascade = CascadeParamConfig(
        ...     source="satiation",
        ...     target="health",
        ...     threshold=0.3,
        ...     strength=0.004,
        ... )
    """

    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1, description="Source meter name")
    target: str = Field(min_length=1, description="Target meter name")
    threshold: float = Field(ge=0.0, le=1.0, description="Trigger when source < threshold")
    strength: float = Field(description="Damage rate (0.0 = explicit disable)")

    @model_validator(mode="after")
    def validate_not_self_cascade(self) -> CascadeParamConfig:
        """Source and target must be different meters."""
        if self.source == self.target:
            raise ValueError(
                f"Cascade source and target cannot be the same meter. "
                f"Got: source='{self.source}', target='{self.target}'. "
                f"Self-cascades are not allowed."
            )
        return self


class BarsV2Config(BaseModel):
    """Bars configuration for Config v2.1.

    Combines meter parameters and cascade parameters in same file.
    ALL FIELDS REQUIRED (no defaults) - enforces operator accountability.

    Validation:
    - Every meter names a declared variable (``resolve_meters``)
    - To disable a cascade: omit it or explicitly set strength: 0.0

    Example:
        >>> config = BarsV2Config(
        ...     version="1.0",
        ...     meters=[...],
        ...     cascades=[...],
        ... )
    """

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = Field(description="Config version")
    meters: list[MeterConfig] = Field(description="Meter parameters for this curriculum level")
    cascades: list[CascadeParamConfig] = Field(description="Cascade parameters for this curriculum level")

    @field_validator("meters")
    @classmethod
    def validate_unique_meter_names(cls, meters: list[MeterConfig]) -> list[MeterConfig]:
        """Ensure meter names are unique."""
        names = [m.name for m in meters]
        duplicates = [name for name in names if names.count(name) > 1]
        if duplicates:
            raise ValueError(f"Duplicate meter names found: {list(set(duplicates))}. " f"Each meter must have a unique name.")
        return meters

    @field_validator("cascades")
    @classmethod
    def validate_unique_cascades(cls, cascades: list[CascadeParamConfig]) -> list[CascadeParamConfig]:
        """Ensure cascade pairs are unique."""
        pairs = [(c.source, c.target) for c in cascades]
        duplicates = [pair for pair in pairs if pairs.count(pair) > 1]
        if duplicates:
            raise ValueError(f"Duplicate cascade pairs found: {list(set(duplicates))}. " f"Each (source, target) pair must be unique.")
        return cascades


METER_NORMALIZATION_KINDS: tuple[str, ...] = ("minmax", "log_scaled", "cyclical_sin_cos", "binary")
"""The observation types a meter token's fixed two-lane value block can carry, in the meter token's
one-hot order: ``minmax`` and ``log_scaled`` with ``clip: true`` (bounded by declaration),
``cyclical_sin_cos`` (both lanes) and ``binary``. Unbounded, batch-coupled or wider kinds are not
meter types. The one vocabulary: the token spec reads it from here."""


@dataclass(frozen=True)
class ResolvedMeter:
    """One meter as the engine runs it: its ``bars`` dynamics joined with its variable's
    declared bounds and initial value (``resolve_meters``)."""

    name: str
    initial: float
    low: float
    high: float
    depletion: MeterDepletionConfig
    recovery: MeterRecoveryConfig
    lethal_min: bool
    lethal_max: bool


@dataclass(frozen=True)
class MeterProblem:
    """One reason a ``bars`` meter does not resolve onto the pack's variables.

    ``on_variable`` says whose fix it is: the named variable's declaration (its scope, bounds,
    exposure or normalization), or the ``bars`` entry (it names no declared variable)."""

    meter: str
    on_variable: bool
    message: str


def meter_problems(bars: BarsV2Config, declarations: Iterable[VariableDeclaration]) -> list[MeterProblem]:
    """Every reason a level's ``bars`` meters do not resolve onto the pack's variables, one per problem."""
    by_id = {declaration.id: declaration for declaration in declarations if declaration.profile is None}
    problems: list[MeterProblem] = []
    for meter in bars.meters:
        variable = by_id.get(meter.name)
        if variable is None:
            problems.append(
                MeterProblem(
                    meter.name,
                    False,
                    f"bars meter '{meter.name}' names no declared variable: declare '{meter.name}' in the pack's variables "
                    "as an agent-scope scalar with bounds",
                )
            )
            continue
        if variable.scope != "agent" or variable.type != "scalar" or variable.expression is not None:
            problems.append(
                MeterProblem(
                    meter.name, True, f"variable '{meter.name}' is a bars meter, so it must be a stored agent-scope scalar (no expression)"
                )
            )
        elif variable.bounds is None:
            problems.append(
                MeterProblem(meter.name, True, f"variable '{meter.name}' is a bars meter and declares bounds: null; a meter is bounded")
            )
        if "agent" not in variable.exposed_to or variable.normalization is None:
            problems.append(
                MeterProblem(
                    meter.name,
                    True,
                    f"variable '{meter.name}' is a bars meter, so it must be exposed to the agent with a normalization: "
                    "the meter token publishes it (exposed_to: [agent])",
                )
            )
        elif variable.normalization.kind not in METER_NORMALIZATION_KINDS or (
            variable.normalization.kind in {"minmax", "log_scaled"} and variable.normalization.clip is not True
        ):
            problems.append(
                MeterProblem(
                    meter.name,
                    True,
                    f"variable '{meter.name}' is a bars meter, and normalization kind '{variable.normalization.kind}' is not a "
                    f"meter token type; a meter observes as one of {', '.join(METER_NORMALIZATION_KINDS)} "
                    "(minmax and log_scaled with clip: true)",
                )
            )
    return problems


def resolve_meters(bars: BarsV2Config, declarations: Iterable[VariableDeclaration]) -> tuple[ResolvedMeter, ...]:
    """Join a level's ``bars`` onto the pack's variables, in variable declaration order.

    Every ``bars`` meter names a stored, bounded, agent-scope scalar exposed to the agent (the
    ``meter`` token publishes it) whose normalization is one of ``METER_NORMALIZATION_KINDS``.
    Raises ``ValueError`` with every ``meter_problems`` entry; the compiler reports them one per
    diagnostic first, so a compile never reaches the raise.
    """
    declarations = tuple(declarations)
    by_id = {declaration.id: declaration for declaration in declarations if declaration.profile is None}
    problems = [problem.message for problem in meter_problems(bars, declarations)]
    if problems:
        raise ValueError("; ".join(problems))
    by_meter = {meter.name: meter for meter in bars.meters}
    resolved = []
    for variable in by_id.values():
        if variable.id not in by_meter:
            continue
        meter = by_meter[variable.id]
        assert variable.bounds is not None
        low, high = variable.bounds
        assert math.isfinite(low) and math.isfinite(high)
        resolved.append(
            ResolvedMeter(
                name=meter.name,
                initial=float(variable.initial_value),
                low=float(low),
                high=float(high),
                depletion=meter.depletion,
                recovery=meter.recovery,
                lethal_min=meter.bounds.lethal_min,
                lethal_max=meter.bounds.lethal_max,
            )
        )
    return tuple(resolved)
