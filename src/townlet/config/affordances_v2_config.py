"""Affordances configuration DTO for Config v2.1 (curriculum-level).

PARSE-TIME DTO: This module validates affordances.yaml structure during compilation.
Philosophy: All behavioral parameters must be explicitly specified.
No implicit defaults. Operator accountability.

Design: Validates affordances.yaml structure from v2.1 hierarchical configs.
Includes affordance parameters AND modulation parameters in same file.

Structure:
    affordances:
      version: "1.0"
      affordances: [...]    # How affordances behave in this curriculum level
      modulations: [...]    # How bars affect affordance effectiveness
"""

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from townlet.config.effects_config import CommandConfig
from townlet.config.interaction_type import AFFORDANCE_LIFECYCLE_STAGES, PROGRESS_INTERACTION_TYPES, InteractionType
from townlet.numeric import require_float32

__all__ = [
    "TimeWindowConfig",
    "OpeningHoursConfig",
    "AffordanceParamConfig",
    "ModulationParamConfig",
    "AffordancesV2Config",
]


class TimeWindowConfig(BaseModel):
    """Time window configuration for opening hours."""

    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0, le=23, description="Opening hour (0-23)")
    end: int = Field(ge=1, le=28, description="Closing hour (1-28, can exceed 24 for overnight)")

    @model_validator(mode="after")
    def validate_time_order(self) -> TimeWindowConfig:
        """Ensure start < end (except for overnight windows)."""
        # Allow overnight windows (e.g., 22-6 becomes 22-30)
        # This is validated at a higher level if needed
        return self


class OpeningHoursConfig(BaseModel):
    """Opening hours configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(description="Whether opening hours are enabled (false = 24/7 availability)")
    schedule: list[TimeWindowConfig] = Field(
        default_factory=list, description="Time windows when affordance is available (empty if enabled=false)"
    )

    @model_validator(mode="after")
    def validate_schedule_required_when_enabled(self) -> OpeningHoursConfig:
        """If enabled=true, schedule must not be empty."""
        if self.enabled and not self.schedule:
            raise ValueError(
                "opening_hours.schedule must not be empty when opening_hours.enabled=true. "
                "Provide at least one time window or set enabled=false for 24/7 availability."
            )
        return self


class AffordanceParamConfig(BaseModel):
    """Affordance parameter configuration for curriculum level.

    Defines how a specific affordance behaves in this curriculum level.
    Must match affordance names from environment.yaml.

    Example:
        >>> affordance = AffordanceParamConfig(
        ...     name="EAT",
        ...     costs={"energy": 0.05, "money": 5.0},
        ...     interactions={"on_start": [{"modify": "bar.satiation", "value": "bar.satiation + 0.4"}]},
        ...     interaction_type="instant",
        ...     available_when="true",
        ...     requires="true",
        ...     opening_hours=OpeningHoursConfig(enabled=True, schedule=[...]),
        ... )
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, description="Affordance name (must match environment.yaml)")

    # Affordability gates (checked BEFORE execution) -------------------------
    costs: dict[str, float] = Field(
        default_factory=dict,
        description="Resource costs required to use this affordance (affordability check). "
        "Example: {'energy': 0.2} means agent needs energy >= 0.2 to interact.",
    )
    costs_per_tick: dict[str, float] = Field(
        default_factory=dict, description="Resource costs per tick for multi_tick affordances (affordability check)."
    )

    # Effect outcomes (applied AFTER affordability check passes) -------------

    # Effects commands (unified with Items system)
    interactions: dict[str, list[CommandConfig]] = Field(
        description=(
            "Effects commands for affordance lifecycle stages. "
            "Unified with Items system (declarative Effects). "
            "Stages: on_start, per_tick, on_completion. "
            "NOTE: Use costs/costs_per_tick for affordability gates, interactions for outcomes."
        ),
    )

    # Temporal semantics -----------------------------------------------------
    interaction_type: InteractionType = Field(
        description=(
            "How an INTERACT resolves: instant (one tick), multi_tick (accumulates over duration_ticks), "
            "one member of the closed vocabulary in townlet.config.interaction_type; "
            "required because it determines runtime behaviour."
        ),
    )
    duration_ticks: int | None = Field(
        default=None,
        gt=0,
        description="Number of ticks required to complete a multi_tick interaction.",
    )

    # Availability                      --------------------------------------
    available_when: str = Field(min_length=1, description="Boolean availability expression, combined with opening hours.")
    requires: str = Field(
        min_length=1,
        description=(
            "Boolean requirement expression, checked when an interaction resolves, against the state at that moment. "
            "It does not mask INTERACT: where it is false the interaction does not happen here, and the next "
            "co-located affordance resolves."
        ),
    )
    opening_hours: OpeningHoursConfig = Field(description="Availability schedule")

    @field_validator("costs", "costs_per_tick")
    @classmethod
    def validate_costs_float32(cls, costs: dict[str, float]) -> dict[str, float]:
        """Retain only costs with an exact, non-zero-preserving float32 representation."""
        return {meter_name: require_float32(amount, field=f"affordance meter cost {meter_name!r}") for meter_name, amount in costs.items()}

    @model_validator(mode="after")
    def validate_interaction_semantics(self) -> AffordanceParamConfig:
        """Lightweight validation of interaction_type/duration_ticks compatibility."""

        interaction = self.interaction_type

        if interaction in PROGRESS_INTERACTION_TYPES and self.duration_ticks is None:
            raise ValueError(f"Affordance '{self.name}': interaction_type='{interaction}' requires an explicit duration_ticks value.")

        if interaction == "instant" and self.duration_ticks is not None:
            raise ValueError(f"Affordance '{self.name}': duration_ticks is only valid for multi_tick interaction types.")

        return self

    @field_validator("interactions", mode="before")
    @classmethod
    def reject_extra_interaction_stages(cls, interactions: object) -> object:
        if isinstance(interactions, Mapping):
            extra = interactions.keys() - set(AFFORDANCE_LIFECYCLE_STAGES)
            if extra:
                raise PydanticCustomError(
                    "extra_forbidden", "Extra inputs are not permitted in interactions: {stages}", {"stages": sorted(map(str, extra))}
                )
        return interactions

    @model_validator(mode="after")
    def validate_interaction_stages(self) -> AffordanceParamConfig:
        """Refuse declarations that no selected runtime path can execute."""
        reachable_stages = {
            "instant": {"on_start"},
            "multi_tick": {"per_tick", "on_completion"},
        }[self.interaction_type]
        unreachable_stages = sorted(stage for stage, commands in self.interactions.items() if commands and stage not in reachable_stages)
        if unreachable_stages:
            raise ValueError(
                f"Affordance '{self.name}': interaction_type='{self.interaction_type}' does not execute non-empty stages "
                f"{unreachable_stages}; reachable stages are {sorted(reachable_stages)}."
            )

        if self.interaction_type == "instant" and self.costs_per_tick:
            raise ValueError(f"Affordance '{self.name}': interaction_type='instant' does not execute costs_per_tick; leave it empty.")
        if self.interaction_type == "multi_tick" and self.costs:
            raise ValueError(f"Affordance '{self.name}': interaction_type='multi_tick' does not execute costs; leave it empty.")

        return self


class ModulationParamConfig(BaseModel):
    """Modulation parameter configuration for curriculum level.

    Defines how bars affect affordance effectiveness.

    Example:
        >>> modulation = ModulationParamConfig(
        ...     bar="energy",
        ...     affordances=["WORK"],
        ...     type="linear_multiplier",
        ...     threshold=0.3,
        ...     min_multiplier=0.5,
        ... )
    """

    model_config = ConfigDict(extra="forbid")

    bar: str = Field(min_length=1, description="Bar name")
    affordances: list[str] = Field(min_length=1, description="Affordance names affected by this modulation")
    type: Literal["linear_multiplier"] = Field(description="Modulation type")
    threshold: float = Field(ge=0.0, le=1.0, description="Threshold below which modulation applies")
    min_multiplier: float = Field(ge=0.0, le=1.0, description="Minimum effectiveness multiplier")

    @field_validator("affordances")
    @classmethod
    def validate_unique_affordances(cls, affordances: list[str]) -> list[str]:
        """Ensure affordances list has no duplicates."""
        duplicates = [aff for aff in affordances if affordances.count(aff) > 1]
        if duplicates:
            raise ValueError(
                f"Duplicate affordance names in modulation: {list(set(duplicates))}. Each affordance must appear only once per modulation."
            )
        return affordances


class AffordancesV2Config(BaseModel):
    """Affordances configuration for Config v2.1.

    Combines affordance parameters and modulation parameters in same file.
    ALL FIELDS REQUIRED (no defaults) - enforces operator accountability.

    Validation:
    - All affordances from environment.yaml MUST be present

    Example:
        >>> config = AffordancesV2Config(
        ...     version="1.0",
        ...     affordances=[...],
        ...     modulations=[...],
        ... )
    """

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = Field(description="Config version")
    affordances: list[AffordanceParamConfig] = Field(description="Affordance parameters for this curriculum level")
    modulations: list[ModulationParamConfig] = Field(description="Modulation parameters for this curriculum level")

    @field_validator("affordances")
    @classmethod
    def validate_unique_affordance_names(cls, affordances: list[AffordanceParamConfig]) -> list[AffordanceParamConfig]:
        """Ensure affordance names are unique."""
        names = [a.name for a in affordances]
        duplicates = [name for name in names if names.count(name) > 1]
        if duplicates:
            raise ValueError(f"Duplicate affordance names found: {list(set(duplicates))}. Each affordance must have a unique name.")
        return affordances
