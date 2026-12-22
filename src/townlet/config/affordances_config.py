"""Level-specific affordance declarations.

PARSE-TIME DTO: This module validates affordances.yaml structure during compilation.
Philosophy: All behavioral parameters must be explicitly specified.
No implicit defaults. Operator accountability.

Design: Validates affordances.yaml structure from hierarchical configs.

Structure:
    affordances:
      version: "1.0"
      traits: {}
      affordances: [...]    # How affordances behave in this level

An affordance is its availability (``available_when``), its gate (``requires``) and its
interaction commands. A cost, a fatigue scaling or opening hours is authored with those: a cost
is a ``requires`` conjunct and a leading command, a scaling a ``let`` and the commands that read
it, hours an ``available_when`` conjunct (``docs/config-schemas/affordances.md``).
"""

from collections.abc import Mapping
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError

from townlet.config.effects_config import CommandConfig
from townlet.config.errors import DuplicateIdentifierError
from townlet.config.interaction_type import AFFORDANCE_LIFECYCLE_STAGES, PROGRESS_INTERACTION_TYPES, InteractionType
from townlet.config.trait_roles import TraitRoles

__all__ = [
    "AffordanceParamConfig",
    "AffordancesConfig",
]


_REPLACED_AFFORDANCE_KEYS = {
    "costs": "a cost is a `requires` conjunct (`m >= c`) and a leading on_start command (`modify: m, value: m - c`)",
    "costs_per_tick": "a per-tick cost is a `requires` conjunct (`m >= c`) and a leading per_tick command (`modify: m, value: m - c`)",
    "opening_hours": "hours are an `available_when` conjunct: `time_in_window(<clock>, start, end)`",
}


class AffordanceParamConfig(BaseModel):
    """Affordance parameter configuration for level.

    Defines how a specific affordance behaves in this level.
    Its name must match a group with ``kind: affordance``.

    Example:
        >>> affordance = AffordanceParamConfig(
        ...     name="EAT",
        ...     interactions={
        ...         "on_start": [{"modify": "money", "value": "money - 5.0"}, {"modify": "satiation", "value": "satiation + 0.4"}]
        ...     },
        ...     interaction_type="instant",
        ...     available_when="true",
        ...     requires="money >= 5.0",
        ... )
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, description="Name of a group with kind: affordance")

    # Effects commands (unified with Items system)
    interactions: dict[str, list[CommandConfig]] = Field(
        description=(
            "Effects commands for affordance lifecycle stages. "
            "Unified with Items system (declarative Effects). "
            "Stages: on_start, per_tick, on_completion."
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
    duration_ticks: StrictInt | None = Field(
        default=None,
        gt=0,
        description="Number of ticks required to complete a multi_tick interaction.",
    )

    # Availability                      --------------------------------------
    available_when: str = Field(min_length=1, description="Boolean availability expression: where false, INTERACT here is masked.")
    requires: str = Field(
        min_length=1,
        description=(
            "Boolean requirement expression, checked when an interaction resolves, against the state at that moment. "
            "It does not mask INTERACT: where it is false the interaction does not happen here, and the next "
            "co-located affordance resolves."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def refuse_replaced_keys(cls, data: object) -> object:
        """A key the engine no longer reads refuses, naming what is written instead."""
        if isinstance(data, Mapping):
            for key, replacement in _REPLACED_AFFORDANCE_KEYS.items():
                if key in data:
                    raise ValueError(f"Affordance {data.get('name')!r}: `{key}` is not an affordance field; {replacement}.")
        return data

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
            "multi_tick": {"on_start", "per_tick", "on_completion"},
        }[self.interaction_type]
        unreachable_stages = sorted(stage for stage, commands in self.interactions.items() if commands and stage not in reachable_stages)
        if unreachable_stages:
            raise ValidationError.from_exception_data(
                type(self).__name__,
                [
                    {
                        "type": "value_error",
                        "loc": ("interactions", stage),
                        "input": self.interactions[stage],
                        "ctx": {
                            "error": ValueError(
                                f"Affordance '{self.name}': interaction_type='{self.interaction_type}' does not execute "
                                f"'{stage}'. Move its commands to a supported stage {sorted(reachable_stages)}."
                            )
                        },
                    }
                    for stage in unreachable_stages
                ],
            )

        return self


class AffordancesConfig(BaseModel):
    """Affordances and their trait roles for one level.

    ALL FIELDS REQUIRED (no defaults) - enforces operator accountability.

    Each level must define behaviour for every affordance group, including
    groups the level does not deploy.

    Example:
        >>> config = AffordancesConfig(
        ...     version="1.0",
        ...     traits={},
        ...     affordances=[],
        ... )
    """

    model_config = ConfigDict(extra="forbid")

    # This tag is part of the affordances_hash stored in artifacts and checkpoints.
    _identity_tag: ClassVar[str] = "AffordancesV2Config"

    version: Literal["1.0"] = Field(description="Config version")
    affordances: list[AffordanceParamConfig] = Field(description="Affordance parameters for this level")
    # Named roles, each listing the affordances that play it. Required: `{}` when the pack names none.
    traits: TraitRoles = Field(description="Trait roles, each listing the affordances that play it")

    @model_validator(mode="before")
    @classmethod
    def refuse_modulations(cls, data: object) -> object:
        if isinstance(data, Mapping) and "modulations" in data:
            raise ValueError(
                "`modulations` is not an affordances field: a scaling is a `let` in the affordance's command list, "
                "read by the commands it scales (`let: eff, value: <factor>`, then `modify: m, value: m + delta * eff`)."
            )
        return data

    @field_validator("affordances")
    @classmethod
    def validate_unique_affordance_names(cls, affordances: list[AffordanceParamConfig]) -> list[AffordanceParamConfig]:
        """Ensure affordance names are unique."""
        names = [a.name for a in affordances]
        duplicates = [name for name in names if names.count(name) > 1]
        if duplicates:
            raise DuplicateIdentifierError(
                f"Duplicate affordance names found: {sorted(set(duplicates))}. Each affordance must have a unique name."
            )
        return affordances
