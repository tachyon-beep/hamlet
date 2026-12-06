"""Authored and resolved curriculum-level configuration schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator


class EnabledActionsConfig(BaseModel):
    """Curriculum-level action control configuration.

    `custom` naming only custom actions enables those on top of the vocabulary's
    `enabled_by_default` set (it cannot disable one). A list that names any action outside
    the custom vocabulary (a substrate or item action) is instead the complete enabled set
    for the level, over every action source (`universe/compilers/actions.py`).
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    custom: list[str] = Field(description="Custom actions to enable for this level (an empty list enables none beyond the defaults)")

    @field_validator("custom")
    @classmethod
    def validate_unique_actions(cls, actions: list[str]) -> list[str]:
        """Ensure action names are unique."""
        duplicates = [action for action in actions if actions.count(action) > 1]
        if duplicates:
            raise ValueError(
                f"Duplicate action names in enabled_actions.custom: {list(set(duplicates))}. Each action must appear only once."
            )
        return actions

    def complete_set(self, custom_action_names: set[str]) -> frozenset[str] | None:
        """The level's complete enabled set when the list names a non-custom action, else None.

        The one home of this rule: the action compiler and arena reachability both read it.
        """
        if any(name not in custom_action_names for name in self.custom):
            return frozenset(self.custom)
        return None


class EpisodeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_limit: PositiveInt


class _CurriculumFields(BaseModel):
    """Fields shared by the authored and resolved curriculum."""

    episode: EpisodeConfig
    enabled_affordances: list[str]
    enabled_actions: EnabledActionsConfig | None
    active_vision: Literal["global", "partial"] = Field(..., description="Vision mode (global=full observability, partial=POMDP)")
    vision_range: float = Field(..., description="Vision range (0.0-1.0 for partial, ignored for global)", ge=0.0, le=1.0)
    active_temporal: bool = Field(..., description="Whether temporal mechanics are active")
    model_config = ConfigDict(extra="forbid")

    def _validate_clock_presence(self, has_clock: bool) -> None:
        if self.active_temporal and not has_clock:
            raise ValueError("day_length is required when active_temporal=true")
        if not self.active_temporal and has_clock:
            raise ValueError("day_length must be null when active_temporal=false")


class ClockReference(BaseModel):
    """The variable declaration is the sole authority for this clock period."""

    model_config = ConfigDict(extra="forbid")
    period_of: str


class CurriculumConfigRoot(_CurriculumFields):
    """The authored curriculum root that supplies declaration identity."""

    day_length: PositiveInt | ClockReference | None

    @model_validator(mode="after")
    def validate_day_length(self):
        self._validate_clock_presence(self.day_length is not None)
        return self


class AuthoredCurriculumConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    curriculum: CurriculumConfigRoot


class ResolvedCurriculumRoot(CurriculumConfigRoot):
    """Curriculum after resolving any clock reference."""

    day_length: PositiveInt | None


class CurriculumConfig(BaseModel):
    """Compiled curriculum DTO with the clock period in ticks."""

    model_config = ConfigDict(extra="forbid")
    curriculum: ResolvedCurriculumRoot
