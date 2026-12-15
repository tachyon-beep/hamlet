"""Authored and resolved level configuration schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

from townlet.config.measures_config import Identifier


class EnabledActionsConfig(BaseModel):
    """Level action control configuration.

    `custom` naming only custom actions enables exactly those custom actions and does not
    filter substrate or item actions. A list that names any action outside
    the custom vocabulary (a substrate or item action) is instead the complete enabled set
    for the level, over every action source (`universe/compilers/actions.py`).
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    custom: list[str] = Field(description="Action names to enable for this level (an empty list enables no custom actions)")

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


class ClockReference(BaseModel):
    """The variable declaration is the sole authority for this clock period."""

    model_config = ConfigDict(extra="forbid")
    period_of: str


class AuthoredLevelConfig(BaseModel):
    """The level declaration as written, including any link to a clock variable."""

    progress_measure: Identifier | None
    episode: EpisodeConfig
    enabled_affordances: list[str]
    enabled_actions: EnabledActionsConfig
    active_vision: Literal["global", "partial"] = Field(..., description="Vision mode (global=full observability, partial=POMDP)")
    vision_range: float | None = Field(
        ...,
        description="Normalized visibility radius in [0, 1]; required under partial vision, null under global vision",
        ge=0.0,
        le=1.0,
    )
    active_temporal: bool = Field(..., description="Whether temporal mechanics are active")
    day_length: PositiveInt | ClockReference | None
    model_config = ConfigDict(extra="forbid")

    @field_validator("enabled_actions", mode="before")
    @classmethod
    def require_action_selection(cls, value: object) -> object:
        if value is None:
            raise ValueError("enabled_actions cannot be null. Declare enabled_actions: {custom: []} to enable no custom actions.")
        return value

    @model_validator(mode="after")
    def validate_vision_range(self):
        if self.active_vision == "partial" and self.vision_range is None:
            raise ValueError("vision_range is required when active_vision=partial; declare a normalized radius in [0, 1]")
        if self.active_vision == "global" and self.vision_range is not None:
            raise ValueError("vision_range must be null when active_vision=global (every entity is visible); declare vision_range: null")
        return self

    @model_validator(mode="after")
    def validate_day_length(self):
        if self.active_temporal and self.day_length is None:
            raise ValueError("day_length is required when active_temporal=true")
        if isinstance(self.day_length, int) and self.day_length >= 1 << 63:
            raise ValueError("day_length must fit the signed int64 tick range (at most 9223372036854775807)")
        if not self.active_temporal and self.day_length is not None:
            raise ValueError("day_length must be null when active_temporal=false")
        return self


class LevelConfig(AuthoredLevelConfig):
    """Resolved settings for one level, with the clock period in ticks."""

    day_length: PositiveInt | None
