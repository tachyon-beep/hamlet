"""Authored and resolved level configuration schemas."""

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    field_validator,
)

from townlet.config.errors import located_error
from townlet.config.measures_config import Identifier
from townlet.config.run_config import MAX_RUN_COUNT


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

        The action compiler uses this set to bind enabled choices before checking legality.
        """
        if any(name not in custom_action_names for name in self.custom):
            return frozenset(self.custom)
        return None


class EpisodeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_limit: StrictInt = Field(gt=0, le=MAX_RUN_COUNT)


class ClockReference(BaseModel):
    """The variable declaration is the sole authority for this clock period."""

    model_config = ConfigDict(extra="forbid")
    period_of: str


def _authored_day_length(value: object, validate: ValidatorFunctionWrapHandler) -> Any:
    """Keep the authored shape's errors without exposing either union label."""
    try:
        return validate(value)
    except ValidationError as exc:
        if isinstance(value, Mapping):
            # Only the reference branch has fields. Keep every offending key.
            fields = [located_error(issue, issue["loc"][1:]) for issue in exc.errors(include_url=False) if len(issue["loc"]) > 1]
            if fields:
                raise ValidationError.from_exception_data(ClockReference.__name__, fields) from exc
        raise ValueError("day_length must be a positive integer or a clock reference such as {period_of: day_phase}") from exc


class AuthoredLevelConfig(BaseModel):
    """The level declaration as written, including any link to a clock variable."""

    progress_measure: Identifier | None
    episode: EpisodeConfig
    enabled_affordances: list[str]
    enabled_actions: EnabledActionsConfig
    active_vision: Literal["global", "partial"] = Field(..., description="Vision mode (global=full observability, partial=POMDP)")
    vision_range: StrictFloat | None = Field(
        ...,
        description="Normalized visibility radius in [0, 1]; required under partial vision, null under global vision",
        ge=0.0,
        le=1.0,
    )
    active_temporal: bool = Field(..., description="Whether temporal mechanics are active")
    day_length: Annotated[Annotated[StrictInt, Field(gt=0)] | ClockReference, WrapValidator(_authored_day_length)] | None
    model_config = ConfigDict(extra="forbid")

    @field_validator("enabled_actions", mode="before")
    @classmethod
    def require_action_selection(cls, value: object) -> object:
        if value is None:
            raise ValueError("enabled_actions cannot be null. Declare enabled_actions: {custom: []} to enable no custom actions.")
        return value

    @field_validator("vision_range")
    @classmethod
    def validate_vision_range(cls, value: float | None, info: ValidationInfo) -> float | None:
        vision = info.data.get("active_vision")
        if vision == "partial" and value is None:
            raise ValueError("vision_range is required when active_vision=partial; declare a normalized radius in [0, 1]")
        if vision == "global" and value is not None:
            raise ValueError("vision_range must be null when active_vision=global (every entity is visible); declare vision_range: null")
        return value

    @field_validator("day_length")
    @classmethod
    def validate_day_length(cls, value: int | ClockReference | None, info: ValidationInfo) -> int | ClockReference | None:
        temporal = info.data.get("active_temporal")
        if temporal is True and value is None:
            raise ValueError("day_length is required when active_temporal=true")
        if isinstance(value, int) and value >= 1 << 63:
            raise ValueError("day_length must fit the signed int64 tick range (at most 9223372036854775807)")
        if temporal is False and value is not None:
            raise ValueError("day_length must be null when active_temporal=false")
        return value


class LevelConfig(AuthoredLevelConfig):
    """Resolved settings for one level, with the clock period in ticks."""

    day_length: Annotated[StrictInt, Field(gt=0)] | None
