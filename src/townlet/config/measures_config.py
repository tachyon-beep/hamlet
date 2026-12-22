"""User-declared measurements of completed worlds, separate from the drive."""

from collections.abc import Mapping
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from townlet.config.terminals_config import TERMINAL_ID_PATTERN

Identifier = Annotated[str, Field(strict=True, pattern=TERMINAL_ID_PATTERN)]


class _Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class TerminalRate(_Declaration):
    terminal: Identifier
    stat: Literal["rate"]


class FinalExpression(_Declaration):
    expression: str = Field(min_length=1)
    stat: Literal["final"]


class FinalVariable(_Declaration):
    variable: Identifier
    stat: Literal["final"]


class EpisodeLength(_Declaration):
    episode: Literal["live_transitions"]
    stat: Literal["final"]


class WorldAggregate(_Declaration):
    over: Literal["worlds"]
    by: Literal["mean", "min", "max"]


class MeasureConfig(_Declaration):
    source: TerminalRate | FinalExpression | FinalVariable | EpisodeLength
    aggregate: WorldAggregate
    empty: float | None
    select: str = Field(min_length=1)
    perspective: Identifier
    better: Literal["higher", "lower"] | None

    @field_validator("source", mode="before")
    @classmethod
    def select_source(cls, value: object) -> TerminalRate | FinalExpression | FinalVariable | EpisodeLength:
        """Validate the named source so errors point at its authored fields, without unrelated union branches."""
        if isinstance(value, TerminalRate | FinalExpression | FinalVariable | EpisodeLength):
            return value
        if isinstance(value, Mapping):
            if "terminal" in value:
                return TerminalRate.model_validate(value)
            if "outcome" in value:
                raise ValueError("Retired outcome source. Name a terminal or use an expression over selected stops.")
            if "expression" in value:
                return FinalExpression.model_validate(value)
            if "episode" in value:
                return EpisodeLength.model_validate(value)
            if "variable" in value:
                return FinalVariable.model_validate(value)
        raise ValueError("A source must specify a terminal, expression, variable or episode and its stat")

    @model_validator(mode="after")
    def rates_are_means(self) -> MeasureConfig:
        if self.source.stat == "rate" and self.aggregate.by != "mean":
            raise ValueError("A rate requires aggregate.by: mean across worlds")
        return self


class MeasuresConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    measures: dict[Identifier, MeasureConfig]
