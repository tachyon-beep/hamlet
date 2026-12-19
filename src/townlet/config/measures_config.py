"""User-declared measurements of completed worlds, separate from the drive."""

from collections.abc import Mapping
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from townlet.config.terminals_config import TERMINAL_ID_PATTERN, TerminalOutcome

Identifier = Annotated[str, Field(strict=True, pattern=TERMINAL_ID_PATTERN)]


class _Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class TerminalRate(_Declaration):
    terminal: Identifier
    stat: Literal["rate"]


class OutcomeRate(_Declaration):
    outcome: TerminalOutcome
    stat: Literal["rate"]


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
    source: TerminalRate | OutcomeRate | FinalVariable | EpisodeLength
    aggregate: WorldAggregate
    empty: float | None
    better: Literal["higher", "lower"]

    @field_validator("source", mode="before")
    @classmethod
    def select_source(cls, value: object) -> TerminalRate | OutcomeRate | FinalVariable | EpisodeLength:
        """Validate the named source so errors point at its authored fields, without unrelated union branches."""
        if isinstance(value, TerminalRate | OutcomeRate | FinalVariable | EpisodeLength):
            return value
        if isinstance(value, Mapping):
            if "terminal" in value:
                return TerminalRate.model_validate(value)
            if "outcome" in value:
                return OutcomeRate.model_validate(value)
            if "episode" in value:
                return EpisodeLength.model_validate(value)
            if "variable" in value:
                return FinalVariable.model_validate(value)
        raise ValueError("A source must specify a terminal, outcome, variable or episode and its stat")

    @model_validator(mode="after")
    def rates_are_means(self) -> MeasureConfig:
        if self.source.stat == "rate" and self.aggregate.by != "mean":
            raise ValueError("A rate requires aggregate.by: mean across worlds")
        return self


class MeasuresConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    measures: dict[Identifier, MeasureConfig]
