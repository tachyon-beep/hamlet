"""Named successor facts and the ordered subset that stop a world."""

from collections.abc import Mapping
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

TERMINAL_ID_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"
Identifier = Annotated[str, Field(pattern=TERMINAL_ID_PATTERN)]


class TerminalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Identifier
    when: str = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def reject_verdict(cls, data: object) -> object:
        if isinstance(data, Mapping) and "outcome" in data:
            raise ValueError("Retired terminal 'outcome' field. List the event ID in terminals.stops to stop and use measures to judge it.")
        return data


class TerminalConditionsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conditions: list[TerminalConfig]
    stops: list[Identifier]

    @model_validator(mode="after")
    def check_bindings(self) -> TerminalConditionsConfig:
        ids = {condition.id for condition in self.conditions}
        if len(ids) != len(self.conditions):
            raise ValueError("Duplicate authored terminal id")
        if len(set(self.stops)) != len(self.stops):
            raise ValueError("Duplicate event ID in terminals.stops")
        if unknown := set(self.stops) - ids:
            raise ValueError(f"Unknown event ID in terminals.stops: {sorted(unknown)}. Declare it in terminals.conditions.")
        return self


class TerminalsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    terminals: TerminalConditionsConfig
