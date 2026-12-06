"""Authored level terminal declarations."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TerminalOutcome = Literal["success", "failure"]
TERMINAL_ID_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"


class TerminalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=TERMINAL_ID_PATTERN)
    when: str
    outcome: TerminalOutcome


class TerminalConditionsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conditions: list[TerminalConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self) -> "TerminalConditionsConfig":
        ids = [condition.id for condition in self.conditions]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate authored terminal id")
        return self


class TerminalsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    terminals: TerminalConditionsConfig
