"""Declarations of the toy family: one field for each way a field can be consumed."""

from pydantic import BaseModel, Field, model_validator


class ToyStepConfig(BaseModel):
    name: str = Field(description="Used: the compiler branches on it.")
    amount: float = Field(description="Used through a hop: copied into CompiledStep.delta, which the runtime branches on.")
    rank: int = Field(description="Used through a hop: copied into CompiledStep.order, which the runtime sorts by.")
    note: str = Field(json_schema_extra={"identity": False}, description="Metadata: only ever formatted into a refusal message.")
    badge: str = Field(description="Metadata through a hop: copied into CompiledStep.caption, which is logged and raised.")
    hint: str = Field(description="Metadata by declaration: only ever stored in the registered diagnostic record.")
    stamp: str = Field(description="Identity: only ever handed to the digest.")
    spare: int = Field(description="Unused: nothing reads it.")
    parked: int = Field(description="Unused through a hop: copied into CompiledStep.unused_slot, which nothing reads.")
    limit: int = Field(description="Validated only: read by this class's own validator and nowhere else.")
    gate: bool = Field(description="Used behind an accessor: read only through ToyPack.toy, a registered descriptor.")

    @model_validator(mode="after")
    def validate_limit(self) -> ToyStepConfig:
        if self.limit < 0:
            raise ValueError("limit must not be negative")
        return self


class ToyConfig(BaseModel):
    steps: tuple[ToyStepConfig, ...] = Field(description="Holds the steps: consumed as strongly as their fields.")
    title: str = Field(default="untitled", description="Has a default, so the report leaves it out.")
