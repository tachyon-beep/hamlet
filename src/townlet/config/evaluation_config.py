"""Held-out policy evaluation declarations."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from townlet.config.terminals_config import TERMINAL_ID_PATTERN
from townlet.config.world_roster import WorldRosterDeclaration, exact_world_ids

RewardMetric = Literal["extrinsic", "intrinsic", "shaping", "total"]


class _Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class EvaluationWorlds(_Declaration):
    """A single ordered cohort shared by every level in an experiment."""

    world_ids: tuple[str, ...]

    @field_validator("world_ids", mode="before")
    @classmethod
    def validate_ids(cls, value: object) -> tuple[str, ...]:
        ids = exact_world_ids(value)
        if any(world != world.strip() for world in ids):
            raise ValueError("world IDs may not start or end with whitespace")
        return ids

    @property
    def world_roster(self) -> WorldRosterDeclaration:
        return WorldRosterDeclaration(self.world_ids)


class UniformLegal(_Declaration):
    kind: Literal["uniform_legal"]


class ConstantAction(_Declaration):
    kind: Literal["constant"]
    action: str = Field(min_length=1)


Baseline = Annotated[UniformLegal | ConstantAction, Field(discriminator="kind")]
BaselineName = Annotated[str, Field(pattern=TERMINAL_ID_PATTERN)]


class EvaluationConfig(_Declaration):
    """Declared policy and curiosity semantics for evaluation."""

    baselines: dict[BaselineName, Baseline]
    seed: int = Field(ge=0, le=2**64 - 1)
    epsilon: float = Field(ge=0, le=1)
    policy_mode: Literal["greedy_eval", "mc_dropout"]
    reward_metric: RewardMetric
    curiosity_initialization: Literal["fresh", "source_snapshot"]
    curiosity_update_policy: Literal["reward_statistics_only", "read_only", "local_learning"]
