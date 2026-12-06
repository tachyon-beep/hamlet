"""Held-out policy evaluation declaration."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RewardMetric = Literal["extrinsic", "intrinsic", "shaping", "composition", "total"]


class EvaluationConfig(BaseModel):
    """Declared policy and curiosity semantics for evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    seed: int = Field(ge=0)
    epsilon: float = Field(ge=0, le=1)
    policy_mode: Literal["greedy_eval", "mc_dropout"]
    reward_metric: RewardMetric
    curiosity_initialization: Literal["fresh", "source_snapshot"]
    curiosity_update_policy: Literal["reward_statistics_only", "read_only", "local_learning"]
