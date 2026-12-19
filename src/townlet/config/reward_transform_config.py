"""Explicit reward policy for the learner's Bellman targets."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from townlet.config.stratum_config import FLOAT32_MAX
from townlet.numeric import require_float32


class _RewardTransform(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class NoRewardTransformConfig(_RewardTransform):
    type: Literal["none"]


class ClipRewardConfig(_RewardTransform):
    type: Literal["clip"]
    # torch.clamp checks the original scalars for overflow before rounding to float32.
    min: float = Field(ge=-FLOAT32_MAX)
    max: float = Field(le=FLOAT32_MAX)

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        low = require_float32(self.min, field="reward_transform.min")
        high = require_float32(self.max, field="reward_transform.max")
        if low >= high:
            raise ValueError("reward_transform.min must be less than reward_transform.max in float32")
        return self


class RunningScaleConfig(_RewardTransform):
    type: Literal["running_scale"]
    min_scale: float = Field(gt=0)


RewardTransformConfig = Annotated[NoRewardTransformConfig | ClipRewardConfig | RunningScaleConfig, Field(discriminator="type")]
