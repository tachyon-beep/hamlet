"""Learner-owned curiosity and the explicit policy for adaptive annealing."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from townlet.config.stratum_config import FLOAT32_MAX
from townlet.numeric import require_float32


def _delivery_weight(value: float) -> float:
    """Check the tensor representation without rounding the authored declaration."""
    require_float32(value, field="intrinsic weight")
    return value


UnitWeight = Annotated[float, Field(ge=0, le=1), AfterValidator(_delivery_weight)]


class IntrinsicConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)


class RndProviderConfig(IntrinsicConfigModel):
    feature_dim: Annotated[int, Field(gt=0)]
    learning_rate: Annotated[float, Field(gt=0)]
    predictor_batch_size: Annotated[int, Field(gt=0)]


class AdaptiveAnnealingConfig(IntrinsicConfigModel):
    threshold: Annotated[float, Field(gt=0)]
    decay_rate: Annotated[float, Field(gt=0, lt=1)]
    min_weight: UnitWeight
    target: float
    measure_window: Annotated[int, Field(ge=2)]


class IcmProviderConfig(IntrinsicConfigModel):
    feature_dim: Annotated[int, Field(gt=0)]
    hidden_dim: Annotated[int, Field(gt=0)]
    learning_rate: Annotated[float, Field(gt=0)]
    inverse_weight: Annotated[float, Field(ge=0)]
    forward_weight: Annotated[float, Field(ge=0)]
    predictor_batch_size: Annotated[int, Field(gt=0)]


class CountProviderConfig(IntrinsicConfigModel):
    quantization_width: Annotated[float, Field(gt=0)]
    max_entries: Annotated[int, Field(gt=0)]


class NoIntrinsicConfig(IntrinsicConfigModel):
    strategy: Literal["none"]


CuriosityScope = Literal["shared", "per_world"]


class CuriosityConfig(IntrinsicConfigModel):
    base_weight: UnitWeight
    weight: Annotated[str, Field(min_length=1)]
    """The intrinsic weight, a numeric expression over the successor state (``"1.0"`` for none)."""
    scope: CuriosityScope
    initial_weight: Annotated[float, Field(ge=0, le=FLOAT32_MAX), AfterValidator(_delivery_weight)]


class RndIntrinsicConfig(CuriosityConfig):
    strategy: Literal["rnd"]
    rnd_config: RndProviderConfig


class AdaptiveRndIntrinsicConfig(CuriosityConfig):
    strategy: Literal["adaptive_rnd"]
    rnd_config: RndProviderConfig
    adaptive_config: AdaptiveAnnealingConfig

    @model_validator(mode="after")
    def floor_at_most_initial_weight(self) -> Self:
        if self.adaptive_config.min_weight > self.initial_weight:
            raise ValueError("adaptive_config.min_weight cannot exceed initial_weight")
        return self


class IcmIntrinsicConfig(CuriosityConfig):
    strategy: Literal["icm"]
    icm_config: IcmProviderConfig


class CountIntrinsicConfig(CuriosityConfig):
    strategy: Literal["count_based"]
    count_config: CountProviderConfig


IntrinsicStrategyConfig = Annotated[
    NoIntrinsicConfig | RndIntrinsicConfig | AdaptiveRndIntrinsicConfig | IcmIntrinsicConfig | CountIntrinsicConfig,
    Field(discriminator="strategy"),
]
INTRINSIC_CONFIG_ADAPTER: TypeAdapter[IntrinsicStrategyConfig] = TypeAdapter(IntrinsicStrategyConfig)
