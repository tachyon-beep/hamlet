"""Declared training algorithm, optimizer, replay, update cadence and behaviour."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, ValidationInfo, field_validator, model_validator

from townlet.config.intrinsic_config import IntrinsicStrategyConfig
from townlet.config.reward_transform_config import RewardTransformConfig


class _LearnerModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class DQNConfig(_LearnerModel):
    type: Literal["dqn"]
    gamma: StrictFloat = Field(ge=0, le=1)
    double: bool
    target_sync_updates: StrictInt = Field(gt=0)


class ConstantScheduleConfig(_LearnerModel):
    type: Literal["constant"]


class ExponentialScheduleConfig(_LearnerModel):
    type: Literal["exponential"]
    gamma: StrictFloat = Field(gt=0, lt=1)


class StepDecayScheduleConfig(_LearnerModel):
    type: Literal["step_decay"]
    step_size: StrictInt = Field(gt=0)
    gamma: StrictFloat = Field(gt=0, lt=1)


class CosineScheduleConfig(_LearnerModel):
    type: Literal["cosine"]
    t_max: StrictInt = Field(gt=0)
    eta_min: StrictFloat = Field(ge=0)


ScheduleConfig = Annotated[
    ConstantScheduleConfig | StepDecayScheduleConfig | CosineScheduleConfig | ExponentialScheduleConfig, Field(discriminator="type")
]


class _OptimizerConfig(_LearnerModel):
    learning_rate: StrictFloat = Field(gt=0)
    weight_decay: StrictFloat = Field(ge=0)
    schedule: ScheduleConfig

    @field_validator("schedule")
    @classmethod
    def validate_eta_min(cls, schedule: ScheduleConfig, info: ValidationInfo) -> ScheduleConfig:
        if "learning_rate" in info.data and schedule.type == "cosine" and schedule.eta_min > info.data["learning_rate"]:
            raise ValueError("optimizer.schedule.eta_min must not exceed optimizer.learning_rate")
        return schedule


class _AdamConfig(_OptimizerConfig):
    adam_beta1: StrictFloat = Field(ge=0, lt=1)
    adam_beta2: StrictFloat = Field(ge=0, lt=1)
    adam_eps: StrictFloat = Field(gt=0)


class AdamConfig(_AdamConfig):
    type: Literal["adam"]


class AdamWConfig(_AdamConfig):
    type: Literal["adamw"]


class SGDConfig(_OptimizerConfig):
    type: Literal["sgd"]
    sgd_momentum: StrictFloat = Field(ge=0, le=1)
    sgd_nesterov: bool

    @model_validator(mode="after")
    def validate_nesterov(self) -> Self:
        if self.sgd_nesterov and self.sgd_momentum == 0:
            raise ValueError("sgd_nesterov requires sgd_momentum > 0")
        return self


class RMSpropConfig(_OptimizerConfig):
    type: Literal["rmsprop"]
    rmsprop_alpha: StrictFloat = Field(ge=0, lt=1)
    rmsprop_eps: StrictFloat = Field(gt=0)


OptimizerConfig = Annotated[AdamConfig | AdamWConfig | SGDConfig | RMSpropConfig, Field(discriminator="type")]


class MSELossConfig(_LearnerModel):
    type: Literal["mse"]


class HuberLossConfig(_LearnerModel):
    type: Literal["huber"]
    huber_delta: StrictFloat = Field(gt=0)


class SmoothL1LossConfig(_LearnerModel):
    type: Literal["smooth_l1"]


LossConfig = Annotated[MSELossConfig | HuberLossConfig | SmoothL1LossConfig, Field(discriminator="type")]


class _ReplayCapacityConfig(BaseModel):
    """Replay capacity and warmup; backend readiness governs sample availability."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    capacity: StrictInt = Field(gt=0, description="Replay buffer capacity")
    batch_size: StrictInt = Field(gt=0, description="Training batch size")
    min_size: StrictInt = Field(
        gt=0, description="Warmup threshold in retained eligible transitions; backend sampleability is checked separately"
    )

    @field_validator("min_size")
    @classmethod
    def validate_capacity(cls, value: int, info: ValidationInfo) -> int:
        if "capacity" in info.data and value > info.data["capacity"]:
            raise ValueError(f"replay.{info.field_name} ({value}) must be <= replay.capacity ({info.data['capacity']})")
        return value


SamplingMode = Literal["successive_without_replacement", "independent_with_replacement"]
SequenceMode = Literal["fixed_full", "adaptive_prefix"]
RetentionMode = Literal["whole_episode", "transition_tail"]
SequenceObjective = Literal["window_mean", "anchor_transition"]
PriorityReduction = Literal["max_abs", "mean_abs"]


class UniformReplayConfig(_ReplayCapacityConfig):
    type: Literal["uniform"]


class _PriorityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    priority_alpha: StrictFloat = Field(ge=0, le=1, description="Prioritization exponent")
    priority_beta: StrictFloat = Field(ge=0, le=1, description="Initial importance sampling exponent")
    priority_beta_annealing: bool = Field(description="Anneal beta to 1.0 over the declared training horizon")
    sampling_mode: SamplingMode


class PrioritizedReplayConfig(_ReplayCapacityConfig, _PriorityConfig):
    type: Literal["prioritized"]


class _SequenceConfig(_ReplayCapacityConfig):
    sequence_mode: SequenceMode
    retention_mode: RetentionMode


class SequentialUniformReplayConfig(_SequenceConfig):
    type: Literal["sequential_uniform"]
    sequence_objective: SequenceObjective


class WindowMeanObjectiveConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["window_mean"]
    priority_reduction: PriorityReduction


class AnchorTransitionObjectiveConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["anchor_transition"]


class SequentialPrioritizedReplayConfig(_SequenceConfig, _PriorityConfig):
    type: Literal["sequential_prioritized"]
    sequence_objective: Annotated[WindowMeanObjectiveConfig | AnchorTransitionObjectiveConfig, Field(discriminator="type")]


ReplayBufferConfig = Annotated[
    UniformReplayConfig | PrioritizedReplayConfig | SequentialUniformReplayConfig | SequentialPrioritizedReplayConfig,
    Field(discriminator="type"),
]


class LearnerUpdateConfig(_LearnerModel):
    train_frequency: StrictInt = Field(gt=0)
    max_grad_norm: StrictFloat = Field(gt=0)
    sequence_length: StrictInt | None = Field(gt=0)


class EpsilonGreedyConfig(_LearnerModel):
    type: Literal["epsilon_greedy"]
    start: StrictFloat = Field(ge=0, le=1)
    end: StrictFloat = Field(ge=0, le=1)
    decay: StrictFloat = Field(gt=0, lt=1)

    @field_validator("end")
    @classmethod
    def validate_floor(cls, end: float, info: ValidationInfo) -> float:
        if "start" in info.data and end > info.data["start"]:
            raise ValueError("learner.behaviour.end must be <= learner.behaviour.start")
        return end


class LearnerConfig(_LearnerModel):
    intrinsic: IntrinsicStrategyConfig
    reward_transform: RewardTransformConfig
    algorithm: Annotated[DQNConfig, Field(discriminator="type")]
    optimizer: OptimizerConfig
    loss: LossConfig
    replay: ReplayBufferConfig
    update: LearnerUpdateConfig
    behaviour: Annotated[EpsilonGreedyConfig, Field(discriminator="type")]
