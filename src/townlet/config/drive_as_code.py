"""
Drive As Code (DAC) configuration DTOs.

This module defines Pydantic schemas for declarative reward function specifications.
DAC extracts all reward logic from Python code into composable YAML configurations.

Task 1.1: RangeConfig DTO - Range definitions for modifiers.
Task 1.2: ModifierConfig DTO - Range-based multipliers for contextual reward adjustment.
Task 1.3: Extrinsic Strategy DTOs - BarBonusConfig, VariableBonusConfig, ExtrinsicStrategyConfig.
Task 1.4: IntrinsicStrategyConfig DTO - Configuration for intrinsic curiosity strategies.
Task 1.5: Shaping Bonus DTOs - ApproachRewardConfig, CompletionBonusConfig, VFSVariableBonusConfig.
Task 1.6: Top-level DAC Config - CompositionConfig, DriveAsCodeConfig.
"""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, TypeAdapter, model_validator

_REWARD_CONSTANT_MAX = 2**24
_TENSOR_INT_MAX = 2**63 - 1


def _validate_reward_constant(value: float) -> float:
    if not -_REWARD_CONSTANT_MAX <= value <= _REWARD_CONSTANT_MAX:
        raise ValueError(f"Reward arithmetic requires magnitude <= {_REWARD_CONSTANT_MAX:,} (2**24) to limit float32 overflow risk")
    return value


RewardConstant = Annotated[float, AfterValidator(_validate_reward_constant)]


class RangeConfig(BaseModel):
    """Single range in a modifier.

    Ranges define multiplier values for different value ranges.
    Used for context-sensitive reward adjustment (crisis suppression, etc).

    Example:
        >>> crisis_range = RangeConfig(
        ...     name="crisis",
        ...     min=0.0,
        ...     max=0.2,
        ...     multiplier=0.0,
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(min_length=1, description="Human-readable range name")
    min: float = Field(description="Range minimum (inclusive)")
    max: float = Field(description="Range maximum (exclusive for all but last)")
    multiplier: RewardConstant = Field(description="Multiplier to apply when value in this range")

    @model_validator(mode="after")
    def validate_range_bounds(self) -> "RangeConfig":
        """Ensure min < max."""
        if self.min >= self.max:
            raise ValueError(f"min ({self.min}) must be < max ({self.max})")
        return self


class ModifierConfig(BaseModel):
    """Range-based modifier for contextual reward adjustment.

    Modifiers apply multipliers based on the current value of a bar or VFS variable.
    Used for crisis suppression, temporal decay, boredom boost, etc.

    Example:
        >>> energy_crisis = ModifierConfig(
        ...     bar="energy",
        ...     ranges=[
        ...         RangeConfig(name="crisis", min=0.0, max=0.2, multiplier=0.0),
        ...         RangeConfig(name="low", min=0.2, max=0.4, multiplier=0.3),
        ...         RangeConfig(name="normal", min=0.4, max=1.0, multiplier=1.0),
        ...     ],
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # Source (exactly one required)
    bar: str | None = Field(default=None, description="Bar name to monitor")
    variable: str | None = Field(default=None, description="VFS variable name to monitor")

    # Range definitions
    ranges: list[RangeConfig] = Field(min_length=1, description="Range definitions with multipliers")

    @model_validator(mode="after")
    def validate_source(self) -> "ModifierConfig":
        """Ensure exactly one source specified."""
        if self.bar is None and self.variable is None:
            raise ValueError("Must specify either 'bar' or 'variable'")
        if self.bar is not None and self.variable is not None:
            raise ValueError("Cannot specify both 'bar' and 'variable'")
        return self

    @model_validator(mode="after")
    def validate_ranges_coverage(self) -> "ModifierConfig":
        """Ensure ranges cover [0.0, 1.0] without gaps or overlaps."""
        sorted_ranges = sorted(self.ranges, key=lambda r: r.min)

        # Check coverage starts at 0.0
        if sorted_ranges[0].min != 0.0:
            raise ValueError(f"Ranges must start at 0.0, got {sorted_ranges[0].min}")

        # Check no gaps or overlaps
        for i in range(len(sorted_ranges) - 1):
            current_max = sorted_ranges[i].max
            next_min = sorted_ranges[i + 1].min
            if current_max != next_min:
                raise ValueError(
                    f"Gap or overlap between ranges: "
                    f"{sorted_ranges[i].name} (max={current_max}) and "
                    f"{sorted_ranges[i+1].name} (min={next_min})"
                )

        # Check coverage ends at 1.0
        if sorted_ranges[-1].max != 1.0:
            raise ValueError(f"Ranges must end at 1.0, got {sorted_ranges[-1].max}")

        return self


class BarBonusConfig(BaseModel):
    """Bar-based bonus for constant_base_with_shaped_bonus strategy.

    Applies a bonus/penalty based on deviation from center point.
    Formula: bonus = scale * (bar_value - center)

    Example:
        >>> energy_bonus = BarBonusConfig(
        ...     bar="energy",
        ...     center=0.5,  # Neutral point
        ...     scale=0.5,   # Magnitude
        ... )
        # energy=1.0 → bonus = 0.5 * (1.0 - 0.5) = +0.25
        # energy=0.0 → bonus = 0.5 * (0.0 - 0.5) = -0.25
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    bar: str = Field(description="Bar name")
    center: RewardConstant = Field(ge=0.0, le=1.0, description="Neutral point (no bonus/penalty)")
    scale: RewardConstant = Field(gt=0.0, description="Magnitude of bonus/penalty")


class VariableBonusConfig(BaseModel):
    """VFS variable-based bonus.

    Applies a weighted bonus from a VFS-computed variable.
    Formula: bonus = weight * variable_value

    Example:
        >>> urgency_bonus = VariableBonusConfig(
        ...     variable="energy_urgency",
        ...     weight=0.5,
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    variable: str = Field(description="VFS variable name")
    weight: RewardConstant = Field(description="Weight (can be negative for penalties)")


class WeightedBarConfig(BaseModel):
    """One term of ``weighted_sum``: ``scale * bar``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    bar: str = Field(description="Bar name")
    scale: RewardConstant = Field(description="Weight of the bar (negative for a penalty)")


class PolynomialBarConfig(BaseModel):
    """One term of ``polynomial``: ``scale * bar ** center``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    bar: str = Field(description="Bar name")
    center: RewardConstant = Field(ge=0.0, description="Exponent")
    scale: RewardConstant = Field(description="Weight of the term (negative for a penalty)")


class ThresholdBarConfig(BaseModel):
    """One term of ``threshold_based``: ``scale`` while ``bar >= center``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    bar: str = Field(description="Bar name")
    center: RewardConstant = Field(ge=0.0, le=1.0, description="Threshold on the bar's fraction of its range")
    scale: RewardConstant = Field(description="Amount added while the bar is at or above the threshold (negative for a penalty)")


class ExtrinsicStrategyBase(BaseModel):
    """What every extrinsic strategy declares besides its own formula."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    apply_modifiers: list[str] = Field(description="Modifier names whose multipliers scale the extrinsic reward")


class MultiplicativeExtrinsicConfig(ExtrinsicStrategyBase):
    """``reward = base * bar1 * bar2 * ...``"""

    type: Literal["multiplicative"]
    base: RewardConstant = Field(description="Multiplicative base")
    bars: list[str] = Field(description="Bars to multiply")


class ConstantBaseExtrinsicConfig(ExtrinsicStrategyBase):
    """``reward = base_reward + sum(scale * (bar - center)) + sum(weight * variable)``"""

    type: Literal["constant_base_with_shaped_bonus"]
    base_reward: RewardConstant = Field(description="Constant survival reward")
    bar_bonuses: list[BarBonusConfig] = Field(description="Bar-based bonuses")
    variable_bonuses: list[VariableBonusConfig] = Field(description="VFS variable bonuses")


class AdditiveUnweightedExtrinsicConfig(ExtrinsicStrategyBase):
    """``reward = base + sum(bars)``"""

    type: Literal["additive_unweighted"]
    base: RewardConstant = Field(description="Additive base")
    bars: list[str] = Field(description="Bars to sum")


class WeightedSumExtrinsicConfig(ExtrinsicStrategyBase):
    """``reward = base + sum(scale_i * bar_i)``"""

    type: Literal["weighted_sum"]
    base: RewardConstant = Field(description="Additive base")
    bar_bonuses: list[WeightedBarConfig] = Field(description="Weighted bars")


class PolynomialExtrinsicConfig(ExtrinsicStrategyBase):
    """``reward = base + sum(scale_i * bar_i ** center_i)``"""

    type: Literal["polynomial"]
    base: RewardConstant = Field(description="Additive base")
    bar_bonuses: list[PolynomialBarConfig] = Field(description="Polynomial terms")


class ThresholdExtrinsicConfig(ExtrinsicStrategyBase):
    """``reward = base + sum(scale_i where bar_i >= center_i)``"""

    type: Literal["threshold_based"]
    base: RewardConstant = Field(description="Additive base")
    bar_bonuses: list[ThresholdBarConfig] = Field(description="Threshold terms")


class AggregationExtrinsicConfig(ExtrinsicStrategyBase):
    """``reward = base + min(bars)``"""

    type: Literal["aggregation"]
    base: RewardConstant = Field(description="Additive base")
    bars: list[str] = Field(min_length=1, description="Bars whose minimum is rewarded")


class VfsVariableExtrinsicConfig(ExtrinsicStrategyBase):
    """``reward = variable``: the reward is computed by a declared variable's expression."""

    type: Literal["vfs_variable"]
    variable: str = Field(description="Global or agent scalar/bool variable holding the reward")


ExtrinsicStrategyConfig = Annotated[
    MultiplicativeExtrinsicConfig
    | ConstantBaseExtrinsicConfig
    | AdditiveUnweightedExtrinsicConfig
    | WeightedSumExtrinsicConfig
    | PolynomialExtrinsicConfig
    | ThresholdExtrinsicConfig
    | AggregationExtrinsicConfig
    | VfsVariableExtrinsicConfig,
    Field(discriminator="type"),
]
"""One model per extrinsic strategy, selected by ``type``. Each accepts only the fields its
formula reads, so a field of another strategy is refused instead of ignored."""


class IntrinsicConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)


class RndProviderConfig(IntrinsicConfigModel):
    feature_dim: Annotated[int, Field(gt=0)]
    learning_rate: Annotated[float, Field(gt=0)]
    predictor_batch_size: Annotated[int, Field(gt=0)]


class AdaptiveAnnealingConfig(IntrinsicConfigModel):
    threshold: Annotated[float, Field(gt=0)]
    decay_rate: Annotated[float, Field(gt=0, lt=1)]
    min_weight: Annotated[float, Field(ge=0, le=1)]
    min_survival_fraction: Annotated[float, Field(gt=0, lt=1)]
    survival_window: Annotated[int, Field(ge=2)]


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
    base_weight: RewardConstant = Field(ge=0, le=1)
    apply_modifiers: list[str]
    scope: CuriosityScope
    initial_weight: Annotated[float, Field(ge=0)]


class RndIntrinsicConfig(CuriosityConfig):
    strategy: Literal["rnd"]
    rnd_config: RndProviderConfig


class AdaptiveRndIntrinsicConfig(CuriosityConfig):
    strategy: Literal["adaptive_rnd"]
    rnd_config: RndProviderConfig
    adaptive_config: AdaptiveAnnealingConfig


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


class ApproachRewardConfig(BaseModel):
    """Reward agents for moving closer to target affordance.

    Gives distance-based bonus for proximity to target affordance.

    Example:
        >>> approach_bed = ApproachRewardConfig(
        ...     type="approach_reward",
        ...     weight=0.5,
        ...     target_affordance="Bed",
        ...     max_distance=10.0,
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["approach_reward"]
    weight: RewardConstant = Field(gt=0.0, description="Bonus weight/magnitude")
    target_affordance: str = Field(description="Affordance to approach")
    max_distance: RewardConstant = Field(gt=0.0, description="Maximum distance for bonus (beyond this, bonus=0)")


class CompletionBonusConfig(BaseModel):
    """Fixed bonus when agent completes interaction with affordance.

    Gives bonus when agent finishes interacting with specific affordance.

    Example:
        >>> completion = CompletionBonusConfig(
        ...     type="completion_bonus",
        ...     weight=1.0,
        ...     affordance="Bed",
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["completion_bonus"]
    weight: RewardConstant = Field(gt=0.0, description="Bonus magnitude")
    affordance: str = Field(description="Affordance to reward completion for")


class EfficiencyBonusConfig(BaseModel):
    """Bonus for maintaining bar above threshold.

    Encourages agents to keep resources in healthy ranges.

    Example:
        >>> efficiency = EfficiencyBonusConfig(
        ...     type="efficiency_bonus",
        ...     weight=0.5,
        ...     bar="energy",
        ...     threshold=0.7,
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["efficiency_bonus"]
    weight: RewardConstant = Field(gt=0.0, description="Bonus magnitude")
    bar: str = Field(description="Bar to monitor")
    threshold: float = Field(ge=0.0, le=1.0, description="Minimum value for bonus")


class BarCondition(BaseModel):
    """Condition on a bar value for state_achievement.

    Example:
        >>> cond = BarCondition(bar="energy", min_value=0.8)
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    bar: str = Field(description="Bar name")
    min_value: float = Field(ge=0.0, le=1.0, description="Minimum required value")


class StateAchievementConfig(BaseModel):
    """Bonus when ALL specified bar conditions are met.

    Rewards agents for achieving target state (all bars above thresholds).

    Example:
        >>> state_goal = StateAchievementConfig(
        ...     type="state_achievement",
        ...     weight=2.0,
        ...     conditions=[
        ...         BarCondition(bar="energy", min_value=0.8),
        ...         BarCondition(bar="health", min_value=0.8),
        ...     ],
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["state_achievement"]
    weight: RewardConstant = Field(gt=0.0, description="Bonus magnitude")
    conditions: list[BarCondition] = Field(min_length=1, description="All conditions must be met")


class VFSVariableBonusConfig(BaseModel):
    """Shaping bonus from VFS variable (escape hatch for custom logic).

    Allows arbitrary shaping logic to be computed in VFS and referenced here.

    Example:
        >>> custom_bonus = VFSVariableBonusConfig(
        ...     type="vfs_variable",
        ...     variable="custom_shaping_signal",
        ...     weight=1.0,
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["vfs_variable"]
    variable: str = Field(description="VFS variable name")
    weight: RewardConstant = Field(description="Weight to apply")


class StreakBonusConfig(BaseModel):
    """Bonus for consecutive uses of affordance.

    Rewards agents for building streaks of using the same affordance.

    Example:
        >>> streak_bonus = StreakBonusConfig(
        ...     type="streak_bonus",
        ...     weight=5.0,
        ...     affordance="Bed",
        ...     min_streak=3,
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["streak_bonus"]
    weight: RewardConstant = Field(gt=0.0, description="Bonus magnitude")
    affordance: str = Field(description="Target affordance to track")
    min_streak: int = Field(ge=1, le=_TENSOR_INT_MAX, description="Minimum streak length for bonus")


class DiversityBonusConfig(BaseModel):
    """Bonus for using many different affordances.

    Rewards agents for exploring diverse interactions.

    Example:
        >>> diversity_bonus = DiversityBonusConfig(
        ...     type="diversity_bonus",
        ...     weight=3.0,
        ...     min_unique_affordances=4,
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["diversity_bonus"]
    weight: RewardConstant = Field(gt=0.0, description="Bonus magnitude")
    min_unique_affordances: int = Field(ge=1, le=_TENSOR_INT_MAX, description="Minimum unique affordances for bonus")


class TimeRange(BaseModel):
    """Time range for timing bonus.

    Defines a time window when using a specific affordance grants a bonus.

    Example:
        >>> nighttime_sleep = TimeRange(
        ...     start_hour=22,
        ...     end_hour=6,
        ...     affordance="Bed",
        ...     multiplier=2.0,
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    start_hour: int = Field(ge=0, le=_TENSOR_INT_MAX, description="Start hour (inclusive); must fall inside the level's day")
    end_hour: int = Field(ge=0, le=_TENSOR_INT_MAX, description="End hour (inclusive); must fall inside the level's day")
    affordance: str = Field(description="Affordance to reward during this window")
    multiplier: RewardConstant = Field(gt=0.0, description="Bonus multiplier for this window")


class TimingBonusConfig(BaseModel):
    """Bonus for using affordance during specific time windows.

    Rewards agents for contextually appropriate timing (e.g., sleeping at night).

    Example:
        >>> timing_bonus = TimingBonusConfig(
        ...     type="timing_bonus",
        ...     weight=1.0,
        ...     time_ranges=[
        ...         TimeRange(start_hour=22, end_hour=6, affordance="Bed", multiplier=2.0),
        ...     ],
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["timing_bonus"]
    weight: RewardConstant = Field(gt=0.0, description="Base bonus weight")
    time_ranges: list[TimeRange] = Field(min_length=1, description="Time windows with multipliers")


class EconomicEfficiencyConfig(BaseModel):
    """Bonus for maintaining money above threshold.

    Rewards agents for financial responsibility and resource management.

    Example:
        >>> economic_bonus = EconomicEfficiencyConfig(
        ...     type="economic_efficiency",
        ...     weight=2.0,
        ...     money_bar="money",
        ...     min_balance=0.6,
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["economic_efficiency"]
    weight: RewardConstant = Field(gt=0.0, description="Bonus magnitude")
    money_bar: str = Field(description="Money bar name")
    min_balance: float = Field(ge=0.0, le=1.0, description="Minimum balance for bonus")


class BalanceBonusConfig(BaseModel):
    """Bonus for keeping multiple bars balanced (close in value).

    Rewards agents for maintaining equilibrium across multiple resources.

    Example:
        >>> balance_bonus = BalanceBonusConfig(
        ...     type="balance_bonus",
        ...     weight=5.0,
        ...     bars=["energy", "health"],
        ...     max_imbalance=0.2,
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["balance_bonus"]
    weight: RewardConstant = Field(gt=0.0, description="Bonus magnitude")
    bars: list[str] = Field(min_length=2, description="Bars to balance (min 2)")
    max_imbalance: float = Field(gt=0.0, le=1.0, description="Max allowed difference between bars")


class CrisisAvoidanceConfig(BaseModel):
    """Bonus for staying ABOVE crisis threshold (proactive maintenance).

    Encourages agents to keep resources well away from crisis levels.
    Differs from efficiency_bonus by using > instead of >=.

    Example:
        >>> crisis_avoid = CrisisAvoidanceConfig(
        ...     type="crisis_avoidance",
        ...     weight=3.0,
        ...     bar="energy",
        ...     crisis_threshold=0.3,
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: Literal["crisis_avoidance"]
    weight: RewardConstant = Field(gt=0.0, description="Bonus magnitude")
    bar: str = Field(description="Bar to monitor")
    crisis_threshold: float = Field(gt=0.0, le=1.0, description="Crisis threshold (must be ABOVE this)")


# Union type for all shaping bonuses (expand as more types are added)
ShapingBonusConfig = (
    ApproachRewardConfig
    | CompletionBonusConfig
    | EfficiencyBonusConfig
    | StateAchievementConfig
    | VFSVariableBonusConfig
    | StreakBonusConfig
    | DiversityBonusConfig
    | TimingBonusConfig
    | EconomicEfficiencyConfig
    | BalanceBonusConfig
    | CrisisAvoidanceConfig
)


class ClipConfig(BaseModel):
    """Closed interval the total reward is clamped to."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    min: RewardConstant = Field(description="Lowest total reward")
    max: RewardConstant = Field(description="Highest total reward")

    @model_validator(mode="after")
    def validate_bounds(self) -> "ClipConfig":
        if self.min >= self.max:
            raise ValueError(f"clip min ({self.min}) must be < max ({self.max})")
        return self


class CompositionConfig(BaseModel):
    """What happens to the composed total, in this order: ``normalize``, then ``clip``.

    ``total = extrinsic + intrinsic + shaping``; with ``normalize`` it becomes
    ``tanh(total)``; with ``clip`` it is then clamped to ``[clip.min, clip.max]``. The
    reported extrinsic, intrinsic and shaping terms are measured before either step.
    The composition component accounts for the difference from the delivered total.
    A lane that is done on the tick keeps a total of 0.

    Example:
        >>> composition = CompositionConfig(normalize=False, clip=ClipConfig(min=-10.0, max=100.0))
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    normalize: bool = Field(description="Squash the total reward into (-1, 1) with tanh")
    clip: ClipConfig | None = Field(description="Clamp the total reward to [min, max]; null leaves it unclamped")


class TerminalRewardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    terminal: str
    value: str


class DriveAsCodeConfig(BaseModel):
    """Complete DAC configuration.

    Declarative reward function specification.

    Formula:
        total_reward = compose(extrinsic + (intrinsic * effective_intrinsic_weight) + shaping)

    ``compose`` is the ``composition`` block (identity when it declares neither step).

    Where:
        effective_intrinsic_weight = base_weight * modifier1 * modifier2 * ...

    Example:
        >>> dac = DriveAsCodeConfig(
        ...     modifiers={
        ...         "energy_crisis": ModifierConfig(...),
        ...     },
        ...     extrinsic=ExtrinsicStrategyConfig(...),
        ...     intrinsic=IntrinsicStrategyConfig(...),
        ...     shaping=[...],
        ...     composition=CompositionConfig(normalize=False, clip=None),
        ... )
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    modifiers: dict[str, ModifierConfig] = Field(description="Named modifier definitions")
    extrinsic: ExtrinsicStrategyConfig = Field(description="Extrinsic reward strategy")
    intrinsic: IntrinsicStrategyConfig = Field(description="Intrinsic reward strategy")
    shaping: list[ShapingBonusConfig] = Field(description="Shaping bonuses")
    composition: CompositionConfig = Field(description="Composition settings")
    terminal_rewards: list[TerminalRewardConfig] | None = None

    @model_validator(mode="after")
    def validate_modifier_references(self) -> "DriveAsCodeConfig":
        """Ensure all referenced modifiers exist."""
        defined = set(self.modifiers.keys())

        # Check extrinsic modifiers
        for mod in self.extrinsic.apply_modifiers:
            if mod not in defined:
                raise ValueError(f"Extrinsic references undefined modifier: {mod}")

        # Check intrinsic modifiers
        for mod in (() if self.intrinsic.strategy == "none" else self.intrinsic.apply_modifiers):
            if mod not in defined:
                raise ValueError(f"Intrinsic references undefined modifier: {mod}")

        return self
