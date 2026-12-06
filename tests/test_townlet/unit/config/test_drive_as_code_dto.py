"""
Tests for Drive As Code (DAC) DTO layer.

Task 1.4: IntrinsicStrategyConfig DTO tests.
Task 1.5: Shaping Bonus DTOs tests.
Task 1.6: Top-level DAC config tests.
"""

import pytest
from pydantic import TypeAdapter, ValidationError

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from townlet.config.drive_as_code import (
    AdaptiveAnnealingConfig,
    ApproachRewardConfig,
    BarBonusConfig,
    ClipConfig,
    CompletionBonusConfig,
    CompositionConfig,
    ConstantBaseExtrinsicConfig,
    DiversityBonusConfig,
    DriveAsCodeConfig,
    ExtrinsicStrategyConfig,
    IntrinsicStrategyConfig,
    ModifierConfig,
    MultiplicativeExtrinsicConfig,
    RangeConfig,
    RndProviderConfig,
    StreakBonusConfig,
    TimeRange,
    VFSVariableBonusConfig,
)


@pytest.mark.parametrize(
    ("model", "values"),
    [
        (RndProviderConfig, {"feature_dim": 128, "learning_rate": 0.001, "predictor_batch_size": 32}),
        (
            AdaptiveAnnealingConfig,
            {"threshold": 100.0, "decay_rate": 0.99, "min_weight": 0.01, "min_survival_fraction": 0.4, "survival_window": 10},
        ),
    ],
)
def test_provider_block_requires_every_field(model, values):
    assert model.model_validate(values).model_dump() == values
    for missing in values:
        with pytest.raises(ValidationError, match=missing):
            model.model_validate({key: value for key, value in values.items() if key != missing})


@pytest.mark.parametrize(
    ("model", "field", "other_fields"),
    [
        (StreakBonusConfig, "min_streak", {"type": "streak_bonus", "affordance": "EAT", "weight": 1.0}),
        (DiversityBonusConfig, "min_unique_affordances", {"type": "diversity_bonus", "weight": 1.0}),
        (TimeRange, "start_hour", {"end_hour": 0, "affordance": "EAT", "multiplier": 1.0}),
        (TimeRange, "end_hour", {"start_hour": 0, "affordance": "EAT", "multiplier": 1.0}),
    ],
)
def test_drive_tensor_scalar_cannot_exceed_signed_int64(model, field, other_fields):
    assert getattr(model.model_validate({**other_fields, field: 2**63 - 1}), field) == 2**63 - 1
    with pytest.raises(ValidationError, match=field):
        model.model_validate({**other_fields, field: 2**200})


@pytest.mark.parametrize("strategy", ["none", "rnd", "adaptive_rnd", "count_based", "icm"])
def test_selected_intrinsic_declaration_round_trips(strategy):
    original = declare_intrinsic(strategy, scope="shared")
    assert TypeAdapter(IntrinsicStrategyConfig).validate_python(original.model_dump()) == original


class TestApproachRewardConfig:
    """Test ApproachRewardConfig validation."""

    def test_valid_approach_reward(self):
        """Valid approach reward configuration."""
        config = ApproachRewardConfig(
            type="approach_reward",
            weight=0.5,
            target_affordance="Bed",
            max_distance=10.0,
        )
        assert config.type == "approach_reward"
        assert config.weight == 0.5
        assert config.target_affordance == "Bed"
        assert config.max_distance == 10.0


class TestCompletionBonusConfig:
    """Test CompletionBonusConfig validation."""

    def test_valid_completion_bonus(self):
        """Valid completion bonus configuration."""
        config = CompletionBonusConfig(
            type="completion_bonus",
            weight=1.0,
            affordance="Bed",
        )
        assert config.type == "completion_bonus"
        assert config.weight == 1.0
        assert config.affordance == "Bed"

    def test_completion_bonus_different_affordance(self):
        """Completion bonus for different affordance."""
        config = CompletionBonusConfig(
            type="completion_bonus",
            weight=2.5,
            affordance="Hospital",
        )
        assert config.weight == 2.5
        assert config.affordance == "Hospital"


class TestVFSVariableBonusConfig:
    """Test VFSVariableBonusConfig (shaping bonus) validation."""

    def test_valid_vfs_variable_bonus(self):
        """Valid VFS variable bonus configuration."""
        config = VFSVariableBonusConfig(
            type="vfs_variable",
            variable="custom_shaping_signal",
            weight=1.0,
        )
        assert config.type == "vfs_variable"
        assert config.variable == "custom_shaping_signal"
        assert config.weight == 1.0


class TestCompositionConfig:
    """Test CompositionConfig validation."""

    def test_both_steps_are_required_fields(self):
        with pytest.raises(ValidationError, match="normalize"):
            CompositionConfig(clip=None)
        with pytest.raises(ValidationError, match="clip"):
            CompositionConfig(normalize=False)

    def test_with_clipping(self):
        config = CompositionConfig(normalize=False, clip={"min": -10.0, "max": 100.0})
        assert config.clip == ClipConfig(min=-10.0, max=100.0)

    @pytest.mark.parametrize(
        "clip", [{"min": 1.0, "max": 1.0}, {"min": 2.0, "max": 1.0}, {"min": 0.0}, {"min": 0.0, "max": 1.0, "mid": 0.5}]
    )
    def test_clip_must_be_a_nonempty_interval_of_min_and_max(self, clip):
        with pytest.raises(ValidationError):
            CompositionConfig(normalize=False, clip=clip)

    @pytest.mark.parametrize("flag", ["log_components", "log_modifiers"])
    def test_logging_flags_are_gone(self, flag):
        with pytest.raises(ValidationError, match=flag):
            CompositionConfig(normalize=False, clip=None, **{flag: True})


IDENTITY = CompositionConfig(normalize=False, clip=None)


class TestDriveAsCodeConfig:
    """Test DriveAsCodeConfig validation."""

    def test_minimal_valid_config(self):
        """Minimal valid DAC configuration."""
        config = DriveAsCodeConfig(
            modifiers={},
            extrinsic=MultiplicativeExtrinsicConfig(type="multiplicative", base=1.0, bars=["energy", "health"], apply_modifiers=[]),
            intrinsic=declare_intrinsic("rnd", scope="shared"),
            shaping=[],
            composition=IDENTITY,
        )
        assert len(config.modifiers) == 0

    def test_full_config_with_modifiers(self):
        """Full configuration with modifiers and shaping."""
        config = DriveAsCodeConfig(
            modifiers={
                "energy_crisis": ModifierConfig(
                    bar="energy",
                    ranges=[
                        RangeConfig(name="crisis", min=0.0, max=0.3, multiplier=0.0),
                        RangeConfig(name="normal", min=0.3, max=1.0, multiplier=1.0),
                    ],
                ),
            },
            extrinsic=ConstantBaseExtrinsicConfig(
                type="constant_base_with_shaped_bonus",
                base_reward=1.0,
                bar_bonuses=[BarBonusConfig(bar="energy", center=0.5, scale=0.5)],
                variable_bonuses=[],
                apply_modifiers=[],
            ),
            intrinsic=declare_intrinsic("rnd", scope="shared", apply_modifiers=("energy_crisis",)),
            shaping=[
                ApproachRewardConfig(type="approach_reward", weight=1.0, target_affordance="Bed", max_distance=10.0),
            ],
            composition=IDENTITY,
        )
        assert len(config.modifiers) == 1
        assert "energy_crisis" in config.modifiers
        assert len(config.shaping) == 1

    def test_validates_modifier_references(self):
        """DAC config validates that referenced modifiers exist."""
        with pytest.raises(ValidationError, match="undefined modifier"):
            DriveAsCodeConfig(
                modifiers={},  # No modifiers defined!
                extrinsic=MultiplicativeExtrinsicConfig(type="multiplicative", base=1.0, bars=["energy"], apply_modifiers=[]),
                intrinsic=declare_intrinsic("rnd", scope="shared", apply_modifiers=("nonexistent_modifier",)),
                shaping=[],
                composition=IDENTITY,
            )

    @pytest.mark.parametrize("section", ["modifiers", "shaping", "composition"])
    def test_every_section_is_required(self, section):
        document = {
            "modifiers": {},
            "extrinsic": {"type": "multiplicative", "base": 1.0, "bars": ["energy"], "apply_modifiers": []},
            "intrinsic": {"strategy": "none"},
            "shaping": [],
            "composition": {"normalize": False, "clip": None},
        }
        del document[section]
        with pytest.raises(ValidationError, match=section):
            DriveAsCodeConfig.model_validate(document)


EXTRINSIC = TypeAdapter(ExtrinsicStrategyConfig)


def _strategy(strategy: str, **fields):
    return {"type": strategy, "apply_modifiers": [], **fields}


class TestExtrinsicStrategyUnion:
    """One model per strategy: each accepts only the fields its formula reads."""

    @pytest.mark.parametrize(
        "document",
        [
            _strategy("multiplicative", base=1.0, bars=["energy"]),
            _strategy("constant_base_with_shaped_bonus", base_reward=0.0, bar_bonuses=[], variable_bonuses=[]),
            _strategy("additive_unweighted", base=0.0, bars=["energy"]),
            _strategy("weighted_sum", base=0.0, bar_bonuses=[{"bar": "energy", "scale": -2.0}]),
            _strategy("polynomial", base=0.0, bar_bonuses=[{"bar": "energy", "center": 2.0, "scale": 1.0}]),
            _strategy("threshold_based", base=0.0, bar_bonuses=[{"bar": "energy", "center": 0.8, "scale": 5.0}]),
            _strategy("aggregation", base=0.0, bars=["energy", "health"]),
            _strategy("vfs_variable", variable="custom_reward"),
        ],
        ids=lambda document: document["type"],
    )
    def test_documented_form_validates(self, document):
        assert EXTRINSIC.validate_python(document).type == document["type"]

    @pytest.mark.parametrize(
        ("document", "refused"),
        [
            (_strategy("multiplicative", bars=["energy"]), "base"),
            (_strategy("constant_base_with_shaped_bonus", bar_bonuses=[], variable_bonuses=[]), "base_reward"),
            (_strategy("additive_unweighted", base_reward=1.0, bars=["energy"]), "base_reward"),
            (_strategy("aggregation", base=1.0, bars=[]), "bars"),
            ({"type": "multiplicative", "base": 1.0, "bars": ["energy"]}, "apply_modifiers"),
            (_strategy("weighted_sum", base=0.0, bar_bonuses=[{"bar": "energy", "center": 0.0, "scale": 1.0}]), "center"),
            (_strategy("polynomial", base=0.0, bar_bonuses=[{"bar": "energy", "center": -1.0, "scale": 1.0}]), "center"),
            (_strategy("threshold_based", base=0.0, bar_bonuses=[{"bar": "energy", "center": 1.5, "scale": 1.0}]), "center"),
            (_strategy("aggregation", base=0.0, bars=["energy"], operation="max"), "operation"),
            (_strategy("vfs_variable", variable="x", base=0.0), "base"),
            (_strategy("vfs_variable"), "variable"),
            (_strategy("hybrid", base=0.0, bar_bonuses=[]), "hybrid"),
        ],
    )
    def test_field_the_strategy_does_not_read_or_lacks_is_refused(self, document, refused):
        with pytest.raises(ValidationError, match=refused):
            EXTRINSIC.validate_python(document)


def test_count_provider_options_are_not_limited_by_reward_arithmetic():
    drive = DriveAsCodeConfig.model_validate(
        {
            "modifiers": {},
            "extrinsic": _strategy("multiplicative", base=1.0, bars=["energy"]),
            "intrinsic": {
                "strategy": "count_based",
                "scope": "shared",
                "initial_weight": 0.4,
                "base_weight": 0.1,
                "apply_modifiers": [],
                "count_config": {"quantization_width": 1e40, "max_entries": 10**40},
            },
            "shaping": [],
            "composition": {"normalize": False, "clip": None},
        }
    )
    assert drive.intrinsic.count_config.quantization_width == 1e40
    assert drive.intrinsic.count_config.max_entries == 10**40
