"""Tests for LevelConfig DTO (Cycle 4)."""

import pytest
from pydantic import ValidationError

from tests.test_townlet._fixtures.declaration_docs import yaml_document
from tests.test_townlet.unit.config.fixtures import (
    PRODUCTION_CONFIG_PACKS,
    VALID_LEVEL_PARAMS,
    make_temp_yaml,
    make_valid_params,
)
from townlet.config.level_config import LevelConfig
from townlet.universe.raw_configs_v21 import RawConfigsV21


class TestLevelConfigValidation:
    """Test LevelConfig schema validation."""

    def test_all_fields_required(self):
        """All fields must be explicitly specified (no-defaults principle)."""
        with pytest.raises(ValidationError) as exc_info:
            LevelConfig()

        assert {issue["loc"][0] for issue in exc_info.value.errors()} == set(VALID_LEVEL_PARAMS)

    def test_valid_config(self):
        """Valid config with all required fields loads successfully."""
        config = LevelConfig.model_validate(VALID_LEVEL_PARAMS)
        assert config.active_vision == "global"
        assert config.vision_range is None
        assert config.active_temporal is False
        assert config.day_length is None
        assert config.progress_measure is None

    def test_progress_measure_requires_explicit_selection_or_null(self):
        selected = LevelConfig.model_validate(make_valid_params(VALID_LEVEL_PARAMS, progress_measure="goals"))
        assert selected.progress_measure == "goals"
        missing = {key: value for key, value in VALID_LEVEL_PARAMS.items() if key != "progress_measure"}
        with pytest.raises(ValidationError, match=r"progress_measure\n\s+Field required"):
            LevelConfig.model_validate(missing)

    def test_inactive_level_must_state_day_length(self):
        """No-defaults: an inactive level states `day_length: null`; omitting it refuses, naming the field."""
        params = {key: value for key, value in VALID_LEVEL_PARAMS.items() if key != "day_length"}
        assert params["active_temporal"] is False
        with pytest.raises(ValidationError) as exc_info:
            LevelConfig.model_validate(params)
        assert "day_length" in str(exc_info.value) and "Field required" in str(exc_info.value)

    def test_vision_range_bounds(self):
        """vision_range must be within [0,1]."""
        with pytest.raises(ValidationError):
            LevelConfig.model_validate(make_valid_params(VALID_LEVEL_PARAMS, active_vision="partial", vision_range=-0.1))
        with pytest.raises(ValidationError):
            LevelConfig.model_validate(make_valid_params(VALID_LEVEL_PARAMS, active_vision="partial", vision_range=1.1))

    def test_partial_vision_accepts_a_radius(self):
        config = LevelConfig.model_validate(make_valid_params(VALID_LEVEL_PARAMS, active_vision="partial", vision_range=0.5))
        assert config.vision_range == 0.5

    def test_global_vision_with_a_radius_refuses_naming_the_fix(self):
        """Global vision sees every entity; a radius there is inert and is refused, like day_length."""
        with pytest.raises(ValidationError, match=r"vision_range must be null when active_vision=global.*declare vision_range: null"):
            LevelConfig.model_validate(make_valid_params(VALID_LEVEL_PARAMS, active_vision="global", vision_range=0.5))

    def test_partial_vision_without_a_radius_refuses_naming_the_fix(self):
        with pytest.raises(ValidationError, match=r"vision_range is required when active_vision=partial; declare a normalized radius"):
            LevelConfig.model_validate(make_valid_params(VALID_LEVEL_PARAMS, active_vision="partial", vision_range=None))

    def test_inactive_vision_must_state_vision_range(self):
        """No-defaults: a global level states `vision_range: null`; omitting it refuses, naming the field."""
        params = {key: value for key, value in VALID_LEVEL_PARAMS.items() if key != "vision_range"}
        assert params["active_vision"] == "global"
        with pytest.raises(ValidationError) as exc_info:
            LevelConfig.model_validate(params)
        assert "vision_range" in str(exc_info.value) and "Field required" in str(exc_info.value)

    def test_day_length_required_when_temporal_active(self):
        """active_temporal=true requires day_length."""
        with pytest.raises(ValidationError):
            LevelConfig.model_validate(make_valid_params(VALID_LEVEL_PARAMS, active_temporal=True, day_length=None))

    def test_day_length_must_be_positive_when_provided(self):
        with pytest.raises(ValidationError):
            LevelConfig.model_validate(make_valid_params(VALID_LEVEL_PARAMS, active_temporal=True, day_length=0))


class TestLevelConfigLoading:
    """Test loading from YAML files."""

    def test_load_from_yaml(self, tmp_path):
        """Load level config from YAML file."""
        make_temp_yaml(tmp_path, "level", VALID_LEVEL_PARAMS)

        config = LevelConfig.model_validate(yaml_document(tmp_path / "level.yaml")["level"])
        assert config.active_vision == VALID_LEVEL_PARAMS["active_vision"]

    def test_load_from_real_config_L0(self):  # noqa: N802
        """Load level config from real L0_0_minimal config pack."""
        config_dir = PRODUCTION_CONFIG_PACKS["L0_0_minimal"]
        if not config_dir.exists():
            pytest.skip(f"Config pack not found: {config_dir}")

        config = LevelConfig.model_validate(yaml_document(config_dir / "level.yaml")["level"])
        assert config.active_vision == "global"
        assert config.vision_range is None

    def test_load_from_all_production_configs(self):
        """Verify all production config packs have valid level sections."""
        missing_packs = []
        validated_packs = 0
        for pack_name, config_dir in PRODUCTION_CONFIG_PACKS.items():
            if not config_dir.exists():
                missing_packs.append(pack_name)
                continue

            # Production packs resolve authored references before constructing runtime DTOs.
            raw = RawConfigsV21.from_experiment_dir(config_dir.parent.parent)
            config = raw.levels[config_dir.name].settings
            assert config.active_vision in {"global", "partial"}, f"{pack_name}: invalid active_vision"
            if config.active_vision == "partial":
                assert config.vision_range is not None and 0.0 <= config.vision_range <= 1.0, pack_name
            else:
                assert config.vision_range is None, f"{pack_name}: global vision must declare vision_range: null"
            if config.active_temporal:
                assert isinstance(config.day_length, int) and config.day_length > 0
            else:
                assert config.day_length is None
            validated_packs += 1

        if validated_packs == 0:
            missing = ", ".join(sorted(missing_packs)) if missing_packs else "unknown packs"
            pytest.skip(f"No production config packs available for level validation: {missing}")

    def test_load_missing_field_error(self, tmp_path):
        """Missing required field raises clear error."""
        import yaml

        level_yaml = tmp_path / "level.yaml"

        # Create YAML with missing fields
        with open(level_yaml, "w") as f:
            yaml.dump(
                {
                    "level": {
                        "active_vision": "global",
                        # Missing: vision_range, active_temporal, day_length
                    }
                },
                f,
            )

        with pytest.raises(ValueError) as exc_info:
            LevelConfig.model_validate(yaml_document(tmp_path / "level.yaml")["level"])

        error = str(exc_info.value)
        assert "enabled_actions" in error and "Field required" in error
