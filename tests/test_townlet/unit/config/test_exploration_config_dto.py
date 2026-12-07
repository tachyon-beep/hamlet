"""Tests for EpsilonGreedyConfig DTO (Cycle 5)."""

import pytest
from pydantic import ValidationError

from tests.test_townlet._fixtures.declaration_docs import level_document_path, yaml_document
from tests.test_townlet.unit.config.fixtures import (
    PRODUCTION_CONFIG_PACKS,
    VALID_EXPLORATION_PARAMS,
    make_temp_yaml,
    make_valid_params,
)
from townlet.config.learner_config import EpsilonGreedyConfig


class TestEpsilonGreedyConfigValidation:
    """Test EpsilonGreedyConfig schema validation (no-defaults principle)."""

    def test_all_fields_required(self):
        """All fields must be explicitly specified (no defaults)."""
        with pytest.raises(ValidationError) as exc_info:
            EpsilonGreedyConfig()

        assert "start" in str(exc_info.value)

    def test_valid_config(self):
        """Valid config with all required fields loads successfully."""
        config = EpsilonGreedyConfig(**VALID_EXPLORATION_PARAMS)
        assert config.start == 1.0
        assert config.end == 0.01
        assert config.decay == 0.995

    def test_epsilon_bounds(self):
        """epsilon values must be within [0,1] and start >= end."""
        with pytest.raises(ValidationError):
            EpsilonGreedyConfig(**make_valid_params(VALID_EXPLORATION_PARAMS, start=-0.1))
        with pytest.raises(ValidationError):
            EpsilonGreedyConfig(**make_valid_params(VALID_EXPLORATION_PARAMS, end=1.5))
        with pytest.raises(ValidationError):
            EpsilonGreedyConfig(**make_valid_params(VALID_EXPLORATION_PARAMS, decay=1.5))
        # start >= end requirement
        with pytest.raises(ValidationError):
            EpsilonGreedyConfig(**make_valid_params(VALID_EXPLORATION_PARAMS, start=0.1, end=0.5))


class TestEpsilonGreedyConfigLoading:
    """Test loading EpsilonGreedyConfig from YAML."""

    def test_load_from_yaml(self, tmp_path):
        """Load exploration config from YAML file."""
        # Create exploration section in learner.yaml
        make_temp_yaml(tmp_path, "learner", {"behaviour": VALID_EXPLORATION_PARAMS})

        config = EpsilonGreedyConfig.model_validate(yaml_document(tmp_path / "learner.yaml")["learner"]["behaviour"])
        assert config.start == VALID_EXPLORATION_PARAMS["start"]

    def test_load_from_real_config_L0(self):  # noqa: N802
        """Load exploration config from real L0_0_minimal config pack."""
        config_dir = PRODUCTION_CONFIG_PACKS["L0_0_minimal"]
        if not config_dir.exists():
            pytest.skip(f"Config pack not found: {config_dir}")

        config = EpsilonGreedyConfig.model_validate(yaml_document(level_document_path(config_dir, "learner.yaml"))["learner"]["behaviour"])
        # Validate it's a valid EpsilonGreedyConfig (fields are required, so if it loads it's valid)
        assert 0.0 <= config.end <= config.start <= 1.0
        assert 0.0 < config.decay < 1.0

    def test_load_from_all_production_configs(self):
        """Verify all production config packs have valid exploration sections."""
        missing_packs = []
        validated_packs = 0
        for pack_name, config_dir in PRODUCTION_CONFIG_PACKS.items():
            if not config_dir.exists():
                missing_packs.append(pack_name)
                continue

            # Should load without errors
            config = EpsilonGreedyConfig.model_validate(
                yaml_document(level_document_path(config_dir, "learner.yaml"))["learner"]["behaviour"]
            )
            assert 0.0 <= config.end <= config.start <= 1.0, f"{pack_name}: epsilon bounds invalid"
            assert 0.0 < config.decay < 1.0, f"{pack_name}: decay must be in (0,1)"
            validated_packs += 1

        if validated_packs == 0:
            missing = ", ".join(sorted(missing_packs)) if missing_packs else "unknown packs"
            pytest.skip(f"No production config packs available for exploration validation: {missing}")

    def test_load_missing_field_error(self, tmp_path):
        """Missing required field raises clear error."""
        import yaml

        config_dir = tmp_path
        training_yaml = config_dir / "learner.yaml"

        # Create YAML with missing fields
        with open(training_yaml, "w") as f:
            yaml.dump(
                {
                    "learner": {
                        "behaviour": {
                            "type": "epsilon_greedy",
                            "start": 1.0,
                            # Missing end / decay
                        }
                    }
                },
                f,
            )

        with pytest.raises(ValueError) as exc_info:
            EpsilonGreedyConfig.model_validate(yaml_document(config_dir / "learner.yaml")["learner"]["behaviour"])

        error = str(exc_info.value)
        assert "behaviour" in error.lower() or "validation" in error.lower()
