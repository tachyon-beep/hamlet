"""Regression coverage for pre-release removal of legacy runtime APIs."""

import pytest
from pydantic import ValidationError

from townlet.config.actions_config import ActionsConfig
from townlet.curriculum.static import StaticCurriculum
from townlet.environment import action_builder, action_config
from townlet.universe.errors import CompilationErrorCollector


def test_legacy_global_actions_apis_are_deleted() -> None:
    assert not hasattr(action_builder, "ActionSpaceBuilder")
    assert not hasattr(action_config, "ActionSpaceConfig")
    assert not hasattr(action_config, "load_global_actions_config")


def test_actions_refuse_removed_substrate_inheritance_switch() -> None:
    with pytest.raises(ValidationError, match="substrate_actions"):
        ActionsConfig.model_validate(
            {
                "actions": {
                    "version": "1.0",
                    "substrate_actions": {"inherit": False},
                    "custom_actions": [],
                    "labels": {"preset": "gaming"},
                }
            }
        )


def test_drive_strategy_menu_is_deleted() -> None:
    """The drive is authored terms: the strategy DTO, its reference pass and its codes are gone."""
    import importlib.util

    from townlet.universe.error_codes import ErrorCode
    from townlet.universe.validation import references

    assert importlib.util.find_spec("townlet.config.drive_as_code") is None
    assert not hasattr(references, "validate_dac_references")
    assert not [code for code in ErrorCode if code.name.startswith("DAC_REF")]


def test_dead_error_collector_alias_is_deleted() -> None:
    assert not hasattr(CompilationErrorCollector, "add_error")


def test_curriculum_exposes_only_canonical_checkpoint_api() -> None:
    assert not hasattr(StaticCurriculum, "state_dict")
    assert not hasattr(StaticCurriculum, "load_state_dict")
    assert not hasattr(StaticCurriculum, "load_checkpoint_state")
