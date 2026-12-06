"""Regression coverage for pre-release removal of legacy runtime APIs."""

from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from townlet.config.actions_config import ActionsConfig
from townlet.curriculum.static import StaticCurriculum
from townlet.environment import action_builder, action_config
from townlet.environment.dac_engine import DACEngine
from townlet.universe.errors import CompilationErrorCollector
from townlet.universe.symbol_table import UniverseSymbolTable
from townlet.universe.validation.references import validate_dac_references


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


def _uninitialized_dac_engine() -> DACEngine:
    engine = object.__new__(DACEngine)
    engine.device = torch.device("cpu")
    engine.num_agents = 1
    return engine


@pytest.mark.parametrize(
    "legacy_bonus",
    [
        SimpleNamespace(type="approach_reward", target="BED", weight=1.0, max_distance=1.0),
        SimpleNamespace(type="completion_bonus", affordance="BED", bonus=1.0),
    ],
)
def test_dac_shaping_refuses_removed_reward_field_aliases(legacy_bonus: SimpleNamespace) -> None:
    engine = _uninitialized_dac_engine()
    engine.dac_config = SimpleNamespace(shaping=[legacy_bonus])  # type: ignore[assignment]

    with pytest.raises(AttributeError):
        engine._compile_shaping()


def test_dac_reference_validation_refuses_removed_target_alias() -> None:
    config = SimpleNamespace(
        modifiers={},
        extrinsic=SimpleNamespace(type="constant_base_with_shaped_bonus", bars=[], bar_bonuses=[], variable_bonuses=[]),
        shaping=[SimpleNamespace(type="approach_reward", target="MISSING")],
    )

    with pytest.raises(AttributeError, match="target_affordance"):
        validate_dac_references(  # type: ignore[arg-type]
            config,
            UniverseSymbolTable(),
            CompilationErrorCollector(),
            drive_location="drive.yaml",
            deployed_affordances=frozenset(),
            day_length=None,
            aspatial=False,
        )


def test_unimplemented_extrinsic_strategy_fails_loudly() -> None:
    engine = _uninitialized_dac_engine()
    engine.dac_config = SimpleNamespace(extrinsic=SimpleNamespace(type="removed_strategy"))  # type: ignore[assignment]

    with pytest.raises(ValueError, match="Unsupported extrinsic strategy.*removed_strategy"):
        engine._compile_extrinsic()


def test_dead_error_collector_alias_is_deleted() -> None:
    assert not hasattr(CompilationErrorCollector, "add_error")


def test_curriculum_exposes_only_canonical_checkpoint_api() -> None:
    assert not hasattr(StaticCurriculum, "state_dict")
    assert not hasattr(StaticCurriculum, "load_state_dict")
    assert not hasattr(StaticCurriculum, "load_checkpoint_state")
