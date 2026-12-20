"""Evaluation declaration DTO."""

from typing import get_args

import pytest
from pydantic import ValidationError

from townlet.config.evaluation_config import EvaluationConfig, RewardMetric
from townlet.demo.evaluation_view import resolve_evaluation_view

DECLARED = {
    "seed": 7,
    "baselines": {"random": {"kind": "uniform_legal"}, "stay": {"kind": "constant", "action": "STAY"}},
    "epsilon": 0.0,
    "policy_mode": "greedy_eval",
    "reward_metric": "extrinsic",
    "curiosity_initialization": "fresh",
    "curiosity_update_policy": "reward_statistics_only",
}


def test_reward_metric_vocabulary_is_the_delivered_ledger_without_its_rounding_residual() -> None:
    """#97: ``composition`` is delivered minus the summed components, float32 rounding only.
    Ranking policies by it ranks noise, so it is not a selectable metric."""
    assert get_args(RewardMetric) == ("extrinsic", "intrinsic", "shaping", "total")
    for metric in get_args(RewardMetric):
        assert EvaluationConfig.model_validate({**DECLARED, "reward_metric": metric}).reward_metric == metric
    with pytest.raises(ValidationError, match="reward_metric"):
        EvaluationConfig.model_validate({**DECLARED, "reward_metric": "composition"})


@pytest.mark.parametrize("cap", [True, 1.0, 0, 2**63])
def test_viewer_horizon_must_fit_the_step_counter(cap):
    with pytest.raises(ValueError, match="episode_cap"):
        resolve_evaluation_view(
            EvaluationConfig.model_validate(DECLARED),
            evaluation_hash="e",
            policy_identity="p",
            exploration_policy=None,  # type: ignore[arg-type]  # refused before the policy is read
            time_limit=10,
            overrides={"episode_cap": cap},
            world_identity="w",
        )


def test_reward_metric_override_cannot_select_composition() -> None:
    with pytest.raises(ValidationError, match="reward_metric"):
        resolve_evaluation_view(
            EvaluationConfig.model_validate(DECLARED),
            evaluation_hash="e",
            policy_identity="p",
            exploration_policy=None,  # type: ignore[arg-type]  # refused before the policy is read
            time_limit=10,
            overrides={"reward_metric": "composition"},
            world_identity="w",
        )


@pytest.mark.parametrize(
    "bad",
    [
        {"": {"kind": "uniform_legal"}},
        {"a": {"kind": "constant"}},
        {"a": {"kind": "constant", "action": ""}},
        {"a": {"kind": "uniform_legal", "action": "WAIT"}},
        {"a": {"kind": "other"}},
    ],
)
def test_invalid_baseline_declarations_refused(bad):
    with pytest.raises(ValidationError, match="baselines"):
        EvaluationConfig.model_validate({**DECLARED, "baselines": bad})


def test_viewer_cannot_override_the_authored_baselines():
    with pytest.raises(ValueError, match="Unknown viewer overrides"):
        resolve_evaluation_view(
            EvaluationConfig.model_validate(DECLARED),
            evaluation_hash="e",
            policy_identity="p",
            exploration_policy=None,  # type: ignore[arg-type]  # refused before the policy is read
            time_limit=10,
            overrides={"baselines": {}},
            world_identity="w",
        )
