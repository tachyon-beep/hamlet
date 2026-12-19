"""The learner requires one complete, unambiguous reward transform."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from townlet.config.learner_config import LearnerConfig


@pytest.fixture
def learner():
    path = Path("configs/test/bac_remediation/feedforward/levels/L1_full_observability/learner.yaml")
    return yaml.safe_load(path.read_text())["learner"]


@pytest.mark.parametrize(
    "policy",
    [{"type": "none"}, {"type": "clip", "min": -2, "max": 1.5}, {"type": "running_scale", "min_scale": 1e-8}],
)
def test_learner_declares_exactly_one_transform(learner, policy):
    learner["reward_transform"] = policy
    assert LearnerConfig.model_validate(learner).reward_transform.model_dump() == policy


def test_reward_transform_cannot_be_omitted(learner):
    learner.pop("reward_transform", None)
    with pytest.raises(ValidationError, match="reward_transform"):
        LearnerConfig.model_validate(learner)


@pytest.mark.parametrize(
    "policy",
    [
        None,
        {"type": "unknown"},
        {"type": "none", "min_scale": 1.0},
        {"type": "clip", "max": 1.0},
        {"type": "clip", "min": 1.0, "max": 1.0},
        {"type": "clip", "min": 3.0, "max": 1.0},
        {"type": "clip", "min": -1.0, "max": float("inf")},
        {"type": "clip", "min": -1.0, "max": True},
        {"type": "clip", "min": -1.0, "max": 1e50},
        {"type": "clip", "min": -1.0, "max": 3.40282347e38},  # Rounds down to FLT_MAX but overflows torch.clamp.
        {"type": "clip", "min": -3.40282347e38, "max": 1.0},
        {"type": "clip", "min": 1.0, "max": 1.0 + 1e-10},  # Collapse to the same float32 bound.
        {"type": "running_scale"},
        {"type": "running_scale", "min_scale": False},
        {"type": "running_scale", "min_scale": True},
        {"type": "running_scale", "min_scale": 0},
        {"type": "running_scale", "min_scale": -1.0},
        {"type": "running_scale", "min_scale": float("nan")},
    ],
)
def test_bad_transform_refused_at_declaration(learner, policy):
    learner["reward_transform"] = policy
    with pytest.raises(ValidationError, match="reward_transform"):
        LearnerConfig.model_validate(learner)
