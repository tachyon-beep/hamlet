"""The completion clock has no authored difficulty or viewer policy."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.test_townlet._fixtures.declaration_docs import learner_dto
from townlet.config.learner_config import LearnerConfig
from townlet.curriculum.static import StaticCurriculum


@pytest.mark.parametrize("payload", [{"curriculum": {"commit_mode": "completion"}}, {"evaluation": {"curriculum_state_policy": "fresh"}}])
def test_removed_bac_curriculum_options_are_refused(payload):
    learner = learner_dto(Path("configs/default_curriculum/levels/L1_full_observability")).model_dump()
    with pytest.raises(ValidationError, match="extra_forbidden"):
        LearnerConfig.model_validate({**learner, "bac_options": payload})


def test_curriculum_in_learner_is_refused():
    learner = learner_dto(Path("configs/default_curriculum/levels/L1_full_observability")).model_dump()
    with pytest.raises(ValidationError, match="extra_forbidden"):
        LearnerConfig.model_validate({**learner, "curriculum": {"strategy": "static", "adversarial": None}})


def test_static_checkpoint_does_not_duplicate_configuration():
    curriculum = StaticCurriculum()
    curriculum.initialize_population(2)
    assert set(curriculum.checkpoint_state()) == {"version", "completion"}
    assert set(curriculum.checkpoint_state()["completion"]) == {"generation", "lanes", "last_commit", "metrics"}
