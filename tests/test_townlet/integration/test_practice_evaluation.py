"""Evaluation of a level that declares practice names its stage, plays it and records it."""

from __future__ import annotations

import pytest

from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, copy_counters
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.training.load_modes import select_latest_checkpoint


def _train(pack, directory):
    with DemoRunner(
        config_dir=pack, db_path=directory / "run.db", checkpoint_dir=directory / "checkpoints", level_name=LEVEL, max_episodes=2
    ) as runner:
        runner.run()
    ref = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
    assert ref is not None
    return ref.path


def _score(pack, checkpoint, stage, **given):
    return evaluate_policy(
        config=pack, level=LEVEL, checkpoint=checkpoint, episodes=1, overrides={"episode_cap": 4}, practice_stage=stage, **given
    )


class _Settings:
    """The setting every world held before each decision."""

    variable = "open_counter"

    def __init__(self):
        self.seen = []

    def record(self, *, before, **_):
        self.seen.append(before)


@pytest.fixture
def pack(tmp_path):
    return copy_counters(tmp_path)


def test_the_named_stage_is_played_and_recorded(pack, tmp_path, monkeypatch):
    prepare = VectorizedHamletEnv.prepare_episode
    with monkeypatch.context() as patch:
        patch.setattr(VectorizedHamletEnv, "prepare_episode", lambda env, **given: prepare(env, **{"practice_stage": 0} | given))
        checkpoint = _train(pack, tmp_path)
    with pytest.raises(ValueError, match=r"Name the stage to evaluate: \['near', 'far'\]"):
        evaluate_policy(config=pack, level=LEVEL, checkpoint=checkpoint, episodes=1, overrides={})
    with pytest.raises(ValueError, match="Unknown practice stage 'middle'"):
        _score(pack, checkpoint, "middle")
    seen = {"near": _Settings(), "far": _Settings()}
    near, far = (_score(pack, checkpoint, stage, observer=observer) for stage, observer in seen.items())
    assert set(seen["near"].seen) == {0} and set(seen["far"].seen) == {1}
    assert (near["practice_stage"], far["practice_stage"]) == ("near", "far")
    assert near["comparison_contract"]["practice"] == {"stage": "near", "settings": {"open_counter": 0}}
    assert far["comparison_contract"]["practice"] == {"stage": "far", "settings": {"open_counter": 1}}
    assert near["evaluation_identity"] != far["evaluation_identity"]
    assert near["policy"]["identity"] == far["policy"]["identity"]


def test_a_level_without_a_plan_takes_no_stage(pack, tmp_path):
    (pack / f"{LEVEL_FILES}/practice.yaml").unlink()
    checkpoint = _train(pack, tmp_path)
    with pytest.raises(ValueError, match="declares no practice"):
        _score(pack, checkpoint, "near")
    report = _score(pack, checkpoint, None)
    assert report["practice_stage"] is None and report["comparison_contract"]["practice"] is None
