"""Paired comparisons isolate world draws from changes to the learner."""

import yaml

from tests.test_townlet.regressions.bac.test_learning_path import LEVEL, _pack, _run
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.training.load_modes import select_latest_checkpoint


def _wait_score(directory, *, weight=0.25, measured=False, clipped=False, changed_drive=False):
    def setup(learner):
        curiosity = learner["intrinsic"]
        curiosity.pop("adaptive_config")
        curiosity.update(strategy="rnd", weight="1.0", base_weight=weight, scope="shared")
        if clipped:
            learner["reward_transform"] = {"type": "clip", "min": -0.5, "max": 0.5}

    pack = _pack(directory / "pack", "feedforward", worlds=2, episodes=1, training=setup)
    level = pack / "levels" / LEVEL / "level.yaml"
    document = yaml.safe_load(level.read_text())
    document["level"]["progress_measure"] = "episode_length" if measured else None
    level.write_text(yaml.safe_dump(document))
    if changed_drive:
        path = level.with_name("drive.yaml")
        drive = yaml.safe_load(path.read_text())
        drive["drive"]["extrinsic"][0]["value"] = "1.0"
        path.write_text(yaml.safe_dump(drive))
    runner = _run(pack, directory / "run")
    ref = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
    assert ref is not None
    return evaluate_policy(
        config=pack, level=LEVEL, checkpoint=ref.path, episodes=1, overrides={"episode_cap": 3, "reward_metric": "total"}, baseline="wait"
    )


def test_held_out_worlds_ignore_training_only_controls_but_rewards_identify_the_actual_bonus(tmp_path):
    base = _wait_score(tmp_path / "base")
    training = _wait_score(tmp_path / "training", measured=True, clipped=True)
    weighted = _wait_score(tmp_path / "weighted", weight=0.50)
    changed_drive = _wait_score(tmp_path / "drive", changed_drive=True)
    assert base["run"]["world_identity"] == training["run"]["world_identity"] == weighted["run"]["world_identity"]
    assert base["evaluation_identity"] == training["evaluation_identity"]
    assert base["worlds"] == training["worlds"]
    for comparison in (weighted, changed_drive):
        assert base["summary"]["mean_total_reward"] != comparison["summary"]["mean_total_reward"]
        assert base["evaluation_identity"] != comparison["evaluation_identity"]
        assert base["reward_identity"] != comparison["reward_identity"]
        assert base["policy"]["identity"] == comparison["policy"]["identity"]
        assert base["run"]["world_identity"] == comparison["run"]["world_identity"]
    for row in base["worlds"]:
        assert row["measures"]["episode_length"] == 3.0
        assert row["action_counts"] == {"WAIT": 3}
