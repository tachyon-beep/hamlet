"""The target policy follows learner history, while replay, logs and evaluation retain delivered rewards."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.config_builder import terminal_pay_terms
from tests.test_townlet.regressions.bac.test_learning_path import LEVEL, _pack, _run
from tests.test_townlet.regressions.bac.test_shutdown_discards_open_episode import _same
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent
from townlet.config.learner_config import LearnerConfig
from townlet.config.reward_transform_config import NoRewardTransformConfig
from townlet.demo.database import read_existing_demo_snapshot
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.checkpoint_utils import assert_checkpoint_identity
from townlet.training.load_modes import select_latest_checkpoint
from townlet.universe.compiler import UniverseCompiler


def _scale(learner):
    learner["reward_transform"] = {"type": "running_scale", "min_scale": 0.01}


@pytest.mark.parametrize(
    ("mode", "valid", "invalid"),
    [("fixed_full", [12], [0, 4, 11, 13]), ("adaptive_prefix", [4, 8, 12], [0, 3, 13])],
)
def test_scale_count_matches_the_replay_window_and_local_update_clock(mode, valid, invalid):
    path = Path("configs/test/bac_remediation/recurrent/levels/L0_0_minimal/learner.yaml")
    data = yaml.safe_load(path.read_text())["learner"]
    _scale(data)
    data["intrinsic"] = {"strategy": "none"}
    data["replay"].update(batch_size=2, sequence_mode=mode)
    data["update"]["sequence_length"] = 3
    learner = LearnerConfig.model_validate(data)

    def restore(count, updates=2):
        payload = {"policy": data["reward_transform"], "scale": {"count": count, "sum_squares": 3.0}}
        return VectorizedPopulation._validate_reward_transform(payload, learner=learner, updates=updates)

    for n in valid:
        assert restore(n).count == n
    for n in invalid:
        with pytest.raises(ValueError, match="reward_transform"):
            restore(n)
    with pytest.raises(ValueError, match="reward_transform"):
        restore(0, updates=0)  # A fresh optimizer cannot have nonzero sum of squares.


@pytest.mark.parametrize("family", ["feedforward", "recurrent"])
def test_running_scale_and_prioritized_learner_resume_exactly(tmp_path, family):
    pack = _pack(tmp_path / "pack", family, training=_scale, worlds=2, episodes=4, prioritized=True)
    whole = _run(pack, tmp_path / "whole")
    first = _run(pack, tmp_path / "split", stop_at=2)
    cut = first._last_native_checkpoint["population_state"]
    assert cut["reward_transform"]["scale"]["count"] > 0 and cut["reward_transform"]["scale"]["sum_squares"] > 0
    resumed = _run(pack, tmp_path / "split")
    assert resumed._loaded_model.checkpoint.next_episode == 2
    actual = resumed._last_native_checkpoint["population_state"]
    expected = whole._last_native_checkpoint["population_state"]
    assert actual["reward_transform"]["scale"]["count"] > cut["reward_transform"]["scale"]["count"]
    for key in ("reward_transform", "q_network", "target_network", "optimizer", "replay_buffer", "clock_ledger"):
        _same(expected[key], actual[key], key)


@pytest.mark.parametrize(
    ("policy", "target"),
    [
        ({"type": "none"}, -7.0),
        ({"type": "clip", "min": -2.0, "max": 2.0}, -2.0),
        ({"type": "running_scale", "min_scale": 0.01}, -1.0),
    ],
)
def test_only_training_targets_change_units(tmp_path, policy, target):
    def setup(learner):
        learner.update(intrinsic={"strategy": "none"}, reward_transform=policy)
        learner["algorithm"]["gamma"] = 0.0

    pack = _pack(tmp_path / "pack", "feedforward", training=setup, minimum=2, worlds=1, max_steps=3, episodes=1)
    level = pack / "levels" / LEVEL
    signal = {"kind": "step", "id": "cost", "when": "true", "value": "-7.0"}
    drive = {"extrinsic": [signal, *terminal_pay_terms(level)], "shaping": []}
    (level / "drive.yaml").write_text(yaml.safe_dump({"drive": drive}))
    runner = _run(pack, tmp_path / "run")
    pop = runner.population
    telemetry = pop.episode_telemetry.learner
    assert telemetry.last[telemetry.fields.index("target_mean")].item() == target
    assert pop.replay_buffer.rewards[:3].tolist() == [-7.0] * 3
    with read_existing_demo_snapshot(runner.db_path, exclusive_custody=True) as connection:
        assert connection.execute("SELECT total_reward, extrinsic_reward FROM episodes").fetchall() == [(-21.0, -21.0)]
        effective = json.loads(connection.execute("SELECT value FROM system_state WHERE key='effective_telemetry'").fetchone()[0])
        assert effective["settings"]["learner"]["reward_transform"] == policy
        assert effective["hparams"]["reward_transform"] == policy["type"]
    ref = select_latest_checkpoint(tmp_path / "run" / "ckpt", run_id=runner.training_run.run_id)
    assert ref is not None
    report = evaluate_policy(config=pack, level=LEVEL, checkpoint=ref.path, episodes=1, overrides={"episode_cap": 3})
    assert report["worlds"][0]["total_reward"] == -21.0


def test_changing_reward_scale_refuses_resume_without_changing_the_drive(tmp_path):
    pack = _pack(tmp_path / "pack", "feedforward", training=_scale, minimum=2, max_steps=3, episodes=1)
    runner = _run(pack, tmp_path / "run")
    checkpoint = runner._last_native_checkpoint
    assert assert_checkpoint_identity(checkpoint, runner.compiled, LEVEL)
    path = pack / "levels" / LEVEL / "learner.yaml"
    data = yaml.safe_load(path.read_text())
    data["learner"]["reward_transform"]["min_scale"] = 0.5
    path.write_text(yaml.safe_dump(data))
    changed = UniverseCompiler().compile(pack, use_cache=False)
    assert changed.get_level(LEVEL).drive_hash == checkpoint["drive_hash"]
    with pytest.raises(ValueError, match="learner_hash"):
        assert_checkpoint_identity(checkpoint, changed, LEVEL)


def test_exact_resume_checks_live_reward_transform_before_and_after_staging(tmp_path, monkeypatch):
    pack = _pack(tmp_path / "pack", "feedforward", training=_scale, minimum=2, worlds=1, max_steps=3, episodes=1)
    parent = build_authored_parent(pack, ("w0",), level_name=LEVEL)
    parent.bind()
    receiver = parent.population
    pristine = receiver.capture_native_checkpoint_data(mode="initial")
    disabled = NoRewardTransformConfig(type="none")
    with monkeypatch.context() as patch:
        patch.setattr(receiver._learner, "reward_transform", disabled)
        with pytest.raises(ValueError, match="reward_transform"):
            receiver.prepare_native_checkpoint_data(pristine, mode="initial")
    plan = receiver.prepare_native_checkpoint_data(pristine, mode="initial")
    with monkeypatch.context() as patch:
        patch.setattr(receiver._learner, "reward_transform", disabled)
        with pytest.raises(ValueError, match="reward_transform"):
            receiver.validate_native_restore_plan(plan=plan, owner=receiver)
    _same(pristine, receiver.capture_native_checkpoint_data(mode="initial"))


def test_invalid_reward_scale_refused_before_installation(tmp_path):
    pack = _pack(tmp_path / "pack", "feedforward", training=_scale, minimum=2, worlds=1, max_steps=3, episodes=1)
    source = _run(pack, tmp_path / "run")
    state = source._last_native_checkpoint["population_state"]
    assert state["reward_transform"]["scale"]["count"] == 2 * state["training_step_counter"] > 0
    parent = build_authored_parent(pack, ("w0",), level_name=LEVEL)
    parent.bind()
    receiver = parent.population
    pristine = receiver.capture_native_checkpoint_data(mode="initial")
    receiver.validate_native_checkpoint_data(state, mode="completed_boundary")
    for field, bad in (
        ("count", True),
        ("count", 0),
        ("count", state["reward_transform"]["scale"]["count"] + 1),
        ("sum_squares", -1.0),
        ("sum_squares", float("nan")),
        ("sum_squares", float("inf")),
        ("sum_squares", 1e300),
        ("sum_squares", 1),
        ("extra", 0),
    ):
        corrupt = deepcopy(state)
        corrupt["reward_transform"]["scale"][field] = bad
        with pytest.raises(ValueError, match="reward_transform"):
            receiver.prepare_native_checkpoint_data(corrupt, mode="completed_boundary")
    for field, bad in (("scale", None), ("policy", {"type": "running_scale", "min_scale": 1.0}), ("policy", {"type": "none"})):
        corrupt = deepcopy(state)
        corrupt["reward_transform"][field] = bad
        with pytest.raises(ValueError, match="reward_transform"):
            receiver.validate_native_checkpoint_data(corrupt, mode="completed_boundary")
    _same(pristine, receiver.capture_native_checkpoint_data(mode="initial"))
