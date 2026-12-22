"""The target policy follows learner history, while replay, logs and evaluation retain delivered rewards."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.helpers.config_builder import terminal_pay_terms
from tests.test_townlet.regressions.bac.test_learning_path import LEVEL, _pack, _run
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
        payload = {"policy": data["reward_transform"], "scale": {"count": count, "sum_squares": 3.0, "origin_updates": 0}}
        return VectorizedPopulation._validate_reward_transform(payload, learner=learner, updates=updates)

    for n in valid:
        assert restore(n).count == n
    for n in invalid:
        with pytest.raises(ValueError, match="reward_transform"):
            restore(n)
    with pytest.raises(ValueError, match="reward_transform"):
        restore(0, updates=0)  # A fresh optimizer cannot have nonzero sum of squares.


def test_scale_count_is_measured_from_the_update_where_the_scale_began():
    data = yaml.safe_load(Path("configs/test/bac_remediation/feedforward/levels/L0_0_minimal/learner.yaml").read_text())["learner"]
    _scale(data)
    data["replay"].update(batch_size=2)
    learner = LearnerConfig.model_validate(data)

    def restore(count, origin, squares=3.0):
        payload = {"policy": data["reward_transform"], "scale": {"count": count, "sum_squares": squares, "origin_updates": origin}}
        return VectorizedPopulation._validate_reward_transform(payload, learner=learner, updates=5)

    assert restore(10, 0).origin_updates == 0
    assert restore(4, 3).origin_updates == 3
    assert restore(0, 5, 0.0).count == 0
    for count, origin, message in ((10, 3, "count"), (4, 0, "count"), (0, 6, "origin_updates exceeds"), (4, True, "origin_updates")):
        with pytest.raises(ValueError, match=message):
            restore(count, origin)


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
        assert_checkpoint_equal(expected[key], actual[key], key)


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
    signal = {"weight": "1.0", "eligibility": "continuing", "kind": "step", "id": "cost", "when": "true", "value": "-7.0"}
    drive = {
        "id": "reward",
        "novelty": "continuing",
        "delivery": "combined",
        "extrinsic": [signal, *terminal_pay_terms(level)],
        "shaping": [],
    }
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
    assert_checkpoint_equal(pristine, receiver.capture_native_checkpoint_data(mode="initial"))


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
    assert_checkpoint_equal(pristine, receiver.capture_native_checkpoint_data(mode="initial"))


@pytest.mark.parametrize(
    "delivery,clip,delivered,target,adjustment",
    [
        ("combined", False, 3.0, 3.0, 0.0),
        ("clamp(combined, -2.0, 2.0)", False, 2.0, 2.0, -1.0),
        ("combined", True, 3.0, 2.0, 0.0),
    ],
)
def test_delivered_pay_and_target_have_independent_transforms(tmp_path, monkeypatch, delivery, clip, delivered, target, adjustment):
    from tests.test_townlet._fixtures.curiosity import declare_intrinsic
    from townlet.exploration.count_based import CountExploration
    from townlet.vfs.random_draws import DrawStream

    def setup(learner):
        learner["intrinsic"] = declare_intrinsic(
            "count_based",
            scope="shared",
            base_weight=1.0,
            initial_weight=1.0,
            quantization_width=1e-8,
        ).model_dump()
        learner["reward_transform"] = {"type": "clip", "min": -2.0, "max": 2.0} if clip else {"type": "none"}
        learner["algorithm"]["gamma"] = 0.0

    pack = _pack(tmp_path / "pack", "feedforward", training=setup, minimum=2, worlds=1, max_steps=3, episodes=1)
    level = pack / "levels" / LEVEL
    drive = {
        "id": "reward",
        "novelty": "live",
        "delivery": delivery,
        "shaping": [],
        "extrinsic": [
            {"id": "work", "kind": "step", "eligibility": "live", "when": "uniform(0.0, 1.0) >= 0.0", "value": "2.0", "weight": "1.0"}
        ],
    }
    (level / "drive.yaml").write_text(yaml.safe_dump({"drive": drive}))
    novelty, draws = [], []
    calculate, draw = CountExploration.compute_intrinsic_rewards, DrawStream.uniform

    def count(self, observations, *args, **kwargs):
        sample = calculate(self, observations, *args, **kwargs)
        novelty.append(sample.tolist())
        return sample

    def observe(self, name, like):
        value = draw(self, name, like)
        draws.append(value.tolist())
        return value

    monkeypatch.setattr(CountExploration, "compute_intrinsic_rewards", count)
    monkeypatch.setattr(DrawStream, "uniform", observe)
    runner = _run(pack, tmp_path / "run")
    telemetry = runner.population.episode_telemetry.learner
    assert telemetry.last[telemetry.fields.index("target_mean")].item() == target
    assert runner.population.replay_buffer.rewards[:3].tolist() == [delivered] * 3
    with read_existing_demo_snapshot(runner.db_path, exclusive_custody=True) as connection:
        assert connection.execute(
            "SELECT total_reward, extrinsic_reward, intrinsic_reward, shaping_reward, adjustment_reward, composition_reward FROM episodes"
        ).fetchall() == [(3 * delivered, 6.0, 3.0, 0.0, 3 * adjustment, 0.0)]
    assert novelty == [[1.0]] * 3
    assert len(draws) == 3


@pytest.mark.parametrize("family", ["feedforward", "recurrent"])
def test_replay_from_a_different_delivery_refuses_before_any_run_data_change(tmp_path, monkeypatch, family):
    from townlet.training.reward_evidence import RewardLayout

    pack = _pack(tmp_path / "pack", family, minimum=2, worlds=1, max_steps=4, episodes=3)
    work = tmp_path / "work"
    runner = _run(pack, work, stop_at=2)
    # Compile the same terms, with a different calculation after their sum.
    drive = pack / "levels" / LEVEL / "drive.yaml"
    if not drive.exists():
        drive = pack / "drive.yaml"
    original = drive.read_bytes()
    definition = yaml.safe_load(original)
    definition["drive"]["delivery"] = "clamp(combined, -1.0, 1.0)"
    drive.write_text(yaml.safe_dump(definition))
    other = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    altered = RewardLayout.compile(other.get_level(LEVEL).reward_program)
    drive.write_bytes(original)
    original_id = runner._last_native_checkpoint["population_state"]["replay_buffer"]["reward_layout"]["program_id"]
    assert altered.program_id != original_id
    # Present an incompatible replay at admission. The good on-disk file,
    # database, recordings and accepted frontier must remain intact.
    prepare = VectorizedPopulation.prepare_native_checkpoint_data
    attempted = []

    def wrong_replay(population, checkpoint, *, mode):
        modified = deepcopy(checkpoint)
        modified["replay_buffer"]["reward_layout"] = altered.describe()
        attempted.append(True)
        return prepare(population, modified, mode=mode)

    def files():
        return {p.relative_to(work): p.read_bytes() for p in work.rglob("*") if p.is_file() and not p.name.endswith((".lock", "-shm"))}

    prior = files()
    with monkeypatch.context() as patch:
        patch.setattr(VectorizedPopulation, "prepare_native_checkpoint_data", wrong_replay)
        with pytest.raises(ValueError, match="reward layout"):
            _run(pack, work)
    assert attempted and files() == prior
    resumed = _run(pack, work)
    assert resumed._loaded_model.checkpoint.next_episode == 2
    assert resumed._last_native_checkpoint["episode"] == 3
