"""Evaluation of a level that declares practice names its stage, plays it, records it and compares only like with like."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts import compare_runs
from scripts import evaluate_policy as evaluate_script
from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, compile_pack, copy_counters, edit
from townlet.demo.evaluation_view import held_out_world_identity
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.training.load_modes import select_latest_checkpoint

PRACTICE = f"{LEVEL_FILES}/practice.yaml"
NEAR_ONLY = (
    "practice:\n  initial: near\n  stages:\n    - {name: near, set: {open_counter: 0}}\n"
    "  window: {size: 10, on_change: clear}\n  transitions: []\n"
    '  replay: {eligible: "true", priority: null, keep_reward_scale: null}\n'
)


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


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Trained runs of the two-way plan, a plan that stays near, one whose stage near opens the far counter, and no plan."""
    prepare = VectorizedHamletEnv.prepare_episode

    def prepare_first_stage(env, **given):
        # The training runner does not choose a stage yet.
        stage = None if env.level.practice_program is None else 0
        return prepare(env, **{"practice_stage": stage} | given)

    def swap(pack):
        edit(pack, PRACTICE, "{name: near, set: {open_counter: 0}}", "{name: near, set: {open_counter: 1}}")
        edit(pack, PRACTICE, "{name: far, set: {open_counter: 1}}", "{name: far, set: {open_counter: 0}}")

    changes = {
        "plan": lambda pack: None,
        "near_only": lambda pack: (pack / PRACTICE).write_text(NEAR_ONLY),
        "swapped": swap,
        "none": lambda pack: (pack / PRACTICE).unlink(),
    }
    found = SimpleNamespace()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        patch.setattr(VectorizedHamletEnv, "prepare_episode", prepare_first_stage)
        for name, change in changes.items():
            root = tmp_path_factory.mktemp(name)
            pack = copy_counters(root)
            change(pack)
            setattr(found, name, SimpleNamespace(pack=pack, checkpoint=_train(pack, root)))
    return found


def test_the_named_stage_is_played_and_recorded(runs):
    pack, checkpoint = runs.plan.pack, runs.plan.checkpoint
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
    assert near["run"]["world_identity"] == far["run"]["world_identity"]
    assert near["policy"]["identity"] == far["policy"]["identity"]


def test_a_level_without_a_plan_takes_no_stage(runs):
    with pytest.raises(ValueError, match="declares no practice"):
        _score(runs.none.pack, runs.none.checkpoint, "near")
    report = _score(runs.none.pack, runs.none.checkpoint, None)
    assert report["practice_stage"] is None and report["comparison_contract"]["practice"] is None


def test_one_stage_name_with_other_settings_is_another_evaluation(runs):
    """The held-out worlds agree. The task does not, although both sides call it near."""
    plan, swapped = (_score(run.pack, run.checkpoint, "near") for run in (runs.plan, runs.swapped))
    assert plan["run"]["world_identity"] == swapped["run"]["world_identity"]
    assert plan["reward_identity"] == swapped["reward_identity"]
    assert plan["evaluation_identity"] != swapped["evaluation_identity"]


def test_the_plan_stays_out_of_the_held_out_worlds_and_the_world_rules_stay_in(tmp_path):
    pack = copy_counters(tmp_path)

    def identity():
        return held_out_world_identity(compile_pack(pack), LEVEL, 1042)

    first = identity()
    edit(pack, PRACTICE, "window_sum >= 8.0", "window_sum >= 7.0")
    assert identity() == first
    (pack / PRACTICE).unlink()
    assert identity() == first
    edit(pack, f"{LEVEL_FILES}/affordances.yaml", 'available_when: "open_counter == 1"', 'available_when: "open_counter >= 1"')
    assert identity() != first


def _compare(capsys, a, b, *stage):
    capsys.readouterr()
    sides = [text for side, run in (("--a", a), ("--b", b)) for text in (side, str(run.pack), LEVEL, str(run.checkpoint))]
    assert compare_runs.main([*sides, "--measure", "goal_rate", "--episodes", "1", *stage]) == 0
    return json.loads(capsys.readouterr().out)


def test_two_plans_compare_on_one_stage(runs, capsys):
    report = _compare(capsys, runs.plan, runs.near_only, "--practice-stage", "near")
    assert report["paired"] and report["mismatches"] == [] and report["mean_a_minus_b"] is not None
    assert report["protocol"]["practice"] == {"stage": "near", "settings": {"open_counter": 0}}
    assert set(report["family_differences"]) == {"practice_hash"}


def test_one_name_for_two_tasks_does_not_compare(runs, capsys):
    report = _compare(capsys, runs.plan, runs.swapped, "--practice-stage", "near")
    assert not report["paired"] and report["mean_a_minus_b"] is None and report["episodes"] == []
    (reason,) = report["mismatches"]
    assert """Run a played stage 'near' with {"open_counter": 0}. Run b played stage 'near' with {"open_counter": 1}""" in reason


@pytest.mark.parametrize(
    ("side", "stage", "played"),
    [("swapped", "far", """stage 'far' with {"open_counter": 0}"""), ("none", None, "a level without a practice plan")],
)
def test_different_stages_do_not_compare(runs, side, stage, played):
    other = getattr(runs, side)
    a, b = _score(runs.plan.pack, runs.plan.checkpoint, "near"), _score(other.pack, other.checkpoint, stage)
    report = compare_runs._compare(a, b, "goal_rate", "reward")
    assert not report["paired"] and report["mean_a_minus_b"] is None
    (reason,) = report["mismatches"]
    near = """stage 'near' with {"open_counter": 0}"""
    assert reason == f"practice differs, so the tasks differ. Run a played {near}. Run b played {played}"


def test_both_scripts_need_the_stage(runs, tmp_path, capsys):
    run = runs.plan
    base = ["--config", str(run.pack), "--level", LEVEL, "--checkpoint", str(run.checkpoint), "--episodes", "1"]
    with pytest.raises(SystemExit):
        evaluate_script.main(base)
    assert "Name the stage to evaluate: ['near', 'far']" in capsys.readouterr().err
    output = tmp_path / "report.json"
    assert evaluate_script.main([*base, "--practice-stage", "far", "--output", str(output)]) == 0
    assert json.loads(output.read_text())["practice_stage"] == "far"
    sides = [text for side in ("--a", "--b") for text in (side, str(run.pack), LEVEL, str(run.checkpoint))]
    with pytest.raises(SystemExit):
        compare_runs.main([*sides, "--measure", "goal_rate", "--episodes", "1"])
    assert "Name the stage to evaluate" in capsys.readouterr().err
