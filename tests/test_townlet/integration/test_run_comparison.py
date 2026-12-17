"""Compare actual published runs on the experiment's held-out worlds."""

import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path
from shutil import copy, copytree, ignore_patterns

import pytest
import torch
import yaml

from scripts.compare_runs import main
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.runner import DemoRunner
from townlet.training.load_modes import select_latest_checkpoint

ROOT = Path(__file__).resolve().parents[3]
REFERENCE = ROOT / "configs/reference"
GOAL = "L0_goal"


@pytest.fixture(autouse=True)
def cpu(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def publish(pack, level, directory):
    directory.mkdir(exist_ok=True)
    with DemoRunner(pack, directory / "run.db", directory / "models", level_name=level) as runner:
        runner.run()
        ref = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
    assert ref is not None
    return ref


def edit(path, *keys, value):
    data = yaml.safe_load(path.read_text())
    node = data
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def snapshot(directory, seed):
    pack = copytree(ROOT / "configs/test/terminal_goal", directory / "pack", ignore=ignore_patterns(".compiled"))
    copy(ROOT / "docs/config-schemas/examples/terminal_goal/measures.yaml", pack)
    level = pack / "levels" / GOAL
    edit(level / "run.yaml", "run", "identity", "seed", value=seed)
    edit(level / "level.yaml", "level", "episode", "time_limit", value=2)
    return pack


def arguments(a, b, level, ref_a, ref_b, measure):
    return ["--a", str(a), level, str(ref_a.path), "--b", str(b), level, str(ref_b.path), "--measure", measure, "--episodes", "2"]


def publications(*refs):
    return {file: hashlib.sha256(file.read_bytes()).hexdigest() for ref in refs for file in (ref.path, ref.path.with_suffix(".pt.sha256"))}


def compare(*inputs):
    args = arguments(*inputs)
    result = subprocess.run([sys.executable, str(ROOT / "scripts/compare_runs.py"), *args], text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_two_training_seeds_of_one_pack_pair_worlds_and_score_the_declared_measure(tmp_path):
    a, b = snapshot(tmp_path / "a", 42), snapshot(tmp_path / "b", 53)
    # Editing another reporting measure does not change the requested score.
    edit(b / "measures.yaml", "measures", "goal_rate", "better", value="lower")
    ref_a, ref_b = publish(a, GOAL, a.parent), publish(b, GOAL, b.parent)
    before = publications(ref_a, ref_b)
    report = compare(a, b, GOAL, ref_a, ref_b, "fuel_left")
    assert report["measure"]["name"] == "fuel_left"
    assert report["measure"]["declaration"]["better"] == "higher"
    assert report["measure"]["declaration"]["source"] == {"variable": "fuel", "stat": "final"}
    assert report["measure"]["unit"] is None  # A scalar has no declared physical unit.
    assert report["protocol"]["world_ids"] == ["eval0", "eval1"]
    assert report["protocol"]["evaluation_seed"] == 1042
    assert report["protocol"]["episode_cap"] == 2
    assert set(report["family_differences"]) == {"run_hash"}
    assert report["mean_a_minus_b"] == 0.0
    assert [(row["episode"], row["world_id"], row["world_episode_seq"]) for row in report["worlds"]] == [
        (ep, name, ep) for ep in (1, 2) for name in ("eval0", "eval1")
    ]
    for side, seed, pack, ref in (("a", 42, a, ref_a), ("b", 53, b, ref_b)):
        run = report["runs"][side]
        assert run["source_run_id"] == ref.run_id
        assert run["config_root"] == str(pack) and run["level"] == GOAL
        assert run["training_seed"] == seed and run["training_world_ids"] == ["w0"]
        assert run["policy"]["checkpoint"]["sha256"] == before[ref.path]
        assert run["policy"]["checkpoint"]["path"] == str(ref.path)
        assert run["summary"] == {"eligible_episodes": 2, "mean": 2.0, "min": 2.0, "max": 2.0}
        for row in report["worlds"]:
            assert row[side]["end_reason"] == "max_steps"
            assert row[side]["terminal_id"] is None and row[side]["terminal_outcome"] is None
            assert row[side]["value"] == 2.0
        assert [row[side] for row in report["episodes"]] == [{"value": 2.0, "samples": 2}] * 2
    assert publications(ref_a, ref_b) == before


def test_one_checkpoint_for_both_sides_is_refused_whatever_seed_each_pack_declares(tmp_path, capsys, caplog):
    """#89: evaluation follows the checkpoint's seed, so the declared seed no longer tells two runs apart.

    A pack that differs only in its declared seed reads the checkpoint on the checkpoint's seed and says
    so. The comparison then refuses one checkpoint given twice and names the run and seed it measured.
    Mutants: without the same-checkpoint check this is a zero-difference report; a refusal that took the
    seed from the pack would name 53.
    """
    a, b = snapshot(tmp_path / "a", 42), snapshot(tmp_path / "b", 53)
    ref_a = publish(a, GOAL, a.parent)
    before = publications(ref_a)
    capsys.readouterr()
    caplog.set_level(logging.WARNING, logger="townlet.training.checkpoint_utils")
    with pytest.raises(SystemExit) as error:
        main(arguments(a, b, GOAL, ref_a, ref_a, "fuel_left"))
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert [record.getMessage() for record in caplog.records if record.getMessage().startswith("Run seed")] == [
        f"Run seed 42, from the checkpoint; the pack declares 53. Level '{GOAL}' is read on the checkpoint's seed."
    ]
    assert not captured.out and "Runs a and b are the same checkpoint" in captured.err
    assert f"run {ref_a.run_id}, training seed 42" in captured.err
    assert publications(ref_a) == before


def test_training_changes_can_pair_but_a_wrong_checkpoint_is_attributed_to_its_input(tmp_path, capsys):
    a, b = snapshot(tmp_path / "a", 42), snapshot(tmp_path / "b", 53)
    # The declared horizon stays in run_hash and still gates; the declared seed no longer does (#89).
    edit(b / "levels" / GOAL / "run.yaml", "run", "identity", "episodes", value=6)
    ref_a = publish(a, GOAL, a.parent)
    before = publications(ref_a)
    capsys.readouterr()
    with pytest.raises(SystemExit) as error:
        main(arguments(a, b, GOAL, ref_a, ref_a, "fuel_left"))
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "Run b" in captured.err and "run_hash" in captured.err
    assert publications(ref_a) == before


def test_compare_preserves_lower_is_better_minimum_duration_across_different_brains(tmp_path, capsys):
    a, b = snapshot(tmp_path / "a", 42), snapshot(tmp_path / "b", 42)
    for pack in (a, b):
        level = pack / "levels" / GOAL
        edit(level / "level.yaml", "level", "episode", "time_limit", value=4)
        edit(level / "terminals.yaml", "terminals", "conditions", 0, "when", value="progress >= 1.0")
        edit(level / "evaluation.yaml", "evaluation", "epsilon", value=1.0)
        edit(pack / "evaluation.yaml", "evaluation_worlds", "world_ids", value=[f"test-{i}" for i in range(16)])
        duration = {
            "source": {"episode": "live_transitions", "stat": "final"},
            "aggregate": {"over": "worlds", "by": "min"},
            "empty": -1.0,
            "better": "lower",
        }
        edit(pack / "measures.yaml", "measures", "fastest", value=duration)
    edit(b / "brain.yaml", "brain", "encoder", "hidden", value=[8])
    ref_a, ref_b = publish(a, GOAL, a.parent), publish(b, GOAL, b.parent)
    capsys.readouterr()
    assert main(arguments(a, b, GOAL, ref_a, ref_b, "fastest")) == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report["family_differences"]) == {"brain_hash"}
    assert report["measure"]["unit"] == "live_transitions" and report["measure"]["declaration"]["better"] == "lower"
    for episode in report["episodes"]:
        assert episode["eligible"] is True
        durations = [row["a"]["survival_steps"] for row in report["worlds"] if row["episode"] == episode["episode"]]
        assert min(durations) < max(durations)
        assert episode["a"] == episode["b"] == {"value": min(durations), "samples": 16}


@pytest.mark.parametrize(
    ("path", "keys", "value", "problem"),
    [
        ("measures.yaml", ("measures",), {}, "fuel_left"),
        ("measures.yaml", ("measures", "fuel_left", "better"), "lower", "fuel_left"),
        ("measures.yaml", ("measures", "fuel_left", "aggregate", "by"), "max", "fuel_left"),
        ("evaluation.yaml", ("evaluation_worlds", "world_ids"), ["eval1", "eval0"], "world_ids"),
        ("levels/L0_goal/evaluation.yaml", ("evaluation", "seed"), 78, "evaluation_seed"),
        ("levels/L0_goal/evaluation.yaml", ("evaluation", "epsilon"), 0.8, "epsilon"),
        ("levels/L0_goal/level.yaml", ("level", "episode", "time_limit"), 3, "episode_cap"),
        ("levels/L0_goal/terminals.yaml", ("terminals", "conditions", 0, "when"), "progress >= 1.0", "terminals_hash"),
    ],
)
def test_mismatched_inputs_do_not_produce_a_comparison(tmp_path, capsys, path, keys, value, problem):
    a, b = snapshot(tmp_path / "a", 42), snapshot(tmp_path / "b", 53)
    edit(b / path, *keys, value=value)
    ref_a, ref_b = publish(a, GOAL, a.parent), publish(b, GOAL, b.parent)
    capsys.readouterr()
    with pytest.raises(SystemExit) as error:
        main(arguments(a, b, GOAL, ref_a, ref_b, "fuel_left"))
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and problem in captured.err and "Traceback" not in captured.err


def test_zyjkl_reaches_ten_in_ten_pushes_in_every_held_out_world(tmp_path):
    pack = REFERENCE / "zyjkl"
    ref = publish(pack, "L0", tmp_path)
    report = evaluate_policy(config=pack, level="L0", checkpoint=ref.path, episodes=2, overrides={})
    assert report["run"]["training_world_ids"] == ["w0"]
    assert len(report["worlds"]) == 4
    for world in report["worlds"]:
        assert world["action_counts"] == {"PUSH": 10}
        assert world["terminal_id"] == "reached_ten" and world["terminal_outcome"] == "success"
        assert world["measures"] == {"reached": 1.0, "ticks": 10.0}


def test_dispatch_reward_and_activity_reward_compared_by_dispatch_rate(tmp_path):
    a, b = REFERENCE / "dispatch_a", REFERENCE / "dispatch_b"
    ref_a, ref_b = publish(a, "L0", tmp_path / "a"), publish(b, "L0", tmp_path / "b")
    report = compare(a, b, "L0", ref_a, ref_b, "dispatch_rate")
    assert set(report["family_differences"]) == {"drive_hash"}
    assert report["runs"]["a"]["reward_identity"] != report["runs"]["b"]["reward_identity"]
    assert report["measure"]["unit"] == "fraction" and report["measure"]["declaration"]["better"] == "higher"
    assert report["mean_a_minus_b"] == 1.0
    assert len(report["worlds"]) == 4
    for row in report["worlds"]:
        assert row["a"]["action_counts"] == {"SHIP": 1} and row["a"]["value"] == 1.0
        assert row["a"]["terminal_id"] == "shipped" and row["a"]["terminal_outcome"] == "success"
        assert row["b"]["action_counts"] == {"SORT": 1} and row["b"]["value"] == 0.0
        assert row["b"]["terminal_id"] == "missed_pickup" and row["b"]["terminal_outcome"] == "failure"
