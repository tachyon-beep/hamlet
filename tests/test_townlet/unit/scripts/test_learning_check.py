"""Unit tests for learning-check verdicts and experiment resume."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

_SCRIPT = Path(__file__).parents[4] / "scripts" / "learning_check" / "run.py"


@pytest.fixture(scope="module")
def learning_check():
    spec = importlib.util.spec_from_file_location("learning_check", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("trained", "diffs", "margin", "sd", "beats_range", "passed"),
    [
        pytest.param([4, 4, 4], [2, 3, 4], 3, 1, True, True, id="pass"),
        pytest.param([4, 3, 2], [2, 2, 2], 2, 0, False, False, id="touching-baseline-range"),
        pytest.param([3, 3, 3], [1, 2, 3], 2, 1, True, False, id="exactly-two-sd"),
    ],
)
def test_q1_verdict(learning_check, trained, diffs, margin, sd, beats_range, passed):
    arm = {
        "trained": {"return": {"per_seed": trained}},
        "wait": {"return": {"mean": 1, "per_seed": [2, 1, 0]}},
        "random": {"return": {"mean": -3, "per_seed": [-9, -9, 9]}},
    }

    verdict = learning_check.q1_verdict(arm, "return")

    assert verdict["best_baseline"] == "wait"
    assert verdict["paired_diffs"] == diffs
    assert verdict["margin"] == margin
    assert verdict["noise_sd_of_paired_diffs"] == sd
    assert verdict["every_seed_beats_best_baseline_range"] is beats_range
    assert verdict["pass"] is passed


@pytest.mark.parametrize(
    ("control_seeds", "treatment_seeds", "delta", "sd", "separate", "present"),
    [
        pytest.param([0, 1, 2], [3, 4, 5], -3, 1, True, True, id="negative-contrast"),
        pytest.param([0, 2, 13], [13, 24, 26], -16, 7, False, False, id="touching-ranges"),
        pytest.param([0, 11, 13], [17, 19, 30], -14, 7, True, False, id="exactly-two-sd"),
    ],
)
def test_q2_contrast(learning_check, control_seeds, treatment_seeds, delta, sd, separate, present):
    control = {"trained": {"survival": {"per_seed": control_seeds}}}
    treatment = {"trained": {"survival": {"per_seed": treatment_seeds}}}

    verdict = learning_check.ab_contrast(control, treatment, "survival")

    assert verdict["defined"] is True
    assert verdict["control_minus_treatment"] == delta
    assert verdict["pooled_seed_sd"] == sd
    assert verdict["ranges_separate"] is separate
    assert verdict["contrast"] is present


@pytest.fixture
def experiment(learning_check, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    out = tmp_path / "out"
    level = "L0_0_minimal"
    base = out / level / "seed42"
    run_yaml = repo / "configs/default_curriculum/levels" / level / "run.yaml"
    run_yaml.parent.mkdir(parents=True)
    run_yaml.write_text("run:\n  identity:\n    seed: 1\n    worlds: 1\n")
    git_state = SimpleNamespace(head="a" * 40, status=b"")

    def git(command, **_):
        output = (git_state.head + "\n").encode() if "rev-parse" in command else git_state.status
        return SimpleNamespace(stdout=output)

    def write_worker_output(args, script, argv, logfile, timeout, gpu):
        dest = Path(argv[argv.index("--out") + 1])
        if script == "train_worker.py":
            dest.mkdir()
            dest = dest / "train_summary.json"
            payload = {"episodes_done": 1, "wall_seconds": 0, "final_checkpoint": "checkpoint"}
        else:
            payload = {
                "seeds": {"training": 42},
                "policy": {"checkpoint": {"next_episode": 1, "training_epsilon": 1.0}},
                "summary": {"mean_metric_reward": 1.0, "mean_survival_steps": 10, "success_rate": 0.5, "failure_rate": 0.25},
                "worlds": [{"end_reason": "done"}] * 3 + [{"end_reason": "max_steps"}],
                "behaviour": {
                    "low_exposure": 0.0,
                    "low_use_rate": None,
                    "totals": {"steps": 10, "low_steps": 0},
                    "use_rate": 0.0,
                    "meter_at_use_mean": None,
                    "illegal_actions": 0,
                },
            }
        dest.write_text(json.dumps(payload))
        return 0.0

    worker = Mock(side_effect=write_worker_output)
    monkeypatch.setattr(learning_check, "worker", worker)
    monkeypatch.setattr(learning_check, "subprocess", SimpleNamespace(run=git))

    def run(*settings):
        monkeypatch.setattr(
            sys,
            "argv",
            [str(_SCRIPT), "--repo", str(repo), "--out", str(out), "--arms", level, "--seeds", "42", "--episodes", f"{level}=1", *settings],
        )
        return learning_check.main()

    return SimpleNamespace(run=run, out=out, base=base, worker=worker, git=git_state, run_yaml=run_yaml)


@pytest.fixture
def completed_experiment(experiment):
    assert experiment.run() == 0
    assert experiment.worker.call_count == 4
    experiment.worker.reset_mock()
    return experiment


def test_results_separate_success_and_failure_from_time_caps(learning_check, completed_experiment):
    results = json.loads((completed_experiment.out / "results.json").read_text())
    assert results["schema"] == learning_check.LEARNING_CHECK_SCHEMA
    metrics = results["arms"]["L0_0_minimal"]["trained"]
    assert metrics["success_rate"]["mean"] == 0.5
    assert metrics["failure_rate"]["mean"] == 0.25


def test_training_uses_only_the_prepared_pack_for_world_identities(experiment):
    assert experiment.run() == 0
    train = experiment.worker.call_args_list[0]
    assert train.args[1] == "train_worker.py"
    assert "--roster" not in train.args[2]
    assert not (experiment.base / "world-roster.json").exists()


def test_same_experiment_resumes(completed_experiment):
    experiment = completed_experiment
    path = experiment.out / "experiment.json"
    fingerprint = path.read_text()
    assert json.loads(fingerprint) == {
        "repo_head": "a" * 40,
        "repo_src_or_configs_dirty": False,
        "repo_src_or_configs_changes_sha256": None,
        "episodes": {"L0_0_minimal": 1},
        "max_world_steps": dict.fromkeys(["L0_0_minimal", "L0_5_dual_resource", "L1_full_observability"], 500000),
        "eval_episodes": 10,
        "seeds": [42],
        "arms": ["L0_0_minimal"],
        "protocol_sha256": hashlib.sha256(_SCRIPT.with_name("PROTOCOL.md").read_bytes()).hexdigest(),
    }

    assert experiment.run() == 0

    experiment.worker.assert_not_called()
    assert path.read_text() == fingerprint


def test_changed_budget_is_refused(completed_experiment):
    experiment = completed_experiment
    with pytest.raises(SystemExit) as error:
        experiment.run("--episodes", "L0_0_minimal=1000", "--max-world-steps", "L0_0_minimal=1000000")

    message = str(error.value)
    assert "episodes: {'L0_0_minimal': 1} -> {'L0_0_minimal': 1000}" in message
    assert "max_world_steps:" in message and "500000" in message and "1000000" in message
    assert "new --out" in message
    experiment.worker.assert_not_called()


def test_changed_eval_episodes_is_refused(completed_experiment):
    experiment = completed_experiment
    (experiment.base / "eval_wait.json").unlink()

    with pytest.raises(SystemExit, match=r"eval_episodes: 10 -> 11"):
        experiment.run("--eval-episodes", "11")

    experiment.worker.assert_not_called()


def test_changed_head_is_refused(completed_experiment):
    experiment = completed_experiment
    experiment.git.head = "b" * 40

    with pytest.raises(SystemExit, match=r"repo_head: 'a{40}' -> 'b{40}'"):
        experiment.run()

    experiment.worker.assert_not_called()


def test_changed_dirty_config_is_refused(experiment):
    experiment.git.status = b" M configs/default_curriculum/levels/L0_0_minimal/run.yaml\0"
    assert experiment.run() == 0
    experiment.worker.reset_mock()
    experiment.run_yaml.write_text(experiment.run_yaml.read_text().replace("worlds: 1", "worlds: 2"))

    with pytest.raises(SystemExit, match=r"repo_src_or_configs_changes_sha256:"):
        experiment.run()

    experiment.worker.assert_not_called()


@pytest.mark.parametrize("artifact", ["results.json", "L0_0_minimal/seed42/pack/levels"])
def test_unfingerprinted_outputs_are_refused(experiment, artifact):
    output = experiment.out / artifact
    output.parent.mkdir(parents=True)
    output.touch()

    with pytest.raises(SystemExit, match=r"missing experiment.json.*new --out"):
        experiment.run()

    experiment.worker.assert_not_called()
    assert not (experiment.out / "experiment.json").exists()
