"""Unit tests for learning-check verdicts and experiment resume."""

import fcntl
import hashlib
import importlib.util
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from townlet.demo.policy_evaluation import EVALUATION_SCHEMA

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


def example_report(level, policy, checkpoint):
    baselines = {
        "trained": None,
        "random": {"name": "random", "kind": "uniform_legal"},
        "wait": {"name": "wait", "kind": "constant", "action": "WAIT"},
    }
    worlds = []
    episodes = []
    for episode in range(1, 11):
        for world_id, terminal in (("eval0", "target"), ("eval1", "fuel_empty" if episode % 2 else None)):
            length = 10 if terminal else 1000
            worlds.append(
                {
                    "episode": episode,
                    "world_episode_seq": episode,
                    "world_id": world_id,
                    "action_counts": {"WAIT": length},
                    "metric_reward": 1.0,
                    "reward_components": {"extrinsic": 1.0},
                    "total_reward": 1.0,
                    "live_transitions": length,
                    "terminal_id": terminal,
                    "completion_reason": "authored_terminal" if terminal else "cap",
                    "events": (
                        []
                        if terminal is None
                        else [
                            {
                                "world_id": world_id,
                                "world_episode_seq": episode,
                                "actor": 0,
                                "decision_tick": length - 1,
                                "tick": length,
                                "matched": ["also_matched", terminal],
                                "terminal_id": terminal,
                            }
                        ]
                    ),
                    "measures": {"episode_length": length},
                }
            )
        measure = {"samples": 2, "excluded": 0, "value": 10 if episode % 2 else 505}
        episodes.append({"episode": episode, "measures": {"episode_length": measure}})
    return {
        "schema": EVALUATION_SCHEMA,
        "view_identity": "declared",
        "evaluation_hash": "protocol",
        "evaluation_worlds_hash": "worlds",
        "evaluation_identity": policy,
        "reward_identity": "reward",
        "measures_hash": "scores",
        "measure_declarations": {
            "episode_length": {
                "source": {"episode": "live_transitions", "stat": "final"},
                "aggregate": {"over": "worlds", "by": "mean"},
                "better": "higher",
                "select": "true",
                "perspective": "actor",
                "empty": None,
            }
        },
        "episode_measures": episodes,
        "episodes": 10,
        "episode_cap": 1000,
        "overrides": {},
        "reward_metric": "extrinsic",
        "epsilon": 0.01 if policy == "trained" else None,
        "seeds": {"training": 42, "evaluation": 1042},
        "run": {
            "level": level,
            "world_ids": ["eval0", "eval1"],
            "training_world_ids": ["w0"],
            "world_identity": "physical",
            "source_run_id": "run",
        },
        "policy": {
            "baseline": baselines[policy],
            "candidate": None,
            "mode": "greedy_eval" if policy == "trained" else baselines[policy]["kind"],
            "checkpoint": {
                "next_episode": 1,
                "training_epsilon": 1.0,
                "sequence": 1,
                "path": str(checkpoint),
                "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            },
        },
        "summary": {
            "samples": 20,
            "mean_metric_reward": 1.0,
            "mean_total_reward": 1.0,
            "mean_live_transitions": 257.5,
        },
        "worlds": worlds,
        "behaviour": {
            "meter": "energy",
            "affordance": "SLEEP",
            "low_threshold": 0.2,
            "low_exposure": 0.0,
            "low_use_rate": None,
            "totals": {"steps": 5150, "low_steps": 0, "uses": 0, "low_uses": 0, "meter_at_use_sum": 0.0},
            "rows": [
                {
                    "episode": w["episode"],
                    "world_id": w["world_id"],
                    "steps": w["live_transitions"],
                    "low_steps": 0,
                    "uses": 0,
                    "low_uses": 0,
                    "meter_at_use_sum": 0.0,
                }
                for w in worlds
            ],
            "use_rate": 0.0,
            "meter_at_use_mean": None,
            "illegal_actions": 0,
        },
    }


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
        execution = {"device": "cpu", "gpu": gpu, "jobs": args.jobs, "versions": {"python": "test", "torch": "test"}}
        if script == "train_worker.py":
            dest.mkdir()
            dest = dest / "train_summary.json"
            folder = dest.parent / "checkpoints" / ("run-" + hashlib.sha256(b"run").hexdigest())
            folder.mkdir(parents=True)
            checkpoint = folder / "checkpoint_save00001_next00001.pt"
            frontier = {"sequence": 1, "next_episode": 1}
            checkpoint.write_bytes(b"checkpoint")
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            clocks = {
                "eligible_transitions": 8,
                "optimizer_updates": 0,
                "vector_ticks": 8,
                "completed_batch_episodes": 1,
                "predictor_admitted_rows": 0,
                "predictor_consumed_minibatches": 0,
                "predictor_dropped_rows": 0,
            }
            saved = {
                "status": "completed",
                "seed": 42,
                "declared_episodes": 10000,
                "requested_episodes": 1,
                "requested_budget": 500000,
                "first_tick_cost": 1,
                "unused_budget": 499992,
                "stop_reason": "episode_limit",
                "diagnosis": "warmup",
                "starting_sequence": 0,
                "starting": dict.fromkeys(clocks, 0),
                "attempted": clocks,
                "retained": clocks,
                "lifetime": clocks,
                "replay_rows": 8,
                "budget_cuts": 0,
                "budget_cut_digest": None,
                "interruptions": 0,
            }
            receipt = {
                "schema": "training-receipt-v1",
                "run_id": "run",
                "level": level,
                "exit_code": 0,
                "opportunity": {"first_tick_cost": 1},
                "checkpoint": {**frontier, "path": str(checkpoint), "sha256": digest},
                **saved,
            }
            with closing(sqlite3.connect(dest.parent / "metrics.db")) as db:
                db.executescript(
                    "CREATE TABLE episodes (episode_id INTEGER, live_agent_transitions INTEGER);"
                    "INSERT INTO episodes VALUES (0, 8);"
                    "CREATE TABLE system_state (key TEXT, value TEXT);"
                )
                db.executemany(
                    "INSERT INTO system_state VALUES (?, ?)",
                    [
                        ("checkpoint_frontier", json.dumps(frontier)),
                        ("training_status", "completed"),
                        ("training_receipt", json.dumps(receipt)),
                        ("townlet.launch:one", json.dumps(receipt)),
                        ("townlet.owned-batch:0", json.dumps({"batch_episode": 0, "clocks": clocks})),
                    ],
                )
                db.commit()
            checkpoint.with_suffix(".pt.sha256").write_text(digest)
            payload = {
                "schema": "training-summary-v2",
                "receipt": receipt,
                "checkpoint_training": saved,
                "level": level,
                "pack": str(base / "pack"),
                "seed": 42,
                "training_world_ids": ["w0"],
                "training_epsilon": 1.0,
                "status": "completed",
                "episodes_done": 1,
                "episodes_requested": 1,
                "world_steps": 8,
                "world_steps_per_second": 8,
                "max_world_steps": 500000,
                "wall_seconds": 1,
                "final_checkpoint": str(checkpoint),
                "checkpoint_sha256": digest,
                "checkpoint_sequence": 1,
                "source_run_id": "run",
                "optimizer_updates": 0,
                "execution": execution,
                "training_view": {
                    "receipt": receipt,
                    "status": "completed",
                    "rows": 1,
                    "checkpoint_frontier": frontier,
                    "world_steps": 8,
                    "optimizer_updates": 0,
                    "mean_world_live_transitions_first_10pct": 8,
                    "mean_world_live_transitions_last_10pct": 8,
                },
            }
        else:
            policy = argv[argv.index("--policy") + 1]
            checkpoint = Path(argv[argv.index("--checkpoint") + 1])
            payload = example_report(level, policy, checkpoint)
            payload["training"] = json.loads((base / "train" / "train_summary.json").read_text())["checkpoint_training"]
            payload["behaviour"]["execution"] = execution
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


def test_results_separate_authored_stops_from_time_caps(learning_check, completed_experiment):
    results = json.loads((completed_experiment.out / "results.json").read_text())
    assert results["schema"] == learning_check.LEARNING_CHECK_SCHEMA
    metrics = results["arms"]["L0_0_minimal"]["trained"]
    assert metrics["authored_stop_rate"]["mean"] == 0.75
    assert "success_rate" not in metrics and "failure_rate" not in metrics
    assert metrics["cap_rate"]["mean"] == 0.25
    assert metrics["episode_length"]["mean"] == 257.5
    assert metrics["wait_rate"]["mean"] == 1.0
    assert set(results["q1"]["L0_0_minimal"]) == {"episode_length", "return"}
    assert "eval0" in (completed_experiment.out / "results.md").read_text()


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
    identity = json.loads(fingerprint)
    assert set(identity.pop("harness_sha256")) == {"run.py", "train_worker.py", "eval_worker.py", "evidence.py"}
    assert set(identity.pop("threads")) == {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"}
    assert identity == {
        "gpus": [""],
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


def test_delirium_swaps_exactly_the_three_lesson_settings(learning_check, tmp_path):
    repo = _SCRIPT.parents[2]
    dest = tmp_path / "pack"
    level = "L0_0_minimal"
    learning_check.prepare_pack(repo, dest, level, 47, "L0_5_dual_resource")
    source = repo / "configs/default_curriculum"
    assert (dest / "levels" / level / "drive.yaml").read_bytes() == (source / "levels/L0_5_dual_resource/drive.yaml").read_bytes()
    original = yaml.safe_load((source / "levels" / level / "learner.yaml").read_text())
    original["learner"]["intrinsic"].update(weight="where(energy >= 0.2, 1.0, 0.0)", base_weight=0.1)
    assert yaml.safe_load((dest / "levels" / level / "learner.yaml").read_text()) == original
    assert yaml.safe_load((dest / "levels" / level / "run.yaml").read_text())["run"]["identity"]["seed"] == 47
    assert (dest / "evaluation.yaml").read_bytes() == (source / "evaluation.yaml").read_bytes()


def test_resume_refuses_a_changed_pack(completed_experiment):
    path = completed_experiment.base / "pack/levels/L0_0_minimal/run.yaml"
    path.write_text(path.read_text().replace("42", "99"))
    with pytest.raises(SystemExit, match="pack"):
        completed_experiment.run()


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("run", "world_ids", ["w0", "eval1"]),
        ("run", "world_identity", "other"),
        ("policy", "baseline", None),
        ("policy", "candidate", {"batch_episode": 0}),
        ("seeds", "evaluation", 1234),
        ("behaviour", "illegal_actions", 1),
        ("behaviour", "low_threshold", 0.3),
        ("policy", "mode", "greedy_eval"),
        ("training", "seed", 43),
        ("summary", "failure_rate", 1),
        ("summary", "success_rate", 1),
        ("summary", "mean_metric_reward", 99),
        ("summary", "samples", 10),
        ("behaviour", "low_use_rate", 1),
        ("worlds", 0, {"episode": 1, "world_episode_seq": 1, "world_id": "wrong"}),
        ("measure_declarations", "episode_length", {}),
        ("episode_measures", 0, {"episode": 1, "measures": {"episode_length": {"value": 11, "samples": 2}}}),
    ],
)
def test_resume_refuses_unpaired_or_unmeasured_evidence(completed_experiment, section, field, value):
    path = completed_experiment.base / "eval_wait.json"
    report = json.loads(path.read_text())
    report[section][field] = value
    path.write_text(json.dumps(report))
    with pytest.raises((ValueError, SystemExit)):
        completed_experiment.run()


def test_resume_refuses_different_checkpoint_at_same_episode(completed_experiment):
    path = completed_experiment.base / "eval_random.json"
    report = json.loads(path.read_text())
    report["policy"]["checkpoint"]["sha256"] = "0" * 64
    path.write_text(json.dumps(report))
    with pytest.raises((ValueError, SystemExit), match="checkpoint"):
        completed_experiment.run()


def test_repeating_one_training_seed_does_not_create_an_independent_pair(experiment):
    with pytest.raises(SystemExit, match="distinct"):
        experiment.run("--seeds", "42,42")


def test_undefined_sleep_diagnostics_do_not_drop_one_arm_only(learning_check):
    a = {"trained": {"low_use_rate": {"per_seed": [None, 0.2, 0.8]}}}
    b = {"trained": {"low_use_rate": {"per_seed": [0.1, 0.4, None]}}}
    result = learning_check.ab_contrast(a, b, "low_use_rate")
    assert not result["defined"]
    assert result["pairs"] == 1


def test_no_exposure_in_either_arm_leaves_delirium_untested(learning_check):
    arm = {"trained": {"low_exposure": {"per_seed": [0.0, 0.0, 0.0]}}}
    result = learning_check.ab_contrast(arm, arm, "low_exposure")
    assert result["control_minus_treatment"] == 0
    assert result["interpretation"] == "untested"


def test_confidence_interval_uses_three_seed_differences(learning_check):
    assert learning_check.paired_interval([2, 3, 4]) == pytest.approx([0.515862, 5.484138])
    assert learning_check.paired_interval([1]) is None


def test_another_invocation_cannot_move_a_live_training_directory(experiment):
    experiment.out.mkdir()
    with (experiment.out / ".study.lock").open("a") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="active"):
            experiment.run()
    assert not (experiment.out / "experiment.json").exists()


def test_restart_archives_interrupted_evidence_and_reevaluates(completed_experiment):
    experiment = completed_experiment
    training = experiment.base / "train"
    (training / "train_summary.json").rename(training / "interrupted.json")
    (experiment.base / "eval_wait.json").write_text("stale")
    assert experiment.run() == 0
    (saved,) = experiment.base.glob("incomplete-*")
    assert (saved / "train/interrupted.json").is_file()
    assert (saved / "eval_wait.json").read_text() == "stale"
    report = json.loads((experiment.base / "eval_wait.json").read_text())
    assert report["policy"]["baseline"]["name"] == "wait"


@pytest.mark.parametrize(
    "corruption", ["receipt", "steps", "checkpoint", "updates", "status", "worker", "missing", "db", "ledger", "saved"]
)
def test_partial_resume_rechecks_training_before_filling_a_missing_policy(completed_experiment, corruption):
    x = completed_experiment
    (x.base / "eval_wait.json").unlink()
    training = x.base / "train"
    path = training / "train_summary.json"
    summary = json.loads(path.read_text())
    if corruption == "receipt":
        summary["training_view"].update(status="interrupted", rows=0)
        path.write_text(json.dumps(summary))
    elif corruption in ("worker", "saved"):
        summary["receipt" if corruption == "worker" else "checkpoint_training"]["replay_rows"] = 7
        path.write_text(json.dumps(summary))
    elif corruption == "checkpoint":
        Path(summary["final_checkpoint"]).write_bytes(b"other checkpoint")
    elif corruption == "updates":
        summary.update(optimizer_updates=7)
        summary["training_view"]["optimizer_updates"] = 7
        path.write_text(json.dumps(summary))
    else:
        with closing(sqlite3.connect(training / "metrics.db")) as db:
            if corruption == "missing":
                db.execute("DELETE FROM system_state WHERE key='training_receipt'")
            elif corruption == "ledger":
                db.execute("DELETE FROM system_state WHERE key='townlet.launch:one'")
            elif corruption == "db":
                db.execute("UPDATE system_state SET value='{}' WHERE key='training_receipt'")
            elif corruption == "steps":
                db.execute("UPDATE episodes SET live_agent_transitions=7")
            else:
                db.execute("UPDATE system_state SET value='interrupted' WHERE key='training_status'")
            db.commit()
    with pytest.raises((ValueError, SystemExit)):
        x.run()
    assert not (x.base / "eval_wait.json").exists()


@pytest.mark.parametrize(
    "field", ["low_exposure", "world_id", "cap", "success", "events", "excluded", "action_counts", "low_uses", "reward"]
)
def test_metrics_reject_inconsistent_native_or_diagnostic_rows(learning_check, completed_experiment, field):
    r = json.loads((completed_experiment.base / "eval_trained.json").read_text())
    b = r["behaviour"]
    if field == "low_exposure":
        b["low_exposure"] = 2.0
        b["totals"]["low_steps"] = 2 * b["totals"]["steps"]
        for row in b["rows"]:
            row["low_steps"] = 2 * row["steps"]
    elif field == "world_id":
        b["rows"][0]["world_id"] = "wrong"
    elif field == "cap":
        r["worlds"][3]["terminal_id"] = "invented"
    elif field == "events":
        r["worlds"][0]["events"][0]["terminal_id"] = "also_matched"
    elif field == "excluded":
        r["episode_measures"][0]["measures"]["episode_length"]["excluded"] = 1
    elif field == "success":
        r["worlds"][0]["success"] = 0.0
    elif field == "action_counts":
        r["worlds"][1]["action_counts"]["WAIT"] += 1
    elif field == "reward":
        r["worlds"][1]["metric_reward"] += 1.0
    else:
        b["rows"][0]["low_uses"] = 1
    with pytest.raises(ValueError):
        learning_check.seed_metrics(r)


def test_partial_resume_keeps_the_worker_that_earned_each_timing(completed_experiment):
    x = completed_experiment
    (x.base / "eval_wait.json").unlink()
    assert x.run("--jobs", "4") == 0
    results = json.loads((x.out / "results.json").read_text())
    assert results["invocation_jobs"] == 4
    assert [row["execution"]["jobs"] for row in results["timings"]] == [1, 1, 1, 4]
    assert all(row["execution"]["device"] == "cpu" and row["execution"]["versions"]["torch"] == "test" for row in results["timings"])


def test_fixed_baseline_actions_must_repeat_across_matched_physical_worlds(learning_check, completed_experiment):
    x = completed_experiment
    r = json.loads((x.base / "eval_random.json").read_text())
    summary = json.loads((x.base / "train/train_summary.json").read_text())
    state = {"world_identity": {}, "reward_identity": {}, "eval_episodes": 10}
    learning_check.check_report(state, "L0_0_minimal", "random", summary, r)
    r["worlds"][0]["action_counts"] = {"INTERACT": 10}
    with pytest.raises(ValueError, match="baseline"):
        learning_check.check_report(state, "L0_0_minimal", "random", summary, r)
