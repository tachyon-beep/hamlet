"""The learning check uses the real training boundary and the stock evaluator for all policies."""

import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
import yaml

from scripts.learning_check import eval_worker, run, train_worker
from tests.test_townlet.helpers.group_declarations import agent_members
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.checkpoint_utils import load_checkpoint_publication

LEVEL = "L0_0_minimal"


@pytest.fixture
def short_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack = tmp_path / "pack"
    run.prepare_pack(Path(__file__).resolve().parents[3], pack, LEVEL, 84, "L0_5_dual_resource")
    variables = pack / "groups.yaml"
    declarations = yaml.safe_load(variables.read_text())
    energy = next(row for row in agent_members(declarations) if row["id"] == "energy")
    energy["initial_value"] = 0.215
    variables.write_text(yaml.safe_dump(declarations))
    level = pack / "levels" / LEVEL / "level.yaml"
    settings = yaml.safe_load(level.read_text())
    settings["level"]["episode"]["time_limit"] = 3
    level.write_text(yaml.safe_dump(settings))
    learner = level.with_name("learner.yaml")
    training = yaml.safe_load(learner.read_text())
    training["learner"]["replay"].update(min_size=8, batch_size=8, capacity=64)
    training["learner"]["update"]["train_frequency"] = 1
    learner.write_text(yaml.safe_dump(training))
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_worker.py", "--pack", str(pack), "--level", LEVEL, "--episodes", "5", "--max-world-steps", "36", "--out", "train"],
    )
    return pack


def test_budget_stops_before_indivisible_tick_and_all_policies_use_that_checkpoint(short_run, monkeypatch):
    assert train_worker.main() == 0
    summary = json.loads(Path("train/train_summary.json").read_text())
    assert summary["status"] == "completed"
    assert summary["world_steps"] == 32
    assert summary["optimizer_updates"] > 0
    assert summary["episodes_done"] == 2
    checkpoint = Path(summary["final_checkpoint"])
    for policy in ("trained", "random", "wait"):
        output = Path(f"eval_{policy}.json")
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "eval_worker.py",
                "--pack",
                str(short_run),
                "--level",
                LEVEL,
                "--checkpoint",
                str(checkpoint),
                "--episodes",
                "2",
                "--policy",
                policy,
                "--out",
                str(output),
            ],
        )
        assert eval_worker.main() == 0
        report = json.loads(output.read_text())
        observation = report.pop("behaviour")
        assert observation["totals"]["steps"] == 12
        assert observation["illegal_actions"] == 0
        if policy == "wait":
            # WAIT enters the three ticks at 0.215, 0.205 and 0.195, ending at 0.185.
            assert [row["low_steps"] for row in observation["rows"]] == [1, 1, 1, 1]
            assert observation["low_exposure"] == pytest.approx(1 / 3)
        assert report["policy"]["checkpoint"]["sha256"] == summary["checkpoint_sha256"]
        assert report["policy"]["checkpoint"]["next_episode"] == 2
        assert report["run"]["world_ids"] == ["eval0", "eval1"]
        assert run.seed_metrics({**report, "behaviour": observation})["episode_length"] == 3
        native = evaluate_policy(
            config=short_run,
            level=LEVEL,
            checkpoint=checkpoint,
            episodes=2,
            overrides={},
            baseline=None if policy == "trained" else policy,
        )
        assert report == native


def test_interruption_preserves_the_last_commit_without_marking_training_complete(short_run, monkeypatch):
    original_run = DemoRunner._run_training
    step = VectorizedPopulation.step_population

    def interrupt_during_second_batch(runner):
        def stop(population, env):
            result = step(population, env)
            if runner.current_episode == 1:
                runner.should_shutdown = True
            return result

        monkeypatch.setattr(VectorizedPopulation, "step_population", stop)
        original_run(runner)

    monkeypatch.setattr(DemoRunner, "_run_training", interrupt_during_second_batch)
    assert train_worker.main() != 0
    assert not Path("train/train_summary.json").exists()
    receipt = json.loads(Path("train/interrupted.json").read_text())
    assert receipt["status"] == "interrupted"
    assert receipt["episodes_done"] == 1 and receipt["world_steps"] == 24
    ref, payload = load_checkpoint_publication(
        Path(receipt["final_checkpoint"]),
        source_run_id=receipt["source_run_id"],
        requested_mode="inference",
    )
    assert ref.next_episode == 1 and ref.sha256 == receipt["checkpoint_sha256"]
    assert payload["completed_live_agent_steps"] == 24


def test_worker_keeps_the_output_exclusive_if_the_orchestrator_dies(tmp_path):
    # A real child waits on our pipe even after its parent dies. Run the same
    # subprocess launcher used by both kinds of worker without starting training.
    worker = tmp_path / "probe.py"
    worker.write_text(
        "import select, sys\n"
        "from pathlib import Path\n"
        "Path('ready').touch()\n"
        "if select.select([sys.stdin], [], [], 15)[0]: sys.stdin.read(1)\n"
        "Path('finished').touch()\n"
    )
    launch = (
        "from scripts.learning_check import run\n"
        "def probe(args):\n"
        "    run.worker(args, str(args.out / 'probe.py'), [], args.out / 'probe.log', 20, '')\n"
        "run.execute = probe\n"
        "run.main()\n"
    )
    with (
        subprocess.Popen(
            [sys.executable, "-c", launch, "--repo", ".", "--out", str(tmp_path)],
            cwd=Path(__file__).resolve().parents[3],
            stdin=subprocess.PIPE,
        ) as parent,
        (tmp_path / ".study.lock").open("a") as attempted_restart,
    ):
        try:
            deadline = time.monotonic() + 10
            while not (tmp_path / "ready").exists():
                assert parent.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
            parent.kill()
            parent.wait(timeout=10)
            with pytest.raises(BlockingIOError):
                fcntl.flock(attempted_restart, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            assert parent.stdin is not None
            parent.stdin.close()  # release the probe even when the assertion failed
        deadline = time.monotonic() + 10
        while True:
            try:
                fcntl.flock(attempted_restart, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                assert time.monotonic() < deadline
                time.sleep(0.01)
        assert (tmp_path / "finished").exists()


@pytest.mark.parametrize(
    ("episodes", "budget", "reason"),
    [
        (5, 36, "budget_already_exhausted"),
        (6, 36, "budget_already_exhausted"),
        (5, 32, "budget_already_exhausted"),
        (2, 40, "episode_limit_already_reached"),
    ],
)
def test_repeating_a_completed_budget_reuses_saved_training_without_claiming_new_work(short_run, episodes, budget, reason):
    assert train_worker.main() == 0
    output = Path("train/train_summary.json")
    first = json.loads(output.read_text())
    sys.argv[sys.argv.index("--episodes") + 1] = str(episodes)
    sys.argv[sys.argv.index("--max-world-steps") + 1] = str(budget)
    assert train_worker.main() == 0
    again = json.loads(output.read_text())
    run.verify_training(again, LEVEL, 84, episodes, budget, full=False)
    assert again["receipt"]["stop_reason"] == reason
    assert again["receipt"]["retained"]["eligible_transitions"] == 0
    assert again["training_view"] == first["training_view"]
    assert again["checkpoint_training"] == first["checkpoint_training"]
    assert again["world_steps_per_second"] == 0
    again["receipt"]["retained"]["eligible_transitions"] = 1
    with pytest.raises(ValueError):
        run.verify_training(again, LEVEL, 84, episodes, budget, full=False)


def test_changed_request_without_a_fitting_tick_records_no_work_and_preserves_publication(short_run):
    assert train_worker.main() == 0
    output = Path("train/train_summary.json")
    first = json.loads(output.read_text())
    budget = sys.argv.index("--max-world-steps") + 1
    sys.argv[budget] = "37"
    for _ in range(2):
        assert train_worker.main() == 2
        assert json.loads(output.read_text()) == first
        report = json.loads(Path("train/no_work.json").read_text())
        assert report["status"] == "no_work" and report["receipt"]["stop_reason"] == "no_fitting_tick"
        assert report["checkpoint_training"] == first["checkpoint_training"]
        assert report["world_steps_per_second"] == 0
        with pytest.raises(ValueError):
            run.verify_training(report, LEVEL, 84, 5, 37, full=False)
    sys.argv[budget] = "36"
    assert train_worker.main() == 0
    restored = json.loads(output.read_text())
    assert restored["checkpoint_training"] == first["checkpoint_training"]
    run.verify_training(restored, LEVEL, 84, 5, 36, full=False)


def test_read_only_inspection_of_a_completed_run_cannot_count_as_training(short_run):
    assert train_worker.main() == 0
    output = Path("train/train_summary.json")
    first = json.loads(output.read_text())
    sys.argv[sys.argv.index("--episodes") + 1] = "0"
    assert train_worker.main() == 0
    inspection = json.loads(Path("train/inspection.json").read_text())
    assert inspection["receipt"]["stop_reason"] == "inspection"
    assert inspection["checkpoint_training"] == first["checkpoint_training"]
    assert json.loads(output.read_text()) == first
    with pytest.raises(ValueError):
        run.verify_training(inspection, LEVEL, 84, 0, 36, full=False)
