"""A stop inside an episode, requested or a hard kill, leaves exactly the committed boundary."""

import multiprocessing
import os
import signal
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader

from tests.test_townlet.helpers.config_builder import PRIMARY_LEVEL_NAME
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.database import DemoDatabase
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.episode_accounting import read_episode_accounting
from townlet.training.load_modes import select_latest_checkpoint

EPISODES, HORIZON, LANES = 6, 12, 2
STOP_EPISODE, STOP_STEP = 2, 5


def _configure(data):
    data["run"]["identity"]["worlds"] = LANES
    data["curriculum"]["episode"]["time_limit"] = HORIZON
    data["learner"]["update"]["train_frequency"] = 2
    data["run"]["envelope"]["checkpoint_interval"] = 100
    data["learner"]["replay"]["batch_size"] = 4
    data["learner"]["replay"]["min_size"] = 4


def _configure_checkpoint_each_episode(data):
    _configure(data)
    data["run"]["envelope"]["checkpoint_interval"] = 1


# Written once per process start or stop, not per episode.
RUN_LIFECYCLE_TAGS = {"Training/Effective_Settings/text_summary", "Owned/Terminal_Status/text_summary"}


def _event_points(root: Path) -> Counter:
    """Every (tag, step) in the raw training event files; hyperparameter runs live in subdirectories."""
    files = sorted(root.rglob("events.out.tfevents.*"))
    event_directory = min((file.parent for file in files), key=lambda directory: len(directory.parts))
    points: Counter = Counter()
    for file in files:
        if file.parent == event_directory:
            for event in EventFileLoader(str(file)).Load():
                points.update(
                    (value.tag, event.step)
                    for value in event.summary.value
                    if value.tag not in RUN_LIFECYCLE_TAGS and not value.tag.startswith("_hparams_/") and "/" in value.tag
                )
    return points


def _repeated_points(root: Path) -> dict:
    """Every (tag, step) written more than once across all raw event files and tags, hyperparameters included."""
    points = Counter(
        (value.tag, event.step)
        for file in root.rglob("events.out.tfevents.*")
        for event in EventFileLoader(str(file)).Load()
        for value in event.summary.value
    )
    return {point: count for point, count in points.items() if count != 1}


def _kill_inside_episode(pack: Path, root: Path, episode: int, step_index: int, threads: int) -> None:
    """Child process: SIGKILL itself inside an open episode, with everything written so far on disk."""
    torch.set_num_threads(threads)  # float results follow the thread count; match the parent's
    step = VectorizedPopulation.step_population
    with _runner(pack, root) as runner:
        calls = {"episode": None, "step": 0}

        def kill_inside_episode(population, env):
            if calls["episode"] != runner.current_episode:
                calls["episode"], calls["step"] = runner.current_episode, 0
            if (calls["episode"], calls["step"]) == (episode, step_index):
                runner.tb_logger.flush()
                os.kill(os.getpid(), signal.SIGKILL)
            calls["step"] += 1
            return step(population, env)

        VectorizedPopulation.step_population = kill_inside_episode
        runner.run()


def _runner(pack: Path, root: Path) -> DemoRunner:
    return DemoRunner(
        config_dir=pack,
        db_path=root / "demo.db",
        checkpoint_dir=root / "checkpoints",
        world_roster=WorldRosterDeclaration(tuple(f"stop-world-{lane}" for lane in range(LANES))),
        level_name=PRIMARY_LEVEL_NAME,
        max_episodes=EPISODES,
    )


def _stopped_rows(db_path: Path) -> list[tuple]:
    with closing(sqlite3.connect(db_path)) as connection:
        return connection.execute("select episode_id, completion_reason from episodes order by episode_id").fetchall()


def _training_status(db_path: Path) -> str | None:
    with closing(DemoDatabase(db_path)) as db:
        return db.get_system_state("training_status")


def _same(left, right, path="checkpoint") -> None:
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and left.dtype == right.dtype and left.shape == right.shape, path
        assert torch.equal(left, right) or bool(((left == right) | (left.isnan() & right.isnan())).all()), path
    elif isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray) and left.dtype == right.dtype and np.array_equal(left, right), path
    elif isinstance(left, dict):
        assert isinstance(right, dict) and left.keys() == right.keys(), path
        for key in left:
            _same(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            _same(a, b, f"{path}[{index}]")
    else:
        assert left == right or (left != left and right != right), path


def _learning_state(runner: DemoRunner) -> dict:
    checkpoint = runner._last_native_checkpoint
    population = checkpoint["population_state"]
    return {
        "curriculum": checkpoint["curriculum_state"],
        "epsilon": checkpoint["epsilon"],
        "live_steps": checkpoint["completed_live_agent_steps"],
        "clocks": population["clock_ledger"],
        "q_network": population["q_network"],
        "optimizer": population["optimizer"],
        "exploration": population["exploration_state"],
        "replay": population["replay_buffer"],
        "vfs_random": checkpoint["vfs_random_state"],
    }


def test_episode_rows_record_the_stage_and_epsilon_the_episode_was_played_at(tmp_path, config_pack_factory):
    pack = config_pack_factory(modifier=_configure)
    with _runner(pack, tmp_path) as runner:
        runner.run()
        policy = runner.compiled.exploration_policy_for_level(runner.level_name)
    with closing(sqlite3.connect(tmp_path / "demo.db")) as connection:
        rows = connection.execute("select survival_time, curriculum_stage, epsilon from episodes order by episode_id").fetchall()
    assert all(survival == HORIZON for survival, _, _ in rows)
    assert [stage for _, stage, _ in rows] == [0] * EPISODES
    assert [epsilon for _, _, epsilon in rows] == pytest.approx([policy.epsilon_start * policy.epsilon_decay**n for n in range(EPISODES)])
    assert rows[0][2] == policy.epsilon_start


def test_per_episode_state_does_not_grow_with_episodes_run(tmp_path, config_pack_factory):
    pack = config_pack_factory(modifier=_configure)
    with _runner(pack, tmp_path) as runner:
        runner.run()
        population = runner.population
        assert population.clock_ledger.completed_batch_episodes == EPISODES
        checkpoint = runner._last_native_checkpoint
    # Receipts cover the latest committed batch only, in memory and in the checkpoint.
    assert set(population._published_events) == {(EPISODES - 1, lane) for lane in range(LANES)}
    assert population._published_outcome_fingerprints.keys() == population._committed_outcomes.keys() == population._published_events.keys()
    assert population._committed_batches == population._begun_batch_ids == set(population._batch_participants) == {EPISODES - 1}
    world = checkpoint["native_boundary"]["world_state"]
    assert [binding["batch_episode"] for binding in world["accepted_bindings"]] == [EPISODES - 1]
    completion = checkpoint["curriculum_state"]["completion"]
    assert [row["identity"] for row in completion["last_commit"]] == [(EPISODES - 1, lane) for lane in range(LANES)]
    assert set(completion) == {"generation", "lanes", "last_commit", "metrics"}


def test_shutdown_then_resume_equals_the_uninterrupted_run(tmp_path, config_pack_factory, monkeypatch: pytest.MonkeyPatch):
    pack = config_pack_factory(modifier=_configure)

    with _runner(pack, tmp_path / "whole") as whole:
        whole.run()
        assert whole._terminal_status == "completed"
        expected_state = _learning_state(whole)
    expected_rows = read_episode_accounting(tmp_path / "whole")
    assert [row.episode_id for row in expected_rows] == list(range(EPISODES))

    step = VectorizedPopulation.step_population
    with _runner(pack, tmp_path / "cut") as stopped:
        calls = {"episode": None, "step": 0}

        def stop_inside_episode(population, env):
            if calls["episode"] != stopped.current_episode:
                calls["episode"], calls["step"] = stopped.current_episode, 0
            if (calls["episode"], calls["step"]) == (STOP_EPISODE, STOP_STEP):
                stopped.should_shutdown = True  # what the SIGTERM handler does
            calls["step"] += 1
            return step(population, env)

        monkeypatch.setattr(VectorizedPopulation, "step_population", stop_inside_episode)
        stopped.run()
        monkeypatch.setattr(VectorizedPopulation, "step_population", step)
        assert stopped._terminal_status == "interrupted"
        assert stopped.current_episode == STOP_EPISODE
        assert stopped.population.clock_ledger.completed_batch_episodes == STOP_EPISODE
        published = select_latest_checkpoint(stopped.checkpoint_dir, run_id=stopped.training_run.run_id)
        assert published is not None and published.next_episode == STOP_EPISODE

    # The discarded episode reaches no sink: the root database holds only the committed episodes.
    assert [row[0] for row in _stopped_rows(tmp_path / "cut" / "demo.db")] == list(range(STOP_EPISODE))
    assert _training_status(tmp_path / "cut" / "demo.db") == "interrupted"

    with _runner(pack, tmp_path / "cut") as resumed:
        resumed.run()
        assert resumed._terminal_status == "completed"
        assert resumed.db.db_path == tmp_path / "cut" / "demo.db"
        resumed_state = _learning_state(resumed)

    # The resume continues in place: no new output generation, and the root database completes.
    assert not (tmp_path / "cut" / "demo.db.output-history").exists()
    assert _training_status(tmp_path / "cut" / "demo.db") == "completed"
    assert _stopped_rows(tmp_path / "cut" / "demo.db") == _stopped_rows(tmp_path / "whole" / "demo.db")
    # The discarded episode's per-step points never reached the event files, so none is duplicated.
    points = _event_points(tmp_path / "cut")
    assert points == _event_points(tmp_path / "whole") and set(points.values()) == {1}
    assert _repeated_points(tmp_path / "cut") == {}
    assert any(tag.endswith("Rewards/Extrinsic_Mean") for tag, _ in points)
    assert read_episode_accounting(tmp_path / "cut") == expected_rows
    _same(resumed_state, expected_state)


@pytest.mark.parametrize("episode", [0, 2])
def test_hard_kill_inside_an_episode_resumes_as_the_uninterrupted_run(tmp_path, config_pack_factory, episode):
    pack = config_pack_factory(modifier=_configure_checkpoint_each_episode)
    with _runner(pack, tmp_path / "whole") as whole:
        whole.run()
        assert whole._terminal_status == "completed"
        expected_state = _learning_state(whole)

    child = multiprocessing.get_context("spawn").Process(
        target=_kill_inside_episode, args=(pack, tmp_path / "cut", episode, STOP_STEP, torch.get_num_threads())
    )
    child.start()
    child.join(600)
    assert child.exitcode == -signal.SIGKILL
    # Leave the crashed SQLite family unopened until the runner admits it.
    assert (tmp_path / "cut" / "demo.db-wal").exists()
    assert all(step < episode * HORIZON for tag, step in _event_points(tmp_path / "cut") if "Rewards/" in tag)

    with _runner(pack, tmp_path / "cut") as resumed:
        resumed.run()
        assert resumed._terminal_status == "completed"
        assert resumed.db.db_path == tmp_path / "cut" / "demo.db"
        resumed_state = _learning_state(resumed)

    assert not (tmp_path / "cut" / "demo.db.output-history").exists()
    points = _event_points(tmp_path / "cut")
    assert points == _event_points(tmp_path / "whole") and set(points.values()) == {1}
    assert _repeated_points(tmp_path / "cut") == {}
    assert read_episode_accounting(tmp_path / "cut") == read_episode_accounting(tmp_path / "whole")
    _same(resumed_state, expected_state)


def test_discard_reports_the_published_boundary_counters(tmp_path, config_pack_factory, monkeypatch: pytest.MonkeyPatch):
    pack = config_pack_factory(modifier=_configure)
    budget = EPISODES * HORIZON * LANES
    step = VectorizedPopulation.step_population
    final_metrics = []
    with DemoRunner(
        config_dir=pack,
        db_path=tmp_path / "demo.db",
        checkpoint_dir=tmp_path / "checkpoints",
        world_roster=WorldRosterDeclaration(tuple(f"stop-world-{lane}" for lane in range(LANES))),
        level_name=PRIMARY_LEVEL_NAME,
        max_episodes=EPISODES,
        max_environment_steps=budget,
    ) as stopped:
        calls = {"episode": None, "step": 0}

        def stop_inside_episode(population, env):
            if calls["episode"] != stopped.current_episode:
                calls["episode"], calls["step"] = stopped.current_episode, 0
            if (calls["episode"], calls["step"]) == (STOP_EPISODE, STOP_STEP):
                stopped.should_shutdown = True
            calls["step"] += 1
            return step(population, env)

        monkeypatch.setattr(VectorizedPopulation, "step_population", stop_inside_episode)
        open_outputs = stopped._open_training_outputs

        def observe_outputs():
            open_outputs()
            log = stopped.tb_logger.log_in_stream_hparams
            monkeypatch.setattr(
                stopped.tb_logger,
                "log_in_stream_hparams",
                lambda *, hparams, metrics, step: (final_metrics.append(metrics), log(hparams=hparams, metrics=metrics, step=step)),
            )

        monkeypatch.setattr(stopped, "_open_training_outputs", observe_outputs)
        stopped.run()
        published = stopped._last_native_checkpoint
        assert stopped.population.total_steps > published["population_state"]["total_steps"]  # the cut episode did step

    committed = STOP_EPISODE * HORIZON * LANES
    assert published["completed_live_agent_steps"] == committed
    with closing(DemoDatabase(tmp_path / "demo.db")) as db:
        assert db.get_system_state("environment_step_budget_realized") == str(committed)
        assert db.get_system_state("environment_step_budget_shortfall") == str(budget - committed)
    ledger = published["population_state"]["clock_ledger"]
    assert final_metrics[-1] == {
        "final_episode": STOP_EPISODE,
        "total_training_steps": published["population_state"]["total_steps"],
        **ledger,
    }
