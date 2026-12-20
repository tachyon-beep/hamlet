"""A stop inside an episode, requested or a hard kill, leaves exactly the committed boundary."""

import json
import multiprocessing
import os
import signal
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import pytest
import torch
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader

from tests.test_townlet.helpers.accounting import read_accounting_rows
from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.helpers.config_builder import TEST_LEVEL_NAME
from townlet.demo.database import DemoDatabase
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.load_modes import select_latest_checkpoint

EPISODES, HORIZON, LANES = 6, 12, 2
STOP_EPISODE, STOP_STEP = 2, 5


def _configure(data):
    data["run"]["identity"]["worlds"] = LANES
    data["level"]["episode"]["time_limit"] = HORIZON
    data["learner"]["update"]["train_frequency"] = 2
    data["run"]["envelope"]["checkpoint_interval"] = 100
    data["learner"]["replay"]["batch_size"] = 4
    data["learner"]["replay"]["min_size"] = 4


def _configure_checkpoint_each_episode(data):
    _configure(data)
    data["run"]["envelope"]["checkpoint_interval"] = 1


# Written once per process start or stop, not per episode.
RUN_LIFECYCLE_TAGS = {
    "Training/Effective_Settings/text_summary",
    "Training/Launch_Overrides/text_summary",
    "Owned/Terminal_Status/text_summary",
}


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
        level_name=TEST_LEVEL_NAME,
        max_episodes=EPISODES,
    )


def _stopped_rows(db_path: Path) -> list[tuple]:
    with closing(sqlite3.connect(db_path)) as connection:
        return connection.execute("select episode_id, completion_reason from episodes order by episode_id").fetchall()


def _training_status(db_path: Path) -> str | None:
    with closing(DemoDatabase(db_path)) as db:
        return db.get_system_state("training_status")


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
        rows = connection.execute("select live_transitions, curriculum_stage, epsilon from episodes order by episode_id").fetchall()
    assert all(live == HORIZON for live, _, _ in rows)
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
    expected_rows = read_accounting_rows(tmp_path / "whole")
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
    assert any(tag.startswith("Drive/Extrinsic/") for tag, _ in points)
    assert read_accounting_rows(tmp_path / "cut") == expected_rows
    assert_checkpoint_equal(resumed_state, expected_state)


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
    assert all(step < episode for tag, step in _event_points(tmp_path / "cut") if tag.startswith("Drive/"))

    with _runner(pack, tmp_path / "cut") as resumed:
        resumed.run()
        assert resumed._terminal_status == "completed"
        assert resumed.db.db_path == tmp_path / "cut" / "demo.db"
        resumed_state = _learning_state(resumed)

    assert not (tmp_path / "cut" / "demo.db.output-history").exists()
    points = _event_points(tmp_path / "cut")
    assert points == _event_points(tmp_path / "whole") and set(points.values()) == {1}
    assert _repeated_points(tmp_path / "cut") == {}
    assert read_accounting_rows(tmp_path / "cut") == read_accounting_rows(tmp_path / "whole")
    assert_checkpoint_equal(resumed_state, expected_state)


def test_discard_reports_the_published_boundary_counters(tmp_path, config_pack_factory, monkeypatch: pytest.MonkeyPatch):
    pack = config_pack_factory(modifier=_configure)
    budget = EPISODES * HORIZON * LANES
    step = VectorizedPopulation.step_population
    final_metrics = []
    with DemoRunner(
        config_dir=pack,
        db_path=tmp_path / "demo.db",
        checkpoint_dir=tmp_path / "checkpoints",
        level_name=TEST_LEVEL_NAME,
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


def _transaction_runner(pack: Path, root: Path, *, budget: int | None = None) -> DemoRunner:
    return DemoRunner(pack, root / "demo.db", root / "checkpoints", level_name="L0", max_environment_steps=budget)


def _recordings(runner):
    with closing(DemoDatabase(runner.db_path)) as database:
        rows = database.list_scoped_recordings(run_id=runner.training_run.run_id, lane=0)
    assert all((runner.recordings_root / row["file_path"]).exists() for row in rows)
    return sorted((row["episode_id"], row["frame_count"], row["completion_reason"]) for row in rows)


def test_shutdown_after_transaction_62_differs_from_a_deliberate_budget_cut_and_resumes_exactly(tmp_path, monkeypatch):
    from tests.test_townlet.helpers.transactions import transaction_pack

    pack = transaction_pack(tmp_path / "pack", record=True)
    with _transaction_runner(pack, tmp_path / "whole") as whole:
        whole.run()
    expected = whole.result
    assert (expected.lifetime.eligible_transitions, expected.lifetime.optimizer_updates) == (96, 24)

    step = VectorizedPopulation.step_population
    with _transaction_runner(pack, tmp_path / "stopped") as stopped, monkeypatch.context() as patch:

        def shutdown(population, env):
            result = step(population, env)
            if population.clock_ledger.eligible_transitions == 62:
                stopped.should_shutdown = True
            return result

        patch.setattr(VectorizedPopulation, "step_population", shutdown)
        stopped.run()
    interrupted = stopped.result
    assert interrupted.stop_reason == "shutdown" and interrupted.interruptions == 1
    assert (interrupted.attempted.eligible_transitions, interrupted.attempted.optimizer_updates) == (62, 15)
    assert (interrupted.retained.eligible_transitions, interrupted.retained.optimizer_updates) == (32, 8)
    assert interrupted.replay_rows == 32
    assert _stopped_rows(stopped.db_path) == [(0, "cap")]
    assert _recordings(stopped) == [(0, 32, "cap")]
    assert sum(r.status == "discarded" for r in stopped.recorder.writer.receipts) == 30
    with _transaction_runner(pack, tmp_path / "stopped") as resumed:
        resumed.run()
    assert resumed.result.starting == interrupted.lifetime
    assert resumed.result.lifetime == expected.lifetime and resumed.result.interruptions == 1
    assert_checkpoint_equal(_learning_state(resumed), _learning_state(whole))
    assert _recordings(resumed) == _recordings(whole) == [(i, 32, "cap") for i in range(3)]

    with _transaction_runner(pack, tmp_path / "budget", budget=62) as short:
        short.run()
    cut = short.result
    assert cut.stop_reason == "budget_cut" and cut.budget_cuts == 1 and cut.interruptions == 0
    assert (cut.retained.eligible_transitions, cut.retained.optimizer_updates) == (62, 15)
    assert cut.replay_rows == 62 and cut.retained == cut.attempted
    assert _stopped_rows(short.db_path) == [(0, "cap"), (1, "budget")]
    assert _recordings(short) == [(0, 32, "cap"), (1, 30, "budget")]
    with closing(DemoDatabase(short.db_path)) as database:
        cut_batch = json.loads(database.get_system_state("townlet.owned-batch:1"))
    assert cut_batch["lanes"][0]["measures"]["fatigue_end"] is None


@pytest.mark.parametrize(
    ("operation", "details"),
    [
        ("product", ("value * weight", "extrinsic[0].value", "extrinsic[0].weight", "1.0e30")),
        ("addition", ("previous + contribution", "extrinsic[1].value", "3.0e38", "previous=", "contribution=")),
        ("combined", ("(extrinsic + intrinsic) + shaping", "extrinsic[0].value", "shaping[0].value")),
        (
            "potential",
            (
                "gamma * successor - entry",
                "shaping[0].value",
                "position_in_stream",
                "algorithm.gamma",
                "gamma=0.99",
                "entry=-",
                "successor=",
            ),
        ),
    ],
)
def test_reward_arithmetic_overflow_names_the_authored_operands(tmp_path, operation, details):
    import traceback

    import yaml

    from tests.test_townlet.helpers.transactions import transaction_pack
    from townlet.environment.reward_ledger import NonFiniteRewardError

    pack = transaction_pack(tmp_path / "pack", fault=64)
    controls = pack / "learning.yaml"
    learning = yaml.safe_load(controls.read_text())
    drive = learning["drive"]
    term = drive["extrinsic"][0]
    if operation == "product":
        term.update(value="1.0e30", weight="1.0e30")
    elif operation == "addition":
        term["value"] = "3.0e38"
        drive["extrinsic"].append(dict(term, id="bonus"))
    elif operation == "combined":
        term["value"] = "3.0e38"
        drive["shaping"].append(dict(term, id="bonus"))
        drive["delivery"] = "min(5.0, combined)"
    else:
        drive["shaping"] = [{"kind": "potential", "id": "difference", "value": "where(position_in_stream > 0.0, 3.0e38, -3.0e38)"}]
    controls.write_text(yaml.safe_dump(learning, sort_keys=False))

    with _transaction_runner(pack, tmp_path / "run") as runner:
        with pytest.raises(NonFiniteRewardError) as caught:
            runner.run()
    receipt = runner.result
    assert receipt.status == "failed" and receipt.lifetime.eligible_transitions == 0
    assert receipt.checkpoint is None and receipt.replay_rows == 0
    trace = "".join(traceback.format_exception(caught.value))
    for part in ("world=w0", "tick=0", "phase=reward", "learning.yaml:", "safe save=none", *details):
        assert part in trace


@pytest.mark.parametrize("progress_measure", [None, "final_rate"])
def test_cap_measurement_fault_identifies_the_closing_tick_and_discards_the_batch(tmp_path, progress_measure):
    import traceback

    import yaml

    from tests.test_townlet.helpers.transactions import transaction_pack
    from townlet.world.expression.domain import ExpressionDomainError

    pack = transaction_pack(tmp_path / "pack", fault=64, record=True)
    settings = pack / "levels/L0/level.yaml"
    level = yaml.safe_load(settings.read_text())
    level["level"]["progress_measure"] = progress_measure
    settings.write_text(yaml.safe_dump(level, sort_keys=False))
    controls = pack / "learning.yaml"
    learning = yaml.safe_load(controls.read_text())
    term = learning["drive"]["extrinsic"][0]
    learning["measures"]["final_rate"] = dict(learning["measures"]["fatigue_end"], source={"expression": term["value"], "stat": "final"})
    term["value"] = "1.0"
    controls.write_text(yaml.safe_dump(learning, sort_keys=False))

    with _transaction_runner(pack, tmp_path / "run") as runner:
        with pytest.raises(ExpressionDomainError) as caught:
            runner.run()
    receipt = runner.result
    assert receipt.status == "failed" and receipt.attempted.eligible_transitions == 64
    assert receipt.lifetime.eligible_transitions == receipt.replay_rows == 32
    assert _stopped_rows(runner.db_path) == [(0, "cap")]
    assert _recordings(runner) == [(0, 32, "cap")]
    trace = "".join(traceback.format_exception(caught.value))
    for part in (
        "world=w0",
        f"actor={runner.population.agent_ids[0]}",
        "episode=2",
        "batch=1",
        "tick=31",
        "phase=measurement",
        "final_rate.source.expression",
        "learning.yaml:",
        "position_in_stream=64.0",
        "denominator=0.0",
        receipt.checkpoint["path"],
        "transitions=32",
    ):
        assert part in trace


def test_reward_fault_at_transaction_63_identifies_only_the_last_safe_save_and_repeats(tmp_path):
    import traceback

    from tests.test_townlet.helpers.transactions import transaction_pack
    from townlet.environment.reward_ledger import NonFiniteRewardError
    from townlet.training.checkpoint_utils import load_checkpoint_publication
    from townlet.world.expression.domain import ExpressionDomainError

    pack = transaction_pack(tmp_path / "pack", fault=63, record=True)
    root = tmp_path / "run"
    safe = None
    for launch in range(2):
        with _transaction_runner(pack, root) as runner:
            with pytest.raises(NonFiniteRewardError) as caught:
                runner.run()
        receipt = runner.result
        assert receipt.status == "failed" and receipt.stop_reason == "failure"
        assert receipt.lifetime.eligible_transitions == 32 and receipt.lifetime.optimizer_updates == 8
        assert receipt.attempted.eligible_transitions == (62 if launch == 0 else 30)
        assert receipt.retained.eligible_transitions == (32 if launch == 0 else 0)
        assert receipt.replay_rows == 32 and receipt.checkpoint is not None
        if safe is not None:
            assert safe == receipt.checkpoint
        safe = receipt.checkpoint
        ref, payload = load_checkpoint_publication(Path(safe["path"]), source_run_id=receipt.run_id, requested_mode="inference")
        assert ref.sha256 == safe["sha256"] and payload["population_state"]["replay_buffer"]["size"] == 32
        assert _stopped_rows(runner.db_path) == [(0, "cap")]
        assert _recordings(runner) == [(0, 32, "cap")]
        assert _training_status(runner.db_path) == "failed"
        assert isinstance(caught.value.__cause__, ExpressionDomainError)
        trace = "".join(traceback.format_exception(caught.value))
        for part in (
            receipt.run_id,
            "level=L0",
            "world=w0",
            f"actor={runner.population.agent_ids[0]}",
            "episode=2",
            "batch=1",
            "tick=30",
            "phase=reward",
            "alert_value",
            "learning.yaml:",
            "1.0 / (63.0 - position_in_stream)",
            "position_in_stream=63.0",
            "denominator=0.0",
            "in check_live",
            "safe save",
            safe["path"],
            "transitions=32",
        ):
            assert part in trace
        assert "denominator" not in str(receipt.to_dict())

    # A fix changes the reward identity. It belongs in its own run.
    assert safe is not None
    checkpoint = Path(safe["path"])
    before = checkpoint.read_bytes(), checkpoint.with_suffix(".pt.sha256").read_bytes(), runner.db_path.read_bytes()
    repaired = transaction_pack(tmp_path / "repaired", fault=163, record=True)
    with pytest.raises(ValueError, match="drive_hash|identity|rewards"):
        with _transaction_runner(repaired, root) as refused:
            refused.run()
    assert before == (checkpoint.read_bytes(), checkpoint.with_suffix(".pt.sha256").read_bytes(), runner.db_path.read_bytes())


def test_vfs_sampled_operand_is_explained_without_advancing_the_stream_again(tmp_path, monkeypatch):
    import traceback

    import yaml

    from tests.test_townlet.helpers.transactions import transaction_pack
    from townlet.vfs.random_draws import DrawStream
    from townlet.world.expression.domain import ExpressionDomainError

    pack = transaction_pack(tmp_path / "pack")
    path = pack / "world.yaml"
    world = yaml.safe_load(path.read_text())
    expression = "uniform(0.0, 1.0) / (amount - 60.0)"
    world["rules"]["rules"][0]["writes"][0]["expression"] = expression
    path.write_text(yaml.safe_dump(world, sort_keys=False))
    samples = []
    uniform = DrawStream.uniform

    def record(stream, *args):
        value = uniform(stream, *args)
        samples.append(value.item())
        return value

    with _transaction_runner(pack, tmp_path / "run") as runner:
        monkeypatch.setattr(DrawStream, "uniform", record)
        with pytest.raises(ExpressionDomainError) as caught:
            runner.run()
    trace = "".join(traceback.format_exception(caught.value))
    assert len(samples) == 1
    for part in (
        "next_transaction",
        "world.yaml:",
        expression,
        f"uniform={samples[0]}",
        "denominator=0.0",
        "world=w0",
        "phase=after_effects",
        "safe save=none",
    ):
        assert part in trace
    assert runner.result.status == "failed" and runner.result.checkpoint is None and runner.result.replay_rows == 0
    assert _stopped_rows(runner.db_path) == []


def test_unpublished_batch_is_only_an_attempt_even_after_a_successful_learner_update(tmp_path, monkeypatch):
    from tests.test_townlet.helpers.transactions import transaction_pack

    pack = transaction_pack(tmp_path / "pack", worlds=2)
    step = VectorizedPopulation.step_population
    original = RuntimeError("stop between vector steps")

    def fail_at_five(population, env):
        if population.clock_ledger.vector_ticks == 4:
            raise original
        return step(population, env)

    monkeypatch.setattr(VectorizedPopulation, "step_population", fail_at_five)
    with _transaction_runner(pack, tmp_path / "run") as runner:
        with pytest.raises(RuntimeError) as caught:
            runner.run()
    assert caught.value is original
    attempt = runner.result
    assert (attempt.attempted.eligible_transitions, attempt.attempted.optimizer_updates) == (8, 1)
    assert attempt.checkpoint is None and attempt.replay_rows == 0
    assert attempt.retained.eligible_transitions == runner.completed_live_agent_steps == 0
    assert attempt.lifetime.optimizer_updates == 0 and attempt.lifetime.completed_batch_episodes == 0
    assert _stopped_rows(runner.db_path) == []
    assert select_latest_checkpoint(runner.checkpoint_dir, run_id=attempt.run_id) is None
    assert runner.population.runtime_registry.get_owned_batch(0) is None
    assert runner._last_native_checkpoint["population_state"]["replay_buffer"]["size"] == 0
    assert not _event_points(tmp_path / "run")
