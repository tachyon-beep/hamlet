"""Real CPU training across checkpoint publication, interruption and rewind."""

from __future__ import annotations

import multiprocessing
import os
import shutil
import signal
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event

from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.regressions.bac.test_learning_path import LEVEL, PACKS, _die_on_second_tick
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo import database
from townlet.demo.run_identity import training_event_directory
from townlet.demo.run_lock import run_writer_lock
from townlet.demo.runner import DemoRunner
from townlet.environment.reward_ledger import NonFiniteRewardError
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.checkpoint_utils import load_checkpoint_for_mode
from townlet.training.load_modes import checkpoint_path, run_directory, select_latest_checkpoint

FAMILIES = ("feedforward", "dueling", "recurrent", "token_set")
FINAL_EPISODE = 8
WORLDS = WorldRosterDeclaration(tuple(f"w{lane}" for lane in range(8)))


def _pack(tmp_path, family, *, recording=False, declared=20, interval=2):
    pack = tmp_path / "pack"
    shutil.copytree(PACKS / family, pack, ignore=shutil.ignore_patterns(".compiled"))
    level = pack / "levels" / LEVEL
    path = level / "run.yaml"
    doc = yaml.safe_load(path.read_text())
    run = doc["run"]
    run["identity"]["episodes"] = declared
    run["envelope"]["checkpoint_interval"] = interval
    if recording:
        run["envelope"]["recording"] = {
            "output_dir": "recordings",
            "max_queue_size": 1000,
            "lane": 0,
            "compression": "lz4",
            "criteria": {"periodic": {"interval": 1}},
        }
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    path = level / "learner.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["learner"]["algorithm"]["target_sync_updates"] = 3
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    path = level / "level.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["level"]["episode"]["time_limit"] = 48
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return pack


def _runner(pack, root, limit, *, store=None, **options):
    return DemoRunner(
        config_dir=pack,
        db_path=root / "demo.db",
        checkpoint_dir=root / "checkpoints" if store is None else store,
        level_name=LEVEL,
        max_episodes=limit,
        **options,
    )


def _run(pack, root, limit, **options):
    with _runner(pack, root, limit, **options) as runner:
        runner.run()
    return runner


def _latest(runner):
    ref = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
    assert ref is not None
    return ref


def _rows(runner):
    with closing(sqlite3.connect(runner.db_path)) as connection:
        cursor = connection.execute("SELECT * FROM episodes ORDER BY episode_id")
        timestamp = next(i for i, column in enumerate(cursor.description) if column[0] == "timestamp")
        return [row[:timestamp] + row[timestamp + 1 :] for row in cursor]


def _state(runner):
    ref = _latest(runner)
    checkpoint = load_checkpoint_for_mode(ref.path, source_run_id=ref.run_id, requested_mode="learned_fresh_episode")
    pop = checkpoint["population_state"]
    assert pop["clock_ledger"]["optimizer_updates"] > 0
    return {key: pop[key] for key in ("q_network", "target_network", "optimizer", "replay_buffer", "clock_ledger")}


def _kill_inside_episode(pack, root, episode, limit, threads):
    torch.set_num_threads(threads)
    step = VectorizedPopulation.step_population
    with _runner(pack, root, limit) as runner:
        ticks = 0

        def kill(population, env):
            nonlocal ticks
            if runner.current_episode == episode:
                ticks += 1
                if ticks == 3:
                    if runner.recorder is not None:
                        runner.recorder.queue.join()
                    runner.tb_logger.flush()
                    os.kill(os.getpid(), signal.SIGKILL)
            return step(population, env)

        VectorizedPopulation.step_population = kill
        runner.run()


# Wall-clock budget for a spawned child to import, train to its cut and SIGKILL itself. It is a
# hang guard, not a behavioural bound: under a loaded box the child legitimately needs more than
# two minutes, and join() then returned with the child still running (exitcode None).
CHILD_DEADLINE_SECONDS = 600


def _join_killed(child) -> None:
    child.join(CHILD_DEADLINE_SECONDS)
    assert child.exitcode is not None, f"child still running after {CHILD_DEADLINE_SECONDS}s"
    assert child.exitcode == -signal.SIGKILL


def _kill(pack, root, episode, limit):
    child = multiprocessing.get_context("spawn").Process(
        target=_kill_inside_episode, args=(pack, root, episode, limit, torch.get_num_threads())
    )
    child.start()
    try:
        _join_killed(child)
    finally:
        if child.is_alive():
            child.kill()
            child.join()
    assert (root / "demo.db-wal").is_file()


@pytest.mark.parametrize("family", FAMILIES)
def test_kill9_resume_equals_uninterrupted(tmp_path, family):
    pack = _pack(tmp_path, family)
    expected = _run(pack, tmp_path / "whole", FINAL_EPISODE)
    root = tmp_path / "cut"
    _kill(pack, root, episode=5, limit=FINAL_EPISODE)
    resumed = _run(pack, root, FINAL_EPISODE)
    assert resumed._loaded_model.checkpoint.next_episode == 4
    assert _rows(resumed) == _rows(expected)
    assert_checkpoint_equal(_state(resumed), _state(expected))
    assert not (root / "demo.db.output-history").exists()


@pytest.mark.parametrize("family", FAMILIES)
def test_stop_resume_equals_uninterrupted(tmp_path, monkeypatch, family):
    pack = _pack(tmp_path, family)
    expected = _run(pack, tmp_path / "whole", FINAL_EPISODE)
    root = tmp_path / "cut"
    stopped = _runner(pack, root, FINAL_EPISODE)
    step = VectorizedPopulation.step_population
    ticks = 0

    def stop(population, env):
        nonlocal ticks
        if stopped.current_episode == 5:
            ticks += 1
            if ticks == 3:
                stopped.should_shutdown = True
        return step(population, env)

    with monkeypatch.context() as patch, stopped:
        patch.setattr(VectorizedPopulation, "step_population", stop)
        stopped.run()
    assert stopped.current_episode == 5
    resumed = _run(pack, root, FINAL_EPISODE)
    assert resumed._loaded_model.checkpoint.next_episode == 5
    assert _rows(resumed) == _rows(expected)
    assert_checkpoint_equal(_state(resumed), _state(expected))


def test_nonfinite_reward_cannot_publish_the_open_episode(tmp_path, monkeypatch):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "cut"
    runner = _runner(pack, root, 5)
    step = VectorizedPopulation.step_population
    ticks = 0

    def fail(population, env):
        nonlocal ticks
        if runner.current_episode == 3:
            ticks += 1
            if ticks == 3:
                raise NonFiniteRewardError("injected non-finite reward")
        return step(population, env)

    with monkeypatch.context() as patch, runner:
        patch.setattr(VectorizedPopulation, "step_population", fail)
        with pytest.raises(NonFiniteRewardError, match="injected"):
            runner.run()
    assert _latest(runner).next_episode == 2
    resumed = _run(pack, root, 5)
    assert resumed._loaded_model.checkpoint.next_episode == 2
    assert [row[0] for row in _rows(resumed)] == list(range(5))


def _check_recordings_and_events(runner, *, episodes):
    run_id = runner.training_run.run_id
    root = run_directory(runner.checkpoint_dir, run_id) / "recordings"
    rows = database.read_scoped_recordings(runner.db_path, run_id=run_id, lane=0)
    assert [row["episode_id"] for row in rows] == list(range(episodes))
    assert all(not Path(row["file_path"]).is_absolute() for row in rows)
    assert {runner.recordings_root / row["file_path"] for row in rows} == set(root.rglob("episode_*.msgpack.lz4"))
    assert not list(root.rglob(".recording-*"))
    event_dir = training_event_directory(runner.db_path, run_id=run_id)
    points = Counter()
    for path in event_dir.glob("events.out.tfevents.*"):
        assert path.suffix.startswith(".seg")
        for record in RawEventFileLoader(str(path)).Load():
            event = Event.FromString(record)
            points.update((value.tag, event.step) for value in event.summary.value)
    assert {step for (tag, step) in points if tag == "Owned/Batch/text_summary"} == set(range(episodes))
    assert set(points.values()) == {1}, [point for point, count in points.items() if count > 1]


def test_resume_truncates_every_sink_to_checkpoint(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True, interval=3)
    root = tmp_path / "cut"
    _kill(pack, root, episode=5, limit=6)
    recordings = list(root.rglob("episode_*.msgpack.lz4"))
    assert len(recordings) == 5
    # A crash can leave an artifact after its link but before the index commits.
    orphan = recordings[0].with_name("episode_000005.msgpack.lz4")
    shutil.copyfile(recordings[0], orphan)
    recordings[0].with_name(".recording-interrupted").write_bytes(b"unfinished")
    namespace = next((root / "checkpoints").glob("run-*"))
    staging = namespace / ".checkpoint-interrupted"
    staging.mkdir()
    (staging / "payload").write_bytes(b"unfinished")
    resumed = _run(pack, root, 6)
    assert resumed._loaded_model.checkpoint.next_episode == 3
    assert [row[0] for row in _rows(resumed)] == list(range(6))
    _check_recordings_and_events(resumed, episodes=6)
    assert not staging.exists()


def test_crash_between_checkpoint_link_and_frontier_resumes_from_file(tmp_path, monkeypatch):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "cut"
    runner = _runner(pack, root, 3)
    set_frontier = database.DemoDatabase.set_checkpoint_frontier

    def cut(db, *, sequence, next_episode):
        if next_episode == 2:
            raise OSError("frontier not committed")
        set_frontier(db, sequence=sequence, next_episode=next_episode)

    with monkeypatch.context() as patch, runner:
        patch.setattr(database.DemoDatabase, "set_checkpoint_frontier", cut)
        with pytest.raises(OSError, match="frontier not committed"):
            runner.run()
    latest = _latest(runner)
    assert latest.next_episode == 2
    assert database.read_checkpoint_frontier(runner.db_path).sequence < latest.sequence
    resumed = _run(pack, root, 3)
    assert resumed._loaded_model.checkpoint == latest
    assert [row[0] for row in _rows(resumed)] == [0, 1, 2]


@pytest.mark.parametrize("step", ["db", "index", "files", "events"])
def test_interrupted_truncation_repeats(tmp_path, monkeypatch, step):
    from townlet.demo import sink_truncation

    pack = _pack(tmp_path, "feedforward", recording=True, interval=3)
    root = tmp_path / "cut"
    _kill(pack, root, episode=5, limit=6)
    assert len(list(root.rglob("episode_*.msgpack.lz4"))) == 5
    owner, name = {
        "db": (database.DemoDatabase, "truncate_from"),
        "index": (database.DemoDatabase, "truncate_recordings_from"),
        "files": (sink_truncation, "truncate_recording_files"),
        "events": (sink_truncation, "truncate_events"),
    }[step]
    truncate = getattr(owner, name)

    def cut(*args, **kwargs):
        truncate(*args, **kwargs)
        raise OSError("truncation interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(owner, name, cut)
        with pytest.raises(OSError, match="truncation interrupted"):
            _run(pack, root, 6)
    resumed = _run(pack, root, 6)
    _check_recordings_and_events(resumed, episodes=6)


def test_corrupt_latest_checkpoint_refuses_without_fallback(tmp_path):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "run"
    latest = _latest(_run(pack, root, 3))
    latest.path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match=latest.path.name):
        _run(pack, root, 4)


def test_foreign_checkpoint_in_namespace_is_refused_by_run_id(tmp_path):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "run"
    latest = _latest(_run(pack, root, 2))
    # Replace the same save and episode so the only mismatch is the source run.
    donor = _latest(_run(pack, tmp_path / "donor", 2))
    foreign = checkpoint_path(root / "checkpoints", run_id=latest.run_id, sequence=donor.sequence, next_episode=donor.next_episode)
    shutil.copyfile(donor.path, foreign)
    shutil.copyfile(donor.path.with_suffix(".pt.sha256"), foreign.with_suffix(".pt.sha256"))
    with pytest.raises(ValueError, match="another source run"):
        _run(pack, root, 4)


def test_second_writer_is_refused(tmp_path, monkeypatch):
    pack = _pack(tmp_path, "feedforward")
    runner = _runner(pack, tmp_path / "run", 2)
    contender = _runner(pack, tmp_path / "run", 2)
    run = runner._run_training
    refused = []

    # The contender runs from inside the held run, where both writer locks are
    # held by construction: no thread, no timed wait. flock is per open file
    # description, so the same process is refused exactly as another would be.
    def hold():
        with contender, pytest.raises(BlockingIOError, match=f"pid {os.getpid()}"):
            contender.run()
        refused.append(True)
        run()

    monkeypatch.setattr(runner, "_run_training", hold)
    with runner:
        runner.run()
    assert refused == [True]
    assert runner.current_episode == 2


def _output_tree(root):
    return {
        path.relative_to(root): None if path.is_dir() else path.read_bytes() for path in root.rglob("*") if not path.name.endswith(".lock")
    }


def test_refused_second_writer_does_not_publish_a_run_declaration(tmp_path):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "run"
    root.mkdir()
    namespace = tmp_path / "held"
    namespace.mkdir()
    with run_writer_lock(root / "demo.db", checkpoint_namespace=lambda: namespace):
        before = _output_tree(root)
        with _runner(pack, root, 2) as contender, pytest.raises(BlockingIOError, match=f"pid {os.getpid()}"):
            contender.run()
        assert _output_tree(root) == before


def test_refused_crashed_family_is_byte_identical(tmp_path):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "run"
    _kill(pack, root, episode=3, limit=5)
    assert (root / "demo.db-shm").is_file()
    before = _output_tree(root)
    frontier = database.read_checkpoint_frontier(root / "demo.db")
    with pytest.raises(ValueError, match=rf"checkpoint_save{frontier.sequence:05d}_next{frontier.next_episode:05d}\.pt"):
        _run(pack, root, 5, store=root / "mistyped" / "nested")
    assert _output_tree(root) == before


@pytest.mark.parametrize("saved, requested", [("shared", "per_world"), ("per_world", "shared")])
def test_resume_names_both_curiosity_scopes_and_requires_a_new_run(tmp_path, saved, requested):
    pack = _pack(tmp_path, "feedforward")
    path = pack / "levels" / LEVEL / "learner.yaml"
    config = yaml.safe_load(path.read_text())

    def set_scope(scope):
        config["learner"]["intrinsic"]["scope"] = scope
        path.write_text(yaml.safe_dump(config, sort_keys=False))

    root = tmp_path / "run"
    set_scope(saved)
    _run(pack, root, 2)
    set_scope(requested)
    before = _output_tree(root)
    with pytest.raises(ValueError, match=rf"{saved}.*{requested}.*new run.*fork"):
        _run(pack, root, 3)
    assert _output_tree(root) == before


def test_rewind_discards_later_checkpoints_and_sinks(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True)
    root = tmp_path / "run"
    runner = _run(pack, root, 5)
    old = _latest(runner)
    rewound = _run(pack, root, 2, rewind_to_sequence=1)
    assert not old.path.exists()
    assert _latest(rewound).next_episode == 2
    _check_recordings_and_events(rewound, episodes=2)


def test_interrupted_rewind_is_repeatable(tmp_path, monkeypatch):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "run"
    latest = _latest(_run(pack, root, 5))
    unlink = Path.unlink

    def cut(path, **kwargs):
        if path == latest.path.with_suffix(".pt.sha256"):
            raise OSError("rewind interrupted")
        unlink(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", cut)
        with pytest.raises(OSError, match="rewind interrupted"):
            _run(pack, root, 2, rewind_to_sequence=1)
    assert not latest.path.exists()
    rewound = _run(pack, root, 2, rewind_to_sequence=1)
    assert _latest(rewound).next_episode == 2
    assert [row[0] for row in _rows(rewound)] == [0, 1]


@pytest.mark.parametrize("rewind", [None, 2])
def test_legacy_event_refuses_before_changing_any_sink(tmp_path, rewind):
    pack = _pack(tmp_path, "feedforward", recording=True)
    root = tmp_path / "run"
    runner = _run(pack, root, 5)
    event_dir = training_event_directory(runner.db_path, run_id=runner.training_run.run_id)
    legacy = event_dir / "events.out.tfevents.legacy"
    legacy.write_bytes(b"legacy")
    before = _output_tree(root)
    with pytest.raises(ValueError, match=legacy.name):
        _run(pack, root, 6, rewind_to_sequence=rewind)
    assert _output_tree(root) == before


def test_rewind_refuses_metrics_file_replacement_since_frontier_read(tmp_path, monkeypatch):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "run"
    runner = _run(pack, root, 5)
    replacement = tmp_path / "replacement.db"
    shutil.copyfile(runner.db_path, replacement)
    load = DemoRunner.load_checkpoint

    def replace_metrics(self):
        episode = load(self)
        replacement.replace(self.db_path)
        return episode

    before = _output_tree(root)
    monkeypatch.setattr(DemoRunner, "load_checkpoint", replace_metrics)
    with pytest.raises(ValueError, match="Metrics file identity changed"):
        _run(pack, root, 6, rewind_to_sequence=2)
    assert _output_tree(root) == before


def test_crashed_recording_binding_refusal_does_not_recover_metrics_family(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True)
    root = tmp_path / "run"
    _kill(pack, root, episode=3, limit=5)
    index = root / "demo.db.recordings.sqlite3"
    with closing(sqlite3.connect(index)) as connection, connection:
        connection.execute("UPDATE recording_index_meta SET family_id=?", ("0" * 32,))
    before = _output_tree(root)
    with pytest.raises(ValueError, match="ownership does not match"):
        _run(pack, root, 6)
    assert _output_tree(root) == before


def test_rewind_refuses_invalid_checkpoint_sidecar_before_changing_any_sink(tmp_path):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "run"
    latest = _latest(_run(pack, root, 5))
    malformed = latest.path.with_name("checkpoint_saveinvalid.pt.sha256")
    malformed.write_bytes(b"invalid")
    before = _output_tree(root)
    with pytest.raises(ValueError, match="checkpoint_saveinvalid"):
        _run(pack, root, 6, rewind_to_sequence=2)
    assert _output_tree(root) == before


def test_rewind_refuses_metrics_trigger_before_changing_any_sink(tmp_path):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "run"
    runner = _run(pack, root, 5)
    with closing(sqlite3.connect(runner.db_path)) as connection, connection:
        connection.execute("CREATE TRIGGER refuse_cut BEFORE DELETE ON episodes BEGIN SELECT RAISE(ABORT, 'refuse_cut'); END")
    before = _output_tree(root)
    with pytest.raises(ValueError, match="refuse_cut"):
        _run(pack, root, 6, rewind_to_sequence=2)
    assert _output_tree(root) == before


def test_resume_refuses_nonregular_recording_before_changing_any_sink(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True)
    root = tmp_path / "run"
    _kill(pack, root, episode=5, limit=6)
    artifact = next(root.rglob("episode_000004.msgpack.lz4"))
    artifact.unlink()
    artifact.mkdir()
    before = _output_tree(root)
    with pytest.raises(ValueError, match=artifact.name):
        _run(pack, root, 6)
    assert _output_tree(root) == before


def test_resume_refuses_recording_namespace_redirect_before_changing_any_sink(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True)
    root = tmp_path / "run"
    _kill(pack, root, episode=5, limit=6)
    scoped = next(root.glob("checkpoints/run-*/recordings/run-*"))
    moved = tmp_path / "outside"
    scoped.rename(moved)
    scoped.symlink_to(moved, target_is_directory=True)
    before, outside = _output_tree(root), _output_tree(moved)
    with pytest.raises(ValueError, match="namespace escapes"):
        _run(pack, root, 6)
    assert _output_tree(root) == before
    assert _output_tree(moved) == outside


def test_resume_refuses_blocked_event_directory_before_changing_any_sink(tmp_path):
    pack = _pack(tmp_path, "feedforward")
    root = tmp_path / "run"
    runner = _run(pack, root, 5)
    event_dir = training_event_directory(runner.db_path, run_id=runner.training_run.run_id)
    shutil.rmtree(event_dir)
    event_dir.write_bytes(b"not a directory")
    before = _output_tree(root)
    with pytest.raises(ValueError, match=event_dir.name):
        _run(pack, root, 6)
    assert _output_tree(root) == before


def test_failed_declared_horizon_is_checkpointed_and_not_replayed(tmp_path, monkeypatch):
    pack = _pack(tmp_path, "feedforward", declared=3)
    _die_on_second_tick(pack)
    root = tmp_path / "run"
    with _runner(pack, root, 4) as runner, pytest.raises(RuntimeError, match="zero optimizer updates"):
        runner.run()
    expected = _rows(runner)
    assert [row[0] for row in expected] == [0, 1, 2]
    final = _latest(runner)
    assert final.next_episode == 3

    def no_episode(*_):
        pytest.fail("Reopened a previously judged episode")

    monkeypatch.setattr(VectorizedPopulation, "step_population", no_episode)
    before = _output_tree(root)
    for _ in range(2):
        with _runner(pack, root, 4) as reopened, pytest.raises(RuntimeError, match="zero optimizer updates"):
            reopened.run()
        assert _output_tree(root) == before
        assert _rows(reopened) == expected
        assert _latest(reopened) == final
    assert not (root / "demo.db.output-history").exists()


def test_completed_run_reopens_without_changing_any_sink(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True)
    root = tmp_path / "run"
    _run(pack, root, 3)
    before = _output_tree(root)
    for _ in range(2):
        _run(pack, root, 3)
        assert _output_tree(root) == before


@pytest.mark.parametrize("extra", [0, 1], ids=["exact", "indivisible_shortfall"])
def test_budget_completed_run_reopens_without_changing_any_sink(tmp_path, extra):
    """A run that ends on its environment-step budget is a judged boundary: reopening it changes nothing."""
    pack = _pack(tmp_path, "feedforward", recording=True)
    root = tmp_path / "run"
    budget = 2 * 48 * len(WORLDS.world_ids) + extra
    runner = _run(pack, root, 6, max_environment_steps=budget)
    assert runner.environment_step_budget_reached and runner.current_episode < 6
    assert runner._terminal_status == "completed"
    before = _output_tree(root)
    for _ in range(2):
        reopened = _run(pack, root, 6, max_environment_steps=budget)
        assert reopened._terminal_status == "completed"
        assert _output_tree(root) == before


def test_judged_reopen_finishes_cut_when_metrics_were_already_truncated(tmp_path, monkeypatch):
    pack = _pack(tmp_path, "feedforward", interval=3)
    root = tmp_path / "run"
    _kill(pack, root, episode=5, limit=6)
    truncate = database.DemoDatabase.truncate_from

    def cut(db, **boundary):
        truncate(db, **boundary)
        raise OSError("interrupted before event truncation")

    with monkeypatch.context() as patch, pytest.raises(OSError, match="before event truncation"):
        patch.setattr(database.DemoDatabase, "truncate_from", cut)
        _run(pack, root, 3)
    _run(pack, root, 3)
    points = _event_points(root)
    assert {step for tag, step, _ in points if tag == "Owned/Batch/text_summary"} == {0, 1, 2}
    assert [(tag, step, text) for tag, step, text in points.elements() if tag == "Owned/Terminal_Status/text_summary"] == [
        ("Owned/Terminal_Status/text_summary", 2, (b"completed",))
    ]
    before = _output_tree(root)
    _run(pack, root, 3)
    assert _output_tree(root) == before


def _kill_before_failed_frontier(pack, root, threads):
    torch.set_num_threads(threads)
    set_frontier = database.DemoDatabase.set_checkpoint_frontier

    def cut(db, *, sequence, next_episode):
        if next_episode == 3:
            os.kill(os.getpid(), signal.SIGKILL)
        set_frontier(db, sequence=sequence, next_episode=next_episode)

    database.DemoDatabase.set_checkpoint_frontier = cut
    _run(pack, root, 4)


def test_kill9_at_failed_verdict_link_repairs_frontier_and_terminal_once(tmp_path):
    pack = _pack(tmp_path, "feedforward", recording=True, declared=3)
    _die_on_second_tick(pack)
    root = tmp_path / "run"
    child = multiprocessing.get_context("spawn").Process(target=_kill_before_failed_frontier, args=(pack, root, torch.get_num_threads()))
    child.start()
    try:
        _join_killed(child)
    finally:
        if child.is_alive():
            child.kill()
            child.join()
    db_path = root / "demo.db"
    stale = database.read_checkpoint_frontier(db_path)
    assert stale.next_episode == 2
    immutable = {
        path: path.read_bytes()
        for pattern in ("*.pt", "*.sha256", "*.msgpack.lz4", "events.out.tfevents.*")
        for path in root.rglob(pattern)
    }
    with _runner(pack, root, 4) as reopened, pytest.raises(RuntimeError, match="zero optimizer updates"):
        reopened.run()
    final = _latest(reopened)
    assert (final.sequence, final.next_episode) == (stale.sequence + 1, 3)
    assert database.read_checkpoint_frontier(db_path) == database.CheckpointFrontier(final.sequence, final.next_episode)
    assert [row[0] for row in _rows(reopened)] == [0, 1, 2]
    assert {path: path.read_bytes() for path in immutable} == immutable
    _check_recordings_and_events(reopened, episodes=3)
    assert [(step, text) for tag, step, text in _event_points(root).elements() if tag == "Owned/Terminal_Status/text_summary"] == [
        (2, (b"failed",))
    ]
    before = _output_tree(root)
    with _runner(pack, root, 4) as reopened, pytest.raises(RuntimeError, match="zero optimizer updates"):
        reopened.run()
    assert _output_tree(root) == before


def _event_points(root):
    points = Counter()
    for path in root.rglob("events.out.tfevents.*"):
        for record in RawEventFileLoader(str(path)).Load():
            event = Event.FromString(record)
            points.update((value.tag, event.step, tuple(value.tensor.string_val)) for value in event.summary.value)
    return points


def test_transfer_does_not_inherit_failed_donor_horizon(tmp_path, monkeypatch):
    from townlet.training.transfer import TransferArtifact, transfer_artifact

    pack = _pack(tmp_path, "token_set", declared=3)
    with monkeypatch.context() as cut, _runner(pack, tmp_path / "donor", 4) as donor:
        cut.setattr(VectorizedPopulation, "_learn", lambda _: None)
        with pytest.raises(RuntimeError, match="zero optimizer updates"):
            donor.run()
    donor_ref = _latest(donor)
    assert (
        load_checkpoint_for_mode(donor_ref.path, source_run_id=donor_ref.run_id, requested_mode="inference")["declared_horizon_verdict"][
            "status"
        ]
        == "failed"
    )
    source = TransferArtifact(
        donor_ref.path,
        source_db=donor.db_path,
        source_run_id=donor_ref.run_id,
        source_universe=donor.compiled,
        source_level=donor.level_name,
    )

    target = _runner(pack, tmp_path / "target", 2)
    capture = target._capture_native_boundary
    seeded = False

    def seed_target():
        nonlocal seeded
        capture()
        if not seeded:
            transfer_artifact(target.population, source, parameter_policy="strict_complete", state_policy="fresh_target")
            seeded = True

    with target:
        monkeypatch.setattr(target, "_capture_native_boundary", seed_target)
        target.run()
    assert seeded
    ref = _latest(target)
    assert ref.next_episode == 2
    assert ref.run_id != donor_ref.run_id
    assert load_checkpoint_for_mode(ref.path, source_run_id=ref.run_id, requested_mode="inference")["declared_horizon_verdict"] == {
        "status": "pending"
    }


def test_viewer_follows_latest_during_training_and_after_rewind(tmp_path, monkeypatch):
    import asyncio

    from townlet.demo.live_inference import LiveInferenceServer
    from townlet.training import checkpoint_utils

    pack = _pack(tmp_path, "feedforward", interval=5)
    root = tmp_path / "run"
    _run(pack, root, 0)
    runner = _runner(pack, root, 1)
    viewer = None

    def start_viewer():
        nonlocal viewer
        viewer = LiveInferenceServer(
            config_dir=pack,
            checkpoint_dir=runner.checkpoint_dir,
            source_db_path=runner.db_path,
            source_run_id=runner.training_run.run_id,
            level_name=LEVEL,
            world_roster=WORLDS,
        )
        viewer._initialize_components()
        assert asyncio.run(viewer._check_and_load_checkpoint())
        seen.append(viewer.current_checkpoint_episode)

    runner.on_outputs_admitted = start_viewer
    seen = []
    publish = runner._publish_checkpoint

    def poll_during_training(*, save_reason):
        publish(save_reason=save_reason)
        assert asyncio.run(viewer._check_and_load_checkpoint())
        seen.append(viewer.current_checkpoint_episode)

    monkeypatch.setattr(runner, "_publish_checkpoint", poll_during_training)
    with runner:
        runner.run()
    assert seen == [0, 1]
    old_path, old_digest = viewer.current_checkpoint_path, viewer.current_checkpoint_sha256

    def no_decode(*_, **__):
        pytest.fail("An unchanged viewer poll decoded the checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_utils, "safe_torch_load", no_decode)
        assert not asyncio.run(viewer._check_and_load_checkpoint())

    # Replaying to the same boundary reuses both numbers. A different sink
    # changes the digest, which must still wake the viewer.
    path = pack / "levels" / LEVEL / "run.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["run"]["envelope"]["output_subdir"] = "replayed"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    _run(pack, root, 1, rewind_to_sequence=1)
    assert asyncio.run(viewer._check_and_load_checkpoint())
    assert viewer.current_checkpoint_path == old_path
    assert viewer.current_checkpoint_sha256 != old_digest
    assert viewer.current_checkpoint_episode == 1

    # Advancing farther reuses only the sequence and retires both old files.
    _run(pack, root, 2, rewind_to_sequence=1)
    assert asyncio.run(viewer._check_and_load_checkpoint())
    assert viewer.current_checkpoint_path == old_path.with_name("checkpoint_save00002_next00002.pt")
    assert not old_path.exists() and not old_path.with_suffix(".pt.sha256").exists()
    assert viewer.current_checkpoint_episode == 2
    asyncio.run(viewer.shutdown())


def test_relative_recording_replays_from_a_moved_store(tmp_path):
    from townlet.recording.replay import ReplayManager

    pack = _pack(tmp_path, "feedforward", recording=True)
    runner = _run(pack, tmp_path / "run", 1)
    run_id = runner.training_run.run_id
    moved = tmp_path / "moved-checkpoints"
    shutil.move(runner.checkpoint_dir, moved)
    [row] = database.read_scoped_recordings(runner.db_path, run_id=run_id, lane=0)
    assert not Path(row["file_path"]).is_absolute()

    recordings = run_directory(moved, run_id)
    replay = ReplayManager(runner.db_path, recordings, run_id=run_id, lane=0)
    assert replay.load_episode(0)
    assert replay.get_metadata()["episode_id"] == 0
    resumed = _run(pack, tmp_path / "run", 2, store=moved)
    _check_recordings_and_events(resumed, episodes=2)
