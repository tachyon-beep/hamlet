"""Real recording durability across immediate close and writer failures.

Thread barriers control scheduling only: the recorder, writer, filesystem,
compression, validator, and SQLite operations remain real.
"""

import faulthandler
import hashlib
import json
import os
import queue
import sqlite3
import sys
import threading
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import lz4.frame
import msgpack
import pytest
import torch

from tests.test_townlet.helpers.recorded_facts import step_facts
from tests.test_townlet.utils.builders import TEST_METER_BOUNDS, TEST_METER_NAMES, make_recording_grid
from tests.test_townlet.utils.demo_db import closed_family_paths, recording_index_path, scoped_recording_by_index
from tests.test_townlet.utils.recording_config import recording_config
from townlet.demo.database import DEMO_SCHEMA_VERSION, RECORDING_BINDING_KEY, DemoDatabase, inspect_recording_index
from townlet.recording.data_structures import RECORDING_FORMAT_VERSION, UnsupportedRecordingFormatError
from townlet.recording.recorder import EpisodeMetadata, EpisodeRecorder, RecordingWriter
from townlet.recording.replay import ReplayManager

# Filesystem and scheduler delays do not define recording correctness. Each case
# owns one hard deadlock deadline, including teardown of its real writer.
_RECORDING_CASE_TIMEOUT = 900


@pytest.fixture(autouse=True)
def recording_case_watchdog(tmp_path, request):
    def expire():
        try:
            with (tmp_path / "recording-deadlock.log").open("w") as report:
                print(f"Recording deadlock watchdog expired for {request.node.nodeid}", file=report, flush=True)
                faulthandler.dump_traceback(file=report)
            faulthandler.dump_traceback(file=sys.__stderr__)
        finally:
            os._exit(1)

    watchdog = threading.Timer(_RECORDING_CASE_TIMEOUT, expire)
    watchdog.daemon = True
    watchdog.start()
    try:
        yield
    finally:
        watchdog.cancel()
        watchdog.join()


def _invoke(call, results, errors):
    try:
        results.append(call())
    except Exception as error:
        errors.append(error)


def _cause(error):
    while hasattr(error, "cause"):
        error = error.cause
    return error


class _Harness:
    def __init__(self, directory, monkeypatch, capacity, interval, compression):
        self.release = threading.Event()
        self.entered = threading.Event()
        self.write_finished = threading.Event()
        self.stop_returned = threading.Event()
        self.loop_errors = []
        original_loop = RecordingWriter.writer_loop
        original_write = RecordingWriter._write_episode
        original_stop = RecordingWriter.stop

        def gated_loop(writer):
            self.entered.set()
            try:
                self.release.wait()
                original_loop(writer)
            except Exception as error:
                # An uncaught writer error is evidence, never a successful receipt.
                self.loop_errors.append(error)

        def observed_write(writer, metadata, start):
            try:
                return original_write(writer, metadata, start)
            finally:
                self.write_finished.set()

        def observed_stop(writer):
            try:
                return original_stop(writer)
            finally:
                self.stop_returned.set()

        monkeypatch.setattr(RecordingWriter, "writer_loop", gated_loop)
        monkeypatch.setattr(RecordingWriter, "_write_episode", observed_write)
        monkeypatch.setattr(RecordingWriter, "stop", observed_stop)
        self.database = DemoDatabase(directory / "demo.db")
        self.output = directory / "recordings"
        self.config = recording_config(interval, max_queue_size=capacity, compression=compression)
        self.recorder = EpisodeRecorder(self.config, self.output, self.database, None, run_id="drain-run", lane=0, locator_root=self.output)
        self.entered.wait()

    def close_while_paused(self):
        results, errors = [], []
        closer = threading.Thread(target=_invoke, args=(self.recorder.shutdown, results, errors), daemon=True)
        closer.start()
        try:
            self.stop_returned.wait()
        finally:
            self.release.set()
            closer.join()
        assert not closer.is_alive(), "Shutdown failed to resolve the closed accepted set"
        assert not self.recorder.writer_thread.is_alive(), "Shutdown left a recording writer alive"
        return results, errors

    def close_running(self):
        self.release.set()
        results, errors = [], []
        _invoke(self.recorder.shutdown, results, errors)
        assert not self.recorder.writer_thread.is_alive()
        return results, errors

    def cleanup(self):
        self.release.set()
        _invoke(self.recorder.shutdown, [], [])
        self.recorder.writer_thread.join()
        self.database.close()


@pytest.fixture
def harness_factory(tmp_path, monkeypatch):
    harnesses = []

    def create(capacity, interval, *, compression="lz4"):
        harness = _Harness(tmp_path, monkeypatch, capacity, interval, compression)
        harnesses.append(harness)
        return harness

    yield create
    for harness in harnesses:
        harness.cleanup()


def _step(recorder, step, done, *, episode=7):
    if step == 0:
        recorder.begin_episode(episode, start=torch.tensor([0, 0]), position_dtype=torch.long)
    return recorder.record_bound_step(**_capture_args(step, done))


def _capture_args(step, done):
    return dict(
        step=step,
        positions=torch.tensor([step, 0]),
        position_dtype=torch.long,
        state=torch.tensor([0.5] * 8),
        action=0,
        reward=1.0,
        extrinsic_reward=0.5,
        intrinsic_reward=0.25,
        shaping_reward=0.25,
        composition_reward=0.0,
        done=done,
        q_values=None,
        epsilon=0.1,
        **step_facts(step, done, 1.0, intrinsic=0.25, shaping=0.25),
        action_masks=torch.ones(6, dtype=torch.bool),
        time_of_day=None,
        interaction_progress=None,
    )


def _metadata(episode):
    return EpisodeMetadata(
        world_id="w0",
        world_episode_seq=1,
        measurements=None,
        adjustment_reward=0.0,
        episode_id=episode,
        live_transitions=2,
        terminal_id=None,
        completion_reason="cap",
        total_reward=2.0,
        extrinsic_reward=1.0,
        intrinsic_reward=0.5,
        shaping_reward=0.5,
        composition_reward=0.0,
        curriculum_stage=0,
        epsilon=0.1,
        intrinsic_weight=1.0,
        timestamp=1.0,
        affordance_layout={},
        substrate=make_recording_grid([8, 8]),
        state_names=TEST_METER_NAMES,
        state_bounds=TEST_METER_BOUNDS,
        affordance_visits={},
        custom_action_uses={},
    )


def _indexed(harness, episode):
    return harness.database.get_scoped_recording(run_id=harness.recorder.run_id, episode_id=episode, lane=0)


def _assert_persisted(harness, episode):
    files = list(harness.output.rglob("*.msgpack.lz4"))
    assert len(files) == 1, "Shutdown discarded a selected recording instead of publishing it"
    assert files[0].parent == harness.recorder.output_dir
    decoded = msgpack.unpackb(lz4.frame.decompress(files[0].read_bytes()), raw=False)
    assert decoded["metadata"]["episode_id"] == episode
    assert len(decoded["steps"]) == 2
    assert [step["step"] for step in decoded["steps"]] == [0, 1]
    assert [step["done"] for step in decoded["steps"]] == [False, False]
    assert decoded["metadata"]["completion_reason"] == "cap"
    assert decoded["metadata"]["live_transitions"] == 2
    assert [step["reward"] for step in decoded["steps"]] == [1.0, 1.0]
    assert decoded["metadata"]["total_reward"] == 2.0
    assert decoded["metadata"]["extrinsic_reward"] == 1.0
    assert decoded["metadata"]["intrinsic_reward"] == 0.5
    assert decoded["metadata"]["shaping_reward"] == 0.5
    row = _indexed(harness, episode)
    assert row is not None, "A recording file alone is not an indexed recording"
    assert row["episode_id"] == episode
    assert (harness.output / row["file_path"]).resolve() == files[0].resolve()
    assert row["file_sha256"] == hashlib.sha256(files[0].read_bytes()).hexdigest()
    assert tuple(row[key] for key in ("total_reward", "extrinsic_reward", "intrinsic_reward", "shaping_reward")) == (2.0, 1.0, 0.5, 0.5)
    assert not harness.loop_errors
    return files[0]


def _episode_receipt(receipts, *, frames=2):
    """Every admitted capture is bound to its episode and resolved with it; the episode ticket comes last."""
    assert len(receipts) == frames + 1
    assert len({receipt.status for receipt in receipts}) == 1
    assert [receipt.ticket.sequence for receipt in receipts] == sorted(receipt.ticket.sequence for receipt in receipts)
    episode = receipts[-1]
    assert all(
        receipt.path == episode.path and receipt.index_id == episode.index_id for receipt in receipts[:-1]
    ), "every frame ticket resolves to its episode's path and index row"
    return episode


def _assert_receipt(harness, ticket, results, errors, status):
    assert not errors, errors
    assert len(results) == 1 and isinstance(results[0], tuple), "Shutdown must return immutable resolved receipts"
    receipt = _episode_receipt(results[0])
    assert ticket is not None, "Successful episode admission did not return its ticket"
    assert receipt.ticket == ticket
    assert ticket.episode == 7 and ticket.lane == 0
    assert isinstance(ticket.sequence, int) and ticket.sequence >= 0
    assert receipt.status == status
    assert receipt.storage_mode == "indexed"
    assert harness.recorder.queue.unfinished_tasks == 0, "Accepted queue work remains unresolved"
    return receipt


def test_naturally_timed_recording_control(harness_factory):
    harness = harness_factory(16, 7)
    _step(harness.recorder, 0, False)
    _step(harness.recorder, 1, False)
    harness.recorder.finish_episode(_metadata(7))
    harness.release.set()
    harness.write_finished.wait()
    _, errors = harness.close_running()
    assert not errors
    _assert_persisted(harness, 7)
    index = harness.database.db_path.with_name(harness.database.db_path.name + ".recordings.sqlite3")
    with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as independent_reader:
        assert independent_reader.execute("SELECT episode_id, frame_count, total_reward FROM recordings").fetchall() == [(7, 2, 2.0)]


def test_immediate_shutdown_drains_selected_episode(harness_factory):
    harness = harness_factory(16, 7)
    _step(harness.recorder, 0, False)
    _step(harness.recorder, 1, False)
    ticket = harness.recorder.finish_episode(_metadata(7))
    results, errors = harness.close_while_paused()
    file_path = _assert_persisted(harness, 7)
    receipt = _assert_receipt(harness, ticket, results, errors, "persisted")
    assert Path(receipt.path).resolve() == file_path.resolve()
    assert receipt.index_id is not None and receipt.error is None
    index = harness.database.db_path.with_name(harness.database.db_path.name + ".recordings.sqlite3")
    with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as independent_reader:
        assert independent_reader.execute("SELECT episode_id, lane, frame_count FROM recordings").fetchall() == [(7, 0, 2)]
    published = file_path.read_bytes()
    assert harness.recorder.shutdown() == results[0]
    assert file_path.read_bytes() == published
    _assert_persisted(harness, 7)


def test_shutdown_fences_concurrent_acceptance(harness_factory, monkeypatch):
    harness = harness_factory(16, 7)
    recorder = harness.recorder
    _step(recorder, 0, False)
    _step(recorder, 1, False)
    producer_entered, release_producer, close_entered = (threading.Event() for _ in range(3))
    original_put = recorder.queue.put_nowait

    def held_put(item):
        producer_entered.set()
        release_producer.wait()
        return original_put(item)

    monkeypatch.setattr(recorder.queue, "put_nowait", held_put)
    admitted, producer_errors, closed, close_errors = [], [], [], []
    producer = threading.Thread(
        target=_invoke, args=(lambda: recorder.finish_episode(_metadata(7)), admitted, producer_errors), daemon=True
    )
    producer.start()
    producer_entered.wait()

    def close():
        close_entered.set()
        return recorder.shutdown()

    closer = threading.Thread(target=_invoke, args=(close, closed, close_errors), daemon=True)
    closer.start()
    try:
        close_entered.wait()
        release_producer.set()
        producer.join()
        assert not producer.is_alive() and not producer_errors
        harness.stop_returned.wait()
        late_results, late_errors = [], []
        late_producer = threading.Thread(target=_invoke, args=(lambda: _step(recorder, 2, False), late_results, late_errors), daemon=True)
        late_producer.start()
        late_producer.join()
    finally:
        release_producer.set()
        harness.release.set()
        producer.join()
        closer.join()
    assert not closer.is_alive() and not recorder.writer_thread.is_alive()
    late_producer.join()
    assert not late_producer.is_alive(), "Admission blocked behind shutdown's writer join"
    _assert_persisted(harness, 7)
    _assert_receipt(harness, admitted[0], closed, close_errors, "persisted")
    assert not late_results and late_errors, "Recording admission succeeded after shutdown's acceptance fence"
    assert all(isinstance(error, (RuntimeError, ValueError)) for error in late_errors)


@pytest.mark.parametrize("failure", ("file", "sql", "full", "incomplete"))
def test_writer_failure_propagates(harness_factory, monkeypatch, failure):
    harness = harness_factory(2 if failure == "full" else 16, 7)
    recorder = harness.recorder
    if failure == "file":
        recorder.output_dir.rmdir()
        recorder.output_dir.write_bytes(b"A regular file cannot contain recordings")
    if failure == "sql":
        original_connect = sqlite3.connect

        def reject_recording(action, table, _column, _database, _trigger):
            return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_INSERT and table == "recordings" else sqlite3.SQLITE_OK

        def failing_index_connect(database, *args, **kwargs):
            connection = original_connect(database, *args, **kwargs)
            if str(database).endswith(".recordings.sqlite3"):
                connection.set_authorizer(reject_recording)
            return connection

        harness.database.conn.set_authorizer(reject_recording)
        monkeypatch.setattr(sqlite3, "connect", failing_index_connect)
    _step(recorder, 0, False)
    _step(recorder, 1, False)
    admission_results, admission_errors = [], []
    if failure != "incomplete":
        _invoke(lambda: recorder.finish_episode(_metadata(7)), admission_results, admission_errors)
    if failure in ("file", "sql"):
        harness.release.set()
        harness.write_finished.wait()
    if failure == "incomplete":
        buffered = threading.Event()
        original_get = recorder.queue.get

        def observed_get(*args, **kwargs):
            if len(recorder.writer.episode_buffer) == 2:
                buffered.set()
            return original_get(*args, **kwargs)

        monkeypatch.setattr(recorder.queue, "get", observed_get)
        harness.release.set()
        buffered.wait()
    results, errors = harness.close_running()
    assert harness.database.list_scoped_recordings(run_id=recorder.run_id, lane=0) == []
    if failure == "sql":
        files = list(harness.output.rglob("*.msgpack.lz4"))
        assert len(files) == 1, "SQL probe must fail after actual publication"
    failures = admission_errors + errors
    if errors and failure == "sql":
        error = errors[0]
        assert type(error).__name__ == "RecordingDrainError" and isinstance(error.receipts, tuple)
        assert error.run_id
        orphan = _episode_receipt(error.receipts)
        assert orphan.storage_mode == "indexed"
        assert orphan.status == "failed" and orphan.ticket == admission_results[0] and orphan.index_id is None
        assert Path(orphan.path).resolve() == files[0].resolve() and isinstance(_cause(orphan.error), sqlite3.Error)
        with pytest.raises(type(error)) as repeated:
            recorder.shutdown()
        assert repeated.value.receipts == error.receipts and repeated.value.run_id == error.run_id
        with pytest.raises((AttributeError, TypeError)):
            error.run_id = "changed"
        with pytest.raises((AttributeError, TypeError)):
            error.receipts = ()
        with pytest.raises((AttributeError, TypeError)):
            orphan.path = "changed"
    if not failures:
        assert results and isinstance(results[0], tuple) and results[0], "Writer failure was silently swallowed"
        failed_receipts = [receipt for receipt in results[0] if receipt.status == "failed"]
        assert failed_receipts, "Failed publication or unresolved work was reported as successful"
        for receipt in failed_receipts:
            assert receipt.ticket is not None and isinstance(receipt.error, Exception)
            assert receipt.index_id is None
            if failure == "sql":
                assert Path(receipt.path).resolve() == files[0].resolve()
                assert receipt.ticket == admission_results[0]
        failures = [receipt.error for receipt in failed_receipts]
    assert all(isinstance(error, (OSError, sqlite3.Error, queue.Full, RuntimeError, ValueError)) for error in failures)
    assert recorder.queue.unfinished_tasks == 0, "Failed accepted work retained queue ownership"


def test_periodic_nonselection_resolves_not_selected(harness_factory):
    harness = harness_factory(16, 2)
    _step(harness.recorder, 0, False)
    _step(harness.recorder, 1, False)
    ticket = harness.recorder.finish_episode(_metadata(7))
    results, errors = harness.close_while_paused()
    receipts = results[0]
    assert not errors and [receipt.status for receipt in receipts] == ["not_selected"] * 3
    receipt = receipts[-1]
    assert receipt.ticket == ticket and receipt.path is None and receipt.index_id is None and receipt.error is None
    assert not list(harness.output.rglob("*.msgpack*"))
    assert harness.database.list_scoped_recordings(run_id=harness.recorder.run_id, lane=0) == []


def test_metric_reads_do_not_create_recording_index(tmp_path):
    path = tmp_path / "history.db"
    index = path.with_name(path.name + ".recordings.sqlite3")
    with DemoDatabase(path) as database:
        database.conn.execute("INSERT INTO system_state VALUES ('unrelated-history', 'keep')")
        database.conn.commit()
    with DemoDatabase(path) as database:
        assert database.get_system_state("unrelated-history") == "keep"
        assert database.get_scoped_recording(run_id="absent", episode_id=7, lane=0) is None
        assert database.list_scoped_recordings(run_id="absent", lane=0) == []
        assert database.get_system_state(RECORDING_BINDING_KEY) is None
        assert database.conn.execute("PRAGMA user_version").fetchone()[0] == DEMO_SCHEMA_VERSION
    assert not index.exists()


def test_run_lane_collisions_preserve_distinct_files_and_indexes(harness_factory):
    harness = harness_factory(16, 7)
    harness.release.set()
    paths = set()
    for run_id, lane in (("run/a", 0), ("run/a", 1), ("run?a", 0), ("run?a", 1)):
        recorder = EpisodeRecorder(
            harness.config, harness.output, harness.database, None, run_id=run_id, lane=lane, locator_root=harness.output
        )
        _step(recorder, 0, False)
        _step(recorder, 1, False)
        ticket = recorder.finish_episode(_metadata(7))
        receipts = recorder.shutdown()
        assert isinstance(receipts, tuple) and len(receipts) == 3
        receipt = receipts[-1]
        assert receipt.status == "persisted" and receipt.ticket == ticket and ticket.episode == 7 and ticket.lane == lane
        path = Path(receipt.path).resolve()
        assert path.is_relative_to(harness.output.resolve()) and path not in paths
        assert len(msgpack.unpackb(lz4.frame.decompress(path.read_bytes()), raw=False)["steps"]) == 2
        row = harness.database.get_scoped_recording(run_id=run_id, episode_id=7, lane=lane)
        assert row["run_id"] == run_id and row["lane"] == lane and row["episode_id"] == 7
        assert row["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert harness.database.list_scoped_recordings(run_id=run_id, lane=lane) == [row]
        assert recorder.shutdown() == receipts
        paths.add(path)
    assert len(paths) == 4
    with closing(sqlite3.connect(recording_index_path(harness.database))) as independent_reader:
        assert independent_reader.execute("SELECT COUNT(*) FROM recordings").fetchone() == (4,)


@pytest.mark.parametrize("invalid", ("malformed", "active", "version", "schema"))
def test_closed_associated_index_export_and_fail_closed_admission(harness_factory, invalid):
    harness = harness_factory(16, 7)
    _step(harness.recorder, 0, False)
    _step(harness.recorder, 1, False)
    harness.recorder.finish_episode(_metadata(7))
    _, errors = harness.close_while_paused()
    assert not errors
    harness.database.close()
    metric = harness.database.db_path
    index = metric.with_name(metric.name + ".recordings.sqlite3")
    assert closed_family_paths(harness.database) == (metric, index)
    assert all(not Path(str(path) + suffix).exists() for path in (metric, index) for suffix in ("-wal", "-shm", "-journal"))
    with DemoDatabase(metric) as owner:
        binding = json.loads(owner.get_system_state(RECORDING_BINDING_KEY))
    inspect_recording_index(index, binding)
    if invalid == "active":
        Path(str(index) + "-wal").write_bytes(b"")
        with pytest.raises(ValueError, match="needs a closed database"):
            inspect_recording_index(index, binding)
        with DemoDatabase(metric) as recovered:
            assert recovered.get_scoped_recording(run_id=harness.recorder.run_id, episode_id=7, lane=0) is not None
        return
    if invalid == "malformed":
        index.write_bytes(b"malformed recording index")
    else:
        with closing(sqlite3.connect(index)) as connection:
            connection.execute("PRAGMA user_version=999" if invalid == "version" else "ALTER TABLE recordings ADD COLUMN unreviewed TEXT")
            connection.commit()
    members = [Path(str(path) + suffix) for path in (metric, index) for suffix in ("", "-wal", "-shm", "-journal")]
    before = {path: path.read_bytes() for path in members if path.exists()}
    with pytest.raises((ValueError, RuntimeError)):
        DemoDatabase(metric)
    assert {path: path.read_bytes() for path in members if path.exists()} == before
    # The production stopped-index preflight owns the refusal, each with its own reason.
    refusal = {
        "malformed": (ValueError, "Malformed or changing recording-index family"),
        "version": (UnsupportedRecordingFormatError, "recording-index schema version: 999"),
        "schema": (ValueError, "closed schema"),
    }[invalid]
    with pytest.raises(refusal[0], match=refusal[1]):
        inspect_recording_index(index, binding)
    assert {path: path.read_bytes() for path in members if path.exists()} == before


def test_reading_refuses_a_v7_recording_index(harness_factory):
    """v8 deleted the always-zero generation column; an index stamped v7 refuses loudly rather than reopening."""
    harness = harness_factory(16, 7)
    _step(harness.recorder, 0, False)
    _step(harness.recorder, 1, False)
    harness.recorder.finish_episode(_metadata(7))
    _, errors = harness.close_while_paused()
    assert not errors
    harness.database.close()
    metric = harness.database.db_path
    index = metric.with_name(metric.name + ".recordings.sqlite3")
    with closing(sqlite3.connect(index)) as connection:
        connection.execute("PRAGMA user_version=7")
        connection.commit()
    with pytest.raises(UnsupportedRecordingFormatError, match="recording-index schema version: 7"):
        DemoDatabase(metric)


def test_explicit_no_database_preserves_durable_file_only_mode(harness_factory):
    harness = harness_factory(16, 7)
    recorder = EpisodeRecorder(
        harness.config, harness.output / "file-only", None, None, run_id="file-only", lane=0, locator_root=harness.output
    )
    try:
        frames = (_step(recorder, 0, False), _step(recorder, 1, False))
        ticket = recorder.finish_episode(_metadata(7))
    finally:
        harness.release.set()
        receipts = recorder.shutdown()
    assert isinstance(receipts, tuple) and tuple(receipt.ticket for receipt in receipts) == (*frames, ticket)
    receipt = receipts[-1]
    assert receipt.status == "persisted" and receipt.storage_mode == "file_only"
    assert receipt.index_id is None and receipt.error is None
    assert len(msgpack.unpackb(lz4.frame.decompress(Path(receipt.path).read_bytes()), raw=False)["steps"]) == 2
    assert recorder.shutdown() == receipts and not harness.database.db_path.with_name("demo.db.recordings.sqlite3").exists()


def test_bound_frame_ticket_requires_real_binding_and_resolves_with_end(harness_factory):
    harness = harness_factory(16, 7)
    recorder = harness.recorder
    with pytest.raises(ValueError):
        recorder.record_bound_step(**_capture_args(0, False))
    recorder.begin_episode(7, start=torch.tensor([0, 0]), position_dtype=torch.long)
    frame_ticket = recorder.record_bound_step(**_capture_args(0, False))
    second_ticket = _step(recorder, 1, False)
    with pytest.raises(ValueError):
        recorder.finish_episode(_metadata(8))
    end_ticket = recorder.finish_episode(_metadata(7))
    results, errors = harness.close_while_paused()
    assert not errors and tuple(receipt.ticket for receipt in results[0]) == (frame_ticket, second_ticket, end_ticket)
    assert frame_ticket.episode == 7 and frame_ticket.lane == 0 and frame_ticket.sequence < end_ticket.sequence
    assert all(receipt.status == "persisted" and receipt.storage_mode == "indexed" for receipt in results[0])
    assert recorder.queue.unfinished_tasks == 0
    _assert_persisted(harness, 7)


@pytest.mark.parametrize(
    "trigger,binding_witness",
    (
        (
            "CREATE TRIGGER binding_ignore BEFORE INSERT ON system_state "
            f"WHEN NEW.key='{RECORDING_BINDING_KEY}' BEGIN SELECT RAISE(IGNORE); END;",
            None,
        ),
        (
            f"CREATE TRIGGER binding_alter AFTER INSERT ON system_state WHEN NEW.key='{RECORDING_BINDING_KEY}' "
            "BEGIN UPDATE system_state SET value='{}' WHERE key=NEW.key; END;",
            "{}",
        ),
    ),
)
def test_publication_requires_committed_binding_and_retains_failed_association(tmp_path, harness_factory, trigger, binding_witness):
    with DemoDatabase(tmp_path / "demo.db") as seed:
        seed.conn.executescript(trigger)
    harness = harness_factory(16, 7)
    assert harness.database.conn.execute("SELECT COUNT(*) FROM sqlite_schema WHERE type='trigger'").fetchone()[0] == 1
    _step(harness.recorder, 0, False)
    _step(harness.recorder, 1, False)
    ticket = harness.recorder.finish_episode(_metadata(7))
    results, errors = harness.close_while_paused()
    assert not list(harness.output.rglob("*.msgpack.lz4"))
    assert harness.database.get_system_state(RECORDING_BINDING_KEY) == binding_witness
    assert errors and not results, "Recording was reported persisted without its committed family binding"
    error = errors[0]
    assert type(error).__name__ == "RecordingDrainError" and isinstance(error.receipts, tuple)
    receipt = _episode_receipt(error.receipts)
    assert receipt.ticket == ticket and receipt.status == "failed" and receipt.storage_mode == "indexed"
    assert receipt.path is None and isinstance(_cause(receipt.error), (RuntimeError, ValueError))
    with pytest.raises(type(error)) as repeated:
        harness.recorder.shutdown()
    assert repeated.value is error and repeated.value.run_id == error.run_id and repeated.value.receipts == error.receipts
    second = EpisodeRecorder(
        harness.config, harness.output, harness.database, None, run_id=harness.recorder.run_id, lane=0, locator_root=harness.output
    )
    try:
        _step(second, 0, False, episode=14)
        _step(second, 1, False, episode=14)
        second_ticket = second.finish_episode(_metadata(14))
    finally:
        second_results, second_errors = [], []
        _invoke(second.shutdown, second_results, second_errors)
    assert second_errors and not second_results, "Later publication bypassed failed association reconciliation"
    second_receipt = second_errors[0].receipts[-1]
    assert second_receipt.status == "failed" and second_receipt.ticket == second_ticket and second_receipt.path is None
    assert second_errors[0].run_id == error.run_id
    # The owner refuses every later publication while the failed association is unreconciled.
    refusal = _cause(second_receipt.error)
    assert isinstance(refusal, RuntimeError)
    assert str(refusal) == "An incomplete recording-index association requires explicit reconciliation"
    assert harness.database.get_scoped_recording(run_id=second.run_id, episode_id=14, lane=0) is None
    assert second.queue.unfinished_tasks == 0
    harness.database.close()
    if binding_witness is None:
        with DemoDatabase(harness.database.db_path) as recovered:
            assert recovered.get_system_state(RECORDING_BINDING_KEY) is None
    else:
        family = (harness.database.db_path, recording_index_path(harness.database))
        before = {path: path.read_bytes() for path in family}
        with pytest.raises((ValueError, RuntimeError)):
            DemoDatabase(harness.database.db_path)
        assert {path: path.read_bytes() for path in family} == before


def _queue_repeat(recorder, total, *, episode=7):
    frames = []
    recorder.begin_episode(episode, start=torch.tensor([0, 0]), position_dtype=torch.long)
    for step in (0, 1):
        capture = _capture_args(step, False)
        capture.update(
            reward=total / 2, extrinsic_reward=total / 4, intrinsic_reward=total / 8, shaping_reward=total / 8, composition_reward=0.0
        )
        capture.update(step_facts(step, False, total / 2, intrinsic=total / 8, shaping=total / 8))
        frames.append(recorder.record_bound_step(**capture))
    metadata = replace(
        _metadata(episode),
        total_reward=total,
        extrinsic_reward=total / 2,
        intrinsic_reward=total / 4,
        shaping_reward=total / 4,
        composition_reward=0.0,
    )
    return tuple(frames), recorder.finish_episode(metadata)


def _assert_immutable(receipt, total, *, episode=7):
    assert receipt.status == "persisted" and receipt.error is None
    path = Path(receipt.path)
    assert path.is_absolute() and path.is_file()
    raw = path.read_bytes()
    payload = msgpack.unpackb(lz4.frame.decompress(raw), raw=False)
    assert set(payload) == {"version", "metadata", "start_position", "steps", "affordances"}
    assert payload["version"] == RECORDING_FORMAT_VERSION
    assert payload["metadata"]["episode_id"] == episode and payload["metadata"]["total_reward"] == total
    assert len(payload["steps"]) == 2 and sum(frame["reward"] for frame in payload["steps"]) == total
    return raw


@pytest.mark.parametrize("route", ("step", "finish"))
def test_capacity_is_strict_and_leaves_admission_unchanged(harness_factory, route):
    harness = harness_factory(1, 7)
    recorder = EpisodeRecorder(
        harness.config, harness.output, harness.database, None, run_id="strict-capacity", lane=3, locator_root=harness.output
    )
    _step(recorder, 0, False)
    before = recorder._sequence, recorder._open_frames, recorder.queue.unfinished_tasks
    with pytest.raises(queue.Full):
        if route == "step":
            _step(recorder, 1, False)
        else:
            recorder.finish_episode(_metadata(7))
    assert (recorder._sequence, recorder._open_frames, recorder.queue.unfinished_tasks) == before
    harness.release.set()
    recorder.queue.join()
    results, errors = [], []
    _invoke(recorder.shutdown, results, errors)
    assert errors and not results and recorder.queue.unfinished_tasks == 0


def test_scoped_publication_refuses_repeat(harness_factory):
    harness = harness_factory(16, 7)
    harness.close_while_paused()
    scoped = EpisodeRecorder(
        harness.config, harness.output, harness.database, None, run_id="repeat-run", lane=0, locator_root=harness.output
    )
    _queue_repeat(scoped, 4.0)
    receipt = scoped.shutdown()[-1]
    original = _assert_immutable(receipt, 4.0)
    duplicate = EpisodeRecorder(
        harness.config, harness.output, harness.database, None, run_id="repeat-run", lane=0, locator_root=harness.output
    )
    _queue_repeat(duplicate, 6.0)
    with pytest.raises(RuntimeError) as failed:
        duplicate.shutdown()
    assert all(item.path is None and item.status == "failed" for item in failed.value.receipts)
    assert Path(receipt.path).read_bytes() == original


@pytest.mark.parametrize("evidence", ("v1_binding", "v1_index", "foreign_binding"))
def test_current_admission_preserves_earlier_or_foreign_index_evidence(tmp_path, evidence):
    metric = tmp_path / "metric.db"
    with DemoDatabase(metric) as database:
        if evidence != "v1_index":
            key = "townlet.recording-index:v1"
            if evidence == "foreign_binding":
                key = "townlet.recording-index:future"
            database.conn.execute("INSERT INTO system_state VALUES (?,?)", (key, "{}"))
            database.conn.commit()
    members = [metric]
    if evidence == "v1_index":
        index = metric.with_name(metric.name + ".recordings.sqlite3")
        connection = sqlite3.connect(index)
        connection.execute("PRAGMA user_version=1")
        connection.close()
        members.append(index)
    before = {path: path.read_bytes() for path in members}
    with pytest.raises(ValueError):
        DemoDatabase(metric)
    assert {path: path.read_bytes() for path in members} == before


@pytest.mark.parametrize("fault", ("artifact", "cleanup", "index_commit", "index_readback"))
def test_later_publication_failure_keeps_prior_immutable_success(harness_factory, monkeypatch, fault):
    import tempfile

    harness = harness_factory(16, 7)
    _queue_repeat(harness.recorder, 2.0)
    results, errors = harness.close_while_paused()
    assert not errors
    prior = results[0][-1]
    prior_raw = _assert_immutable(prior, 2.0)
    prior_row = scoped_recording_by_index(harness.database, index_id=prior.index_id)
    if fault == "artifact":

        def broken_stage(*args, **kwargs):
            raise OSError("injected artifact staging failure")

        monkeypatch.setattr(tempfile, "mkstemp", broken_stage)
    elif fault == "cleanup":
        original_unlink = Path.unlink

        def unlinking(path, *args, **kwargs):
            if path.name.startswith(".recording-"):
                raise OSError("injected temporary cleanup failure")
            return original_unlink(path, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", unlinking)
    else:
        committed = threading.Event()

        def index_authorizer(action, first, _second, _db, _trigger):
            if action == sqlite3.SQLITE_TRANSACTION and first == "COMMIT":
                if fault == "index_commit":
                    return sqlite3.SQLITE_DENY
                committed.set()
            if fault == "index_readback" and committed.is_set() and action == sqlite3.SQLITE_READ and first == "recordings":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        harness.database._index_conn.set_authorizer(index_authorizer)
    actor = EpisodeRecorder(
        harness.config, harness.output, harness.database, None, run_id=harness.recorder.run_id, lane=0, locator_root=harness.output
    )
    _queue_repeat(actor, 4.0, episode=14)
    with pytest.raises(RuntimeError) as failed:
        actor.shutdown()
    harness.database._index_conn.set_authorizer(None)
    receipt = failed.value.receipts[-1]
    error = receipt.error
    assert type(error).__name__ == "RecordingPublicationError" and receipt.status == "failed" and receipt.storage_mode == "indexed"
    assert error.path == receipt.path and error.cause is not None
    assert error.canonical_state == "not_attempted"
    if fault == "artifact":
        assert receipt.path is None and error.index_state == "not_attempted"
    else:
        assert Path(receipt.path).is_file() and receipt.path != prior.path
    if fault == "index_commit":
        assert error.index_state == "unconfirmed"
        with closing(sqlite3.connect(recording_index_path(harness.database))) as reader:
            assert reader.execute("SELECT COUNT(*) FROM recordings").fetchone() == (1,)
    if fault == "index_readback":
        assert error.index_state == "unconfirmed"
        assert len(harness.database.list_scoped_recordings(run_id=harness.recorder.run_id, lane=0)) == 2
    assert Path(prior.path).read_bytes() == prior_raw
    assert scoped_recording_by_index(harness.database, index_id=prior.index_id) == prior_row
    with pytest.raises((AttributeError, TypeError)):
        error.phase = "confirmed"
    with pytest.raises(type(failed.value)) as repeated:
        actor.shutdown()
    assert repeated.value is failed.value


def test_committed_index_then_failure_preserves_structured_primary_error(harness_factory, monkeypatch):
    fail_commit = threading.Event()
    original_connect = sqlite3.connect

    class CommitAfterFailure(sqlite3.Connection):
        def commit(self):
            super().commit()
            if fail_commit.is_set():
                raise OSError("companion commit completed before injected failure")

    def connecting(database, *args, **kwargs):
        if str(database).endswith(".recordings.sqlite3"):
            kwargs["factory"] = CommitAfterFailure
        return original_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connecting)
    harness = harness_factory(16, 7)
    _queue_repeat(harness.recorder, 2.0)
    results, errors = harness.close_while_paused()
    assert not errors
    prior = results[0][-1]
    prior_bytes = _assert_immutable(prior, 2.0)
    prior_row = scoped_recording_by_index(harness.database, index_id=prior.index_id)
    fail_commit.set()
    actor = EpisodeRecorder(
        harness.config, harness.output, harness.database, None, run_id=harness.recorder.run_id, lane=0, locator_root=harness.output
    )
    _queue_repeat(actor, 4.0, episode=14)
    with pytest.raises(RuntimeError) as failed:
        actor.shutdown()
    receipt = failed.value.receipts[-1]
    error = receipt.error
    assert error.phase == "index" and error.index_state == "unconfirmed"
    assert error.index_id == 2 and error.canonical_state == "not_attempted"
    assert error.path == receipt.path and Path(receipt.path).is_file()

    def messages(cause):
        parts = [str(cause)]
        if isinstance(cause, BaseExceptionGroup):
            for child in cause.exceptions:
                parts.extend(messages(child))
        elif hasattr(cause, "cause"):
            parts.extend(messages(cause.cause))
        return parts

    assert "companion commit completed" in " ".join(messages(error.cause))
    assert len(harness.database.list_scoped_recordings(run_id=harness.recorder.run_id, lane=0)) == 2
    assert (
        Path(prior.path).read_bytes() == prior_bytes and scoped_recording_by_index(harness.database, index_id=prior.index_id) == prior_row
    )


def test_scoped_replay_reads_only_owned_index_and_verified_file(harness_factory, tmp_path):
    harness = harness_factory(16, 7)
    harness.close_while_paused()
    for run_id, reward in (("source", 4.0), ("peer", 6.0)):
        scoped = EpisodeRecorder(harness.config, harness.output, harness.database, None, run_id=run_id, lane=0, locator_root=harness.output)
        _queue_repeat(scoped, reward)
        scoped.shutdown()

    replay = ReplayManager(harness.database, harness.output, run_id="source", lane=0)
    assert replay.load_episode(7)
    assert replay.get_metadata()["total_reward"] == 4.0
    assert not ReplayManager(harness.database, harness.output, run_id="source", lane=1).load_episode(7)
    assert not ReplayManager(harness.database, tmp_path / "other", run_id="source", lane=0).load_episode(7)
    [row] = replay.list_recordings(reason="periodic", min_reward=4, max_reward=4)
    assert row["run_id"] == "source" and row["recording_reason"] == "periodic"
    assert not replay.list_recordings(reason="different")
    assert not replay.list_recordings(limit=0)
    assert not replay.list_recordings(stage=row["curriculum_stage"] + 1)
    path = harness.output / row["file_path"]
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    assert not replay.load_episode(7)
    assert replay.get_metadata()["total_reward"] == 4.0


@pytest.mark.parametrize(("codec", "suffix"), [("none", ".msgpack"), ("lz4", ".msgpack.lz4")])
def test_scoped_replay_uses_indexed_codec(harness_factory, codec, suffix):
    harness = harness_factory(16, 7)
    _, errors = harness.close_while_paused()
    assert not errors
    config = harness.config.model_copy(update={"compression": codec})
    recorder = EpisodeRecorder(config, harness.output, harness.database, None, run_id="codec-run", lane=0, locator_root=harness.output)
    _queue_repeat(recorder, 4.0)
    receipts = recorder.shutdown()
    assert len(receipts) == 3 and all(receipt.status == "persisted" for receipt in receipts)

    replay = ReplayManager(harness.database, harness.output, run_id="codec-run", lane=0)
    [row] = replay.list_recordings()
    path = harness.output / row["file_path"]
    assert path.name == f"episode_000007{suffix}"
    assert row["codec"] == codec
    stored = path.read_bytes()
    serialized = lz4.frame.decompress(stored) if codec == "lz4" else stored
    assert msgpack.unpackb(serialized, raw=False)["metadata"]["total_reward"] == 4.0
    assert (row["file_size_bytes"], row["compressed_size_bytes"]) == (len(serialized), len(stored))
    assert replay.load_episode(7) and replay.get_metadata()["total_reward"] == 4.0

    # Keep the real bytes, size, digest and frame metadata. Change only the declared encoding.
    other_codec = "none" if codec == "lz4" else "lz4"
    with closing(sqlite3.connect(recording_index_path(harness.database))) as conn:
        conn.execute("UPDATE recordings SET codec=? WHERE index_id=?", (other_codec, row["index_id"]))
        conn.commit()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE recordings SET codec='unsupported' WHERE index_id=?", (row["index_id"],))
    assert not replay.load_episode(7)
    assert replay.get_metadata()["total_reward"] == 4.0


def test_unsupported_recording_codec_rejected_before_writer_starts(tmp_path):
    with pytest.raises(ValueError, match="compression"):
        recording_config(compression="gzip")
    output = tmp_path / "unsupported"
    # An unvalidated copy reaches the writer's own codec check.
    unvalidated = recording_config().model_copy(update={"compression": "gzip"})
    with pytest.raises(ValueError, match="RecordingCodec"):
        EpisodeRecorder(unvalidated, output, None, None, run_id="bad-codec", lane=0, locator_root=output)
    assert not output.exists()
