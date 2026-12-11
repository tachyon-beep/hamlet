"""Runner termination must agree with real recording and checkpoint publication."""

import hashlib
import json
import multiprocessing
import signal
import sqlite3
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
from threading import Event

import lz4.frame
import msgpack
import pytest

from tests.test_townlet.helpers.config_builder import PRIMARY_LEVEL_NAME
from tests.test_townlet.utils.demo_db import closed_family_paths, recording_index_path, scoped_recording_by_index
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.database import RECORDING_BINDING_KEY, DemoDatabase
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.recording.receipts import RecordingDrainError
from townlet.recording.recorder import EpisodeRecorder, RecordingWriter
from townlet.training.load_modes import select_latest_checkpoint


def _configure_recording(data):
    data["run"]["identity"]["worlds"] = 1
    data["curriculum"]["episode"]["time_limit"] = 3
    data["run"]["envelope"]["checkpoint_interval"] = 100
    data["run"]["envelope"]["recording"] = {
        "enabled": True,
        "output_dir": "recordings",
        "max_queue_size": 100,
        "lane": 0,
        "compression": "lz4",
        "criteria": {"periodic": {"interval": 1}},
    }


@pytest.mark.parametrize("case", ["ordinary", "metrics", "recordings", "status-refused", "learner-metrics"])
def test_real_sqlite_close_owns_training_status(case, tmp_path, config_pack_factory, monkeypatch):
    runner = DemoRunner(
        config_dir=config_pack_factory(modifier=_configure_recording),
        db_path=tmp_path / "metrics.db",
        checkpoint_dir=tmp_path / "checkpoints",
        world_roster=WorldRosterDeclaration(("authored-world",)),
        max_episodes=1,
        level_name=PRIMARY_LEVEL_NAME,
    )
    metric, index = None, None
    open_outputs = runner._open_training_outputs
    learner_error = RuntimeError("learner failed after completing a lane")
    status_query = "SELECT value FROM system_state WHERE key='training_status'"

    def hold_snapshot(path, query, expected):
        reader = readers.enter_context(closing(sqlite3.connect(path)))
        reader.execute("BEGIN")
        assert reader.execute(query).fetchone() == (expected,)

    def close_logger_with_snapshot(close_logger):
        nonlocal metric, index
        metric, index = runner.db.conn, runner.db._index_conn
        assert not runner.recorder.writer_thread.is_alive()
        assert runner.recorder.queue.unfinished_tasks == 0
        assert runner.db.get_system_state("training_status") == "running"
        metric.execute("PRAGMA busy_timeout=1")
        index.execute("PRAGMA busy_timeout=1")
        if case == "status-refused":
            metric.execute(
                "CREATE TRIGGER refuse_terminal_status BEFORE INSERT ON system_state "
                "WHEN NEW.key='training_status' AND NEW.value<>'running' "
                "BEGIN SELECT raise(ABORT, 'terminal status refused'); END"
            )
        if case == "recordings":
            hold_snapshot(recording_index_path(runner.db), "SELECT count(*) FROM recordings", 1)
        elif case in ("metrics", "status-refused", "learner-metrics"):
            hold_snapshot(runner.db.db_path, status_query, "running")
        return close_logger()

    def fail_training_metrics(population):
        raise learner_error

    def open_with_close_observer():
        open_outputs()
        close_logger = runner.tb_logger.close
        monkeypatch.setattr(runner.tb_logger, "close", lambda: close_logger_with_snapshot(close_logger))

    monkeypatch.setattr(runner, "_open_training_outputs", open_with_close_observer)
    if case == "learner-metrics":
        monkeypatch.setattr(VectorizedPopulation, "get_training_metrics", fail_training_metrics)

    expected_status = {"ordinary": "completed", "status-refused": "running"}.get(case, "failed")
    busy_message = "Owned SQLite family remained busy during close"
    with ExitStack() as readers:
        if case == "ordinary":
            runner.run()
            runner._cleanup()
            assert len(closed_family_paths(runner.db)) == 2
        else:
            with pytest.raises(RuntimeError) as failed:
                runner.run()
            close_error = failed.value
            if case == "learner-metrics":
                assert failed.value is learner_error
                close_error = failed.value.__cause__
            assert isinstance(close_error, RuntimeError) and str(close_error) == busy_message
            if case == "status-refused":
                secondary = close_error.__cause__
                assert isinstance(secondary, BaseExceptionGroup)
                (status_error,) = secondary.exceptions
                assert isinstance(status_error, sqlite3.IntegrityError) and str(status_error) == "terminal status refused"
            with pytest.raises(RuntimeError, match=busy_message) as repeated:
                runner._cleanup()
            assert repeated.value is close_error
            with pytest.raises(RuntimeError, match=busy_message) as db_repeated:
                runner.db.close()
            assert db_repeated.value is close_error
            with pytest.raises(RuntimeError, match="requires successful drain/close"):
                closed_family_paths(runner.db)
            with closing(sqlite3.connect(runner.db.db_path)) as fresh_reader:
                assert fresh_reader.execute(status_query).fetchone() == (expected_status,)

    for connection in metric, index:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connection.execute("SELECT 1")
    with closing(DemoDatabase(runner.db.db_path)) as observed:
        (row,) = observed.list_scoped_recordings(run_id=runner.training_run.run_id, lane=0)
        assert scoped_recording_by_index(observed, index_id=row["index_id"]) == row
        status = observed.get_system_state("training_status")
    compressed = (runner.recordings_root / row["file_path"]).read_bytes()
    assert hashlib.sha256(compressed).hexdigest() == row["file_sha256"]
    artifact = msgpack.unpackb(lz4.frame.decompress(compressed), raw=False)
    assert artifact["metadata"] == json.loads(row["metadata_json"])
    assert row["frame_count"] == len(artifact["steps"]) == 3
    assert status == expected_status


@pytest.mark.parametrize(
    ("fault", "expected_status", "error_type"),
    [
        ("writer-before", "running", sqlite3.OperationalError),
        ("writer-after", "completed", None),
        ("reader-after", "completed", None),
        ("data-close-before", "failed", OSError),
        ("data-close-after", "failed", OSError),
        ("publisher-commit-before", "running", OSError),
        ("publisher-commit-after", "completed", OSError),
        ("publisher-close-before", "completed", OSError),
        ("publisher-close-after", "completed", OSError),
    ],
)
def test_sqlite_terminal_publication_commit_boundary(fault, expected_status, error_type, tmp_path, monkeypatch):
    metrics = tmp_path / "metrics.db"
    status_query = "SELECT value FROM system_state WHERE key='training_status'"
    injected = OSError(fault)
    connect = sqlite3.connect
    data_handles, auxiliary_handles = [], []
    pinned_status = []

    class ObservedConnection(sqlite3.Connection):
        terminal_write = False

        def execute(self, sql, parameters=(), /):
            if self.role == "publisher" and sql == "BEGIN IMMEDIATE":
                assert super().execute("PRAGMA busy_timeout").fetchone() == (1,)
                for owner in (*data_handles, episode):
                    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
                        owner.execute("SELECT 1")
                if fault == "writer-before":
                    external.execute("BEGIN IMMEDIATE")
            result = super().execute(sql, parameters)
            if sql.startswith("INSERT OR REPLACE INTO system_state") and parameters == ("training_status", "completed"):
                self.terminal_write = True
            return result

        def commit(self):
            if self.role == "publisher" and fault == "publisher-commit-before":
                raise injected
            super().commit()
            if self.role == "publisher" and fault == "publisher-commit-after":
                raise injected
            if self.terminal_write and fault == "writer-after":
                external.execute("BEGIN IMMEDIATE")
            elif self.terminal_write and fault == "reader-after":
                external.execute("BEGIN")
                pinned_status.append(external.execute(status_query).fetchone())

        def close(self):
            if fault == f"{self.role}-close-before":
                raise injected
            super().close()
            if fault == f"{self.role}-close-after":
                raise injected

    def connect_with_faults(database, **kwargs):
        if database == metrics:
            connection = connect(database, factory=ObservedConnection, **kwargs)
            connection.role = "data"
            data_handles.append(connection)
            return connection
        if database == metrics.as_uri() + "?mode=rw":
            connection = connect(database, factory=ObservedConnection, **kwargs)
            connection.role = "auxiliary"
            auxiliary_handles.append(connection)
            return connection
        return connect(database, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect_with_faults)
        db = DemoDatabase(metrics)
        (data,) = data_handles
        episode, publisher = db._episode_conn, db._status_conn
        assert db.conn is data and episode is not publisher
        assert len(auxiliary_handles) == 2 and set(auxiliary_handles) == {episode, publisher}
        episode.role = "episode"
        publisher.role = "publisher"
        assert not publisher.in_transaction
        db.set_system_state("training_status", "running")
        db.conn.execute("PRAGMA busy_timeout=1")
        with closing(connect(metrics)) as external:
            if error_type is None:
                db.close_training(status="completed")
                db.close()
                assert external.in_transaction
                if fault == "reader-after":
                    assert pinned_status == [("completed",)]
            else:
                with pytest.raises(error_type) as reported:
                    db.close_training(status="completed")
                with pytest.raises(error_type) as repeated:
                    db.close()
                assert repeated.value is reported.value
                if error_type is OSError:
                    assert reported.value is injected
                else:
                    assert str(reported.value) == "database is locked"
                if fault.startswith("publisher-") and expected_status == "completed":
                    assert any("Training status 'completed'" in note for note in reported.value.__notes__)
                with pytest.raises(RuntimeError, match="requires successful drain/close"):
                    closed_family_paths(db)
            external.rollback()
    assert data_handles == [data]
    assert len(auxiliary_handles) == 2 and set(auxiliary_handles) == {episode, publisher}
    for connection in data_handles + auxiliary_handles:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connection.execute("SELECT 1")
    with closing(connect(metrics)) as observer:
        assert observer.execute(status_query).fetchone() == (expected_status,)


@pytest.mark.parametrize("status", [None, "completed"])
def test_admitted_sqlite_owner_closes_from_another_thread(status, tmp_path, monkeypatch):
    metrics = tmp_path / "metrics.db"
    with DemoDatabase(metrics) as db:
        db.set_system_state("training_status", "running")
        publisher = db._status_conn

        def reject_reopen(*args, **kwargs):
            pytest.fail("SQLite connect called during close")

        with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as worker:
            patch.setattr(sqlite3, "connect", reject_reopen)
            if status is None:
                worker.submit(db.close).result()
            else:
                worker.submit(db.close_training, status=status).result()
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            publisher.execute("SELECT 1")
    with DemoDatabase(metrics) as observed:
        assert observed.get_system_state("training_status") == (status or "running")


def test_sqlite_admission_failure_closes_open_handles(tmp_path, monkeypatch):
    metrics = tmp_path / "metrics.db"
    with DemoDatabase(metrics) as db:
        db._ensure_recording_index()
        index = recording_index_path(db)
    index_uri = index.as_uri() + "?mode=rw"
    connect = sqlite3.connect
    connections = {}
    injected = OSError("recording index admission failed")

    class FailingIndexConnection:
        """Real index connection whose first admission statement fails."""

        def __init__(self, connection):
            self._connection = connection

        def execute(self, sql, *args):
            if sql.startswith("PRAGMA journal_mode"):
                raise injected
            return self._connection.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._connection, name)

    def observe_connect(database, **kwargs):
        connection = connect(database, **kwargs)
        if database in (metrics, metrics.as_uri() + "?mode=rw", index_uri):
            connections[database] = connection
        return FailingIndexConnection(connection) if database == index_uri else connection

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", observe_connect)
        with pytest.raises(OSError) as reported:
            DemoDatabase(metrics)
    assert reported.value is injected
    assert len(connections) == 3
    for connection in connections.values():
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connection.execute("SELECT 1")
    with DemoDatabase(metrics) as reopened:
        assert json.loads(reopened.get_system_state(RECORDING_BINDING_KEY))["index_name"] == index.name


def test_training_status_refuses_replacement_metrics_file(tmp_path, monkeypatch):
    metrics, replacement, original = (tmp_path / name for name in ("metrics.db", "replacement.db", "original.db"))
    with DemoDatabase(replacement) as other:
        other.set_system_state("training_status", "replacement")
    db = DemoDatabase(metrics)
    db.set_system_state("training_status", "running")
    release = db._release_connection

    def replace_metrics_on_release(connection, errors, *, committed_status):
        release(connection, errors, committed_status=committed_status)
        if connection is db.conn:
            metrics.rename(original)
            replacement.rename(metrics)

    monkeypatch.setattr(db, "_release_connection", replace_metrics_on_release)
    with pytest.raises(ValueError, match="Metrics file identity changed") as refused:
        db.close_training(status="completed")
    with pytest.raises(ValueError) as repeated:
        db.close()
    assert refused.value is repeated.value
    for path, status in ((original, "running"), (metrics, "replacement")):
        with DemoDatabase(path) as observed:
            assert observed.get_system_state("training_status") == status


@pytest.mark.parametrize(
    "case",
    [
        "ordinary",
        "signal",
        "keyboard",
        "writer",
        "learner-writer",
        "metrics",
        "learner-metrics",
        "early-stop",
        "join-interrupt",
        "join-writer",
    ],
)
def test_runner_cleanup_persists_or_reports_failure(case, tmp_path, config_pack_factory):
    config_dir = config_pack_factory(modifier=_configure_recording)
    # A separate process lets the parent end a genuine deadlock even inside executor shutdown.
    child = multiprocessing.get_context("spawn").Process(target=_run_cleanup_case, args=(case, tmp_path, config_dir))
    child.start()
    try:
        child.join(timeout=900)
        assert not child.is_alive(), f"{case} cleanup deadlocked (15-minute watchdog)"
        assert child.exitcode == 0, f"{case} cleanup child exited with status {child.exitcode}"
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()


def _run_cleanup_case(case, tmp_path, config_dir):
    with pytest.MonkeyPatch.context() as monkeypatch:
        _exercise_cleanup(case, tmp_path, config_dir, monkeypatch)


def _exercise_cleanup(case, tmp_path, config_dir, monkeypatch):
    episodes = 2 if case == "ordinary" else 1
    runner = DemoRunner(
        config_dir=config_dir,
        db_path=tmp_path / "metrics.db",
        checkpoint_dir=tmp_path / "checkpoints",
        world_roster=WorldRosterDeclaration(("authored-world",)),
        max_episodes=episodes,
        level_name=PRIMARY_LEVEL_NAME,
    )
    events = []
    terminal_states = []
    drain_entered, writing, second_entered, join_retried = Future(), Future(), Future(), Future()
    release_writer = Event()
    interrupted_join = case in ("join-interrupt", "join-writer")
    writer_failed = case in ("writer", "learner-writer", "join-writer")
    refusal = OSError("selected episode index refused")
    learner = RuntimeError("post-boundary learner failure")
    learner_cause = ValueError("learner input refused")
    keyboard = KeyboardInterrupt("keyboard stop at completed boundary")
    metric_error = OSError("final metrics refused")
    write = RecordingWriter._write_episode
    open_outputs = runner._open_training_outputs
    drain = EpisodeRecorder.shutdown
    training_metrics = VectorizedPopulation.get_training_metrics
    publish = runner._publish_checkpoint
    capture = EpisodeRecorder.record_bound_step

    def gated_write(writer, metadata):
        # Pause outside the publication transaction, which owns the shared DB lock.
        if metadata.episode_id == episodes - 1:
            writing.set_result(None)
            release_writer.wait()
        return write(writer, metadata)

    def observe_drain(recorder):
        if interrupted_join and not drain_entered.done():
            real_join = recorder.writer_thread.join

            def interrupt_then_join():
                if "join-interrupted" not in events:
                    events.append("join-interrupted")
                    raise keyboard
                join_retried.set_result(None)
                real_join()

            monkeypatch.setattr(recorder.writer_thread, "join", interrupt_then_join)
        if not drain_entered.done():
            drain_entered.set_result(None)
        try:
            return drain(recorder)
        finally:
            if not recorder.writer_thread.is_alive():
                events.append("drained")

    def observe_publish(*, save_reason):
        result = publish(save_reason=save_reason)
        events.append(f"checkpoint-{save_reason}")
        return result

    def observe_capture(recorder, **kwargs):
        result = capture(recorder, **kwargs)
        if case == "signal":
            assert (result.episode, result.lane, result.sequence) == (runner.current_episode, 0, 0)
            runner._handle_shutdown(signal.SIGINT, None)
        return result

    def retrieve_training_metrics(population):
        if case in ("learner-writer", "learner-metrics"):
            if case == "learner-metrics":
                raise learner from learner_cause
            raise learner
        if case == "keyboard":
            raise keyboard
        return training_metrics(population)

    def open_with_lifecycle_observers():
        open_outputs()
        insert = runner.db.insert_scoped_recording
        close_training, close_logger = runner.db.close_training, runner.tb_logger.close
        set_state = runner.db.set_system_state
        publish_status = runner.db._publish_training_status
        hyperparameters = runner.tb_logger.log_in_stream_hparams

        def observe_insert(**kwargs):
            if writer_failed:
                events.append("refused")
                raise refusal
            result = insert(**kwargs)
            events.append("committed")
            return result

        def observe_status(key, value):
            if key == "training_status":
                terminal_states.append(value)
                events.append(value)
            return set_state(key, value)

        def observe_terminal_status(status, timeout, errors):
            terminal_states.append(status)
            events.append(status)
            return publish_status(status, timeout, errors)

        def observe_db_close(*, status):
            events.append("db-close-start")
            try:
                return close_training(status=status)
            finally:
                events.append("db-close")

        def observe_logger_close():
            events.append("logger-close")
            return close_logger()

        def emit_hparams(*, hparams, metrics, step):
            if metrics and case in ("metrics", "learner-metrics"):
                raise metric_error
            return hyperparameters(hparams=hparams, metrics=metrics, step=step)

        monkeypatch.setattr(runner.db, "insert_scoped_recording", observe_insert)
        monkeypatch.setattr(runner.db, "set_system_state", observe_status)
        monkeypatch.setattr(runner.db, "_publish_training_status", observe_terminal_status)
        monkeypatch.setattr(runner.db, "close_training", observe_db_close)
        monkeypatch.setattr(runner.tb_logger, "close", observe_logger_close)
        monkeypatch.setattr(runner.tb_logger, "log_in_stream_hparams", emit_hparams)

    monkeypatch.setattr(runner, "_open_training_outputs", open_with_lifecycle_observers)
    monkeypatch.setattr(runner, "_publish_checkpoint", observe_publish)
    monkeypatch.setattr(RecordingWriter, "_write_episode", gated_write)
    monkeypatch.setattr(EpisodeRecorder, "shutdown", observe_drain)
    monkeypatch.setattr(EpisodeRecorder, "record_bound_step", observe_capture)
    monkeypatch.setattr(VectorizedPopulation, "get_training_metrics", retrieve_training_metrics)

    def execute():
        try:
            if case == "early-stop":
                runner._handle_shutdown(signal.SIGINT, None)
                runner.run()
            else:
                with runner:
                    runner.run()
        except BaseException as error:
            return error
        return None

    def concurrent_cleanup():
        second_entered.set_result(None)
        try:
            runner._cleanup()
        except Exception as error:
            return error
        return None

    concurrent = case in ("ordinary", "writer", "learner-writer")
    with ThreadPoolExecutor(max_workers=2) as pool:
        execution = pool.submit(execute)

        def require_milestone(milestone, description):
            wait((milestone, execution), return_when=FIRST_COMPLETED)
            assert milestone.done(), f"run exited before {description}: {execution.result()!r}"

        second = None
        try:
            if case != "early-stop":
                if case != "signal":  # the signalled episode is discarded before any write
                    require_milestone(writing, "writer admission")
                require_milestone(drain_entered, "recorder drain")
                if interrupted_join:
                    require_milestone(join_retried, "retrying interrupted writer join")
                    assert runner.recorder.writer_thread.is_alive()
                    assert runner.recorder.queue.unfinished_tasks > 0
                    assert "logger-close" not in events
                if concurrent:
                    second = pool.submit(concurrent_cleanup)
                    require_milestone(second_entered, "concurrent cleanup")
                assert "db-close-start" not in events
        finally:
            release_writer.set()
        result = execution.result()
        other = second.result() if second is not None else None

    if writer_failed:
        failure = result if case == "writer" else result.__cause__
        assert isinstance(failure, RecordingDrainError)
        if concurrent:
            assert other is failure
        assert failure.__cause__.__cause__ is refusal
        assert failure.run_id == runner.training_run.run_id
        assert failure.receipts and all(receipt.status == "failed" for receipt in failure.receipts)
        replayed = keyboard if interrupted_join else failure
        with pytest.raises(type(replayed)) as repeated:
            runner._cleanup()
        assert repeated.value is replayed
    elif case == "join-interrupt":
        assert result is keyboard
        with pytest.raises(KeyboardInterrupt) as repeated:
            runner._cleanup()
        assert repeated.value is keyboard
    else:
        assert other is None
        runner._cleanup()

    if case in ("learner-writer", "learner-metrics"):
        assert result is learner
        assert "retrieve_training_metrics" in [frame.name for frame in traceback.extract_tb(result.__traceback__)]
        if case == "learner-metrics":
            assert isinstance(result.__cause__, BaseExceptionGroup)
            assert result.__cause__.exceptions == (learner_cause, metric_error)
    elif case == "metrics":
        assert result is metric_error
    elif case in ("keyboard", "join-interrupt", "join-writer"):
        assert result is keyboard
    elif not writer_failed:
        assert result is None

    if case == "ordinary":
        status = "completed"
    elif case in ("early-stop", "signal", "keyboard", "join-interrupt"):
        status = "interrupted"
    else:
        status = "failed"
    assert terminal_states == ([status] if case == "early-stop" else ["running", status])
    assert events.count("db-close-start") == events.count("db-close") == events.count("logger-close") == events.count("drained") == 1
    assert events.index("drained") < events.index("db-close-start") < events.index(status) < events.index("db-close")
    if writer_failed:
        assert "checkpoint-final" not in events
    elif case in ("ordinary", "signal", "early-stop"):
        assert events.count("checkpoint-final") == 1
        assert events.index("drained") < events.index("checkpoint-final") < events.index(status)
    assert not runner.recorder.writer_thread.is_alive()
    assert runner.recorder.queue.unfinished_tasks == 0
    with closing(DemoDatabase(runner.db.db_path)) as observed:
        assert observed.get_system_state("training_status") == status
        run_id = runner.training_run.run_id
        rows = observed.list_scoped_recordings(run_id=run_id, lane=0)
        if case in ("early-stop", "signal") or writer_failed:
            # A signalled stop discards its open episode; its provisional frames reach no sink.
            assert rows == []
        else:
            assert [row["episode_id"] for row in rows] == list(range(episodes))
            assert max(i for i, event in enumerate(events) if event == "committed") < events.index("drained")
            for row in rows:
                assert row["run_id"] == run_id and row["lane"] == 0
                compressed = (runner.recordings_root / row["file_path"]).read_bytes()
                assert hashlib.sha256(compressed).hexdigest() == row["file_sha256"]
                artifact = msgpack.unpackb(lz4.frame.decompress(compressed), raw=False)
                assert artifact["metadata"] == json.loads(row["metadata_json"])
                assert artifact["metadata"]["episode_id"] == row["episode_id"]
                assert artifact["metadata"]["completion_reason"] == row["completion_reason"] == "cap"
                assert len(artifact["steps"]) == row["frame_count"] == 3
        if case in ("ordinary", "signal"):
            latest = select_latest_checkpoint(runner.checkpoint_dir, run_id=run_id)
            # A signalled stop discards its open episode and publishes the previous boundary.
            assert latest is not None and latest.next_episode == (0 if case == "signal" else episodes)
            assert json.loads(observed.get_system_state("checkpoint_frontier")) == {
                "sequence": latest.sequence,
                "next_episode": latest.next_episode,
            }
