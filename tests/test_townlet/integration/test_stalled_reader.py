"""A process that stops while it reads the run's databases. It must not fail the run, and nothing it leaves may hide the results."""

from __future__ import annotations

import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import pytest

from tests.test_townlet.helpers.transactions import transaction_pack
from townlet.demo.database import (
    DemoDatabase,
    inspect_recording_index,
    read_attempt_history,
    read_checkpoint_frontier,
    read_existing_demo_snapshot,
    read_recording_roots,
    read_scoped_recordings,
    read_system_state,
)
from townlet.demo.runner import DemoRunner

EPISODES = 3
HOLD = """
import sqlite3, sys, time
connection = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
for _ in range(6000):
    if connection.execute("SELECT 1 FROM sqlite_schema WHERE name=?", (sys.argv[2],)).fetchall():
        break
    time.sleep(0.01)
connection.execute("BEGIN")
connection.execute("SELECT * FROM sqlite_schema").fetchall()
connection.execute(f"SELECT * FROM {sys.argv[2]}").fetchall()
print("held", flush=True)
time.sleep(600)
"""


@contextmanager
def _stopped_reader(path: Path, table: str) -> Iterator[subprocess.Popen[str]]:
    """A real process, stopped by the system in the middle of a read."""
    reader = subprocess.Popen([sys.executable, "-c", HOLD, str(path), table], stdout=subprocess.PIPE, text=True)
    try:
        assert reader.stdout is not None and reader.stdout.readline().strip() == "held"
        reader.send_signal(signal.SIGSTOP)
        os.waitid(os.P_PID, reader.pid, os.WSTOPPED | os.WNOWAIT)
        yield reader
    finally:
        reader.kill()
        reader.wait(30)
        reader.stdout.close()


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    return transaction_pack(tmp_path / "pack", worlds=2, episodes=EPISODES, record=True)


def _train(pack: Path, root: Path, *, episodes: int, held: str | None) -> tuple[DemoRunner, bool]:
    """Train, with a reader that stops before the run's last save if ``held`` names a database. Return whether it still lived at the end."""
    runner = DemoRunner(pack, root / "metrics.db", root / "models", level_name="L0", max_episodes=episodes)
    if held is None:
        with runner:
            runner.run()
        return runner, False
    path, table = {"metrics": ("metrics.db", "attempts"), "recordings": ("metrics.db.recordings.sqlite3", "recordings")}[held]
    publish, readers = runner._publish_checkpoint, []

    def save(**reason: object) -> None:
        if not readers and runner.current_episode == 1:
            # The recorder creates its database in its own time.
            deadline = time.monotonic() + 60
            while not Path(f"{root / path}-wal").exists():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            readers.append(_stopped_reader(root / path, table))
            readers[0].__enter__()
        publish(**reason)  # type: ignore[arg-type]

    runner._publish_checkpoint = save  # type: ignore[method-assign]
    try:
        with runner:
            runner.run()
        return runner, bool(readers)
    finally:
        for reader in readers:
            reader.__exit__(None, None, None)


@pytest.mark.parametrize("held", ["metrics", "recordings"])
def test_a_reader_stopped_at_the_end_neither_fails_the_run_nor_hides_it(
    tmp_path: Path, pack: Path, held: str, caplog: pytest.LogCaptureFixture
) -> None:
    runner, stopped = _train(pack, tmp_path, episodes=2, held=held)
    assert stopped and runner.result is not None and runner.result.status == "completed"
    metrics, index = tmp_path / "metrics.db", tmp_path / "metrics.db.recordings.sqlite3"
    left, closed = (metrics, index) if held == "metrics" else (index, metrics)
    assert f"{left} keeps its write-ahead log" in caplog.text and f"{closed} keeps" not in caplog.text
    assert Path(f"{left}-wal").stat().st_size > 0 and not Path(f"{closed}-wal").exists()

    # Everything that reads a stopped run finds all of it.
    assert read_system_state(metrics, "training_status") == "completed"
    assert [row.status for row in read_attempt_history(metrics, limit=None)] == ["retained"] * 2
    assert read_checkpoint_frontier(metrics).next_episode == 2
    (recording_root,) = read_recording_roots(metrics)
    assert recording_root.parts[0] == "recordings"
    recordings = read_scoped_recordings(metrics, run_id=runner.training_run.run_id, lane=None)
    assert [row["episode_id"] for row in recordings] == [0, 1]

    # What needs a closed database says so, names the file and gives a command that works.
    with pytest.raises(ValueError, match="needs a closed database") as refused:
        if held == "metrics":
            with read_existing_demo_snapshot(metrics, exclusive_custody=True):
                pass
        else:
            inspect_recording_index(index, {})
    assert str(left) in str(refused.value)
    command = str(refused.value).partition("close it with: python ")[2]
    subprocess.run(f"{sys.executable} {command}", shell=True, check=True, capture_output=True)
    assert not Path(f"{left}-wal").exists()
    with read_existing_demo_snapshot(metrics, exclusive_custody=True) as connection:
        assert connection.execute("SELECT count(*) FROM episodes").fetchone() == (2,)


def test_the_next_launch_goes_on_from_a_log_that_a_reader_left_behind(tmp_path: Path, pack: Path) -> None:
    (tmp_path / "held").mkdir()
    (tmp_path / "plain").mkdir()
    for root, held in ((tmp_path / "held", "metrics"), (tmp_path / "plain", None)):
        _train(pack, root, episodes=2, held=held)
        assert Path(f"{root / 'metrics.db'}-wal").exists() == (held is not None)
        runner, _ = _train(pack, root, episodes=EPISODES, held=None)
        assert runner.result is not None and runner.result.status == "completed"
        assert not Path(f"{root / 'metrics.db'}-wal").exists()
        with DemoDatabase(root / "metrics.db") as database:
            assert [row.status for row in database.attempt_history()] == ["retained"] * EPISODES
    rows = []
    for name in ("held", "plain"):
        with closing(sqlite3.connect(tmp_path / name / "metrics.db")) as connection:
            rows.append(connection.execute("SELECT episode_id,total_reward,live_transitions FROM episodes").fetchall())
    assert rows[0] == rows[1] and len(rows[0]) == EPISODES


def test_a_launch_starts_and_ends_while_the_reader_is_still_stopped(tmp_path: Path, pack: Path) -> None:
    _train(pack, tmp_path, episodes=1, held=None)
    with _stopped_reader(tmp_path / "metrics.db", "attempts"):
        runner, _ = _train(pack, tmp_path, episodes=2, held=None)
        assert runner.result is not None and runner.result.status == "completed"
        assert read_system_state(tmp_path / "metrics.db", "training_status") == "completed"
    assert [row.status for row in read_attempt_history(tmp_path / "metrics.db", limit=None)] == ["retained"] * 2
