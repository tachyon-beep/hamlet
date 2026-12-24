"""A practice run beside its viewer. Every watched trainer here is a real launch in its own process."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.helpers.practice import LEVEL, copy_counters
from tests.test_townlet.integration.test_practice_training import LEARNED, _batches, _changes, _run, _set
from tests.test_townlet.integration.test_training_ends import ROOT, _join, _rest, _silent, _until
from townlet.demo.database import read_attempt_history, read_scoped_recordings
from townlet.demo.run_identity import read_training_run
from townlet.demo.training_feed import DEFAULT_FEED_BYTES, feed_path
from townlet.recording.replay import ReplayManager
from townlet.training.checkpoint_utils import load_checkpoint_publication
from townlet.training.load_modes import select_latest_checkpoint

EPISODES = 10
WATCHED = 6

#: Runs ``scripts/run_demo.py`` unchanged, except that training waits before its first decision until a file exists,
#: and that the process kills itself around the chosen call of one function.
LAUNCH = """
import os, runpy, signal, sys, time
import townlet.demo.runner as runner
from townlet.population.vectorized import VectorizedPopulation

gate, site, side, call = sys.argv.pop(1), sys.argv.pop(1), sys.argv.pop(1), int(sys.argv.pop(1))
step = VectorizedPopulation.step_population

def wait(population, env):
    while not os.path.exists(gate):
        time.sleep(0.01)
    return step(population, env)

VectorizedPopulation.step_population = wait
if site:
    owner = runner.DemoRunner if hasattr(runner.DemoRunner, site) else runner
    real, calls = getattr(owner, site), []

    def lethal(*args, **kwargs):
        calls.append(None)
        if len(calls) == call and side == "before":
            os.kill(os.getpid(), signal.SIGKILL)
        result = real(*args, **kwargs)
        if len(calls) == call:
            os.kill(os.getpid(), signal.SIGKILL)
        return result

    setattr(owner, site, lethal)
sys.argv[0] = "scripts/run_demo.py"
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.fixture
def quick(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Ten worlds that move between the counters under ordinary play. Every fourth batch is saved."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack = copy_counters(tmp_path)
    _set(pack, "run", lambda run: (run["identity"].update(worlds=10, episodes=60), run["envelope"].update(checkpoint_interval=4)))
    rules = ["window_count >= 5 and window_sum >= 2.0", "batches_at_stage >= 2"]
    _set(pack, "practice", lambda plan: [entry.update(when=rule) for entry, rule in zip(plan["transitions"], rules, strict=True)])
    return pack


def _record(pack: Path) -> None:
    criteria = {"periodic": {"interval": 1}}
    recording = {"output_dir": "recordings", "max_queue_size": 100, "compression": "lz4", "criteria": criteria, "lane": WATCHED}
    _set(pack, "run", lambda run: run["envelope"].update(recording=recording))


@contextmanager
def _launch(pack: Path, root: Path, gate: Path, kill: tuple[str, str, int] = ("", "", 0)) -> Iterator[tuple[subprocess.Popen[bytes], int]]:
    root.mkdir(exist_ok=True)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    options = {"config": pack, "level": LEVEL, "episodes": EPISODES, "inference-port": port, "watch-world": f"w{WATCHED}"}
    options |= {"metrics-db": root / "metrics.db", "checkpoint-dir": root / "models"}
    arguments = [str(part) for name, value in options.items() for part in (f"--{name}", value)]
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT / "src")}
    # The last bits of a CPU sum depend on the thread count, so the launch uses as many as the run it is compared with.
    # PyTorch follows MKL_NUM_THREADS where both are set.
    environment["OMP_NUM_THREADS"] = environment["MKL_NUM_THREADS"] = str(torch.get_num_threads())
    with (root / "log").open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", LAUNCH, str(gate), *map(str, kill), *arguments], cwd=ROOT, env=environment, stdout=log, stderr=log
        )
        try:
            yield process, port
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(30)


def _learned(root: Path) -> dict[str, Any]:
    run_id = read_training_run(root / "metrics.db").run_id
    latest = select_latest_checkpoint((root / "models").absolute(), run_id=run_id)
    assert latest is not None
    _, checkpoint = load_checkpoint_publication(latest.path, source_run_id=run_id, requested_mode="learned_fresh_episode")
    return {name: checkpoint[name] for name in LEARNED}


def _decisions(root: Path) -> list[tuple[Any, ...]]:
    return [(batch["batch_episode"], batch["practice"], batch["candidate"], batch["lanes"]) for batch in _batches(root)]


def _recorded(root: Path) -> dict[int, list[dict[str, Any]]]:
    """The recorded steps of each batch. The files on disk are exactly the indexed ones."""
    run_id = read_training_run(root / "metrics.db").run_id
    rows = read_scoped_recordings(root / "metrics.db", run_id=run_id, lane=WATCHED)
    files = [path for path in (root / "models").rglob("*") if path.is_file() and "recordings" in path.parts]
    (folder,) = (root / "models").iterdir()
    assert len(files) == len(rows)
    manager = ReplayManager(root / "metrics.db", folder, run_id=run_id, lane=WATCHED)
    episodes = {row["episode_id"]: manager.read_episode(row["episode_id"]) for row in rows}
    assert None not in episodes.values()
    return {episode: payload["steps"] for episode, payload in episodes.items()}


def _shown(messages: list[dict[str, Any]]) -> list[tuple[int, int, float]]:
    """Each world plays one episode per batch, and counts its own from one."""
    updates = [message for message in messages if message["type"] == "state_update"]
    return [(update["decision"]["world_episode"] - 1, update["decision"]["tick"], update["reward"]) for update in updates]


def _paid(recorded: dict[int, list[dict[str, Any]]]) -> list[tuple[int, int, float]]:
    return [(episode, tick, step["reward"]) for episode, steps in sorted(recorded.items()) for tick, step in enumerate(steps)]


def test_a_watched_and_recorded_practice_run_is_the_run_nobody_watched(quick: Path, tmp_path: Path) -> None:
    _run(quick, tmp_path / "alone", max_episodes=EPISODES)
    assert {stage for _, stage in _changes(tmp_path / "alone")} == {"near", "far"}
    _record(quick)
    root, gate = tmp_path / "watched", tmp_path / "go"
    with _launch(quick, root, gate) as (process, port):
        follower, silent = _join(process, port), _silent(port)
        assert _until(follower, "source")["world_id"] == f"w{WATCHED}"
        gate.touch()
        messages, code = _rest(follower)
        silent.close()
        assert (process.wait(60), code) == (0, 1001)
    assert_checkpoint_equal(_learned(root), _learned(tmp_path / "alone"))
    assert _decisions(root) == _decisions(tmp_path / "alone")
    # The follower, the recording and the run agree on every payment of the watched world, and nothing was dropped.
    recorded = _recorded(root)
    assert _shown(messages) == _paid(recorded) and sorted(recorded) == list(range(EPISODES))
    assert not [message for message in messages if message["type"] == "gap"]
    stages = {batch["batch_episode"]: batch["practice"]["stage"] for batch in _batches(root)}
    assert {(m["decision"]["world_episode"] - 1, m["decision"]["stage"]) for m in messages if m["type"] == "state_update"} == set(
        stages.items()
    )
    assert feed_path(root / "metrics.db").stat().st_size == DEFAULT_FEED_BYTES


@pytest.mark.parametrize("site", ["decided", "accepted", "saved"])
def test_a_killed_boundary_leaves_one_history_for_everyone(quick: Path, tmp_path: Path, site: str) -> None:
    """The trainer dies without any cleanup: after deciding, before recording the batch, or between a save and its record."""
    _record(quick)
    whole = tmp_path / "whole"
    _run(quick, whole, max_episodes=EPISODES)
    lost = next(batch for batch, _ in _changes(whole) if batch > 4 and batch % 4 != 3)
    kill, resumes_at = {
        "decided": (("_advance_practice", "after", lost + 1), 4),
        "accepted": (("_publish_owned_episode", "before", lost + 1), 4),
        # The second periodic save is complete on disk. The metrics do not know it yet.
        "saved": (("publish_next_checkpoint", "after", 2), 8),
    }[site]
    root, first, second = tmp_path / "cut", tmp_path / "first", tmp_path / "second"
    with _launch(quick, root, first, kill) as (process, port):
        before = _join(process, port)
        first.touch()
        seen, _ = _rest(before)
        assert process.wait(30) == -signal.SIGKILL
    assert [message["ended"] for message in seen if message["type"] == "source"][-1] == "unknown"
    abandoned = {row.attempt_id for row in read_attempt_history(root / "metrics.db", limit=None) if row.batch_episode >= resumes_at}
    assert bool(abandoned) == (site != "saved")

    with _launch(quick, root, second) as (process, port):
        after = _join(process, port)
        assert _until(after, "source")["ended"] is None
        second.touch()
        rest, _ = _rest(after)
        assert process.wait(60) == 0
    assert_checkpoint_equal(_learned(root), _learned(whole))
    assert _decisions(root) == _decisions(whole)
    recorded = _recorded(root)
    assert recorded == _recorded(whole)
    # Both spectators together hold each surviving decision once. What the first one saw of a lost attempt is withdrawn.
    history = read_attempt_history(root / "metrics.db", limit=None)
    assert {row.attempt_id for row in history if row.status == "withdrawn"} == abandoned
    assert {row.batch_episode for row in history if row.status == "retained"} == set(range(EPISODES))
    kept = [message for message in [*seen, *rest] if message["type"] != "state_update" or message["decision"]["attempt"] not in abandoned]
    assert _shown(kept) == _paid(recorded)
    told = {message["attempt"] for message in rest if message["type"] == "status" and message["status"] == "withdrawn"}
    assert abandoned <= told
