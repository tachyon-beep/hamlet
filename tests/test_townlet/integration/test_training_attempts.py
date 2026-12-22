"""Every playing of a batch episode is an attempt. The run database shows which one counts and why others do not."""

from __future__ import annotations

import multiprocessing
import os
import signal
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.helpers.transactions import transaction_pack
from townlet.demo.attempts import AttemptRecord
from townlet.demo.database import DemoDatabase, read_attempt_history
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation

TICKS = 32
EPISODES = 3


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    return transaction_pack(tmp_path / "pack", worlds=2, episodes=EPISODES)


def _runner(pack: Path, root: Path, **options) -> DemoRunner:
    return DemoRunner(pack, root / "metrics.db", root / "models", level_name="L0", **options)


def _run(pack: Path, root: Path, **options) -> DemoRunner:
    with _runner(pack, root, **options) as runner:
        runner.run()
    return runner


def _history(root: Path) -> list[tuple]:
    """(batch episode, status, ticks, save, reason) in the order the attempts were opened."""
    records = read_attempt_history(root / "metrics.db", limit=None)
    assert len({record.attempt_id for record in records}) == len(records)
    assert all(record.world_episodes == (record.batch_episode + 1,) * 2 for record in records)
    return [(record.batch_episode, record.status, record.ticks, record.sequence, record.reason) for record in records]


def _learning(runner: DemoRunner) -> dict:
    checkpoint = runner._last_native_checkpoint
    return {key: checkpoint[key] for key in ("population_state", "curriculum_state", "vfs_random_state", "native_boundary")}


RETAINED = [(episode, "retained", TICKS, episode + 1, None) for episode in range(EPISODES)]


def test_an_uninterrupted_run_retains_one_attempt_per_episode(tmp_path: Path, pack: Path) -> None:
    _run(pack, tmp_path)
    assert _history(tmp_path) == RETAINED


def test_repeating_an_acknowledgement_changes_nothing(tmp_path: Path) -> None:
    with DemoDatabase(tmp_path / "metrics.db") as db:
        db.open_attempt(attempt_id="a", batch_episode=0, world_episodes=(0,))
        db.accept_attempt(attempt_id="a", ticks=4)
        accepted = db.attempt_history()
        db.accept_attempt(attempt_id="a", ticks=4)
        assert db.attempt_history() == accepted == (AttemptRecord(1, "a", 0, (0,), "accepted", 4, None, None),)
        with pytest.raises(ValueError, match="accepted with 4 ticks, not 5"):
            db.accept_attempt(attempt_id="a", ticks=5)
        db.set_checkpoint_frontier(sequence=1, next_episode=1)
        db.accept_attempt(attempt_id="a", ticks=4)
        db.set_checkpoint_frontier(sequence=2, next_episode=1)
        assert db.attempt_history() == (AttemptRecord(1, "a", 0, (0,), "retained", 4, 1, None),)
        with pytest.raises(ValueError, match="is retained"):
            db.withdraw_attempt(attempt_id="a", ticks=4, reason="failure")


def test_a_withdrawn_attempt_cannot_return_and_only_one_attempt_stands(tmp_path: Path) -> None:
    with DemoDatabase(tmp_path / "metrics.db") as db:
        db.open_attempt(attempt_id="a", batch_episode=0, world_episodes=(0,))
        with pytest.raises(sqlite3.IntegrityError):
            db.open_attempt(attempt_id="b", batch_episode=0, world_episodes=(0,))
        for reason in ("shutdown", "failure"):
            db.withdraw_attempt(attempt_id="a", ticks=2, reason=reason)
        with pytest.raises(ValueError, match="withdrawn .shutdown. and cannot be accepted"):
            db.accept_attempt(attempt_id="a", ticks=2)
        db.open_attempt(attempt_id="b", batch_episode=0, world_episodes=(0,))
        assert [(record.attempt_id, record.status, record.reason) for record in db.attempt_history()] == [
            ("a", "withdrawn", "shutdown"),
            ("b", "open", None),
        ]


def test_a_shutdown_withdraws_the_open_attempt_and_the_retry_replays_the_same_decisions(
    tmp_path: Path, pack: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole = _run(pack, tmp_path / "whole")
    step = VectorizedPopulation.step_population
    with _runner(pack, tmp_path / "cut") as stopped, monkeypatch.context() as patch:

        def shutdown(population, env):
            result = step(population, env)
            if population.clock_ledger.vector_ticks == TICKS + 5:
                stopped.should_shutdown = True
            return result

        patch.setattr(VectorizedPopulation, "step_population", shutdown)
        stopped.run()
    assert _history(tmp_path / "cut") == [RETAINED[0], (1, "withdrawn", 5, None, "shutdown")]
    resumed = _run(pack, tmp_path / "cut")
    assert _history(tmp_path / "cut") == [
        RETAINED[0],
        (1, "withdrawn", 5, None, "shutdown"),
        # The stop published save 2 of the first episode's boundary.
        (1, "retained", TICKS, 3, None),
        (2, "retained", TICKS, 4, None),
    ]
    assert_checkpoint_equal(_learning(resumed), _learning(whole))


def _die(pack: Path, root: Path, site: str, threads: int) -> None:
    """Child process: SIGKILL itself during the second batch episode."""
    torch.set_num_threads(threads)
    owner, name, due = {
        "tick": (VectorizedPopulation, "step_population", lambda args: args[0].clock_ledger.vector_ticks == TICKS + 5),
        "before the save": (DemoRunner, "_publish_checkpoint", lambda args: args[0].current_episode == 2),
        "before the acknowledgement": (
            DemoDatabase,
            "set_checkpoint_frontier",
            lambda args: args[0].attempt_history()[-1].batch_episode == 1,
        ),
    }[site]
    original: Callable = getattr(owner, name)

    def killed(*args, **kwargs):
        if due(args):
            os.kill(os.getpid(), signal.SIGKILL)
        return original(*args, **kwargs)

    setattr(owner, name, killed)
    _run(pack, root)


@pytest.mark.parametrize(
    ("site", "found"),
    [
        ("tick", [(1, "withdrawn", None, None, "crash"), RETAINED[1]]),
        ("before the save", [(1, "withdrawn", TICKS, None, "crash"), RETAINED[1]]),
        # The save is on disk, so the next launch acknowledges it instead of playing the episode again.
        ("before the acknowledgement", [RETAINED[1]]),
    ],
)
def test_the_next_launch_settles_what_a_crash_left(tmp_path: Path, pack: Path, site: str, found: list[tuple]) -> None:
    root = tmp_path / "run"
    child = multiprocessing.get_context("spawn").Process(target=_die, args=(pack, root, site, torch.get_num_threads()))
    child.start()
    child.join(300)
    assert child.exitcode == -signal.SIGKILL
    before = read_attempt_history(root / "metrics.db", limit=None)
    assert [record.status for record in before] == ["retained", "open" if site == "tick" else "accepted"]
    _run(pack, root)
    assert _history(root) == [RETAINED[0], *found, RETAINED[2]]
    assert read_attempt_history(root / "metrics.db", limit=None)[1].attempt_id == before[1].attempt_id


@pytest.mark.parametrize("site", ["tick", "save"])
def test_a_failure_withdraws_the_attempt_it_lost(tmp_path: Path, pack: Path, monkeypatch: pytest.MonkeyPatch, site: str) -> None:
    with monkeypatch.context() as broken:
        if site == "tick":
            step = VectorizedPopulation.step_population

            def fail(population, env):
                if population.clock_ledger.vector_ticks == TICKS + 5:
                    raise RuntimeError("lost")
                return step(population, env)

            broken.setattr(VectorizedPopulation, "step_population", fail)
        else:
            publish = DemoRunner._publish_checkpoint

            def fail(runner, *, save_reason):
                if runner.current_episode == 2:
                    raise RuntimeError("lost")
                publish(runner, save_reason=save_reason)

            broken.setattr(DemoRunner, "_publish_checkpoint", fail)
        with pytest.raises(RuntimeError, match="lost"):
            _run(pack, tmp_path)
    # A save that fails can still be on disk, so only the next launch can say that the accepted batch is lost.
    assert _history(tmp_path)[1] == ((1, "withdrawn", 5, None, "failure") if site == "tick" else (1, "accepted", TICKS, None, None))
    _run(pack, tmp_path)
    assert _history(tmp_path) == [
        RETAINED[0],
        (1, "withdrawn", 5 if site == "tick" else TICKS, None, "failure"),
        *RETAINED[1:],
    ]


def test_a_rewind_withdraws_saved_attempts_and_keeps_which_save_held_them(tmp_path: Path, pack: Path) -> None:
    _run(pack, tmp_path)
    _run(pack, tmp_path, rewind_to_sequence=1)
    assert _history(tmp_path) == [
        RETAINED[0],
        (1, "withdrawn", TICKS, 2, "rewind"),
        (2, "withdrawn", TICKS, 3, "rewind"),
        *RETAINED[1:],
    ]


def test_an_accepted_batch_stays_accepted_when_its_observer_fails(tmp_path: Path, pack: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The failing report runs after acceptance. The batch is neither withdrawn nor recorded twice."""

    def fail(runner, *args, **kwargs):
        raise RuntimeError("the observer failed")

    with monkeypatch.context() as broken:
        broken.setattr(DemoRunner, "_publish_owned_episode", fail)
        with pytest.raises(RuntimeError, match="the observer failed"):
            _run(pack, tmp_path)
    assert _history(tmp_path) == [(0, "accepted", TICKS, None, None)]


def test_a_captured_batch_is_kept_when_its_first_acknowledgement_fails(tmp_path: Path, pack: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The learner holds the batch, and the shutdown acknowledges it again. No save holds it, so the next launch replays it."""
    accept, failures = DemoDatabase.accept_attempt, []

    def fail_once(database: DemoDatabase, *, attempt_id: str, ticks: int) -> None:
        if not failures and database.attempt_history()[-1].batch_episode == 1:
            failures.append(attempt_id)
            raise OSError("the database is not writable")
        accept(database, attempt_id=attempt_id, ticks=ticks)

    monkeypatch.setattr(DemoDatabase, "accept_attempt", fail_once)
    with pytest.raises(OSError, match="not writable"):
        _run(pack, tmp_path)
    assert _history(tmp_path) == [RETAINED[0], (1, "accepted", TICKS, None, None)]
    _run(pack, tmp_path)
    assert _history(tmp_path) == [RETAINED[0], (1, "withdrawn", TICKS, None, "failure"), *RETAINED[1:]]
