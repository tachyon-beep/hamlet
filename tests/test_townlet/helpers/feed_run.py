"""Runs that write a training feed, and readers of what they wrote."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from townlet.demo.runner import DemoRunner
from townlet.demo.training_feed import FeedReader, FeedRequest, TrainingFeed, feed_path
from townlet.population.vectorized import VectorizedPopulation

FEED_BYTES = 4 * 1024 * 1024


def train(pack: Path, root: Path, *, level: str, follow: str | None, limit: int = FEED_BYTES, **options: Any) -> DemoRunner:
    """Train once in ``root``, following one world unless ``follow`` is ``None``."""
    request = None if follow is None else FeedRequest(follow, limit)
    with DemoRunner(pack, root / "metrics.db", root / "models", level_name=level, training_feed=request, **options) as runner:
        runner.run()
    return runner


def read_feed(root: Path) -> tuple[FeedReader, list[dict[str, Any]]]:
    """Every decision the feed still holds, each with its attempt."""
    reader = FeedReader(feed_path(root / "metrics.db"))
    entries = []
    for cursor in range(reader.state.first, reader.state.latest + 1):
        slot, entry = reader.read(cursor)
        entries.append({**entry, "cursor": cursor, "attempt": slot.attempt_id, "attempt_first": slot.attempt_first})
    return reader, entries


class SteppedTraining:
    """A run in its own thread that takes a decision only when the test allows one."""

    def __init__(self, pack: Path, root: Path, *, level: str, follow: str, limit: int = FEED_BYTES, **options: Any) -> None:
        self.db_path = root / "metrics.db"
        self._permits = threading.Semaphore(0)
        self._free = False
        self._error: BaseException | None = None
        self._run = lambda: train(pack, root, level=level, follow=follow, limit=limit, **options)
        self._thread = threading.Thread(target=self._work, daemon=True)
        #: Decisions recorded since the start, over all batches.
        self.recorded = 0
        self.runner: DemoRunner | None = None

    def _work(self) -> None:
        try:
            self._run()
        except BaseException as error:
            self._error = error

    def __enter__(self) -> SteppedTraining:
        step, record, initialise = VectorizedPopulation.step_population, TrainingFeed.leave, DemoRunner.__init__

        def wait(population: VectorizedPopulation, env: Any) -> Any:
            if threading.current_thread() is self._thread and not self._free:
                assert self._permits.acquire(timeout=60), "the test allowed no further decision"
            return step(population, env)

        def count(feed: TrainingFeed, *args: Any, **kwargs: Any) -> None:
            record(feed, *args, **kwargs)
            self.recorded += 1

        def keep(runner: DemoRunner, *args: Any, **kwargs: Any) -> None:
            self.runner = runner
            initialise(runner, *args, **kwargs)

        self._patch = pytest.MonkeyPatch()
        self._patch.setattr(VectorizedPopulation, "step_population", wait)
        self._patch.setattr(TrainingFeed, "leave", count)
        self._patch.setattr(DemoRunner, "__init__", keep)
        self._thread.start()
        try:
            self._until(self._opened)
        except BaseException:
            self.__exit__()
            raise
        return self

    def _opened(self) -> bool:
        """Whether this launch's feed holds an open attempt. A previous launch's closed feed does not count."""
        try:
            reader = FeedReader(feed_path(self.db_path))
        except FileNotFoundError:
            return False
        try:
            return reader.state.attempt > 0 and reader.state.ended is None
        finally:
            reader.close()

    def _until(self, condition: Any) -> None:
        deadline = time.monotonic() + 60
        while not condition():
            assert self._thread.is_alive(), f"training ended early: {self._error!r}"
            assert time.monotonic() < deadline, "training did not get there"
            time.sleep(0.005)

    def allow(self, decisions: int) -> None:
        """Take this many more decisions and return once they are recorded."""
        target = self.recorded + decisions
        for _ in range(decisions):
            self._permits.release()
        self._until(lambda: self.recorded >= target)

    def finish(self) -> None:
        """Run to the end without waiting for the test."""
        self._free = True
        self._permits.release(1000)
        self._thread.join(60)
        assert not self._thread.is_alive()
        if self._error is not None:
            raise self._error

    def __exit__(self, *_: Any) -> None:
        try:
            if self.runner is not None:
                self.runner.should_shutdown = True
            self._free = True
            self._permits.release(1000)
            self._thread.join(60)
        finally:
            self._patch.undo()
