"""Stopping the viewer's process: how long it is given, and what never holds it."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import uvicorn

from townlet.demo import inference_worker, live_inference, run_identity
from townlet.demo.inference_worker import DRAIN_SECONDS, InferenceSession


class _Child:
    """A process that records how it is stopped. ``leaves`` is what makes it exit."""

    pid = 1

    def __init__(self, leaves: str) -> None:
        self.leaves = leaves
        self.calls: list[tuple[str, float | None]] = []

    def _call(self, name: str, timeout: float | None) -> None:
        self.calls.append((name, timeout))

    def join(self, timeout: float | None = None) -> None:
        self._call("join", timeout)

    def terminate(self) -> None:
        self._call("terminate", None)

    def is_alive(self) -> bool:
        return self.leaves not in [name for name, _ in self.calls]


@pytest.mark.parametrize(
    ("report", "leaves", "calls"),
    [
        (True, "join", ["join", "join"]),
        (True, "terminate", ["join", "terminate", "join", "join"]),
        (False, "terminate", ["terminate", "join", "join"]),
    ],
    ids=["serving", "serving but stuck", "still starting"],
)
def test_only_a_serving_viewer_is_given_time_to_finish(tmp_path: Path, report: bool, leaves: str, calls: list[str]) -> None:
    options: dict[str, Any] = {"host": "127.0.0.1", "extra_origins": (), "run_seed": None, "view": "operator", "watch_world": None}
    session = InferenceSession(tmp_path, tmp_path, "L0", 1, 0, tmp_path / "run.db", **options)
    child, closed = _Child(leaves), []
    session.process = child  # type: ignore[assignment]
    session._connection = SimpleNamespace(closed=False, poll=lambda: report, close=lambda: closed.append(True))  # type: ignore[assignment]
    session.close()
    assert closed == [True] and [name for name, _ in child.calls] == calls
    if report:
        assert child.calls[0][1] == pytest.approx(DRAIN_SECONDS + 1.0)


def test_a_viewer_that_is_busy_does_not_extend_the_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A long decision holds the server's loop, so the server cannot keep the limit itself."""
    done = threading.Event()

    class _Server:
        started = True

        def __init__(self, config: Any) -> None:
            """Nothing to serve."""

        async def serve(self) -> None:
            while not done.is_set():
                await asyncio.sleep(0.01)

    async def busy(seconds: float) -> None:
        time.sleep(10 * seconds)

    monkeypatch.setattr(inference_worker, "DRAIN_SECONDS", 0.1)
    monkeypatch.setattr(uvicorn, "Server", _Server)
    monkeypatch.setattr(run_identity, "read_training_run", lambda path: SimpleNamespace(world_roster=None, run_id="run"))
    monkeypatch.setattr(live_inference, "LiveInferenceServer", lambda **kwargs: SimpleNamespace(app=object(), drain=busy))
    waited: list[float] = []

    def ready(port: int, drain: Callable[[], None]) -> None:
        def stop() -> None:
            started = time.monotonic()
            drain()
            waited.append(time.monotonic() - started)
            done.set()

        threading.Thread(target=stop).start()

    arguments = (tmp_path, tmp_path, "L0", 1, 8766, tmp_path / "run.db", "127.0.0.1", (), None, "operator", None)
    inference_worker.serve_live_viewer(*arguments, on_ready=ready)
    assert 0.1 <= waited[0] < 0.6
