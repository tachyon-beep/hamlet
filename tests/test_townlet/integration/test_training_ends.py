"""What spectators learn when training ends: normally, or killed. Every trainer here is a real process."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection, connect

from tests.test_townlet.helpers.feed_run import SteppedTraining
from tests.test_townlet.helpers.transactions import transaction_pack
from tests.test_townlet.helpers.viewer_client import AsgiWebSocket, Message
from townlet.demo.database import read_attempt_history
from townlet.demo.inference_worker import DRAIN_SECONDS
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.run_identity import read_training_run
from townlet.demo.training_feed import FeedReader, feed_path

ROOT = Path(__file__).resolve().parents[3]
TICKS = 32
HELD = TICKS + 8

#: Runs ``scripts/run_demo.py`` unchanged, except that training waits before one decision until a file exists.
LAUNCH = """
import os, runpy, sys, time
from townlet.population.vectorized import VectorizedPopulation

gate, held = sys.argv.pop(1), int(sys.argv.pop(1))
step = VectorizedPopulation.step_population

def wait(population, env):
    while population.clock_ledger.vector_ticks == held and not os.path.exists(gate):
        time.sleep(0.01)
    return step(population, env)

VectorizedPopulation.step_population = wait
sys.argv[0] = "scripts/run_demo.py"
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _wait_until_held(trainer: subprocess.Popen[bytes], root: Path) -> None:
    """Return once the feed holds the last decision before the gate, in the second episode."""
    path, deadline = feed_path(root / "metrics.db"), time.monotonic() + 90
    while not path.exists() or FeedReader(path).state.latest < HELD - 1:
        assert trainer.poll() is None and time.monotonic() < deadline, "training did not get there"
        time.sleep(0.05)


@contextmanager
def _launch(root: Path) -> Iterator[tuple[subprocess.Popen[bytes], int, Path]]:
    """A real launch, held in its second episode: the process, the viewer's port and the file that lets it go on."""
    pack, gate = transaction_pack(root / "pack", worlds=2), root / "go"
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    options = {"config": pack, "level": "L0", "inference-port": port, "watch-world": "w1"}
    options |= {"metrics-db": root / "metrics.db", "checkpoint-dir": root / "models"}
    arguments = [str(part) for name, value in options.items() for part in (f"--{name}", value)]
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT / "src")}
    with (root / "log").open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", LAUNCH, str(gate), str(HELD), *arguments], cwd=ROOT, env=environment, stdout=log, stderr=log
        )
        try:
            _wait_until_held(process, root)
            yield process, port, gate
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(30)


def _join(process: subprocess.Popen[bytes], port: int) -> ClientConnection:
    deadline = time.monotonic() + 90
    while True:
        try:
            return connect(f"ws://127.0.0.1:{port}/ws")
        except OSError:
            assert process.poll() is None and time.monotonic() < deadline, "the viewer did not start"
            time.sleep(0.1)


def _until(client: ClientConnection, kind: str) -> Message:
    while True:
        message: Message = json.loads(client.recv(timeout=30))
        if message["type"] == kind:
            return message


def _rest(client: ClientConnection) -> tuple[list[Message], int | None]:
    """Everything until the server closes the connection, and the code it gave. ``None``: it just vanished."""
    messages = []
    try:
        while True:
            messages.append(json.loads(client.recv(timeout=30)))
    except ConnectionClosed as closed:
        return messages, None if closed.rcvd is None else closed.rcvd.code


def _silent(port: int) -> socket.socket:
    """A client that completes the handshake and then neither reads nor answers, not even a close."""
    client = socket.create_connection(("127.0.0.1", port))
    client.sendall(
        b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
        b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
    )
    assert client.recv(12) == b"HTTP/1.1 101"
    return client


def _of(messages: list[Message], kind: str, field: str) -> list[Any]:
    return [message[field] for message in messages if message["type"] == kind]


@pytest.mark.parametrize("ending", ["complete", "killed"])
def test_spectators_of_a_launch_learn_how_it_ended(tmp_path: Path, ending: str) -> None:
    with _launch(tmp_path) as (process, port, gate):
        follower, paused = _join(process, port), _join(process, port)
        source, first = _until(follower, "source"), _until(follower, "state_update")
        assert (source["kind"], source["world_id"], source["ended"]) == ("training", "w1", None)
        assert first["decision"]["status"] == "observed" and first["cursor"] == HELD - 1
        # Both start in the open attempt and one stays where it is.
        _until(paused, "state_update")
        paused.send(json.dumps({"command": "pause"}))
        while not _until(paused, "source")["playback"]["paused"]:
            pass
        silent = _silent(port)
        if ending == "complete":
            gate.touch()
        else:
            process.kill()
        messages, code = _rest(follower)
        closed = time.monotonic()
        held, held_code = _rest(paused)
        assert (code, held_code) == (1001, 1001)
        assert _of(held, "state_update", "cursor") == []
        attempt = first["decision"]["attempt"]
        standings = [message["status"] for message in messages if message["type"] == "status" and message["attempt"] == attempt]
        if ending == "complete":
            assert process.wait(30) == 0
            # The silent client cost no more than the limit.
            assert time.monotonic() - closed < DRAIN_SECONDS + 2.0
            assert standings[-1] == "retained" == _of(held, "status", "status")[-1]
            assert _of(messages, "source", "ended")[-1] == _of(held, "source", "ended")[-1] == "complete"
            assert _of(messages, "state_update", "cursor") == list(range(HELD, 3 * TICKS)) and not _of(messages, "gap", "reason")
        else:
            assert _of(messages, "source", "ended")[-1] == _of(held, "source", "ended")[-1] == "unknown"
            # Nobody knows yet what becomes of the open attempt.
            assert standings == [] == _of(held, "status", "status")
            assert [row.status for row in read_attempt_history(tmp_path / "metrics.db", limit=None)] == ["retained", "open"]
        silent.close()
        # The viewer does not outlive the launch.
        deadline = time.monotonic() + DRAIN_SECONDS + 5.0
        while time.monotonic() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port)).close()
            except OSError:
                return
            time.sleep(0.05)
        raise AssertionError("the viewer is still listening")


TRAIN = """
import sys, time
from pathlib import Path
from townlet.demo.runner import DemoRunner
from townlet.demo.training_feed import FeedRequest
from townlet.population.vectorized import VectorizedPopulation

pack, root, held = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
step = VectorizedPopulation.step_population

def wait(population, env):
    while population.clock_ledger.vector_ticks == held:
        time.sleep(0.01)
    return step(population, env)

VectorizedPopulation.step_population = wait
with DemoRunner(pack, root / "metrics.db", root / "models", level_name="L0", training_feed=FeedRequest("w1", 4 * 1024 * 1024)) as runner:
    runner.run()
"""


@pytest.mark.asyncio
async def test_a_killed_trainer_leaves_an_unknown_end_and_the_next_launch_settles_it(tmp_path: Path) -> None:
    """This viewer is a separate process from the trainer, so it is still there for the next launch."""
    pack = transaction_pack(tmp_path / "pack", worlds=2)
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT / "src")}
    trainer = subprocess.Popen([sys.executable, "-c", TRAIN, str(pack), str(tmp_path), str(HELD)], cwd=ROOT, env=environment)
    try:
        _wait_until_held(trainer, tmp_path)
        run = read_training_run(tmp_path / "metrics.db")
        server = LiveInferenceServer(
            tmp_path / "models",
            "L0",
            step_delay=0.0,
            config_dir=pack,
            world_roster=run.world_roster,
            source_run_id=run.run_id,
            source_db_path=tmp_path / "metrics.db",
        )
        await server.startup()
        client = AsgiWebSocket(server.app)
        await client.connect()
        source, *_, shown = await client.until("state_update")
        assert source["ended"] is None and shown["decision"]["status"] == "observed"
        # A trainer that is only stopped still holds its feed.
        trainer.send_signal(signal.SIGSTOP)
        await client.quiet()
        trainer.kill()
        trainer.wait(30)
        (ended,) = await client.until("source")
        assert (ended["source_id"], ended["ended"]) == (source["source_id"], "unknown")
        await client.quiet()
        client.command("step")
        assert "has ended" in (await client.until("refused"))[-1]["reason"]
        client.command("resume")
        await client.until("source")
        # Whoever comes now is not sent to a feed that nobody writes.
        late = AsgiWebSocket(server.app)
        await late.connect()
        assert (await late.receive_json())["kind"] != "training"
        await late.close()

        with SteppedTraining(pack, tmp_path, level="L0", follow="w1") as training:
            training.allow(1)
            fresh = await client.until(lambda message: message["type"] == "source" and message["source_id"] != source["source_id"])
            assert fresh[-1]["ended"] is None
            status = (await client.until("status"))[-1]
            assert (status["attempt"], status["status"]) == (shown["decision"]["attempt"], "withdrawn")
            await client.close()
        lost = [row for row in read_attempt_history(tmp_path / "metrics.db", limit=None) if row.attempt_id == status["attempt"]]
        assert [(row.status, row.reason) for row in lost] == [("withdrawn", "crash")]
        await server.shutdown()
    finally:
        if trainer.poll() is None:
            trainer.kill()
        trainer.wait(30)
