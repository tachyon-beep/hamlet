"""The live viewer as a spawned child that owns its policy, worlds and RNG.

Building the viewer policy and resetting viewer worlds draw from the ambient RNG of the
process that does it. Beside training that must never be the trainer's process, so the
unified server runs the viewer through ``InferenceSession``: a spawned child builds the
``LiveInferenceServer`` and serves its public websocket. The child reports its bound port,
or its startup failure, over a pipe. When the parent closes the pipe or goes away, the child
tells its connections what is known already, closes them and exits within ``DRAIN_SECONDS``.
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import os
import threading
from collections.abc import Callable, Sequence
from contextlib import suppress
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path

from townlet.demo.viewer_frames import View

logger = logging.getLogger(__name__)

#: The most time that a stopping viewer gives its connections.
DRAIN_SECONDS = 2.0

#: ``serve_live_viewer``'s arguments before ``on_ready``, in order.
_ViewerArguments = tuple[Path, Path, str, int, int, Path, str, tuple[str, ...], int | None, View, str | None]


def serve_live_viewer(
    checkpoint_dir: Path,
    config_dir: Path,
    level_name: str,
    total_episodes: int,
    port: int,
    source_db_path: Path,
    host: str,
    extra_origins: Sequence[str],
    run_seed: int | None,
    view: View,
    watch_world: str | None,
    on_ready: Callable[[int, Callable[[], None]], None],
) -> None:
    """Build and serve the viewer on ``host``; call ``on_ready`` once it listens.

    ``on_ready`` receives the bound port and a function for another thread to call before it stops this process.
    That function lets the connections finish and returns within ``DRAIN_SECONDS``, whatever they do.

    ``extra_origins`` are browser origins allowed by CORS besides the frontend dev server's.
    ``run_seed`` is the training launch's explicit seed override, or None when it used the declared seed.
    ``view`` limits what every connection receives, and ``watch_world`` is the world shown first.
    """
    import uvicorn

    from townlet.demo.live_inference import LiveInferenceServer
    from townlet.demo.run_identity import read_training_run

    source_run = read_training_run(source_db_path)
    viewer = LiveInferenceServer(
        checkpoint_dir=checkpoint_dir,
        config_dir=config_dir,
        level_name=level_name,
        total_episodes=total_episodes,
        port=port,
        step_delay=0.2,
        world_roster=source_run.world_roster,
        source_run_id=source_run.run_id,
        source_db_path=source_db_path,
        extra_origins=extra_origins,
        view=view,
        watch_world=watch_world,
    )
    if run_seed is not None:
        viewer.select_run_seed(run_seed)
    server = uvicorn.Server(uvicorn.Config(viewer.app, host=host, port=port, log_level="warning"))

    async def serve() -> None:
        serving = asyncio.create_task(server.serve())
        while not server.started and not serving.done():
            await asyncio.sleep(0.02)
        if not server.started:
            serving.result()
            # uvicorn returns normally when lifespan startup (policy build, first load) fails.
            raise RuntimeError("Inference server failed to start (lifespan startup error)")
        loop = asyncio.get_running_loop()

        def drain() -> None:
            # A server that is busy, stuck or already stopping is left at the limit. The process ends either way.
            with suppress(Exception):
                asyncio.run_coroutine_threadsafe(viewer.drain(DRAIN_SECONDS), loop).result(DRAIN_SECONDS)

        on_ready(server.servers[0].sockets[0].getsockname()[1] if port == 0 else port, drain)
        await serving

    asyncio.run(serve())


def _child_main(connection: Connection, args: _ViewerArguments) -> None:
    drains: list[Callable[[], None]] = []

    def exit_with_parent() -> None:
        with suppress(EOFError, OSError):
            connection.recv()
        try:
            for drain in drains:
                drain()
        finally:
            os._exit(0)

    def ready(port: int, drain: Callable[[], None]) -> None:
        drains.append(drain)
        connection.send(("ready", port))

    threading.Thread(target=exit_with_parent, name="ParentWatch", daemon=True).start()
    try:
        serve_live_viewer(*args, on_ready=ready)
    except BaseException as error:
        connection.send(("error", f"{type(error).__name__}: {error}"))
        raise


class InferenceSession:
    """Parent handle on one spawned viewer child: ``start``, ``wait_ready``, ``close``."""

    def __init__(
        self,
        checkpoint_dir: Path,
        config_dir: Path,
        level_name: str,
        total_episodes: int,
        port: int,
        source_db_path: Path,
        *,
        host: str,
        extra_origins: Sequence[str],
        run_seed: int | None,
        view: View,
        watch_world: str | None,
    ):
        self._args: _ViewerArguments = (
            Path(checkpoint_dir),
            Path(config_dir),
            level_name,
            total_episodes,
            port,
            Path(source_db_path),
            host,
            tuple(extra_origins),
            run_seed,
            view,
            watch_world,
        )
        self.process: BaseProcess | None = None
        self._connection: Connection | None = None
        self._port: int | None = None
        self._closed = False

    def start(self) -> None:
        """Spawn the child and return at once; it builds the viewer in the background."""
        if self.process is not None or self._closed:
            raise RuntimeError("An inference session starts once")
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        self._connection = parent
        self.process = context.Process(target=_child_main, args=(child, self._args), name="LiveInference")
        self.process.start()
        child.close()
        if self._closed:  # close() ran while the child was spawning
            self._reap()

    def wait_ready(self, timeout: float) -> int:
        """Block until the child listens and return its port; raise its reported startup failure."""
        if self.process is None or self._connection is None or self._closed:
            raise RuntimeError("The inference session is not running")
        if not self._connection.poll(timeout):
            raise TimeoutError(f"The inference session did not start within {timeout}s")
        try:
            status, value = self._connection.recv()
        except EOFError:
            self.process.join()
            raise RuntimeError(f"The inference session exited (status {self.process.exitcode}) before it was ready") from None
        if status == "error":
            self.process.join()
            raise RuntimeError(f"The inference session failed to start: {value}")
        self._port = int(value)
        return self._port

    def close(self) -> None:
        """Stop and reap the child in whatever state it is in. A viewer that is serving finishes first. Idempotent."""
        self._closed = True
        self._reap()

    def _reap(self) -> None:
        serving = self._port is not None
        if self._connection is not None and not self._connection.closed:
            # Its report may be waiting unread.
            with suppress(OSError):
                if self._connection.poll():
                    serving = True
            self._connection.close()
        process = self.process
        if process is None or process.pid is None:
            return
        if serving:
            process.join(timeout=DRAIN_SECONDS + 1.0)
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        if process.is_alive():
            logger.warning("[Inference] Viewer exceeded shutdown timeout")
            process.kill()
        process.join()
