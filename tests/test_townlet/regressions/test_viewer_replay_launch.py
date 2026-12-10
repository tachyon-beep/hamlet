"""A standard viewer launch finds the run's recordings through its metrics database (#112)."""

import asyncio
import shutil
from pathlib import Path

import pytest

from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from tests.test_townlet.unit.demo.test_live_inference_unit import _AsgiWebSocket
from tests.test_townlet.utils.recording_config import recording_config
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo import live_inference
from townlet.demo.runner import DemoRunner

LEVEL = "L1_two_rooms"


@pytest.fixture
def recorded_run(tmp_path, monkeypatch) -> tuple[Path, Path, Path, str]:
    """One short CPU training run of a two-world pack that records world 1."""
    pack = shutil.copytree(Path("configs/test/two_rooms"), tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))
    monkeypatch.chdir(tmp_path)
    with edit(pack / "levels" / LEVEL / "run.yaml") as doc:
        doc["run"]["envelope"]["recording"] = recording_config(lane=1).model_dump(mode="json")
    db_path, checkpoints = tmp_path / "demo.db", tmp_path / "checkpoints"
    with DemoRunner(
        pack, db_path, checkpoints, max_episodes=1, level_name=LEVEL, world_roster=WorldRosterDeclaration(("a", "b"))
    ) as runner:
        runner.run()
        run_id = runner.training_run.run_id
    return pack, db_path, checkpoints, run_id


def _listed(app: object) -> set[tuple[str, int, int]]:
    """``list_recordings`` over the served app's websocket, as the Recordings panel sends it."""

    async def list_recordings() -> dict:
        socket = _AsgiWebSocket(app)
        await socket.connect()
        assert (await socket.receive_json())["type"] == "connected"
        socket.send_json({"command": "list_recordings"})
        reply = await socket.receive_json()
        await socket.close()
        return reply

    reply = asyncio.run(list_recordings())
    assert reply["type"] == "recordings_list", reply
    rows = reply["recordings"]
    assert rows, "a standard launch must expose the run's recordings"
    return {(row["run_id"], row["lane"], row["episode_id"]) for row in rows}


def test_command_line_viewer_lists_the_runs_recordings(recorded_run, monkeypatch):
    """``python -m townlet.demo.live_inference`` with only ``--source-db`` serves the run's recorded lane."""
    import uvicorn

    pack, db_path, checkpoints, run_id = recorded_run
    served: list[object] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, *, host, port: served.append(app))
    live_inference.main(["--checkpoint-dir", str(checkpoints), "--source-db", str(db_path), "--config", str(pack), "--level", LEVEL])
    (app,) = served
    assert _listed(app) == {(run_id, 1, 0)}


def test_unified_server_viewer_lists_the_runs_recordings(recorded_run, monkeypatch):
    """The viewer child the unified server spawns (``serve_live_viewer``) serves the run's recordings too."""
    import uvicorn

    from townlet.demo.inference_worker import serve_live_viewer

    pack, db_path, checkpoints, run_id = recorded_run
    served: list[object] = []

    class _Server:
        def __init__(self, config: uvicorn.Config) -> None:
            served.append(config.app)
            self.started = False

        async def serve(self) -> None:
            self.started = True

    monkeypatch.setattr(uvicorn, "Server", _Server)
    serve_live_viewer(checkpoints, pack, LEVEL, 5, 8766, db_path, "127.0.0.1", (), on_ready=lambda port: None)
    (app,) = served
    assert _listed(app) == {(run_id, 1, 0)}
