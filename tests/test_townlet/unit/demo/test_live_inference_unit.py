"""Targeted unit tests for LiveInferenceServer helpers."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo import live_inference
from townlet.demo.live_inference import LiveInferenceServer, build_agent_telemetry_payload
from townlet.substrate.aspatial import AspatialSubstrate
from townlet.substrate.grid2d import Grid2DSubstrate


class _StubPopulation:
    def __init__(self):
        self.calls: list[int | None] = []

    def build_telemetry_snapshot(self, episode_index: int | None = None) -> dict[str, Any]:
        self.calls.append(episode_index)
        return {"episode_index": episode_index, "agents": [{"agent_id": "a0"}]}


@pytest.fixture
def noop_qvalue_log(monkeypatch):
    """Avoid touching the real qvalues log file."""

    monkeypatch.setattr(LiveInferenceServer, "_open_qvalue_log", lambda self: None)


@pytest.fixture
def live_server(tmp_path: Path, test_config_pack_path: Path, noop_qvalue_log):
    checkpoint_dir = tmp_path / "ckpts"
    checkpoint_dir.mkdir()
    server = LiveInferenceServer(
        world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
        checkpoint_dir=checkpoint_dir,
        port=9999,
        step_delay=0.01,
        total_episodes=10,
        config_dir=test_config_pack_path,
        level_name="L0_0_minimal",
    )
    yield server
    # ensure we don't leave open descriptors
    if getattr(server, "_qvalue_log_file", None):
        server._qvalue_log_file.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("greedy_eval", "mc_dropout"))
async def test_live_policy_uses_resolved_dropout_mode(tmp_path, test_config_pack_path, noop_qvalue_log, mode):
    pack = tmp_path / "viewer-pack"
    shutil.copytree(test_config_pack_path, pack, ignore=shutil.ignore_patterns(".compiled"))
    brain_path = pack / "brain.yaml"
    brain = yaml.safe_load(brain_path.read_text())
    brain["architecture"]["feedforward"]["dropout"] = 0.5
    brain_path.write_text(yaml.safe_dump(brain, sort_keys=False))
    if mode == "mc_dropout":
        training_path = pack / "levels/L0_test/training.yaml"
        training = yaml.safe_load(training_path.read_text())
        training["training"]["bac_options"] = {"serving": {"policy_mode": mode}}
        training_path.write_text(yaml.safe_dump(training, sort_keys=False))
    server = LiveInferenceServer(
        checkpoint_dir=tmp_path,
        level_name="L0_test",
        config_dir=pack,
        world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
    )
    server.device = torch.device("cpu")
    try:
        await server.startup()
        policy = server.population.q_network
        assert any(isinstance(layer, torch.nn.Dropout) and layer.p == 0.5 for layer in policy.modules())
        observation = torch.ones(8, server.env.observation_dim)
        before = torch.get_rng_state()
        with torch.no_grad():
            first = policy(observation)
            second = policy(observation)
        deterministic = mode == "greedy_eval"
        assert torch.equal(before, torch.get_rng_state()) == deterministic
        assert torch.equal(first, second) == deterministic
        assert policy.training == (mode == "mc_dropout")
    finally:
        await server.shutdown()


def test_build_agent_telemetry_payload_includes_schema():
    population = _StubPopulation()

    payload = build_agent_telemetry_payload(population, episode_index=7)

    assert payload["schema_version"] == live_inference.TELEMETRY_SCHEMA_VERSION
    assert payload["agents"] == [{"agent_id": "a0"}]
    assert population.calls == [7]


def test_build_agent_telemetry_payload_handles_missing_population():
    payload = build_agent_telemetry_payload(None, episode_index=None)

    assert payload == {"schema_version": live_inference.TELEMETRY_SCHEMA_VERSION, "episode_index": None, "agents": []}


def test_live_inference_requires_explicit_level_name(tmp_path: Path, test_config_pack_path: Path, noop_qvalue_log) -> None:
    checkpoint_dir = tmp_path / "ckpts"
    checkpoint_dir.mkdir()

    with pytest.raises(ValueError, match="level_name is required"):
        LiveInferenceServer(
            world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
            checkpoint_dir=checkpoint_dir,
            port=9999,
            step_delay=0.01,
            total_episodes=10,
            config_dir=test_config_pack_path,
            level_name=None,
        )


def test_live_inference_requires_complete_replay_paths(tmp_path: Path, test_config_pack_path: Path, noop_qvalue_log) -> None:
    checkpoint_dir = tmp_path / "ckpts"
    checkpoint_dir.mkdir()

    with pytest.raises(ValueError, match="db_path.*recordings_dir"):
        LiveInferenceServer(
            world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
            checkpoint_dir=checkpoint_dir,
            port=9999,
            step_delay=0.01,
            total_episodes=10,
            config_dir=test_config_pack_path,
            level_name="L0_0_minimal",
            db_path=tmp_path / "demo.db",
        )


def test_build_substrate_metadata_for_grid2d(live_server: LiveInferenceServer):
    live_server.env = type("Env", (), {"substrate": Grid2DSubstrate(width=4, height=5, boundary="clamp", distance_metric="manhattan")})()

    metadata = live_server._build_substrate_metadata()

    assert metadata["type"] == "grid2d"
    assert metadata["width"] == 4
    assert metadata["height"] == 5
    assert metadata["position_dim"] == 2


def test_build_grid_data_handles_aspatial(live_server: LiveInferenceServer):
    live_server.env = type("Env", (), {"substrate": AspatialSubstrate()})()

    grid_data = live_server._build_grid_data(agent_pos=[], last_action=0, affordances=[])

    assert grid_data == {"type": "aspatial"}


@pytest.mark.asyncio
async def test_broadcast_to_clients_removes_dead_connections(live_server: LiveInferenceServer):
    class _StubClient:
        def __init__(self, should_fail: bool = False):
            self.should_fail = should_fail
            self.messages: list[dict[str, Any]] = []

        async def send_json(self, message: dict[str, Any]):
            if self.should_fail:
                raise RuntimeError("boom")
            self.messages.append(message)

    healthy = _StubClient()
    failing = _StubClient(should_fail=True)
    live_server.clients = {healthy, failing}

    await live_server._broadcast_to_clients({"type": "update"})

    assert healthy.messages == [{"type": "update"}]
    assert failing not in live_server.clients


@pytest.mark.asyncio
async def test_websocket_commands_require_the_canonical_command_field(live_server: LiveInferenceServer) -> None:
    with pytest.raises(ValueError, match="command"):
        await live_server._handle_command(object(), {"type": "pause"})  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_set_speed_requires_an_explicit_positive_speed(live_server: LiveInferenceServer) -> None:
    with pytest.raises(ValueError, match="speed"):
        await live_server._handle_command(object(), {"command": "set_speed"})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="speed"):
        await live_server._handle_command(object(), {"command": "set_speed", "speed": 0})  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_unknown_websocket_command_fails_loudly(live_server: LiveInferenceServer) -> None:
    with pytest.raises(ValueError, match="Unknown WebSocket command"):
        await live_server._handle_command(object(), {"command": "not-a-command"})  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_manual_refresh_waits_for_suspended_episode_after_pause(live_server, monkeypatch):
    started, finish = asyncio.Event(), asyncio.Event()

    async def serve_episode():
        started.set()
        await finish.wait()

    monkeypatch.setattr(live_server, "_serve_episode", serve_episode)
    episode = asyncio.create_task(live_server._run_single_episode())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await live_server._handle_command(None, {"command": "pause"})
        refresh = asyncio.create_task(live_server._handle_command(None, {"command": "refresh_checkpoint"}))
        await asyncio.sleep(0)
        assert not refresh.done()
        # The loader must discover the directory after the episode ends.
        (live_server.checkpoint_dir / "checkpoint_epinvalid.pt").touch()
    finally:
        finish.set()
        await episode
    with pytest.raises(ValueError, match="Invalid checkpoint filename"):
        await asyncio.wait_for(refresh, timeout=5)


def test_build_agent_telemetry_payload_uses_episode_index(live_server: LiveInferenceServer):
    live_server.population = _StubPopulation()

    telemetry = live_server._build_agent_telemetry()

    assert telemetry["schema_version"] == live_inference.TELEMETRY_SCHEMA_VERSION
    assert telemetry["episode_index"] == 0


# --- Presentation is declared, never inferred (hamlet-0dd4ac24d9, PDR-0025) -------------------


def _compile_for(server: LiveInferenceServer, level: str = "L0_test") -> None:
    server.level_name = level
    server.compiled_universe = server.compiler.compile(server.config_dir, primary_level=level, use_cache=False)


def test_observer_metadata_carries_declared_bounds_and_no_presentation_by_default(live_server: LiveInferenceServer) -> None:
    _compile_for(live_server)
    meta = live_server._build_observer_metadata()
    assert meta["presentation"] is None, "no presentation declaration → the honest default"
    names = [row["name"] for row in meta["meters"]]
    assert names == list(live_server.compiled_universe.metadata.meter_names)
    money = next(row for row in meta["meters"] if row["name"] == "money")
    assert money["bounds"]["max"] == 999999.0
    assert live_server._affordance_icon("EAT") is None


def test_no_module_level_name_to_icon_map_survives() -> None:
    """The server may not know what EAT looks like; the pack declares it or nothing does."""
    assert not hasattr(live_inference, "AFFORDANCE_ICON_MAP")


def test_declared_icons_and_formats_reach_the_payload(tmp_path: Path, test_config_pack_path: Path, noop_qvalue_log) -> None:
    import shutil

    pack = tmp_path / "pack"
    shutil.copytree(test_config_pack_path, pack, ignore=shutil.ignore_patterns(".compiled"))
    # Discovered by content and read from the artifact: the filename is transport.
    (pack / "display.yaml").write_text(
        'version: "1.0"\n'
        "meters:\n"
        "  money: {label: Money, format: {kind: currency, symbol: '$', decimals: 0}, color: '#fbbf24'}\n"
        "affordances:\n"
        "  EAT: {label: Eat, icon: 'E'}\n"
    )
    checkpoint_dir = tmp_path / "ckpts"
    checkpoint_dir.mkdir()
    server = LiveInferenceServer(
        world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
        checkpoint_dir=checkpoint_dir,
        port=9999,
        step_delay=0.01,
        total_episodes=10,
        config_dir=pack,
        level_name="L0_test",
    )
    try:
        _compile_for(server)
        meta = server._build_observer_metadata()
        assert meta["presentation"]["meters"]["money"]["format"] == {"kind": "currency", "symbol": "$", "decimals": 0}
        assert server._affordance_icon("EAT") == "E"
        assert server._affordance_icon("SLEEP") is None, "undeclared affordances get no icon, not a guessed one"
    finally:
        if getattr(server, "_qvalue_log_file", None):
            server._qvalue_log_file.close()


@pytest.mark.asyncio
async def test_real_replay_prefix_and_components_project_through_actual_broadcast(live_server, tmp_path: Path) -> None:
    from types import SimpleNamespace

    import lz4.frame
    import msgpack

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.demo.database import DemoDatabase
    from townlet.recording.replay import ReplayManager

    class CollectingClient:
        def __init__(self):
            self.messages = []

        async def send_json(self, message):
            # Serialize the actual observer message to catch non-JSON projections.
            import json

            self.messages.append(json.loads(json.dumps(message, allow_nan=False)))

    client = CollectingClient()
    live_server.clients = {client}
    live_server.env = SimpleNamespace(
        substrate=Grid2DSubstrate(width=8, height=8, boundary="clamp", distance_metric="manhattan"),
        bars_config=SimpleNamespace(meter_names=[f"meter_{index}" for index in range(8)]),
    )
    with DemoDatabase(tmp_path / "demo.db") as db:
        for episode_id in (7, 8):
            payload = make_test_recording_payload(episode_id=episode_id, completion_reason="authored_terminal")
            if episode_id == 8:
                for key in ("reward", "extrinsic_reward", "intrinsic_reward", "shaping_reward"):
                    payload["steps"][0][key] *= 2
                for key in ("total_reward", "extrinsic_reward", "intrinsic_reward", "shaping_reward"):
                    payload["metadata"][key] *= 2
            serialized = msgpack.packb(payload, use_bin_type=True)
            compressed = lz4.frame.compress(serialized)
            path = tmp_path / f"episode_{episode_id:06d}.msgpack.lz4"
            path.write_bytes(compressed)
            db.insert_recording(
                episode_id=episode_id,
                file_path=path.name,
                metadata=SimpleNamespace(**payload["metadata"]),
                reason="periodic",
                file_size=len(serialized),
                compressed_size=len(compressed),
            )
        replay = ReplayManager(db, tmp_path)
        live_server.replay_manager = replay
        await live_server._handle_load_replay(client, {"episode_id": 7})
        loaded = client.messages[-2]
        first = client.messages[-1]
        assert loaded["type"] == "replay_loaded"
        for key, expected in (("total_reward", 1.0), ("extrinsic_reward", 0.5), ("intrinsic_reward", 0.3), ("shaping_reward", 0.2)):
            assert loaded["metadata"][key] == expected
            assert first["replay_metadata"][key] == expected
        assert loaded["metadata"]["completion_reason"] == "authored_terminal"
        assert first["replay_metadata"]["completion_reason"] == "authored_terminal"
        assert first["reward"] == 1.0
        assert first["extrinsic_reward"] == 0.5
        assert first["intrinsic_reward"] == 0.3
        assert first["shaping_reward"] == 0.2
        assert first["cumulative_reward"] == 1.0
        replay.next_step()
        await live_server._send_replay_step()
        terminal = client.messages[-1]
        assert terminal["reward"] == 0.0
        assert terminal["cumulative_reward"] == 1.0
        await live_server._send_replay_step()
        assert client.messages[-1] == terminal
        replay.seek(0)
        await live_server._send_replay_step()
        assert client.messages[-1] == first
        replay.reset()
        await live_server._send_replay_step()
        assert client.messages[-1] == first
        replay.next_step()
        replay.next_step()
        count = len(client.messages)
        await live_server._send_replay_step()
        assert len(client.messages) == count
        await live_server._handle_load_replay(client, {"episode_id": 8})
        assert client.messages[-1]["cumulative_reward"] == 2.0
        replay.unload()
        count = len(client.messages)
        await live_server._send_replay_step()
        assert len(client.messages) == count
