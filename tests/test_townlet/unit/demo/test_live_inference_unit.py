"""Targeted unit tests for LiveInferenceServer helpers."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import mutate_level_documents, terminal_pay_terms
from tests.test_townlet.utils.recording_index import index_fixture
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo import live_inference
from townlet.demo.live_inference import LiveInferenceServer, WebSocketCommandError, build_agent_telemetry_payload
from townlet.population.vectorized import TELEMETRY_SCHEMA_VERSION
from townlet.substrate.aspatial import AspatialSubstrate
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.training.load_modes import run_directory


class _StubPopulation:
    def __init__(self):
        self.calls: list[int | None] = []

    def build_telemetry_snapshot(self, episode_index: int | None = None) -> dict[str, Any]:
        self.calls.append(episode_index)
        return {"schema_version": TELEMETRY_SCHEMA_VERSION, "episode_index": episode_index, "agents": [{"agent_id": "a0"}]}


class _AsgiWebSocket:
    """Drive one ``/ws`` connection through the ASGI app directly (no network, no lifespan)."""

    def __init__(self, app: Any, headers: tuple[tuple[bytes, bytes], ...] = ()) -> None:
        self._inbound: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._outbound: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "scheme": "ws",
            "path": "/ws",
            "raw_path": b"/ws",
            "root_path": "",
            "query_string": b"",
            "headers": list(headers),
            "server": ("127.0.0.1", 8766),
            "client": ("127.0.0.1", 50000),
            "subprotocols": [],
        }
        self._task = asyncio.create_task(app(scope, self._inbound.get, self._outbound.put))

    async def connect(self) -> None:
        assert (await self.handshake())["type"] == "websocket.accept"

    async def handshake(self) -> dict[str, Any]:
        """Offer the connection and return the server's first answer (accept, or close to refuse it)."""
        self._inbound.put_nowait({"type": "websocket.connect"})
        return await self._next()

    async def _next(self) -> dict[str, Any]:
        return await asyncio.wait_for(self._outbound.get(), timeout=5)

    def send_text(self, text: str) -> None:
        self._inbound.put_nowait({"type": "websocket.receive", "text": text})

    def send_json(self, payload: object) -> None:
        self.send_text(json.dumps(payload))

    def send_bytes(self, data: bytes) -> None:
        self._inbound.put_nowait({"type": "websocket.receive", "bytes": data})

    async def receive_json(self) -> dict[str, Any]:
        message = await self._next()
        assert message["type"] == "websocket.send", f"connection did not answer: {message}"
        return json.loads(message["text"])

    async def close(self) -> None:
        self._inbound.put_nowait({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(self._task, timeout=5)


async def _http_headers(app: Any, method: str, headers: dict[str, str]) -> dict[str, str]:
    """Send one HTTP request to ``/`` through the ASGI app and return the response headers."""
    sent: list[dict[str, Any]] = []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": "/",
        "raw_path": b"/",
        "root_path": "",
        "query_string": b"",
        "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
        "server": ("127.0.0.1", 8766),
        "client": ("127.0.0.1", 50000),
    }

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    await app(scope, receive, send)
    (start,) = [message for message in sent if message["type"] == "http.response.start"]
    return {name.decode(): value.decode() for name, value in start["headers"]}


def _serve_recordings_from(live_server: LiveInferenceServer, db: Any, *, roots: tuple[str, ...] = ("recordings",)) -> Path:
    """Make ``db`` the viewer's source run database, its sink binding admitting ``roots``.

    Returns the run's checkpoint namespace, the base every indexed recording path is relative to.
    """
    from townlet.demo.run_identity import TrainingRun, run_identity_path

    namespace = run_directory(live_server.checkpoint_dir.absolute(), live_server.source_run_id)
    namespace.mkdir(parents=True, exist_ok=True)
    db.bind_run_sink_envelope({"recording": None, "output_subdir": "viewer-test"}, recording_roots={Path(root) for root in roots})
    run_identity_path(db.db_path).write_bytes(TrainingRun(live_server.source_run_id, live_server.world_roster).encode())
    live_server.source_db_path = Path(db.db_path)
    return namespace


def _replay_selection(episode_id: int, lane: int = 0, run_id: str = "viewer-test-run") -> dict[str, Any]:
    """A ``load_replay`` command body naming one recording of the ``live_server`` fixture's run."""
    return {"command": "load_replay", "run_id": run_id, "lane": lane, "episode_id": episode_id}


@pytest.fixture
def live_server(tmp_path: Path, test_config_pack_path: Path):
    checkpoint_dir = tmp_path / "ckpts"
    checkpoint_dir.mkdir()
    server = LiveInferenceServer(
        source_run_id="viewer-test-run",
        world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
        checkpoint_dir=checkpoint_dir,
        port=9999,
        step_delay=0.01,
        total_episodes=10,
        config_dir=test_config_pack_path,
        level_name="L0_0_minimal",
    )
    return server


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("greedy_eval", "mc_dropout"))
async def test_live_policy_uses_resolved_dropout_mode(tmp_path, test_config_pack_path, mode):
    pack = tmp_path / "viewer-pack"
    shutil.copytree(test_config_pack_path, pack, ignore=shutil.ignore_patterns(".compiled"))
    brain_path = pack / "brain.yaml"
    brain = yaml.safe_load(brain_path.read_text())["brain"]
    brain["encoder"]["dropout"] = 0.5
    brain_path.write_text(yaml.safe_dump({"brain": brain}, sort_keys=False))
    if mode == "mc_dropout":
        training_path = pack / "levels/L0_test/evaluation.yaml"
        training = yaml.safe_load(training_path.read_text())
        training["evaluation"]["policy_mode"] = mode
        training_path.write_text(yaml.safe_dump(training, sort_keys=False))
    server = LiveInferenceServer(
        source_run_id="viewer-test-run",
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
        for layer in policy.modules():
            assert layer.training == (isinstance(layer, torch.nn.Dropout) and mode == "mc_dropout")
    finally:
        await server.shutdown()


@pytest.mark.asyncio
async def test_serving_episodes_writes_nothing_into_the_working_directory(
    tmp_path: Path, test_config_pack_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#86: serving (and so evaluating) a policy left ``qvalues_inference.log`` in whatever
    directory it ran from, overwritten by the next run. The Q-values ride on each state update."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    server = LiveInferenceServer(
        source_run_id="viewer-test-run",
        checkpoint_dir=tmp_path,
        level_name="L0_test",
        config_dir=test_config_pack_path,
        world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
        viewer_overrides={"episode_cap": 2},
    )
    server.device = torch.device("cpu")
    try:
        await server.startup()
        server._begin_served_episode()
        (update,) = server._advance_served_episode()
        assert len(update["q_values"]) == server.env.action_dim
    finally:
        await server.shutdown()
    assert list(cwd.iterdir()) == []


def test_build_agent_telemetry_payload_includes_schema():
    population = _StubPopulation()

    payload = build_agent_telemetry_payload(population, episode_index=7)

    assert payload["schema_version"] == TELEMETRY_SCHEMA_VERSION
    assert payload["agents"] == [{"agent_id": "a0"}]
    assert population.calls == [7]


def test_build_agent_telemetry_payload_handles_missing_population():
    payload = build_agent_telemetry_payload(None, episode_index=None)

    assert payload == {"schema_version": TELEMETRY_SCHEMA_VERSION, "episode_index": None, "agents": []}


def test_live_inference_requires_explicit_level_name(tmp_path: Path, test_config_pack_path: Path) -> None:
    checkpoint_dir = tmp_path / "ckpts"
    checkpoint_dir.mkdir()

    with pytest.raises(ValueError, match="level_name is required"):
        LiveInferenceServer(
            source_run_id="viewer-test-run",
            world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
            checkpoint_dir=checkpoint_dir,
            port=9999,
            step_delay=0.01,
            total_episodes=10,
            config_dir=test_config_pack_path,
            level_name=None,
        )


def test_build_substrate_metadata_for_grid2d(live_server: LiveInferenceServer):
    live_server.env = type(
        "Env",
        (),
        {
            "substrate": Grid2DSubstrate(
                width=4,
                height=5,
                boundaries=("clamp",) * 2,
                distance_metric="manhattan",
                topology="square",
                enable_diagonals=True,
                blocked=(),
            )
        },
    )()

    metadata = live_server._build_substrate_metadata()

    assert metadata["kind"] == "grid"
    assert metadata["sizes"] == [4, 5]
    assert metadata["rank"] == 2


def test_build_grid_data_handles_aspatial(live_server: LiveInferenceServer):
    live_server.env = type("Env", (), {"substrate": AspatialSubstrate()})()

    grid_data = live_server._build_grid_data(live_server._build_substrate_metadata(), [], 0, [], agent_color="blue")

    assert grid_data is None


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
async def test_rejected_command_gets_an_error_frame_and_keeps_the_connection(live_server: LiveInferenceServer) -> None:
    """#105: an unknown or malformed command is answered with an error naming it; the client stays."""
    socket = _AsgiWebSocket(live_server.app)
    await socket.connect()
    assert (await socket.receive_json())["type"] == "connected"
    rejected: list[tuple[str | None, object]] = [
        ("not-a-command", {"command": "not-a-command"}),
        (None, {"type": "pause"}),
        ("set_speed", {"command": "set_speed", "speed": 0}),
        (None, ["not", "an", "object"]),
        (None, "{not json"),
    ]
    for command, payload in rejected:
        if isinstance(payload, str):
            socket.send_text(payload)
        else:
            socket.send_json(payload)
        reply = await socket.receive_json()
        assert reply["type"] == "error"
        assert reply["command"] == command
        if command is not None:
            assert command in reply["message"]
    # Still connected: the next valid command is served on the same socket.
    socket.send_json({"command": "toggle_auto_checkpoint"})
    assert await socket.receive_json() == {"type": "auto_checkpoint_mode", "enabled": True}
    await socket.close()
    assert not live_server.clients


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
        folder = run_directory(live_server.checkpoint_dir, live_server.source_run_id)
        folder.mkdir()
        (folder / "checkpoint_saveinvalid.pt").touch()
    finally:
        finish.set()
        await episode
    with pytest.raises(ValueError, match="invalid checkpoint filename"):
        await asyncio.wait_for(refresh, timeout=5)


def test_build_agent_telemetry_payload_uses_episode_index(live_server: LiveInferenceServer):
    live_server.population = _StubPopulation()

    telemetry = live_server._build_agent_telemetry()

    assert telemetry["schema_version"] == TELEMETRY_SCHEMA_VERSION
    assert telemetry["episode_index"] == 0


# --- Presentation is declared, never inferred ---------------------------------------------


def _compile_for(server: LiveInferenceServer, level: str = "L0_test") -> None:
    server.level_name = level
    server.compiled_universe = server.compiler.compile(server.config_dir, use_cache=False)


def test_observer_metadata_carries_declared_bounds_and_no_presentation_by_default(live_server: LiveInferenceServer) -> None:
    _compile_for(live_server)
    meta = live_server._build_observer_metadata()
    assert meta["day_length"] is None
    assert meta["presentation"] is None, "no presentation declaration → the honest default"
    names = [row["name"] for row in meta["meters"]]
    # Without a presentation declaration the bars are the exposed bounded agent scalars, in declaration order.
    level = live_server.compiled_universe.get_level(live_server.level_name)
    assert names == [
        variable.id
        for variable in level.vfs_variables
        if variable.scope == "agent" and variable.type == "scalar" and variable.bounds is not None and variable.exposed_to
    ]
    assert names
    money = next(row for row in meta["meters"] if row["name"] == "money")
    assert money["bounds"]["max"] == 999999.0
    assert live_server._affordance_icon("EAT") is None


def test_observer_clock_uses_the_served_level(live_server: LiveInferenceServer) -> None:
    live_server.config_dir = Path("configs/default_curriculum")
    _compile_for(live_server, "L3_temporal_mechanics")
    assert live_server._build_observer_metadata()["day_length"] == 24
    live_server.level_name = "L0_0_minimal"
    assert live_server._build_observer_metadata()["day_length"] is None


def test_no_module_level_name_to_icon_map_survives() -> None:
    """The server may not know what EAT looks like; the pack declares it or nothing does."""
    assert not hasattr(live_inference, "AFFORDANCE_ICON_MAP")


def test_declared_icons_and_formats_reach_the_payload(tmp_path: Path, test_config_pack_path: Path) -> None:
    import shutil

    pack = tmp_path / "pack"
    shutil.copytree(test_config_pack_path, pack, ignore=shutil.ignore_patterns(".compiled"))
    # Discovered by content and read from the artifact: the filename is transport.
    (pack / "display.yaml").write_text(
        'presentation:\n  version: "1.0"\n'
        "  meters:\n"
        "    money: {label: Money, format: {kind: currency, symbol: '$', decimals: 0}, color: '#fbbf24',\n"
        "            critical_below: null, critical_above: null}\n"
        "  affordances:\n"
        "    EAT: {label: Eat, icon: 'E'}\n"
    )
    checkpoint_dir = tmp_path / "ckpts"
    checkpoint_dir.mkdir()
    server = LiveInferenceServer(
        source_run_id="viewer-test-run",
        world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
        checkpoint_dir=checkpoint_dir,
        port=9999,
        step_delay=0.01,
        total_episodes=10,
        config_dir=pack,
        level_name="L0_test",
    )
    _compile_for(server)
    meta = server._build_observer_metadata()
    assert meta["presentation"]["meters"]["money"]["format"] == {"kind": "currency", "symbol": "$", "decimals": 0}
    assert server._affordance_icon("EAT") == "E"
    assert server._affordance_icon("SLEEP") is None, "undeclared affordances get no icon, not a guessed one"


def _scale_recorded_inputs(inputs: dict, factor: int) -> None:
    inputs["subtotal"] *= factor
    for term in inputs["terms"]:
        term["value"] *= factor
        term["contribution"] *= factor
    for key in ("raw", "base_weighted"):
        inputs["novelty"][key] *= factor


@pytest.mark.asyncio
async def test_real_replay_prefix_and_components_project_through_actual_broadcast(live_server, tmp_path: Path) -> None:
    from types import SimpleNamespace

    import lz4.frame
    import msgpack

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.demo.database import DemoDatabase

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
        substrate=Grid2DSubstrate(
            width=8,
            height=8,
            boundaries=("clamp",) * 2,
            distance_metric="manhattan",
            topology="square",
            enable_diagonals=True,
            blocked=(),
        ),
    )
    with DemoDatabase(tmp_path / "demo.db") as db:
        root = _serve_recordings_from(live_server, db)
        for episode_id in (7, 8):
            payload = make_test_recording_payload(episode_id=episode_id, completion_reason="authored_terminal")
            payload["steps"][0].update(time_of_day=9, interaction_progress=0.25, action_masks=[True, False, False, False, False, False])
            if episode_id == 8:
                _scale_recorded_inputs(payload["steps"][0]["reward_inputs"], 2)
                for key in ("reward", "extrinsic_reward", "intrinsic_reward", "shaping_reward"):
                    payload["steps"][0][key] *= 2
                for key in ("total_reward", "extrinsic_reward", "intrinsic_reward", "shaping_reward"):
                    payload["metadata"][key] *= 2
            serialized = msgpack.packb(payload, use_bin_type=True)
            compressed = lz4.frame.compress(serialized)
            path = root / f"episode_{episode_id:06d}.msgpack.lz4"
            path.write_bytes(compressed)
            index_fixture(db, path, root=root, run_id=live_server.source_run_id, lane=0, reason="periodic")
        await live_server._handle_load_replay(client, _replay_selection(7))
        replay = live_server.replay_manager
        assert replay is not None
        loaded = client.messages[-2]
        first = client.messages[-1]
        assert loaded["type"] == "replay_loaded"
        for key, expected in (("total_reward", 1.0), ("extrinsic_reward", 0.5), ("intrinsic_reward", 0.375), ("shaping_reward", 0.125)):
            assert loaded["metadata"][key] == expected
            assert first["replay_metadata"][key] == expected
        assert loaded["metadata"]["completion_reason"] == "authored_terminal"
        assert first["replay_metadata"]["completion_reason"] == "authored_terminal"
        assert first["reward"] == first["step_reward"] == 1.0
        assert first["temporal"] == {"time_of_day": 9, "interaction_progress": 0.25, "agent_age": 1, "lifetime_progress": None}
        assert first["action_masks"] == [True, False, False, False, False, False]
        assert "time_of_day" not in first and "interaction_progress" not in first
        assert first["extrinsic_reward"] == 0.5
        assert first["intrinsic_reward"] == 0.375
        assert first["shaping_reward"] == 0.125
        assert first["cumulative_reward"] == 1.0
        replay.next_step()
        await live_server._send_replay_step()
        terminal = client.messages[-1]
        assert terminal["reward"] == terminal["step_reward"] == 0.0
        assert terminal["temporal"] == {"time_of_day": None, "interaction_progress": None, "agent_age": 2, "lifetime_progress": None}
        assert terminal["action_masks"] == [True] * 6
        assert terminal["events"]["terminal_id"] == "test_terminal"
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
        await live_server._handle_load_replay(client, _replay_selection(8))
        assert client.messages[-1]["cumulative_reward"] == 2.0
        live_server.replay_manager.unload()
        count = len(client.messages)
        await live_server._send_replay_step()
        assert len(client.messages) == count


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metric", "base", "multiplier", "steps"),
    [("extrinsic", 5.0, 1.0, 1), ("total", 5.0, 1.0, 1), ("extrinsic", 2**24, 2**24, 5)],
)
async def test_live_episode_separates_delivered_reward_from_selected_metric(
    tmp_path, test_config_pack_path, metric, base, multiplier, steps
):
    pack = tmp_path / "viewer-pack"
    shutil.copytree(test_config_pack_path, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "levels/L0_test/drive.yaml"
    document = yaml.safe_load(path.read_text())
    # The approach bonus is just under 1.0 anywhere on the grid: the delivered float32 total differs from the
    # extrinsic metric, and on top of 2**48 it rounds away entirely, leaving it in the composition component.
    document["drive"] = {
        "id": "reward",
        "novelty": "continuing",
        "delivery": "combined",
        "extrinsic": [
            {
                "weight": "1.0",
                "eligibility": "continuing",
                "id": "alive",
                "kind": "step",
                "when": "true",
                "value": f"({float(base)!r}) * ({float(multiplier)!r})",
            },
            *terminal_pay_terms(pack / "levels/L0_test"),
        ],
        "shaping": [
            {
                "weight": "1.0",
                "eligibility": "continuing",
                "id": "approach",
                "kind": "step",
                "when": "true",
                "value": 'clamp(1.0 * (1.0 - distance_to_affordance("SLEEP") / 16777216.0), 0.0, 1.0)',
            }
        ],
    }
    path.write_text(yaml.safe_dump(document))
    mutate_level_documents(path.parent, lambda data: data["learner"].update(intrinsic={"strategy": "none"}))
    server = LiveInferenceServer(
        source_run_id="rounded-viewer",
        checkpoint_dir=tmp_path,
        level_name="L0_test",
        config_dir=pack,
        world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
        viewer_overrides={"episode_cap": steps, "reward_metric": metric},
    )
    server.device = torch.device("cpu")
    try:
        await server.startup()
        server._begin_served_episode()
        updates = []
        for _ in range(steps - 1):
            (update,) = server._advance_served_episode()
            updates.append(update)
        update, end = server._advance_served_episode()
        updates.append(update)
        from townlet.environment.reward_ledger import accumulate, derive_composition

        extrinsic = base * multiplier
        delivered_steps: list[float] = []
        shaping_steps: list[float] = []
        for update in updates:
            shaping = update["shaping_reward"]
            assert 0.99 < shaping <= 1.0
            delivered = torch.tensor(extrinsic + shaping, dtype=torch.float32).item()
            composition = math.fsum((delivered, -extrinsic, -shaping))
            if base == 2**24:
                assert delivered == extrinsic and composition < 0.0
            else:
                assert delivered != extrinsic
            score = extrinsic if metric == "extrinsic" else delivered
            delivered_steps.append(delivered)
            shaping_steps.append(shaping)
            # Episode totals are exact sums, and their composition is derived from them exactly.
            delivered_total, shaping_total = accumulate(delivered_steps), accumulate(shaping_steps)
            extrinsic_total = len(delivered_steps) * extrinsic
            composition_total = derive_composition(delivered_total, extrinsic_total, 0.0, shaping_total, 0.0)
            metric_total = extrinsic_total if metric == "extrinsic" else delivered_total
            assert update["reward"] == delivered
            assert update["cumulative_total_reward"] == delivered_total
            assert update["step_reward"] == score
            assert update["cumulative_reward"] == metric_total
            for field, value in {"extrinsic": extrinsic, "intrinsic": 0.0, "composition": composition}.items():
                assert update[f"{field}_reward"] == value
            # L0_test has no temporal mechanics: no clock and no interaction progress, not a fake 00:00 / 0% (#104).
            assert not server.env.enable_temporal_mechanics
            assert update["temporal"]["time_of_day"] is None and update["temporal"]["interaction_progress"] is None
        assert end["total_reward"] == delivered_total
        assert end["reward_metric"] == metric
        assert end["reward_metric_total"] == metric_total
        assert end["extrinsic_reward"] == steps * extrinsic
        assert end["intrinsic_reward"] == 0.0
        assert end["shaping_reward"] == shaping_total
        assert end["composition_reward"] == composition_total
    finally:
        await server.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("served", [(5, 5), None, (8, 8)])
async def test_replay_refuses_a_recording_from_another_arena_and_keeps_nothing(live_server, tmp_path: Path, served) -> None:
    """A recording from a different arena is refused even when only the walls differ."""
    from types import SimpleNamespace

    import lz4.frame
    import msgpack

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from tests.test_townlet.utils.recording_index import index_fixture
    from townlet.demo.database import DemoDatabase

    class CollectingClient:
        def __init__(self):
            self.messages = []

        async def send_json(self, message):
            self.messages.append(message)

    client = CollectingClient()

    if served is not None:
        live_server.env = SimpleNamespace(
            substrate=Grid2DSubstrate(
                width=served[0],
                height=served[1],
                boundaries=("clamp",) * 2,
                distance_metric="manhattan",
                topology="square",
                enable_diagonals=True,
                blocked=((1, 1),) if served == (8, 8) else (),
            )
        )
    with DemoDatabase(tmp_path / "demo.db") as db:
        root = _serve_recordings_from(live_server, db)
        payload = make_test_recording_payload(episode_id=7, completion_reason="authored_terminal")
        path = root / "episode_000007.msgpack.lz4"
        path.write_bytes(lz4.frame.compress(msgpack.packb(payload, use_bin_type=True)))
        index_fixture(db, path, root=root, run_id=live_server.source_run_id, lane=0, reason="periodic")
    with pytest.raises(WebSocketCommandError, match=r"\[8, 8\]"):
        await live_server._handle_load_replay(client, _replay_selection(7))
    assert client.messages == []
    assert live_server.replay_manager is None
    assert live_server.mode != "replay"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["aspatial", "grid2d", "grid3d", "gridnd", "continuous"])
async def test_replay_accepts_its_own_arena_and_renders_only_rank_two_grids(live_server, tmp_path, kind):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import lz4.frame
    import msgpack

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.demo.database import DemoDatabase
    from townlet.substrate.continuousnd import ContinuousNDSubstrate
    from townlet.substrate.grid3d import Grid3DSubstrate
    from townlet.substrate.gridnd import GridNDSubstrate

    grid = {"distance_metric": "manhattan", "blocked": ()}
    substrate = {
        "aspatial": lambda: AspatialSubstrate(),
        "grid2d": lambda: Grid2DSubstrate(8, 8, ("clamp",) * 2, topology="square", enable_diagonals=True, **grid),
        "grid3d": lambda: Grid3DSubstrate(8, 8, 8, ("clamp",) * 3, topology="cubic", enable_diagonals=True, **grid),
        "gridnd": lambda: GridNDSubstrate([8] * 4, ("clamp",) * 4, topology="hypercube", **grid),
        "continuous": lambda: ContinuousNDSubstrate([(0.0, 8.0)] * 4, "clamp", 0.5, 0.75, "euclidean"),
    }[kind]()
    description = substrate.describe()
    position = [1.0 if kind == "continuous" else 1] * description["rank"]
    live_server.env = SimpleNamespace(substrate=substrate)
    client = AsyncMock()
    live_server.clients.add(client)
    payload = make_test_recording_payload(episode_id=7, completion_reason="budget")
    for row in payload["steps"]:
        row["position"] = list(position)
    payload["metadata"]["substrate"] = description
    payload["metadata"]["affordance_layout"] = payload["affordances"] = {"Bed": list(position)}
    metrics = tmp_path / "demo.db"
    with DemoDatabase(metrics) as db:
        root = _serve_recordings_from(live_server, db)
        path = root / "episode_000007.msgpack.lz4"
        path.write_bytes(lz4.frame.compress(msgpack.packb(payload, use_bin_type=True)))
        index_fixture(db, path, root=root, run_id=live_server.source_run_id, lane=0, reason="periodic")

    await live_server._handle_load_replay(client, _replay_selection(7))
    loaded, frame = [call.args[0] for call in client.send_json.await_args_list]
    assert loaded["type"] == "replay_loaded"
    assert frame["substrate"] == description
    assert frame["agent_meters"]["agent_0"]["meters"]
    if kind == "grid2d":
        assert frame["grid"]["width"] == 8
        assert frame["grid"]["agents"][0]["x"] == position[0]
    else:
        assert frame["grid"] is None
        assert frame["affordances"][0]["type"] == "Bed"
        if kind == "aspatial":
            assert "x" not in frame["affordances"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("new_checkpoint", [False, True])
async def test_refresh_checkpoint_returns_replay_to_live_inference(live_server, tmp_path, monkeypatch, new_checkpoint) -> None:
    """#106: loading or refreshing a checkpoint leaves replay mode, whether or not the checkpoint changed."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import lz4.frame
    import msgpack

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.demo.database import DemoDatabase

    substrate = AspatialSubstrate()
    live_server.env = SimpleNamespace(substrate=substrate)
    client = AsyncMock()
    live_server.clients.add(client)
    payload = make_test_recording_payload(episode_id=7, completion_reason="budget")
    for row in payload["steps"]:
        row["position"] = []
    payload["metadata"]["substrate"] = substrate.describe()
    payload["metadata"]["affordance_layout"] = payload["affordances"] = {"Bed": []}
    metrics = tmp_path / "demo.db"
    with DemoDatabase(metrics) as db:
        root = _serve_recordings_from(live_server, db)
        path = root / "episode_000007.msgpack.lz4"
        path.write_bytes(lz4.frame.compress(msgpack.packb(payload, use_bin_type=True)))
        index_fixture(db, path, root=root, run_id=live_server.source_run_id, lane=0, reason="periodic")
    await live_server._handle_load_replay(client, _replay_selection(7))
    assert live_server.mode == "replay"

    async def load_latest_checkpoint() -> bool:
        return new_checkpoint

    started = asyncio.Event()

    async def run_inference_loop() -> None:
        started.set()

    monkeypatch.setattr(live_server, "_load_latest_checkpoint", load_latest_checkpoint)
    monkeypatch.setattr(live_server, "_run_inference_loop", run_inference_loop)
    client.send_json.reset_mock()
    await live_server._handle_command(client, {"command": "refresh_checkpoint"})

    assert live_server.mode == "inference"
    assert not live_server.replay_manager.is_loaded()
    (changed,) = [call.args[0] for call in client.send_json.await_args_list]
    assert changed["type"] == "mode_changed" and changed["mode"] == "inference"
    # #112: returning to live inference resumes it; the viewer is not left paused.
    await asyncio.wait_for(started.wait(), timeout=5)
    assert live_server.is_running

    # A replay loop still in flight ends without announcing a finished replay.
    client.send_json.reset_mock()
    await live_server._run_replay_loop()
    assert client.send_json.await_args_list == []

    # Replay control has nothing loaded.
    with pytest.raises(WebSocketCommandError, match="No replay loaded"):
        await live_server._handle_command(client, {"command": "replay_control", "action": "play"})


def test_default_launch_listens_on_loopback_only(monkeypatch, tmp_path: Path) -> None:
    """#111: run_server binds loopback unless a caller explicitly names another host."""
    from types import SimpleNamespace

    import uvicorn

    binds: list[str] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, *, host, port: binds.append(host))
    monkeypatch.setattr(live_inference, "read_training_run", lambda path: SimpleNamespace(world_roster=None, run_id="run"))

    class _Viewer:
        allowed_origins = ("http://localhost:5173",)

        def __init__(self, *args: object, **kwargs: object) -> None:
            self.app = object()

    monkeypatch.setattr(live_inference, "LiveInferenceServer", _Viewer)
    live_inference.run_server("ckpts", config_dir="pack", level_name="L0", source_db_path=tmp_path / "run.db", run_seed=None)
    assert binds == ["127.0.0.1"]


def test_command_line_host_and_origins_are_explicit(monkeypatch) -> None:
    """#111: the CLI defaults to loopback and the frontend dev origins; --host and --allow-origin widen them."""
    launches: list[dict[str, object]] = []
    monkeypatch.setattr(live_inference, "run_server", lambda *args, **kwargs: launches.append(kwargs))
    required = ["--checkpoint-dir", "c", "--source-db", "d", "--config", "p", "--level", "L0"]

    live_inference.main(required)
    live_inference.main([*required, "--host", "0.0.0.0", "--allow-origin", "http://viewer.lan:5173", "--allow-origin", "https://x.y"])

    assert [(launch["host"], launch["extra_origins"]) for launch in launches] == [
        ("127.0.0.1", ()),
        ("0.0.0.0", ("http://viewer.lan:5173", "https://x.y")),
    ]


def test_spawned_viewer_listens_on_the_host_it_is_given(monkeypatch, tmp_path: Path) -> None:
    """#111: the unified server's viewer child binds the configured host, which defaults to loopback."""
    from types import SimpleNamespace

    import uvicorn

    from townlet.demo import inference_worker, run_identity
    from townlet.demo.unified_server import UnifiedServer

    hosts: list[str] = []

    class _Server:
        def __init__(self, config: uvicorn.Config) -> None:
            hosts.append(config.host)
            self.started = False

        async def serve(self) -> None:
            return None

    monkeypatch.setattr(uvicorn, "Server", _Server)
    monkeypatch.setattr(run_identity, "read_training_run", lambda path: SimpleNamespace(world_roster=None, run_id="run"))
    monkeypatch.setattr(live_inference, "LiveInferenceServer", lambda **kwargs: SimpleNamespace(app=object()))
    with pytest.raises(RuntimeError, match="failed to start"):
        inference_worker.serve_live_viewer(tmp_path, tmp_path, "L0", 1, 0, tmp_path / "run.db", "127.0.0.1", (), None, on_ready=print)
    assert hosts == ["127.0.0.1"]

    sessions: list[dict[str, object]] = []

    class _Session:
        def __init__(self, *args: object, **kwargs: object) -> None:
            sessions.append(kwargs)

        def start(self) -> None:
            return None

    monkeypatch.setattr("townlet.demo.unified_server.InferenceSession", _Session)
    parameters = inspect.signature(UnifiedServer.__init__).parameters
    assert parameters["inference_host"].default == "127.0.0.1"
    assert parameters["inference_extra_origins"].default == ()
    server = UnifiedServer.__new__(UnifiedServer)
    server.checkpoint_dir, server.config_dir, server.metrics_db = tmp_path, tmp_path, tmp_path / "run.db"
    server._snapshot_dir = None
    server.level_name, server.total_episodes, server.inference_port = "L0", 1, 0
    server.inference_host, server.inference_extra_origins, server.run_seed = "127.0.0.1", (), None
    server._start_inference()
    assert sessions == [{"host": "127.0.0.1", "extra_origins": (), "run_seed": None}]


@pytest.mark.asyncio
async def test_cors_allows_only_listed_origins_without_credentials(live_server, tmp_path: Path, test_config_pack_path) -> None:
    """#111: an unlisted origin gets no Access-Control-Allow-Origin; listed ones do, and credentials are never allowed."""
    unlisted = await _http_headers(live_server.app, "GET", {"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in unlisted
    preflight = await _http_headers(live_server.app, "OPTIONS", {"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in preflight
    for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        listed = await _http_headers(live_server.app, "GET", {"Origin": origin})
        assert listed["access-control-allow-origin"] == origin
        assert "access-control-allow-credentials" not in listed

    widened = LiveInferenceServer(
        source_run_id="viewer-test-run",
        world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
        checkpoint_dir=tmp_path,
        config_dir=test_config_pack_path,
        level_name="L0_0_minimal",
        extra_origins=("http://viewer.lan:5173",),
    )
    added = await _http_headers(widened.app, "GET", {"Origin": "http://viewer.lan:5173"})
    assert added["access-control-allow-origin"] == "http://viewer.lan:5173"


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", [None, "http://localhost:5173", "http://127.0.0.1:5173"])
async def test_websocket_admits_listed_origins_and_non_browser_clients(live_server, origin) -> None:
    """#111: a listed browser origin connects, and so does a client that sends no Origin (scripts, tests)."""
    headers = () if origin is None else ((b"origin", origin.encode()),)
    socket = _AsgiWebSocket(live_server.app, headers=headers)
    await socket.connect()
    assert (await socket.receive_json())["type"] == "connected"
    await socket.close()


@pytest.mark.asyncio
async def test_websocket_refuses_an_unlisted_origin(live_server) -> None:
    """#111: CORS does not cover the WebSocket, so the handshake itself refuses an unlisted browser origin."""
    socket = _AsgiWebSocket(live_server.app, headers=((b"origin", b"http://evil.example"),))
    answer = await socket.handshake()
    assert answer["type"] == "websocket.close"
    assert answer["code"] == 1008
    assert not live_server.clients


@pytest.mark.parametrize("origin", ["*", "http://viewer.lan:5173/", "viewer.lan", "http://a b"])
def test_allowed_origins_must_be_explicit(origin: str) -> None:
    from townlet.demo.viewer_access import viewer_origins

    with pytest.raises(ValueError, match="explicit"):
        viewer_origins((origin,))


@pytest.mark.parametrize(
    ("frame", "kind"),
    [("[1, 2]", "an array"), ('"hi"', "a string"), ("3", "a number"), ("true", "a boolean"), ("null", "null")],
)
def test_non_object_payload_names_its_json_kind(frame: str, kind: str) -> None:
    from townlet.demo.live_inference import WebSocketCommandError, parse_command

    with pytest.raises(WebSocketCommandError, match=f"must be a JSON object, got {kind}\\.$"):
        parse_command(frame)


# --- #112: replay selection by run, lane and episode; leaving replay; error replies ------------


def _publish_aspatial_recordings(live_server: LiveInferenceServer, tmp_path: Path, lanes: dict[int, tuple[int, ...]]) -> None:
    """Record aspatial episodes of the served run on the given lanes and point the viewer at them.

    A lane's recordings pay ``lane + 1`` times the builder's reward, so a frame names the lane it came from.
    """
    import lz4.frame
    import msgpack

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.demo.database import DemoDatabase

    substrate = AspatialSubstrate()
    live_server.env = SimpleNamespace(substrate=substrate, get_action_label_names=dict, get_action_names=dict)
    metrics = tmp_path / "demo.db"
    with DemoDatabase(metrics) as db:
        root = _serve_recordings_from(live_server, db)
        for lane, episodes in lanes.items():
            (root / f"lane-{lane}").mkdir()
            for episode_id in episodes:
                payload = make_test_recording_payload(episode_id=episode_id, completion_reason="budget")
                for row in payload["steps"]:
                    row["position"] = []
                    _scale_recorded_inputs(row["reward_inputs"], lane + 1)
                    for key in ("reward", "extrinsic_reward", "intrinsic_reward", "shaping_reward"):
                        row[key] *= lane + 1
                for key in ("total_reward", "extrinsic_reward", "intrinsic_reward", "shaping_reward"):
                    payload["metadata"][key] *= lane + 1
                payload["metadata"]["substrate"] = substrate.describe()
                payload["metadata"]["affordance_layout"] = payload["affordances"] = {"Bed": []}
                path = root / f"lane-{lane}" / f"episode_{episode_id:06d}.msgpack.lz4"
                path.write_bytes(lz4.frame.compress(msgpack.packb(payload, use_bin_type=True)))
                index_fixture(db, path, root=root, run_id=live_server.source_run_id, lane=lane, reason="periodic")


@pytest.mark.asyncio
async def test_replay_lists_and_loads_across_every_admitted_recording_root(live_server, tmp_path: Path) -> None:
    """A run that wrote to two recording roots (a resume that moved output_dir) replays from both."""
    import lz4.frame
    import msgpack

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.demo.database import DemoDatabase

    substrate = AspatialSubstrate()
    live_server.env = SimpleNamespace(substrate=substrate, get_action_label_names=dict, get_action_names=dict)
    with DemoDatabase(tmp_path / "demo.db") as db:
        namespace = _serve_recordings_from(live_server, db, roots=("recordings", "moved/recordings"))
        for episode_id, root in ((3, "recordings"), (5, "moved/recordings")):
            payload = make_test_recording_payload(episode_id=episode_id, completion_reason="budget")
            for row in payload["steps"]:
                row["position"] = []
            payload["metadata"]["substrate"] = substrate.describe()
            payload["metadata"]["affordance_layout"] = payload["affordances"] = {"Bed": []}
            path = namespace / root / f"episode_{episode_id:06d}.msgpack.lz4"
            path.parent.mkdir(parents=True)
            path.write_bytes(lz4.frame.compress(msgpack.packb(payload, use_bin_type=True)))
            index_fixture(db, path, root=namespace, run_id=live_server.source_run_id, lane=0, reason="periodic")
    client = _Collecting()
    live_server.clients.add(client)

    await live_server._handle_command(client, {"command": "list_recordings"})
    assert [row["episode_id"] for row in client.messages[-1]["recordings"]] == [5, 3]
    for episode_id in (5, 3):
        await live_server._handle_command(client, _replay_selection(episode_id))
        assert live_server.replay_manager is not None and live_server.replay_manager.episode_id == episode_id


class _Collecting:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []

    async def send_json(self, message: dict[str, Any]) -> None:
        self.messages.append(json.loads(json.dumps(message)))


@pytest.mark.asyncio
async def test_binary_frame_gets_an_error_reply_and_keeps_the_connection(live_server: LiveInferenceServer) -> None:
    """#112: a binary frame is answered with an error frame; the client stays connected."""
    socket = _AsgiWebSocket(live_server.app)
    await socket.connect()
    assert (await socket.receive_json())["type"] == "connected"
    socket.send_bytes(b'{"command": "toggle_auto_checkpoint"}')
    reply = await socket.receive_json()
    assert reply["type"] == "error" and reply["command"] is None
    assert "binary" in reply["message"]
    socket.send_json({"command": "toggle_auto_checkpoint"})
    assert await socket.receive_json() == {"type": "auto_checkpoint_mode", "enabled": True}
    await socket.close()


@pytest.mark.asyncio
async def test_bad_replay_arguments_get_error_replies_and_keep_the_connection(live_server, tmp_path: Path) -> None:
    """#112: malformed replay arguments are answered with an error naming the command; the client stays."""
    _publish_aspatial_recordings(live_server, tmp_path, {0: (7,)})
    socket = _AsgiWebSocket(live_server.app)
    await socket.connect()
    assert (await socket.receive_json())["type"] == "connected"
    rejected: list[tuple[dict[str, Any], str]] = [
        ({"command": "list_recordings", "filters": [1]}, "filters"),
        ({"command": "list_recordings", "filters": {"limit": "10"}}, "limit"),
        ({"command": "list_recordings", "filters": {"limit": 0}}, "limit"),
        ({"command": "list_recordings", "filters": {"min_reward": "high"}}, "min_reward"),
        ({"command": "list_recordings", "filters": {"stage": True}}, "stage"),
        ({"command": "list_recordings", "filters": {"lane": 0}}, "lane"),
        ({"command": "load_replay", "episode_id": 7, "lane": 0}, "run_id"),
        (_replay_selection(7) | {"lane": "0"}, "lane"),
        (_replay_selection(7) | {"lane": -1}, "lane"),
        (_replay_selection(7) | {"episode_id": True}, "episode_id"),
        (_replay_selection(7) | {"episode_id": [7]}, "episode_id"),
        (_replay_selection(7, run_id="another-run"), "another-run"),
        (_replay_selection(9), "episode 9"),
        ({"command": "replay_control", "action": "play"}, "No replay loaded"),
        ({"command": "replay_control", "action": "rewind"}, "rewind"),
        ({"command": "replay_control"}, "action"),
        ({"command": "replay_control", "action": "seek"}, "seek_step"),
        ({"command": "replay_control", "action": "seek", "seek_step": "1"}, "seek_step"),
        ({"command": "leave_replay"}, "No replay is loaded"),
    ]
    for payload, needle in rejected:
        socket.send_json(payload)
        reply = await socket.receive_json()
        assert reply["type"] == "error", (payload, reply)
        assert reply["command"] == payload["command"]
        assert needle in reply["message"], (payload, reply)
    # Once loaded, a seek outside the replay is refused the same way.
    socket.send_json(_replay_selection(7))
    assert (await socket.receive_json())["type"] == "replay_loaded"
    assert (await socket.receive_json())["type"] == "state_update"
    socket.send_json({"command": "replay_control", "action": "seek", "seek_step": 2})
    reply = await socket.receive_json()
    assert reply["type"] == "error" and reply["command"] == "replay_control" and "seek step 2" in reply["message"]
    # Still connected.
    socket.send_json({"command": "toggle_auto_checkpoint"})
    assert await socket.receive_json() == {"type": "auto_checkpoint_mode", "enabled": True}
    await socket.close()


@pytest.mark.asyncio
async def test_replay_unavailable_is_an_error_reply(live_server: LiveInferenceServer, tmp_path: Path) -> None:
    """Without the run's metrics database, or for a run that bound no recording root, replay says why."""
    for payload in ({"command": "list_recordings"}, _replay_selection(7)):
        with pytest.raises(WebSocketCommandError, match="Replay is not available.*--source-db"):
            await live_server._handle_command(_Collecting(), payload)  # type: ignore[arg-type]

    from townlet.demo.database import DemoDatabase

    with DemoDatabase(tmp_path / "demo.db") as db:
        _serve_recordings_from(live_server, db, roots=())
    for payload in ({"command": "list_recordings"}, _replay_selection(7)):
        with pytest.raises(WebSocketCommandError, match="no recording root.*run.envelope.recording"):
            await live_server._handle_command(_Collecting(), payload)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_replay_lists_every_recorded_lane_and_loads_the_selected_one(live_server, tmp_path: Path) -> None:
    """#112: replay is not hard-wired to lane 0; a recording is selected by run, lane and episode."""
    _publish_aspatial_recordings(live_server, tmp_path, {0: (7,), 2: (7, 9)})
    client = _Collecting()
    live_server.clients.add(client)

    await live_server._handle_command(client, {"command": "list_recordings"})
    (listing,) = client.messages
    assert listing["type"] == "recordings_list"
    rows = [(row["run_id"], row["lane"], row["episode_id"], row["total_reward"]) for row in listing["recordings"]]
    assert rows == [("viewer-test-run", 2, 9, 3.0), ("viewer-test-run", 0, 7, 1.0), ("viewer-test-run", 2, 7, 3.0)]
    # Every field the frontend's Recordings panel renders is on each row.
    for row in listing["recordings"]:
        assert {"run_id", "lane", "episode_id", "live_transitions", "total_reward", "recording_reason"} <= row.keys()
    await live_server._handle_command(client, {"command": "list_recordings", "filters": {"limit": 1}})
    assert [(row["lane"], row["episode_id"]) for row in client.messages[-1]["recordings"]] == [(2, 9)]

    client.messages.clear()
    await live_server._handle_command(client, _replay_selection(7, lane=2))
    loaded, frame = client.messages
    assert (loaded["type"], loaded["run_id"], loaded["lane"], loaded["episode_id"]) == ("replay_loaded", "viewer-test-run", 2, 7)
    assert loaded["metadata"]["total_reward"] == 3.0
    assert frame["mode"] == "replay" and frame["step_reward"] == 3.0
    assert live_server.replay_manager is not None and live_server.replay_manager.lane == 2

    with pytest.raises(WebSocketCommandError, match=r"no episodes on lane 1; it recorded lanes \[0, 2\]"):
        await live_server._handle_command(client, _replay_selection(7, lane=1))
    assert live_server.replay_manager.lane == 2 and live_server.replay_manager.is_loaded()


@pytest.mark.asyncio
async def test_replay_steps_forward_from_the_shown_frame_and_finishes(live_server, tmp_path: Path) -> None:
    """A step shows the next recorded frame; stepping past the last frame announces the end."""
    _publish_aspatial_recordings(live_server, tmp_path, {0: (7,)})
    client = _Collecting()
    live_server.clients.add(client)
    await live_server._handle_command(client, _replay_selection(7))
    assert client.messages[-1]["replay_metadata"]["current_step"] == 0
    await live_server._handle_command(client, {"command": "step"})
    assert client.messages[-1]["type"] == "state_update" and client.messages[-1]["replay_metadata"]["current_step"] == 1
    await live_server._handle_command(client, {"command": "replay_control", "action": "step"})
    assert client.messages[-1] == {"type": "replay_finished", "episode_id": 7}
    await live_server._handle_command(client, {"command": "reset"})
    assert client.messages[-1]["replay_metadata"]["current_step"] == 0

    # Played through: each frame once after the shown one, then the end.
    live_server.step_delay = 0
    client.messages.clear()
    await live_server._handle_command(client, {"command": "play"})
    assert live_server._replay_task is not None
    await asyncio.wait_for(live_server._replay_task, timeout=5)
    assert [message.get("replay_metadata", {}).get("current_step") for message in client.messages] == [1, None]
    assert client.messages[-1]["type"] == "replay_finished"


@pytest.mark.asyncio
async def test_leave_replay_unloads_and_resumes_live_inference(live_server, tmp_path: Path, monkeypatch) -> None:
    """#112: an explicit command leaves replay, unloads it, and does not leave the viewer paused."""
    _publish_aspatial_recordings(live_server, tmp_path, {0: (7,)})
    started = asyncio.Event()

    async def run_inference_loop() -> None:
        started.set()

    monkeypatch.setattr(live_server, "_run_inference_loop", run_inference_loop)
    socket = _AsgiWebSocket(live_server.app)
    await socket.connect()
    assert (await socket.receive_json())["mode"] == "inference"
    socket.send_json(_replay_selection(7))
    assert (await socket.receive_json())["type"] == "replay_loaded"
    assert (await socket.receive_json())["type"] == "state_update"
    assert live_server.mode == "replay" and not live_server.is_running
    replay = live_server.replay_manager
    assert replay is not None and replay.is_loaded()

    socket.send_json({"command": "leave_replay"})
    changed = await socket.receive_json()
    assert changed["type"] == "mode_changed" and changed["mode"] == "inference"
    await asyncio.wait_for(started.wait(), timeout=5)
    assert live_server.mode == "inference" and live_server.is_running
    assert not replay.is_loaded()
    await socket.close()


@pytest.mark.asyncio
async def test_no_live_frame_follows_a_loaded_replay(live_server, tmp_path: Path, monkeypatch) -> None:
    """A paused live episode runs on to its end; its frames must reach clients before the replay, not after."""
    _publish_aspatial_recordings(live_server, tmp_path, {0: (7,)})
    client = _Collecting()
    live_server.clients.add(client)
    started, finish = asyncio.Event(), asyncio.Event()

    async def serve_episode() -> None:
        started.set()
        await finish.wait()
        await live_server._broadcast_to_clients({"type": "episode_end", "live": True})

    monkeypatch.setattr(live_server, "_serve_episode", serve_episode)
    episode = asyncio.create_task(live_server._run_single_episode())
    await asyncio.wait_for(started.wait(), timeout=5)
    load = asyncio.create_task(live_server._handle_command(client, _replay_selection(7)))
    await asyncio.sleep(0)
    finish.set()
    await asyncio.wait_for(asyncio.gather(episode, load), timeout=5)
    assert [message["type"] for message in client.messages] == ["episode_end", "replay_loaded", "state_update"]
