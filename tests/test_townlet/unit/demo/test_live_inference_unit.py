"""Targeted unit tests for LiveInferenceServer helpers."""

from __future__ import annotations

import asyncio
import inspect
import math
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import mutate_level_documents, terminal_pay_terms
from tests.test_townlet.helpers.viewer_client import AsgiWebSocket, SteppedViewer
from tests.test_townlet.utils.recording_index import index_fixture
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo import live_inference
from townlet.demo.live_inference import LiveInferenceServer, build_agent_telemetry_payload, parse_command
from townlet.demo.training_feed import DEFAULT_FEED_BYTES, FeedRequest
from townlet.demo.viewer_frames import VIEWER_PROTOCOL, ViewedLevel
from townlet.demo.viewer_sessions import CommandRefusedError, PlayLog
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


def _show(server: LiveInferenceServer, substrate: Any) -> None:
    """Give the server a level and a space to describe, without a world to play."""
    _compile_for(server)
    server.env = SimpleNamespace(substrate=substrate, get_action_label_names=dict, get_action_names=dict)
    server.viewed = ViewedLevel(server.compiled_universe, server.level_name, substrate.describe(), action_names={})


def _name_world(payload: dict[str, Any], world_id: str) -> None:
    payload["metadata"]["world_id"] = world_id
    for row in payload["steps"]:
        row["events"]["world_id"] = world_id


async def _plays_nothing(log: PlayLog, cursor: int) -> None:
    """Stands in for policy play where only the messages around it matter."""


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
        server._begin_served_episode([0])
        (update,) = server._advance_served_episode()
        assert len(update["entry"]["q_values"]) == server.env.action_dim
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


def test_a_world_without_places_has_no_grid(live_server: LiveInferenceServer):
    _show(live_server, AspatialSubstrate())

    assert live_server.viewed.grid([], {"EAT": []}, 0) is None


@pytest.mark.asyncio
async def test_news_reaches_the_other_connections_when_one_is_dead(live_server: LiveInferenceServer):
    dead, healthy = AsgiWebSocket(live_server.app), AsgiWebSocket(live_server.app)
    for socket in (dead, healthy):
        await socket.connect()
        assert (await socket.receive_json())["type"] == "connected"

    async def fail(message: dict[str, Any]) -> None:
        raise RuntimeError("boom")

    broken = next(client for client in live_server.clients)
    broken._websocket.send_text = fail
    sockets = {id(client): None for client in live_server.clients}
    assert len(sockets) == 2

    await live_server._broadcast_to_clients({"type": "auto_checkpoint_mode", "enabled": True})

    answers = await asyncio.gather(dead._next(), healthy._next())
    assert sorted(answer["type"] for answer in answers) == ["websocket.close", "websocket.send"]
    async with asyncio.timeout(5):
        while broken in live_server.clients:
            await asyncio.sleep(0.01)
    assert len(live_server.clients) == 1
    for socket in (dead, healthy):
        await socket.close()


@pytest.mark.asyncio
async def test_websocket_commands_require_the_canonical_command_field(live_server: LiveInferenceServer) -> None:
    with pytest.raises(ValueError, match="command"):
        await live_server._handle_command(object(), {"type": "pause"})  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_speed_requires_an_explicit_positive_speed(live_server: LiveInferenceServer) -> None:
    with pytest.raises(ValueError, match="speed"):
        await live_server._handle_command(object(), {"command": "speed"})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="speed"):
        await live_server._handle_command(object(), {"command": "speed", "value": 0})  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_unknown_websocket_command_fails_loudly(live_server: LiveInferenceServer) -> None:
    with pytest.raises(ValueError, match="Unknown WebSocket command"):
        await live_server._handle_command(object(), {"command": "not-a-command"})  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_rejected_command_is_refused_and_keeps_the_connection(live_server: LiveInferenceServer) -> None:
    """#105: an unknown or malformed command is refused by name with a reason; the client stays."""
    socket = AsgiWebSocket(live_server.app)
    await socket.connect()
    assert (await socket.receive_json())["type"] == "connected"
    rejected: list[tuple[str | None, object]] = [
        ("not-a-command", {"command": "not-a-command"}),
        (None, {"type": "pause"}),
        ("speed", {"command": "speed", "value": 0}),
        (None, ["not", "an", "object"]),
        (None, "{not json"),
    ]
    for command, payload in rejected:
        if isinstance(payload, str):
            socket.send_text(payload)
        else:
            socket.send_json(payload)
        reply = await socket.receive_json()
        assert reply["type"] == "refused"
        assert reply["command"] == command
        if command is not None:
            assert command in reply["reason"]
    # Still connected: the next valid command is served on the same socket.
    socket.send_json({"command": "toggle_auto_checkpoint"})
    assert await socket.receive_json() == {"type": "auto_checkpoint_mode", "protocol": VIEWER_PROTOCOL, "enabled": True}
    await socket.close()
    assert not live_server.clients


@pytest.mark.asyncio
async def test_manual_refresh_waits_for_the_decision_being_played(live_server):
    # Policy play holds this lock while it takes a decision.
    async with live_server._episode_lock:
        refresh = asyncio.create_task(live_server._handle_command(SteppedViewer(live_server).session, {"command": "refresh_checkpoint"}))
        await asyncio.sleep(0)
        assert not refresh.done()
        # The loader must discover the directory after the decision.
        folder = run_directory(live_server.checkpoint_dir, live_server.source_run_id)
        folder.mkdir()
        (folder / "checkpoint_saveinvalid.pt").touch()
        assert live_server._refused_save is None
    await asyncio.wait_for(refresh, timeout=5)
    assert live_server._refused_save is not None and "invalid checkpoint filename" in live_server._refused_save.reason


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
    _show(live_server, AspatialSubstrate())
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
    assert live_server.viewed.icon("EAT") is None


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
        "    EAT: {label: Eat, icon: 'E', color: null}\n"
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
    _show(server, AspatialSubstrate())
    meta = server._build_observer_metadata()
    assert meta["presentation"]["meters"]["money"]["format"] == {"kind": "currency", "symbol": "$", "decimals": 0}
    assert server.viewed.icon("EAT") == "E"
    assert server.viewed.icon("SLEEP") is None, "undeclared affordances get no icon, not a guessed one"


def _scale_recorded_inputs(inputs: dict, factor: int) -> None:
    inputs["subtotal"] *= factor
    for term in inputs["terms"]:
        term["value"] *= factor
        term["contribution"] *= factor
    for key in ("raw", "base_weighted"):
        inputs["novelty"][key] *= factor


@pytest.mark.asyncio
async def test_real_replay_prefix_and_components_project_through_the_connection(live_server, tmp_path: Path) -> None:
    import lz4.frame
    import msgpack

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.demo.database import DemoDatabase

    _show(
        live_server,
        Grid2DSubstrate(
            width=8,
            height=8,
            boundaries=("clamp",) * 2,
            distance_metric="manhattan",
            topology="square",
            enable_diagonals=True,
            blocked=(),
        ),
    )
    client = SteppedViewer(live_server)
    with DemoDatabase(tmp_path / "demo.db") as db:
        root = _serve_recordings_from(live_server, db)
        for episode_id in (7, 8):
            payload = make_test_recording_payload(episode_id=episode_id, completion_reason="authored_terminal")
            _name_world(payload, "viewer-0")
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
        *_, source, first = await client.command("follow", kind="recording", world_id="viewer-0", episode=7)
        assert source["type"] == "source" and source["playback"]["paused"] is True
        for key, expected in (("total_reward", 1.0), ("extrinsic_reward", 0.5), ("intrinsic_reward", 0.375), ("shaping_reward", 0.125)):
            assert first["replay_metadata"][key] == expected
        assert first["replay_metadata"]["completion_reason"] == "authored_terminal"
        assert first["reward"] == first["step_reward"] == 1.0
        assert first["temporal"] == {"time_of_day": 9, "interaction_progress": 0.25, "agent_age": 1, "lifetime_progress": None}
        assert first["entry"]["action_masks"] == [True, False, False, False, False, False]
        # The recording format does not hold these. They are named as missing.
        assert first["entry"]["observation"] is first["entry"]["q_values"] is first["resolution"]["fell_through"] is None
        assert "time_of_day" not in first and "interaction_progress" not in first
        assert first["extrinsic_reward"] == 0.5
        assert first["intrinsic_reward"] == 0.375
        assert first["shaping_reward"] == 0.125
        assert first["cumulative_reward"] == 1.0
        # A recording without a surviving attempt history was still accepted, or it would not exist.
        assert first["decision"]["attempt"] is None and first["decision"]["status"] == "accepted"
        (terminal,) = await client.command("step")
        assert terminal["reward"] == terminal["step_reward"] == 0.0
        assert terminal["temporal"] == {"time_of_day": None, "interaction_progress": None, "agent_age": 2, "lifetime_progress": None}
        assert terminal["entry"]["action_masks"] == [True] * 6
        assert terminal["events"]["terminal_id"] == "test_terminal"
        assert terminal["cumulative_reward"] == 1.0
        assert await client.command("seek", cursor=1) == [terminal]
        assert await client.command("seek", cursor=0) == [first]
        assert await client.command("seek", cursor=0) == [first]
        assert await client.command("step") == [terminal]
        with pytest.raises(CommandRefusedError, match="This source has ended"):
            await client.command("step")
        with pytest.raises(CommandRefusedError, match="holds decisions 0 to 1"):
            await client.command("seek", cursor=2)
        assert (await client.command("follow", kind="recording", world_id="viewer-0", episode=8))[-1]["cumulative_reward"] == 2.0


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
        server._begin_served_episode([0])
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
    import lz4.frame
    import msgpack

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from tests.test_townlet.utils.recording_index import index_fixture
    from townlet.demo.database import DemoDatabase

    if served is not None:
        _show(
            live_server,
            Grid2DSubstrate(
                width=served[0],
                height=served[1],
                boundaries=("clamp",) * 2,
                distance_metric="manhattan",
                topology="square",
                enable_diagonals=True,
                blocked=((1, 1),) if served == (8, 8) else (),
            ),
        )
    client = SteppedViewer(live_server)
    with DemoDatabase(tmp_path / "demo.db") as db:
        root = _serve_recordings_from(live_server, db)
        payload = make_test_recording_payload(episode_id=7, completion_reason="authored_terminal")
        _name_world(payload, "viewer-0")
        path = root / "episode_000007.msgpack.lz4"
        path.write_bytes(lz4.frame.compress(msgpack.packb(payload, use_bin_type=True)))
        index_fixture(db, path, root=root, run_id=live_server.source_run_id, lane=0, reason="periodic")
    reason = "has not loaded a world" if served is None else r"\[8, 8\]"
    with pytest.raises(CommandRefusedError, match=reason):
        await client.command("follow", kind="recording", world_id="viewer-0", episode=7)
    assert client.messages == []
    assert client.session.source is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["aspatial", "grid2d", "grid3d", "gridnd", "continuous"])
async def test_replay_accepts_its_own_arena_and_renders_only_rank_two_grids(live_server, tmp_path, kind):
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
    _show(live_server, substrate)
    client = SteppedViewer(live_server)
    payload = make_test_recording_payload(episode_id=7, completion_reason="budget")
    _name_world(payload, "viewer-0")
    payload["start_position"] = list(position) or None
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

    *_, source, frame = await client.command("follow", kind="recording", world_id="viewer-0", episode=7)
    assert source["type"] == "source" and source["kind"] == "recording"
    assert frame["substrate"] == description
    assert frame["agent_meters"]["agent_0"]["meters"]
    if kind == "grid2d":
        assert frame["grid"]["width"] == 8
        assert frame["grid"]["agents"][0]["x"] == position[0]
    else:
        assert frame["grid"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("new_checkpoint", [False, True])
async def test_refresh_checkpoint_returns_replay_to_policy_play(live_server, tmp_path, monkeypatch, new_checkpoint) -> None:
    """#106: refreshing a checkpoint leaves the recording, whether or not the checkpoint changed."""
    _publish_aspatial_recordings(live_server, tmp_path, {0: (7,)})
    monkeypatch.setattr(live_server, "_play", _plays_nothing)
    client = SteppedViewer(live_server)
    await client.command("follow", kind="recording", world_id="viewer-0", episode=7)

    async def load_latest_checkpoint() -> bool:
        return new_checkpoint

    monkeypatch.setattr(live_server, "_load_latest_checkpoint", load_latest_checkpoint)
    messages = await client.command("refresh_checkpoint")

    source = messages[-1]
    assert source["type"] == "source" and source["kind"] == "fresh_policy" and source["world_id"] == "viewer-0"
    # #112: returning to policy play resumes it; the viewer is not left paused.
    assert source["playback"]["paused"] is False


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
    # No wait between decisions is a delay like any other.
    live_inference.run_server(
        "ckpts", config_dir="pack", level_name="L0", source_db_path=tmp_path / "run.db", run_seed=None, step_delay=0.0
    )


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


@pytest.mark.parametrize("delay", ["-1", "nan", "inf", "soon"])
def test_command_line_refuses_a_delay_it_cannot_wait(monkeypatch, capsys, delay: str) -> None:
    launches: list[dict[str, object]] = []
    monkeypatch.setattr(live_inference, "run_server", lambda *args, **kwargs: launches.append(kwargs))
    with pytest.raises(SystemExit):
        live_inference.main(["--checkpoint-dir", "c", "--source-db", "d", "--config", "p", "--level", "L0", f"--step-delay={delay}"])
    assert not launches and "--step-delay" in capsys.readouterr().err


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
        inference_worker.serve_live_viewer(
            tmp_path, tmp_path, "L0", 1, 0, tmp_path / "run.db", "127.0.0.1", (), None, "operator", None, on_ready=print
        )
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
    assert parameters["inference_view"].default == "operator" and parameters["training_feed"].default is None
    server.inference_view, server.training_feed = "participant", FeedRequest("w3", DEFAULT_FEED_BYTES)
    server._start_inference()
    assert sessions == [{"host": "127.0.0.1", "extra_origins": (), "run_seed": None, "view": "participant", "watch_world": "w3"}]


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
    socket = AsgiWebSocket(live_server.app, headers=headers)
    await socket.connect()
    assert (await socket.receive_json())["type"] == "connected"
    await socket.close()


@pytest.mark.asyncio
async def test_websocket_refuses_an_unlisted_origin(live_server) -> None:
    """#111: CORS does not cover the WebSocket, so the handshake itself refuses an unlisted browser origin."""
    socket = AsgiWebSocket(live_server.app, headers=((b"origin", b"http://evil.example"),))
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
    with pytest.raises(CommandRefusedError, match=f"must be a JSON object, got {kind}\\.$"):
        parse_command(frame)


# --- #112: replay selection by world and episode; leaving replay; refusals ------------


def _publish_aspatial_recordings(live_server: LiveInferenceServer, tmp_path: Path, lanes: dict[int, tuple[int, ...]]) -> None:
    """Record aspatial episodes of the served run on the given lanes and point the viewer at them.

    A lane's recordings pay ``lane + 1`` times the builder's reward, so a frame names the lane it came from.
    """
    import lz4.frame
    import msgpack

    from tests.test_townlet.utils.builders import make_test_recording_payload
    from townlet.demo.database import DemoDatabase

    substrate = AspatialSubstrate()
    _show(live_server, substrate)
    metrics = tmp_path / "demo.db"
    with DemoDatabase(metrics) as db:
        root = _serve_recordings_from(live_server, db)
        for lane, episodes in lanes.items():
            (root / f"lane-{lane}").mkdir()
            for episode_id in episodes:
                payload = make_test_recording_payload(episode_id=episode_id, completion_reason="budget")
                _name_world(payload, live_server.world_roster.world_ids[lane])
                payload["start_position"] = None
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
    _show(live_server, substrate)
    with DemoDatabase(tmp_path / "demo.db") as db:
        namespace = _serve_recordings_from(live_server, db, roots=("recordings", "moved/recordings"))
        for episode_id, root in ((3, "recordings"), (5, "moved/recordings")):
            payload = make_test_recording_payload(episode_id=episode_id, completion_reason="budget")
            _name_world(payload, "viewer-0")
            payload["start_position"] = None
            for row in payload["steps"]:
                row["position"] = []
            payload["metadata"]["substrate"] = substrate.describe()
            payload["metadata"]["affordance_layout"] = payload["affordances"] = {"Bed": []}
            path = namespace / root / f"episode_{episode_id:06d}.msgpack.lz4"
            path.parent.mkdir(parents=True)
            path.write_bytes(lz4.frame.compress(msgpack.packb(payload, use_bin_type=True)))
            index_fixture(db, path, root=namespace, run_id=live_server.source_run_id, lane=0, reason="periodic")
    client = SteppedViewer(live_server)

    (listing,) = await client.command("list_recordings")
    assert [row["episode_id"] for row in listing["recordings"]] == [5, 3]
    for episode_id in (5, 3):
        frame = (await client.command("follow", kind="recording", world_id="viewer-0", episode=episode_id))[-1]
        assert frame["episode_id"] == episode_id


@pytest.mark.asyncio
async def test_binary_frame_is_refused_and_keeps_the_connection(live_server: LiveInferenceServer) -> None:
    """#112: a binary frame is refused; the client stays connected."""
    socket = AsgiWebSocket(live_server.app)
    await socket.connect()
    assert (await socket.receive_json())["type"] == "connected"
    socket.send_bytes(b'{"command": "toggle_auto_checkpoint"}')
    reply = await socket.receive_json()
    assert reply["type"] == "refused" and reply["command"] is None
    assert "binary" in reply["reason"]
    socket.send_json({"command": "toggle_auto_checkpoint"})
    assert await socket.receive_json() == {"type": "auto_checkpoint_mode", "protocol": VIEWER_PROTOCOL, "enabled": True}
    await socket.close()


@pytest.mark.asyncio
async def test_bad_replay_arguments_are_refused_and_keep_the_connection(live_server, tmp_path: Path, monkeypatch) -> None:
    """#112: malformed replay arguments are refused by command name; the client stays."""
    _publish_aspatial_recordings(live_server, tmp_path, {0: (7,)})
    monkeypatch.setattr(live_server, "_play", _plays_nothing)
    socket = AsgiWebSocket(live_server.app)
    await socket.connect()
    assert (await socket.receive_json())["type"] == "source"
    assert (await socket.receive_json())["type"] == "connected"
    recording = {"command": "follow", "kind": "recording", "world_id": "viewer-0", "episode": 7}
    rejected: list[tuple[dict[str, Any], str]] = [
        ({"command": "list_recordings", "filters": [1]}, "filters"),
        ({"command": "list_recordings", "filters": {"limit": "10"}}, "limit"),
        ({"command": "list_recordings", "filters": {"limit": 0}}, "limit"),
        ({"command": "list_recordings", "filters": {"min_reward": "high"}}, "min_reward"),
        ({"command": "list_recordings", "filters": {"stage": True}}, "stage"),
        ({"command": "list_recordings", "filters": {"lane": 0}}, "lane"),
        ({"command": "follow"}, "kind"),
        ({"command": "follow", "kind": "replay", "world_id": "viewer-0"}, '"replay"'),
        ({"command": "follow", "kind": "recording", "episode": 7}, "world_id"),
        (recording | {"world_id": 0}, "world_id"),
        (recording | {"world_id": "viewer-9"}, "viewer-9"),
        (recording | {"episode": True}, "episode"),
        (recording | {"episode": [7]}, "episode"),
        (recording | {"episode": -1}, "episode"),
        (recording | {"episode": 9}, "episode 9"),
        ({"command": "seek"}, "cursor"),
        ({"command": "seek", "cursor": "1"}, "cursor"),
        ({"command": "seek", "cursor": 1}, "no decisions yet"),
        ({"command": "speed", "value": True}, "value"),
        # The commands of the previous protocol are gone.
        ({"command": "load_replay", "episode_id": 7}, "Unknown"),
        ({"command": "replay_control", "action": "play"}, "Unknown"),
        ({"command": "leave_replay"}, "Unknown"),
    ]
    for payload, needle in rejected:
        socket.send_json(payload)
        reply = await socket.receive_json()
        assert reply["type"] == "refused", (payload, reply)
        assert reply["command"] == payload["command"]
        assert needle in reply["reason"], (payload, reply)
    # Once followed, a seek outside the recording is refused the same way.
    socket.send_json(recording)
    await socket.until("state_update")
    socket.send_json({"command": "seek", "cursor": 2})
    reply = await socket.receive_json()
    assert reply["type"] == "refused" and reply["command"] == "seek" and "Decision 2" in reply["reason"]
    # Still connected.
    socket.send_json({"command": "toggle_auto_checkpoint"})
    assert await socket.receive_json() == {"type": "auto_checkpoint_mode", "protocol": VIEWER_PROTOCOL, "enabled": True}
    await socket.close()


@pytest.mark.asyncio
async def test_replay_unavailable_is_refused_with_the_reason(live_server: LiveInferenceServer, tmp_path: Path) -> None:
    """Without the run's metrics database, or for a run that bound no recording root, replay says why."""
    _show(live_server, AspatialSubstrate())
    client = SteppedViewer(live_server)
    commands = (("list_recordings", {}), ("follow", {"kind": "recording", "world_id": "viewer-0", "episode": 7}))
    for command, fields in commands:
        with pytest.raises(CommandRefusedError, match="Replay is not available.*--source-db"):
            await client.command(command, **fields)

    from townlet.demo.database import DemoDatabase

    with DemoDatabase(tmp_path / "demo.db") as db:
        _serve_recordings_from(live_server, db, roots=())
    for command, fields in commands:
        with pytest.raises(CommandRefusedError, match="no recording root.*run.envelope.recording"):
            await client.command(command, **fields)


@pytest.mark.asyncio
async def test_replay_lists_every_recorded_world_and_follows_the_selected_one(live_server, tmp_path: Path) -> None:
    """#112: replay is not hard-wired to the first world; a recording is selected by world and episode."""
    _publish_aspatial_recordings(live_server, tmp_path, {0: (7,), 2: (7, 9)})
    client = SteppedViewer(live_server)

    (listing,) = await client.command("list_recordings")
    assert listing["type"] == "recordings_list"
    rows = [(row["run_id"], row["world_id"], row["lane"], row["episode_id"], row["total_reward"]) for row in listing["recordings"]]
    run = "viewer-test-run"
    assert rows == [(run, "viewer-2", 2, 9, 3.0), (run, "viewer-0", 0, 7, 1.0), (run, "viewer-2", 2, 7, 3.0)]
    # Every field the frontend's Recordings panel renders is on each row.
    for row in listing["recordings"]:
        assert {"run_id", "lane", "episode_id", "live_transitions", "total_reward", "recording_reason"} <= row.keys()
    (listing,) = await client.command("list_recordings", filters={"limit": 1})
    assert [(row["lane"], row["episode_id"]) for row in listing["recordings"]] == [(2, 9)]

    *_, source, frame = await client.command("follow", kind="recording", world_id="viewer-2", episode=7)
    assert (source["kind"], source["run_id"], source["world_id"], source["lane"]) == ("recording", run, "viewer-2", 2)
    assert (frame["episode_id"], frame["replay_metadata"]["total_reward"], frame["step_reward"]) == (7, 3.0, 3.0)

    with pytest.raises(CommandRefusedError, match="no recording of episode 7 in world 'viewer-1'"):
        await client.command("follow", kind="recording", world_id="viewer-1", episode=7)
    # The refused request leaves the connection where it was.
    assert client.session.source is not None and client.session.source.world_id == "viewer-2"


@pytest.mark.asyncio
async def test_replay_steps_forward_from_the_shown_frame_and_finishes(live_server, tmp_path: Path) -> None:
    """A step shows the next recorded frame; a step past the last one is refused."""
    _publish_aspatial_recordings(live_server, tmp_path, {0: (7,)})
    client = SteppedViewer(live_server)
    recording = {"kind": "recording", "world_id": "viewer-0", "episode": 7}
    assert (await client.command("follow", **recording))[-1]["replay_metadata"]["current_step"] == 0
    (frame,) = await client.command("step")
    assert frame["type"] == "state_update" and frame["replay_metadata"]["current_step"] == 1
    with pytest.raises(CommandRefusedError, match="has ended"):
        await client.command("step")
    (frame,) = await client.command("seek", cursor=0)
    assert frame["replay_metadata"]["current_step"] == 0

    # Played through: each frame once after the shown one, then nothing.
    source, frame = await client.command("resume")
    assert source["playback"]["paused"] is False and frame["replay_metadata"]["current_step"] == 1
    assert frame["replay_metadata"]["completion_reason"] == frame["completion_reason"] == "budget"


@pytest.mark.asyncio
async def test_leaving_a_recording_resumes_policy_play(live_server, tmp_path: Path, monkeypatch) -> None:
    """#112: following policy play leaves the recording and does not leave the viewer paused."""
    _publish_aspatial_recordings(live_server, tmp_path, {0: (7,)})
    asked: list[int] = []

    async def play(log: PlayLog, cursor: int) -> None:
        asked.append(cursor)

    monkeypatch.setattr(live_server, "_play", play)
    client = SteppedViewer(live_server)
    await client.command("follow", kind="recording", world_id="viewer-0", episode=7)
    assert client.session.paused and not asked
    source = (await client.command("follow", kind="fresh_policy", world_id="viewer-0"))[-1]
    assert (source["kind"], source["playback"]["paused"]) == ("fresh_policy", False)
    assert asked and isinstance(client.session.source, PlayLog)


@pytest.mark.asyncio
async def test_no_frame_of_policy_play_follows_a_recording(live_server, tmp_path: Path, monkeypatch) -> None:
    """A decision that was being played when the viewer chose a recording must not reach it afterwards."""
    _publish_aspatial_recordings(live_server, tmp_path, {0: (7,)})
    started, finish = asyncio.Event(), asyncio.Event()

    async def play(log: PlayLog, cursor: int) -> None:
        started.set()
        await finish.wait()
        log.append({"type": "state_update", "live": True}, {})

    monkeypatch.setattr(live_server, "_play", play)
    client = SteppedViewer(live_server)
    client.session.follow(live_server._play_log("viewer-0"))
    turn = asyncio.create_task(client.session._turn())
    await asyncio.wait_for(started.wait(), timeout=5)
    await live_server._handle_command(client.session, {"command": "follow", "kind": "recording", "world_id": "viewer-0", "episode": 7})
    finish.set()
    await asyncio.wait_for(turn, timeout=5)
    while await client.session._turn() == 0.0:
        pass
    assert client.messages[-1]["type"] == "state_update" and client.messages[-1]["episode_id"] == 7
    assert not any("live" in message for message in client.messages)
