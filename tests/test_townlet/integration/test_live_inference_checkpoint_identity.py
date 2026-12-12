"""WS-1 task 5 (hamlet-1029f99f4b): the serving path runs the shared identity guard.

Before this task, ``LiveInferenceServer._check_and_load_checkpoint`` verified the file
digest (INTEGRITY: the file is not corrupted) and ran ZERO identity guards (the
checkpoint matches this universe). Measured A/B, 2026-08-11: DemoRunner RAISED on a
vfs-visible mutation while the serving path returned True with no exception — and this
is the tech-demo path, so the wrong-universe agent would have rendered completely
normally.

The tests cover headless checkpoint loading and the spawned viewer lifecycle. Every test chdirs into
``tmp_path`` FIRST because the server opens a q-value log in CWD.
"""

from __future__ import annotations

import multiprocessing
import os
import random
import shutil
import signal
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.helpers.run_declaration import declare_training_run
from tests.test_townlet.regressions.fixtures.replay_config import author_recurrent_pack
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import POPULATION_CHECKPOINT_FORMAT_VERSION
from townlet.training.checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    persist_checkpoint_digest,
)
from townlet.training.load_modes import CheckpointRef, checkpoint_path, select_latest_checkpoint
from townlet.universe.compiler import UniverseCompiler

# Resolved to an absolute path BEFORE any monkeypatch.chdir moves CWD.
SOURCE_PACK = Path(__file__).resolve().parents[3] / "configs" / "test" / "model_config"
LEVEL = "L0_test"


def _copy_pack(tmp_path: Path, name: str) -> Path:
    """Copy the test pack, stripping every compiled artifact (stale-cache hazard)."""
    dest = tmp_path / name
    shutil.copytree(SOURCE_PACK, dest)
    for compiled_dir in dest.rglob(".compiled"):
        shutil.rmtree(compiled_dir, ignore_errors=True)
    for artifact in dest.rglob("*.msgpack"):
        artifact.unlink()
    level_dir = dest / "levels" / LEVEL
    document = read_level_documents(level_dir)
    document["run"]["identity"]["episodes"] = 7
    document["curriculum"]["episode"]["time_limit"] = 2
    document["run"]["envelope"]["checkpoint_interval"] = 7
    document["learner"]["behaviour"].update(start=0.73, end=0.73)
    document["evaluation"]["epsilon"] = 0.73
    document["learner"]["replay"].update(capacity=256, min_size=32)
    write_level_documents(level_dir, document)
    return dest


def _mutate_energy_passive(pack: Path) -> None:
    """The ``tick_energy`` rule's drain 0.01 → 0.03 — keep this edit exactly.

    It is pinned because the compiled dynamics are content identity: the transition graph
    and ``vfs_hash`` move while dimensions, the transfer schema and positional layout
    remain unchanged.
    """
    rules_path = pack / "levels" / LEVEL / "rules.yaml"
    data = yaml.safe_load(rules_path.read_text())
    (write,) = (write for rule in data["rules"]["rules"] if rule["id"] == "tick_energy" for write in rule["writes"])
    assert (write["expression"], write["composition"]) == (
        "(-0.01)",
        "additive_delta",
    ), "test pack changed under this pin — re-derive the edit"
    write["expression"] = "(-0.03)"
    rules_path.write_text(yaml.safe_dump(data, sort_keys=False))


def _make_server(pack: Path, checkpoint_dir: Path) -> LiveInferenceServer:
    roster = WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8)))
    run = declare_training_run(checkpoint_dir.parent / "training.db", world_roster=roster)
    server = LiveInferenceServer(
        world_roster=roster,
        source_run_id=run.run_id,
        checkpoint_dir=checkpoint_dir,
        level_name=LEVEL,
        port=8799,
        step_delay=0.0,
        total_episodes=10,
        config_dir=pack,
    )
    server._initialize_components()
    return server


def _train_checkpoint(checkpoint_dir: Path, server: LiveInferenceServer, *, episode: int) -> CheckpointRef:
    """Produce a registered native checkpoint through the training runner."""
    with DemoRunner(
        config_dir=server.config_dir,
        max_episodes=episode,
        checkpoint_dir=checkpoint_dir,
        db_path=checkpoint_dir.parent / "training.db",
        world_roster=server.world_roster,
        level_name=LEVEL,
    ) as runner:
        runner.run()
        assert runner.training_run.run_id == server.source_run_id
    publication = select_latest_checkpoint(checkpoint_dir, run_id=server.source_run_id)
    assert publication is not None and publication.next_episode == episode
    return publication


def _write_checkpoint(
    checkpoint_dir: Path,
    server: LiveInferenceServer,
    *,
    episode: int = 7,
    filename_sequence: int | None = None,
    version: int = CHECKPOINT_FORMAT_VERSION,
) -> Path:
    """Copy a native payload into an unbound store to exercise its inner guards."""
    native_store = checkpoint_dir.with_name(checkpoint_dir.name + "-native")
    publication = _train_checkpoint(native_store, server, episode=episode)
    # Keep tensors on the device that trained them: the copy must stay a payload of the
    # same declared device profile, which curiosity restore binds (source_device).
    checkpoint = torch.load(publication.path, weights_only=False)
    assert checkpoint["native_boundary"]["kind"] == "COMPLETED" and checkpoint["episode"] == episode
    checkpoint["version"] = version
    sequence = publication.sequence
    if filename_sequence is not None:
        assert filename_sequence > sequence
        sequence = filename_sequence
    path = checkpoint_path(checkpoint_dir, run_id=server.source_run_id, sequence=sequence)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    persist_checkpoint_digest(path)
    return path


def _q_state_snapshot(server: LiveInferenceServer) -> dict[str, torch.Tensor]:
    assert server.population is not None
    return {k: v.clone() for k, v in server.population.q_network.state_dict().items()}


@pytest.mark.asyncio
async def test_serving_refuses_population_version_five_before_network_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    pack = _copy_pack(tmp_path, "base")
    checkpoint_dir = tmp_path / "ckpts"
    server = _make_server(pack, checkpoint_dir)
    checkpoint_path = _write_checkpoint(checkpoint_dir, server)
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    assert checkpoint["version"] == CHECKPOINT_FORMAT_VERSION
    assert checkpoint["population_state"]["version"] == POPULATION_CHECKPOINT_FORMAT_VERSION
    checkpoint["population_state"]["version"] = 5
    torch.save(checkpoint, checkpoint_path)
    persist_checkpoint_digest(checkpoint_path)
    before = _q_state_snapshot(server)
    network = server.population.q_network
    with patch.object(network, "load_state_dict", wraps=network.load_state_dict) as load_network:
        with pytest.raises(ValueError, match=rf"population checkpoint version.*5.*expected={POPULATION_CHECKPOINT_FORMAT_VERSION}"):
            await server._check_and_load_checkpoint()
        load_network.assert_not_called()
    assert all(torch.equal(before[key], after) for key, after in _q_state_snapshot(server).items())
    assert server.current_checkpoint_path is None


@pytest.mark.asyncio
async def test_serving_refuses_invalid_checkpoint_version_even_with_new_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    pack = _copy_pack(tmp_path, "base")
    checkpoint_dir = tmp_path / "ckpts"
    server = _make_server(pack, checkpoint_dir)
    publication = _train_checkpoint(checkpoint_dir, server, episode=7)
    checkpoint = torch.load(publication.path, map_location="cpu", weights_only=False)
    checkpoint["version"] = 2
    torch.save(checkpoint, publication.path)
    persist_checkpoint_digest(publication.path)

    before = _q_state_snapshot(server)
    with pytest.raises(ValueError, match="Unsupported checkpoint version"):
        await server._check_and_load_checkpoint()
    assert all(torch.equal(before[key], after) for key, after in _q_state_snapshot(server).items())
    assert server.current_checkpoint_path is None


@pytest.mark.asyncio
async def test_serving_path_accepts_matching_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A completed training run from the same universe supplies the serving weights."""
    monkeypatch.chdir(tmp_path)
    pack = _copy_pack(tmp_path, "base")
    checkpoint_dir = tmp_path / "ckpts"

    server = _make_server(pack, checkpoint_dir)
    checkpoint_path = _train_checkpoint(checkpoint_dir, server, episode=7).path

    before = _q_state_snapshot(server)
    expected = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["population_state"]["q_network"]
    assert any(not torch.equal(before[key].cpu(), expected[key]) for key in before)
    loaded = await server._check_and_load_checkpoint()

    assert loaded is True
    assert server.current_checkpoint_path == checkpoint_path
    assert server.current_checkpoint_episode == 7
    after = _q_state_snapshot(server)
    assert all(torch.equal(after[key].cpu(), expected[key]) for key in after)


@pytest.mark.asyncio
@pytest.mark.parametrize("architecture", ("feedforward", "dueling", "token_set", "recurrent"))
async def test_completed_view_serves_successive_world_episodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, architecture: str) -> None:
    monkeypatch.chdir(tmp_path)
    pack = _copy_pack(tmp_path, "world-view")
    brain_path = pack / "brain.yaml"
    brain = yaml.safe_load(brain_path.read_text())["brain"]
    family = SOURCE_PACK.parent / "bac_remediation" / architecture / "brain.yaml"
    brain.update(yaml.safe_load(family.read_text())["brain"])
    brain_path.write_text(yaml.safe_dump({"brain": brain}, sort_keys=False))
    if architecture == "recurrent":
        author_recurrent_pack(pack, length=2, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")
    server = _make_server(pack, tmp_path / "checkpoints")
    path = _write_checkpoint(server.checkpoint_dir, server)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved_sequences = checkpoint["native_boundary"]["world_state"]["accepted_episode_seqs"]
    messages = []

    async def collect(message):
        messages.append(message)

    monkeypatch.setattr(server, "_broadcast_to_clients", collect)
    assert await server._check_and_load_checkpoint()
    assert dict(server.env.accepted_episode_seqs) == saved_sequences
    assert server.env.vfs_random_state() == checkpoint["vfs_random_state"]
    with pytest.raises(ValueError, match="viewer world"):
        server.env.bind_boundary_authority(owner=server, role_owners={})
    before = _q_state_snapshot(server)
    for episode in (1, 2):
        messages.clear()
        await server._run_single_episode()
        assert [message["type"] for message in messages] == ["episode_start", "state_update", "state_update", "episode_end"]
        assert messages[0]["episode"] == episode and messages[0]["checkpoint_episode"] == 7
        assert messages[0]["episode_cap"] == 2 and messages[0]["policy_mode"] == "greedy_eval"
        assert messages[0]["epsilon"] == messages[-1]["epsilon"] == 0.73
        assert messages[-1]["steps"] == 2
        assert dict(server.env.accepted_episode_seqs) == {name: value + episode for name, value in saved_sequences.items()}
        assert server.env.world_phase == "viewer-ready"
        assert server.population.training_step_counter == 0
        assert not server.population.optimizer.state
    assert all(torch.equal(before[key], value) for key, value in _q_state_snapshot(server).items())


@pytest.mark.asyncio
async def test_serving_path_uses_canonical_top_level_epsilon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    pack = _copy_pack(tmp_path, "base")
    checkpoint_dir = tmp_path / "ckpts"
    server = _make_server(pack, checkpoint_dir)
    _write_checkpoint(checkpoint_dir, server)

    assert await server._check_and_load_checkpoint() is True
    assert server.current_epsilon == 0.73


@pytest.mark.asyncio
async def test_serving_path_refuses_filename_payload_sequence_mismatch_before_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pack = _copy_pack(tmp_path, "base")
    checkpoint_dir = tmp_path / "ckpts"
    server = _make_server(pack, checkpoint_dir)
    _write_checkpoint(checkpoint_dir, server, episode=7, filename_sequence=8)
    before = _q_state_snapshot(server)

    with pytest.raises(ValueError, match="filename sequence disagrees"):
        await server._check_and_load_checkpoint()

    after = _q_state_snapshot(server)
    assert all(torch.equal(before[key], after[key]) for key in before)


@pytest.mark.asyncio
@pytest.mark.parametrize("schema_change", ("missing", "unknown"))
async def test_serving_path_refuses_outer_schema_change_before_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schema_change: str
) -> None:
    monkeypatch.chdir(tmp_path)
    pack = _copy_pack(tmp_path, "base")
    checkpoint_dir = tmp_path / "ckpts"
    server = _make_server(pack, checkpoint_dir)
    path = _write_checkpoint(checkpoint_dir, server)
    checkpoint = torch.load(path, weights_only=False)
    if schema_change == "missing":
        checkpoint.pop("epsilon")
    else:
        checkpoint["removed_epsilon"] = 0.5
    torch.save(checkpoint, path)
    persist_checkpoint_digest(path)
    before = _q_state_snapshot(server)

    with pytest.raises(ValueError, match="Demo checkpoint key set mismatch"):
        await server._check_and_load_checkpoint()

    after = _q_state_snapshot(server)
    assert all(torch.equal(before[key], after[key]) for key in before)


@pytest.mark.asyncio
async def test_serving_path_refuses_incomplete_population_payload_before_mutation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    pack = _copy_pack(tmp_path, "base")
    checkpoint_dir = tmp_path / "ckpts"
    server = _make_server(pack, checkpoint_dir)
    path = _write_checkpoint(checkpoint_dir, server)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["population_state"].pop("target_network")
    torch.save(checkpoint, path)
    persist_checkpoint_digest(path)
    before = _q_state_snapshot(server)

    with pytest.raises(ValueError, match="Population checkpoint key set mismatch"):
        await server._check_and_load_checkpoint()

    after = _q_state_snapshot(server)
    assert all(torch.equal(before[key], after[key]) for key in before)


@pytest.mark.asyncio
async def test_serving_path_refuses_malformed_curriculum_before_network_mutation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    pack = _copy_pack(tmp_path, "base")
    checkpoint_dir = tmp_path / "ckpts"
    server = _make_server(pack, checkpoint_dir)
    path = _write_checkpoint(checkpoint_dir, server)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["curriculum_state"].pop(next(iter(checkpoint["curriculum_state"])))
    torch.save(checkpoint, path)
    persist_checkpoint_digest(path)
    before = _q_state_snapshot(server)

    with pytest.raises(ValueError, match="exact current curriculum schema"):
        await server._check_and_load_checkpoint()

    after = _q_state_snapshot(server)
    assert all(torch.equal(before[key], after[key]) for key in before)


@pytest.mark.asyncio
async def test_serving_path_refuses_network_action_shape_mismatch_before_mutation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    pack = _copy_pack(tmp_path, "base")
    checkpoint_dir = tmp_path / "ckpts"
    server = _make_server(pack, checkpoint_dir)
    path = _write_checkpoint(checkpoint_dir, server)
    checkpoint = torch.load(path, weights_only=False)
    assert server.env is not None
    action_parameters = [
        key
        for key, tensor in checkpoint["population_state"]["q_network"].items()
        if tensor.ndim > 0 and tensor.shape[0] == server.env.action_dim
    ]
    assert action_parameters, "test network has no action-sized output parameter"
    action_parameter = action_parameters[-1]
    checkpoint["population_state"]["q_network"][action_parameter] = checkpoint["population_state"]["q_network"][action_parameter][:-1]
    torch.save(checkpoint, path)
    persist_checkpoint_digest(path)
    before = _q_state_snapshot(server)

    with pytest.raises(ValueError, match="q_network.*shape mismatch"):
        await server._check_and_load_checkpoint()

    after = _q_state_snapshot(server)
    assert all(torch.equal(before[key], after[key]) for key in before)


@pytest.mark.asyncio
async def test_serving_path_rejects_checkpoint_from_mutated_universe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B2 — THE pinning test. One vfs-visible YAML value separates the universes; the
    serving path must fail loudly and apply nothing. Before task 5 this returned True
    with no exception (measured, tracker A/B)."""
    monkeypatch.chdir(tmp_path)
    base_pack = _copy_pack(tmp_path, "base")
    mutated_pack = _copy_pack(tmp_path, "mutated")
    _mutate_energy_passive(mutated_pack)

    checkpoint_dir = tmp_path / "ckpts"
    base_server = _make_server(base_pack, checkpoint_dir)
    _write_checkpoint(checkpoint_dir, base_server)

    serving = _make_server(mutated_pack, checkpoint_dir)
    before = _q_state_snapshot(serving)

    with pytest.raises(ValueError, match="vfs_hash mismatch"):
        await serving._check_and_load_checkpoint()

    # No weights applied; the server keeps serving its previous (here: initial) state.
    assert serving.current_checkpoint_path is None
    assert serving.current_checkpoint_episode == 0
    after = _q_state_snapshot(serving)
    assert all(torch.equal(before[k], after[k]) for k in before), "guard raised but weights were still applied"


def test_dimension_checks_provably_cannot_catch_a_universe_swap(tmp_path: Path) -> None:
    """B3 — dimensions and layout stay blind while compiled content identity moves."""
    base_pack = _copy_pack(tmp_path, "base")
    mutated_pack = _copy_pack(tmp_path, "mutated")
    _mutate_energy_passive(mutated_pack)

    base = UniverseCompiler().compile(base_pack, primary_level=LEVEL, use_cache=False)
    mutated = UniverseCompiler().compile(mutated_pack, primary_level=LEVEL, use_cache=False)
    base_level = base.get_level(base.metadata.primary_level)
    mutated_level = mutated.get_level(mutated.metadata.primary_level)

    assert base.metadata.observation_dim == mutated.metadata.observation_dim
    assert base.metadata.action_count == mutated.metadata.action_count
    assert base_level.token_type_schema_hash == mutated_level.token_type_schema_hash
    assert base_level.layout_hash == mutated_level.layout_hash
    assert base_level.transition_graph_hash != mutated_level.transition_graph_hash
    assert base_level.vfs_hash != mutated_level.vfs_hash


@pytest.fixture
def preserve_training_process_state():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        for number, handler in handlers.items():
            signal.signal(number, handler)


def _serve_headless_policy(pipe, args, *, connection):
    """Replace only the HTTP listener in the spawned production viewer."""
    import uvicorn

    from townlet.demo.inference_worker import serve_live_viewer

    async def serve(server):
        app = server.config.app
        async with app.router.lifespan_context(app):
            (route,) = [route for route in app.routes if getattr(route, "path", None) == "/ws"]
            viewer = route.endpoint.__self__
            connection.send(("ready", os.getpid()))
            assert connection.recv() == "select"
            assert viewer.current_checkpoint_episode == 7
            before = torch.get_rng_state()
            await viewer._run_single_episode()
            assert viewer.current_step == 2
            # Reset and selection noise come from world identity; the viewer leaves even its own stream alone.
            assert torch.equal(before, torch.get_rng_state())
            connection.send("selected")
            assert connection.recv() == "stop"
        server.started = True

    with connection, patch.object(uvicorn.Server, "serve", serve):
        serve_live_viewer(*args, on_ready=lambda port: None)


@pytest.mark.usefixtures("preserve_training_process_state")
def test_viewer_selection_between_training_ticks_preserves_next_checkpoint(tmp_path, monkeypatch):
    from tests.test_townlet.regressions.bac.test_pw_local_service import _equal
    from townlet.demo import inference_worker, unified_server

    monkeypatch.chdir(tmp_path)
    # UnifiedServer's viewer inherits the trainer's device visibility, so it serves on the
    # trainer's device. A reader on another device is test_cross_device_checkpoints.py.
    pack = _copy_pack(tmp_path, "paired-pack")
    roster = WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8)))
    parent, child = multiprocessing.get_context("spawn").Pipe()
    viewer = unified_server.UnifiedServer(
        config_dir=str(pack),
        level_name=LEVEL,
        total_episodes=7,
        checkpoint_dir=str(tmp_path / "training-alone/checkpoints"),
        metrics_db=tmp_path / "training-alone/run.db",
        inference_port=8799,  # never bound: the headless child replaces only the listener
        world_roster=roster,
    )
    monkeypatch.setattr(inference_worker, "_child_main", partial(_serve_headless_policy, connection=child))

    def run(name, interleave):
        directory = tmp_path / name
        with DemoRunner(
            config_dir=pack,
            db_path=directory / "run.db",
            checkpoint_dir=directory / "checkpoints",
            world_roster=roster,
            level_name=LEVEL,
        ) as runner:
            if interleave:
                complete = runner._complete_training_episode

                def complete_with_viewer_selection():
                    complete()
                    if runner.completed_live_agent_steps == 16:
                        parent.send("select")
                        assert parent.poll(30) and parent.recv() == "selected"
                        selections.append(runner.completed_live_agent_steps)

                monkeypatch.setattr(runner, "_complete_training_episode", complete_with_viewer_selection)
            random.seed(817)
            np.random.seed(383)
            torch.default_generator.manual_seed(149)
            runner.run()
        publication = select_latest_checkpoint(directory / "checkpoints", run_id=runner.training_run.run_id)
        assert publication is not None and publication.next_episode == 7
        return torch.load(publication.path, weights_only=False)

    selections = []
    try:
        expected = run("training-alone", False)
        viewer._start_inference()
        assert parent.poll(60)
        assert parent.recv() == ("ready", viewer.inference_process.pid)
        actual = run("training-with-viewer", True)
        assert selections == [16]
        assert actual["population_state"]["training_step_counter"] > 0
        for field in (
            "population_state",
            "native_boundary",
            "curriculum_state",
            "vfs_random_state",
            "vfs_persistent_state",
        ):
            _equal(expected[field], actual[field])
        parent.send("stop")
        viewer.inference_process.join(timeout=30)
        assert viewer.inference_process.exitcode == 0
    finally:
        viewer.stop()
        parent.close()
        child.close()


@pytest.mark.usefixtures("preserve_training_process_state")
def test_spawned_viewer_startup_preserves_training_rng(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd):
    """Even failed startup builds real viewer networks, without drawing from the trainer."""
    from townlet.demo.unified_server import UnifiedServer

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    pack = _copy_pack(tmp_path, "pack")
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    roster = WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8)))
    metrics_db = tmp_path / "training.db"
    run = declare_training_run(metrics_db, world_roster=roster)
    broken = checkpoint_path(checkpoints, run_id=run.run_id, sequence=1)
    broken.parent.mkdir()
    broken.write_bytes(b"incomplete")
    # A digest failure occurs after startup constructed the policy and before opening a socket.
    server = UnifiedServer(
        config_dir=str(pack),
        level_name=LEVEL,
        total_episodes=2,
        checkpoint_dir=str(checkpoints),
        inference_port=0,
        world_roster=roster,
        metrics_db=metrics_db,
    )
    python_rng = random.Random()
    python_rng.setstate(random.getstate())
    numpy_rng = np.random.RandomState()
    numpy_rng.set_state(np.random.get_state())
    torch_rng = torch.Generator().set_state(torch.get_rng_state())

    def compare_draws():
        assert random.random() == python_rng.random()
        assert np.array_equal(np.random.random(16), numpy_rng.random_sample(16))
        assert torch.equal(torch.rand(16), torch.rand(16, generator=torch_rng))

    try:
        server._start_inference()
        process = server.inference_process
        assert process is not None and process.pid != os.getpid()
        compare_draws()
        process.join(timeout=60)
        assert process.exitcode is not None and process.exitcode > 0
        assert "Missing checksum file" in capfd.readouterr().err
        assert not (tmp_path / "qvalues_inference.log").exists()
        compare_draws()
    finally:
        server.stop()


def test_unified_server_raises_when_inference_server_never_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B4 — startup propagation. uvicorn (pinned 0.46.0, verified) returns NORMALLY from
    ``serve()`` when lifespan startup fails — which is exactly what happens when the
    identity guard rejects the initial checkpoint inside ``startup()``. Without the
    ``server.started`` check, training runs for hours beside a dead inference server."""
    import uvicorn

    from townlet.demo import live_inference
    from townlet.demo.inference_worker import serve_live_viewer

    monkeypatch.chdir(tmp_path)

    class _StubInferenceServer:
        def __init__(self, **kwargs: Any) -> None:
            async def _noop_app(scope: Any, receive: Any, send: Any) -> None:  # pragma: no cover - never invoked
                return None

            self.app = _noop_app

    monkeypatch.setattr(live_inference, "LiveInferenceServer", _StubInferenceServer)

    db_path = tmp_path / "training.db"
    declare_training_run(db_path, world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))))

    def serve():
        serve_live_viewer(tmp_path / "ckpts", SOURCE_PACK, LEVEL, 1, 8766, db_path, "127.0.0.1", (), on_ready=lambda port: None)

    # Control leg: serve() completes normally WITH a successful startup — no shutdown.
    async def _serve_started(self: uvicorn.Server) -> None:
        self.started = True

    monkeypatch.setattr(uvicorn.Server, "serve", _serve_started)
    serve()

    async def _serve_never_started(self: uvicorn.Server) -> None:
        return None

    monkeypatch.setattr(uvicorn.Server, "serve", _serve_never_started)
    with pytest.raises(RuntimeError, match="lifespan startup"):
        serve()


@pytest.mark.asyncio
async def test_serving_path_rejects_wrong_format_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B5 — a wrong-format checkpoint is refused by name, before anything else is
    trusted to even be present."""
    monkeypatch.chdir(tmp_path)
    pack = _copy_pack(tmp_path, "base")
    checkpoint_dir = tmp_path / "ckpts"

    server = _make_server(pack, checkpoint_dir)
    _write_checkpoint(checkpoint_dir, server, version=2)

    with pytest.raises(ValueError, match="Unsupported checkpoint version"):
        await server._check_and_load_checkpoint()

    assert server.current_checkpoint_path is None
    assert server.current_checkpoint_episode == 0
