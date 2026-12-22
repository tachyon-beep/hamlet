"""T31: viewing beside shared training never touches the trainer's state.

Training runs in this process exactly as the unified server runs it. At checkpoint
publications the training thread itself starts the server's viewer child and drives it
through its public websocket (connect, episode, refresh to a newer checkpoint, play and
pause), then kills it. A second, untouched training run is the control: everything the
training owns must come out bitwise identical. Isolation is process-level, so one flat
family and the recurrent family are enough.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from websockets.sync.client import ClientConnection, connect

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.helpers.run_declaration import declare_training_run
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.runner import DemoRunner
from townlet.demo.unified_server import UnifiedServer
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.load_modes import select_latest_checkpoint

LEVEL = "L0_0_minimal"
REPO = Path(__file__).resolve().parents[4]
PACKS = REPO / "configs/test/bac_remediation"
FAMILIES = ("feedforward", "recurrent")
EPISODES = 4
CAP = 4
ROSTER = WorldRosterDeclaration(("w0", "w1"))


@pytest.fixture
def preserve_process_state():
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        for number, handler in handlers.items():
            signal.signal(number, handler)


def _pack(tmp_path: Path, family: str) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(PACKS / family, pack, ignore=shutil.ignore_patterns(".compiled"))
    brain_path = pack / "brain.yaml"
    brain = yaml.safe_load(brain_path.read_text())["brain"]
    if brain["encoder"]["type"] == "flat_mlp":
        brain["encoder"]["dropout"] = 0.5
    if brain["memory"]["type"] == "lstm":
        brain["memory"].update(num_layers=2, dropout=0.5)
    brain_path.write_text(yaml.safe_dump({"brain": brain}, sort_keys=False))
    level_dir = pack / "levels" / LEVEL
    config = read_level_documents(level_dir)
    config["run"]["identity"]["worlds"] = 2
    config["run"]["identity"]["episodes"] = EPISODES
    config["level"]["episode"]["time_limit"] = CAP
    config["learner"]["update"]["train_frequency"] = 1
    config["run"]["envelope"]["checkpoint_interval"] = 1
    config["learner"]["replay"].update(capacity=128, min_size=4, batch_size=4)
    if family == "recurrent":
        config["learner"]["update"]["sequence_length"] = 2
    config["evaluation"].update(seed=137, epsilon=0.0, policy_mode="greedy_eval")
    write_level_documents(level_dir, config)
    return pack


def _train(pack: Path, root: Path, monkeypatch: pytest.MonkeyPatch, hook) -> dict[str, Any]:
    """One seeded training run; record what training samples, draws and owns."""
    observed: dict[str, list] = {"actions": [], "rows": []}
    population_step = VectorizedPopulation.step_population

    def recording_step(population, envs):
        buffer = type(population.replay_buffer)
        if getattr(buffer.sample_batch, "_t31_recorded", None) is not observed:
            sample = buffer.sample_batch

            def recording_sample(self, request, *, lineage):
                batch = sample(self, request, lineage=lineage)
                observed["rows"].append(batch.unit_ids.tolist())
                return batch

            recording_sample._t31_recorded = observed  # type: ignore[attr-defined]
            patched.setattr(buffer, "sample_batch", recording_sample)
        state = population_step(population, envs)
        observed["actions"].append(state.actions.tolist())
        return state

    with monkeypatch.context() as patched:
        patched.setattr(VectorizedPopulation, "step_population", recording_step)
        with DemoRunner(
            config_dir=pack,
            db_path=root / "run.db",
            checkpoint_dir=root / "checkpoints",
            level_name=LEVEL,
            max_episodes=EPISODES,
        ) as runner:
            write = runner._write_checkpoint
            published = []

            def write_then_serve(*, save_reason):
                ref = write(save_reason=save_reason)
                published.append(ref)
                hook(len(published), ref)
                return ref

            runner._write_checkpoint = write_then_serve
            runner.run()
            run_id = runner.training_run.run_id
            clocks = runner.population.clock_ledger
            observed["clocks"] = (runner.current_episode, runner.completed_live_agent_steps, clocks)
            observed["ambient"] = (torch.get_rng_state(), random.getstate(), np.random.get_state())
    final = select_latest_checkpoint(root / "checkpoints", run_id=run_id)
    assert final is not None and final.next_episode == EPISODES
    observed["checkpoint"] = torch.load(final.path, weights_only=False)
    return observed


def _equal(left: Any, right: Any) -> None:
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert isinstance(right, dict) and left.keys() == right.keys()
        for key in left:
            _equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _equal(a, b)
    else:
        assert left == right


def _receive_until(socket: ClientConnection, kind: str) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    while not messages or messages[-1]["type"] != kind:
        messages.append(json.loads(socket.recv(timeout=120)))
    return messages


class _Serving:
    """Start and drive the unified server's viewer from inside the training thread."""

    def __init__(self, server: UnifiedServer):
        self.server = server
        self.log: list[str] = []
        self.socket: ClientConnection | None = None

    def __call__(self, count: int, ref) -> None:
        if count == 1:
            before = torch.get_rng_state()
            self.server._start_inference()
            session = self.server.inference_session
            assert session is not None
            port = session.wait_ready(600)
            self.socket = connect(f"ws://127.0.0.1:{port}/ws", open_timeout=60)
            assert json.loads(self.socket.recv(timeout=60))["kind"] == "checkpoint"
            connected = json.loads(self.socket.recv(timeout=60))
            assert connected["type"] == "connected" and connected["checkpoint_episode"] == ref.next_episode
            # Canonical names are sent beside the display labels, keyed by action index.
            names = {int(index): name for index, name in connected["action_names"].items()}
            labels = {int(index) for index in connected["action_labels"]}
            assert set(names) == labels and "INTERACT" in names.values()
            episode = _receive_until(self.socket, "episode_end")
            start = next(m for m in episode if m["type"] == "episode_start")
            assert start["checkpoint_sequence"] == ref.sequence and start["episode_cap"] == CAP
            assert torch.equal(before, torch.get_rng_state())
            self.socket.send(json.dumps({"command": "pause"}))
            self.log.append("first")
        elif count == 2:
            assert self.socket is not None
            self.socket.send(json.dumps({"command": "refresh_checkpoint"}))
            loaded = _receive_until(self.socket, "model_loaded")[-1]
            assert loaded["checkpoint_sequence"] == ref.sequence and loaded["episode"] == ref.next_episode == 2
            self.socket.send(json.dumps({"command": "resume"}))
            played = _receive_until(self.socket, "episode_end")
            self.socket.send(json.dumps({"command": "pause"}))
            assert next(m for m in played if m["type"] == "episode_start")["checkpoint_sequence"] == ref.sequence
            self.log.append("reload")
        elif count == 3:
            assert self.socket is not None
            self.socket.close()
            process = self.server.inference_process
            assert process is not None
            process.kill()
            process.join(timeout=30)
            assert process.exitcode is not None
            self.server.stop()
            self.log.append("killed")


@pytest.mark.usefixtures("preserve_process_state")
@pytest.mark.parametrize("family", FAMILIES)
def test_training_serving_interleaving_isolated(tmp_path, monkeypatch, family):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack = _pack(tmp_path, family)
    alone = _train(pack, tmp_path / "alone", monkeypatch, lambda count, ref: None)

    served_root = tmp_path / "served"
    declare_training_run(served_root / "run.db", world_roster=ROSTER)
    server = UnifiedServer(
        config_dir=str(pack),
        level_name=LEVEL,
        total_episodes=EPISODES,
        checkpoint_dir=str(served_root / "checkpoints"),
        metrics_db=served_root / "run.db",
        inference_port=0,
    )
    serving = _Serving(server)
    try:
        served = _train(pack, served_root, monkeypatch, serving)
    finally:
        server.stop()
    assert serving.log == ["first", "reload", "killed"]

    assert alone["checkpoint"]["population_state"]["training_step_counter"] > 0
    assert alone["rows"] and alone["actions"]
    assert served["rows"] == alone["rows"]
    assert served["actions"] == alone["actions"]
    _equal(served["clocks"][:2], alone["clocks"][:2])
    assert served["clocks"][2] == alone["clocks"][2]
    _equal(list(served["ambient"]), list(alone["ambient"]))
    for field in (
        "population_state",
        "native_boundary",
        "curriculum_state",
        "vfs_random_state",
        "vfs_persistent_state",
    ):
        _equal(served["checkpoint"][field], alone["checkpoint"][field])


def test_stop_reaps_a_viewer_that_is_still_building(tmp_path, monkeypatch):
    """stop() terminates and joins the child at once, whatever state its startup is in."""
    monkeypatch.chdir(tmp_path)
    pack = _pack(tmp_path, "feedforward")
    declare_training_run(tmp_path / "run.db", world_roster=ROSTER)
    server = UnifiedServer(
        config_dir=str(pack),
        level_name=LEVEL,
        total_episodes=1,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        metrics_db=tmp_path / "run.db",
        inference_port=0,
    )
    began = time.monotonic()
    server._start_inference()
    assert time.monotonic() - began < 30, "starting the viewer must not wait for it to build"
    server.stop()
    process = server.inference_process
    assert process is not None and process.exitcode is not None
    assert time.monotonic() - began < 60


def test_viewer_exits_with_its_parent(tmp_path):
    """A viewer child whose parent dies (pipe EOF) exits instead of serving on as an orphan."""
    pack = _pack(tmp_path, "feedforward")
    declare_training_run(tmp_path / "run.db", world_roster=ROSTER)
    parent = (
        "import os, sys\n"
        "from townlet.demo.inference_worker import InferenceSession\n"
        f"session = InferenceSession({str(tmp_path / 'checkpoints')!r}, {str(pack)!r}, {LEVEL!r}, 1, 0, {str(tmp_path / 'run.db')!r},\n"
        "    host='127.0.0.1', extra_origins=(), run_seed=None, view='operator', watch_world=None)\n"
        "session.start()\n"
        "print(session.process.pid, flush=True)\n"
        "session.wait_ready(600)\n"
        "os._exit(0)\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(REPO / "src")}
    done = subprocess.run([sys.executable, "-c", parent], capture_output=True, text=True, env=env, timeout=900, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-4000:]
    child = int(done.stdout.split()[0])
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            return
        time.sleep(0.2)
    os.kill(child, signal.SIGKILL)
    pytest.fail("viewer child outlived its parent")


@pytest.mark.usefixtures("preserve_process_state")
def test_direct_execution_draws_from_its_own_process(tmp_path, monkeypatch):
    """Control: in-process construction draws from the constructing process's RNG; an episode reset draws from world identity."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack = _pack(tmp_path, "feedforward")
    run = declare_training_run(tmp_path / "run.db", world_roster=ROSTER)
    viewer = LiveInferenceServer(
        tmp_path / "checkpoints",
        config_dir=pack,
        level_name=LEVEL,
        world_roster=ROSTER,
        source_run_id=run.run_id,
        viewer_overrides={"episode_cap": CAP},
    )
    before = torch.get_rng_state()
    viewer._initialize_components()
    built = torch.get_rng_state()
    assert not torch.equal(before, built)
    viewer._begin_served_episode([0])
    viewer._abandon_served_episode()
    assert torch.equal(built, torch.get_rng_state()), "a viewer episode reset draws from world identity, not the process stream"
