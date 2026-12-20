"""A path validates exactly what it consumes, so only device-bound consumers refuse another device.

A run trained on CUDA is read with CUDA hidden, and a run trained with CUDA hidden is read on CUDA.
Evaluate and serve under ``fresh`` curiosity consume the weights, world snapshot, VFS state and
epsilon, all device-portable: they run whole episodes on the reader's device under every update
policy, with the reader's tensors all on its device, and leave the source run's files untouched.
``source_snapshot`` curiosity and training resume consume curiosity and native RNG state bound to
the training device: each refuses with the engine's device-profile message, naming both devices and
pointing at ``fresh``, never torch's raw deserialize error. A refusal changes nothing but lock files.

Two curiosity declarations: the pack's shared ``adaptive_rnd`` and a per_world ``icm``.
Not covered: cuda:N to cuda:M (one GPU on the test box) and the rewind resume path.

The CUDA-hidden side runs in a spawned child, so CUDA is hidden before torch initialises it.
"""

from __future__ import annotations

import asyncio
import hashlib
import multiprocessing
import os
import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.integration.test_live_inference_checkpoint_identity import LEVEL, _copy_pack
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.training.checkpoint_utils import load_checkpoint_publication
from townlet.training.load_modes import select_latest_checkpoint
from townlet.universe.compiler import UniverseCompiler

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="a cross-device read needs a CUDA device")

ROSTER = WorldRosterDeclaration(tuple(f"w{index}" for index in range(8)))
REFUSING = ("evaluate-source_snapshot", "serve-source_snapshot", "resume")
POLICIES = ("reward_statistics_only", "read_only", "local_learning")
VARIANTS = ("shared-adaptive_rnd", "per_world-icm")


def _runner(pack: Path, root: Path, episodes: int) -> DemoRunner:
    return DemoRunner(
        config_dir=pack,
        max_episodes=episodes,
        checkpoint_dir=root / "checkpoints",
        db_path=root / "training.db",
        level_name=LEVEL,
    )


def _train(pack: Path, root: Path) -> None:
    with _runner(pack, root, 7) as runner:
        runner.run()


def _off_device(value: Any, device: torch.device, path: str, seen: set[int]) -> list[str]:
    """Every tensor reachable from ``value`` through townlet objects, mappings and sequences, not on ``device``."""
    if id(value) in seen:
        return []
    seen.add(id(value))
    if isinstance(value, torch.Tensor):
        # Generator states are CPU byte tensors by torch's contract, CUDA generators' included;
        # these are the reader's own, seeded here, never loaded.
        generator = value.dtype == torch.uint8 and value.device.type == "cpu" and re.search(r"\._(rng|stream)\b", path)
        return [] if value.device == device or generator else [f"{path}: {value.device}"]
    children: list[tuple[Any, Any]]
    if isinstance(value, torch.nn.Module):
        children = list(value.state_dict().items())
    elif isinstance(value, dict):
        children = list(value.items())
    elif isinstance(value, (list, tuple)):
        children = list(enumerate(value))
    elif type(value).__module__.startswith("townlet") and hasattr(value, "__dict__"):
        children = list(vars(value).items())
    else:
        return []
    return [found for key, child in children for found in _off_device(child, device, f"{path}.{key}", seen)]


def _fresh_reads(pack: Path, root: Path) -> dict[str, Any]:
    """Evaluate one episode and serve one episode under ``fresh`` for each update policy."""
    run_id = read_training_run(root / "training.db").run_id
    publication = select_latest_checkpoint(root / "checkpoints", run_id=run_id)
    assert publication is not None
    _, payload = load_checkpoint_publication(publication.path, source_run_id=run_id, requested_mode="inference")
    results: dict[str, Any] = {"persistent": {name: str(value.device) for name, value in payload["vfs_persistent_state"].items()}}
    for policy in POLICIES:
        overrides = {"curiosity_initialization": "fresh", "curiosity_update_policy": policy}
        report = evaluate_policy(config=pack, level=LEVEL, checkpoint=publication.path, episodes=1, overrides=overrides)
        results[f"evaluate-{policy}"] = {
            "sha256": report["policy"]["checkpoint"]["sha256"],
            "survival": [record["live_transitions"] for record in report["worlds"]],
        }
        server = LiveInferenceServer(
            root / "checkpoints",
            config_dir=pack,
            level_name=LEVEL,
            world_roster=ROSTER,
            source_run_id=run_id,
            viewer_overrides=overrides,
        )
        server._initialize_components()
        assert server.population is not None
        sent: list[str] = []
        server._broadcast_to_clients = AsyncMock(side_effect=lambda message: sent.append(message["type"]))  # type: ignore[method-assign]
        try:
            assert asyncio.run(server._check_and_load_checkpoint())
            placed = _off_device(server.env, server.device, "env", set())
            placed += _off_device(server.population.q_network, server.device, "q_network", set())
            sent.clear()  # the load announces itself; the episode messages follow
            asyncio.run(server._run_single_episode())
            placed += _off_device(server.env, server.device, "env", set())
        finally:
            asyncio.run(server.shutdown())
        results[f"serve-{policy}"] = {"device": str(server.device), "off_device": placed, "messages": sent}
    return results


def _attempt(path: str, pack: Path, root: Path) -> str:
    """Run one user path against the trained run; return its refusal message."""
    run_id = read_training_run(root / "training.db").run_id
    try:
        if path == "evaluate-source_snapshot":
            publication = select_latest_checkpoint(root / "checkpoints", run_id=run_id)
            assert publication is not None
            overrides = {"curiosity_initialization": "source_snapshot"}
            evaluate_policy(config=pack, level=LEVEL, checkpoint=publication.path, episodes=1, overrides=overrides)
        elif path.startswith("serve-"):
            server = LiveInferenceServer(
                root / "checkpoints",
                config_dir=pack,
                level_name=LEVEL,
                world_roster=ROSTER,
                source_run_id=run_id,
                viewer_overrides={"curiosity_initialization": path.removeprefix("serve-")},
            )
            server._initialize_components()
            assert server.population is not None
            before = {key: value.clone() for key, value in server.population.q_network.state_dict().items()}
            try:
                asyncio.run(server._check_and_load_checkpoint())
            finally:
                after = server.population.q_network.state_dict()
                assert all(torch.equal(before[key], after[key]) for key in before), "a refused load mutated the network"
        else:
            with _runner(pack, root, 7) as runner:
                runner.run()
    except ValueError as error:
        return str(error)
    return "no refusal"


def _hidden(cwd: Path, target, *args) -> Any:
    """Run ``target`` in a spawned child with CUDA hidden, working in ``cwd``; return its result."""
    parent, child = multiprocessing.get_context("spawn").Pipe(duplex=False)
    with pytest.MonkeyPatch.context() as env:
        env.setenv("CUDA_VISIBLE_DEVICES", "")
        process = multiprocessing.get_context("spawn").Process(target=_report, args=(child, cwd, target, *args))
        process.start()
    child.close()
    try:
        assert parent.poll(600), "CUDA-hidden child produced no result"
        result = parent.recv()
    finally:
        process.join(60)
        if process.is_alive():
            process.kill()
            process.join()
    assert process.exitcode == 0, result
    return result


def _report(connection, cwd: Path, target, *args) -> None:
    os.chdir(cwd)  # the server opens its q-value log in the working directory
    assert not torch.cuda.is_available()
    try:
        connection.send(target(*args))
    except BaseException as error:  # the parent asserts on the text
        connection.send(f"child raised {type(error).__name__}: {error}")
        raise


def _tree(root: Path) -> dict[str, str]:
    """Every file under the run root except lock files, by content."""
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.name.endswith(".lock")
    }


CARRY = {
    "id": "xdev_carry",
    "readable_by": ["engine"],
    "writable_by": ["engine"],
    "type": "scalar",
    "lifetime": "persistent",
    "exposed_to": [],
    "bounds": None,
    "initial_value": 0.25,
    "expression": "energy",
}


def _pack(root: Path, variant: str) -> Path:
    """The test pack plus a persistent VFS variable, so the checkpoint carries VFS state to install."""
    pack = _copy_pack(root, "pack")
    groups_path = pack / "groups.yaml"
    groups = yaml.safe_load(groups_path.read_text())
    (agent,) = [group for group in groups["groups"]["groups"] if group["kind"] == "agent"]
    agent["members"].append(CARRY)
    groups_path.write_text(yaml.safe_dump(groups, sort_keys=False))
    if variant == "per_world-icm":
        learner_path = pack / "levels" / LEVEL / "learner.yaml"
        learner_doc = yaml.safe_load(learner_path.read_text())
        learner_doc["learner"]["intrinsic"] = declare_intrinsic("icm", scope="per_world").model_dump()
        learner_path.write_text(yaml.safe_dump(learner_doc, sort_keys=False))
    return pack


@pytest.mark.parametrize("variant", VARIANTS)
def test_cross_device_pack_declares_persistent_agent_state(tmp_path: Path, variant: str) -> None:
    """Exercise the fixture on CPU-only CI, which cannot run the device handoffs."""
    level = UniverseCompiler().compile(_pack(tmp_path, variant), use_cache=False).get_level(LEVEL)
    (carry,) = [variable for variable in level.vfs_variables if variable.id == "xdev_carry"]
    assert (carry.scope, carry.lifetime) == ("agent", "persistent")


@pytest.fixture(scope="module")
def cuda_trained(tmp_path_factory, request) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp(f"cuda-trained-{request.param}")
    pack = _pack(root, request.param)
    _train(pack, root / "run")
    return pack, root / "run"


@pytest.fixture(scope="module")
def cpu_trained(tmp_path_factory, request) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp(f"cpu-trained-{request.param}")
    pack = _pack(root, request.param)
    _hidden(root, _train, pack, root / "run")
    return pack, root / "run"


def _refusal(message: str, *, trained: str, reader: str) -> None:
    assert "Attempting to deserialize" not in message
    pattern = (
        rf"checkpoint was trained on {trained} but this process runs on {reader}: .*declared device profile"
        r".*evaluation and serving under fresh curiosity work on any device"
    )
    assert re.search(pattern, message), message


def _served(results: dict[str, Any], *, reader: str) -> None:
    """Every fresh read produced an episode on the reader's device and verified the checkpoint digest."""
    assert set(results) == {"persistent"} | {f"{path}-{policy}" for path in ("evaluate", "serve") for policy in POLICIES}
    assert "xdev_carry" in results["persistent"], results["persistent"]
    digests = {results[f"evaluate-{policy}"]["sha256"] for policy in POLICIES}
    assert len(digests) == 1 and all(digests), results
    for policy in POLICIES:
        survival = results[f"evaluate-{policy}"]["survival"]
        assert len(survival) == 2 and min(survival) >= 1, (policy, survival)
        served = results[f"serve-{policy}"]
        assert re.fullmatch(reader, served["device"]), (policy, served["device"])
        assert served["off_device"] == [], (policy, served["off_device"])
        messages = served["messages"]
        assert messages[0] == "episode_start" and "state_update" in messages and messages[-1] == "episode_end", (policy, messages)


@requires_cuda
@pytest.mark.parametrize("cuda_trained", VARIANTS, indirect=True)
def test_cuda_trained_run_evaluates_and_serves_fresh_with_cuda_hidden(cuda_trained) -> None:
    pack, root = cuda_trained
    before = _tree(root)
    _served(_hidden(root.parent, _fresh_reads, pack, root), reader="cpu")
    assert _tree(root) == before


@requires_cuda
@pytest.mark.parametrize("cpu_trained", VARIANTS, indirect=True)
def test_cpu_trained_run_evaluates_and_serves_fresh_on_cuda(cpu_trained, monkeypatch) -> None:
    pack, root = cpu_trained
    monkeypatch.chdir(root.parent)  # the server opens its q-value log in the working directory
    before = _tree(root)
    _served(_fresh_reads(pack, root), reader=r"cuda:\d+")
    assert _tree(root) == before


@requires_cuda
@pytest.mark.parametrize("cuda_trained", VARIANTS[:1], indirect=True)
@pytest.mark.parametrize("path", REFUSING)
def test_cuda_trained_run_refuses_device_bound_paths_with_cuda_hidden(cuda_trained, path) -> None:
    pack, root = cuda_trained
    before = _tree(root)
    message = _hidden(root.parent, _attempt, path, pack, root)
    _refusal(str(message), trained=r"cuda:\d+", reader="cpu")
    assert _tree(root) == before


@requires_cuda
@pytest.mark.parametrize("cpu_trained", VARIANTS[:1], indirect=True)
@pytest.mark.parametrize("path", REFUSING)
def test_cpu_trained_run_refuses_device_bound_paths_on_cuda(cpu_trained, monkeypatch, path) -> None:
    pack, root = cpu_trained
    monkeypatch.chdir(root.parent)  # the server opens its q-value log in the working directory
    before = _tree(root)
    _refusal(_attempt(path, pack, root), trained="cpu", reader=r"cuda:\d+")
    assert _tree(root) == before
