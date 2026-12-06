"""DemoRunner seeds the run from authored run identity (hamlet-834108b55a).

The seed is declared in run.yaml (required field), the runner pushes it
through the single seeding door at admission — before anything random is
built — and the checkpoint carries it via the persisted run identity, so a
run is reproducible from its own artifact.
"""

import fcntl
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from stat import S_IMODE
from threading import Event

import numpy as np
import pytest
import torch

from tests.test_townlet.integration.test_checkpointing import _new_checkpoint_receiver, write_unbound_checkpoint
from tests.test_townlet.integration.test_live_inference_checkpoint_identity import _copy_pack
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.determinism import seed_all
from townlet.training.checkpoint_utils import (
    DEMO_CHECKPOINT_KEYS,
    load_checkpoint_for_mode,
    publish_next_checkpoint,
)
from townlet.training.load_modes import checkpoint_path, run_directory, select_latest_checkpoint

LEVEL = "L0_test"
PACK_SEED = 42  # declared in configs/test/model_config/levels/L0_test/run.yaml


def _make_runner(tmp_path: Path) -> DemoRunner:
    return DemoRunner(
        config_dir=_copy_pack(tmp_path, "pack"),
        world_roster=WorldRosterDeclaration(tuple(f"seed-world-{lane}" for lane in range(8))),
        db_path=tmp_path / "test.db",
        checkpoint_dir=tmp_path / "checkpoints",
        max_episodes=7,
        level_name=LEVEL,
    )


def _latest(runner):
    selected = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
    assert selected is not None
    return selected


@pytest.fixture
def completed(tmp_path):
    with _make_runner(tmp_path) as producer:
        producer.run()
        yield producer


def test_admitted_runner_seeds_every_stream_before_constructing_worlds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the lock owner seeds the three streams, before constructing worlds."""
    from townlet.demo.runner import VectorizedHamletEnv

    seed_all(PACK_SEED)
    expected = (random.random(), float(np.random.rand()), torch.rand(4).tolist())
    # Deliberately scramble every stream so a runner that fails to seed cannot pass.
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    create = VectorizedHamletEnv.from_universe

    def observe(*args, **kwargs):
        assert (random.random(), float(np.random.rand()), torch.rand(4).tolist()) == expected
        return create(*args, **kwargs)

    monkeypatch.setattr(VectorizedHamletEnv, "from_universe", observe)
    with _make_runner(tmp_path) as runner:
        runner.run()


def test_checkpoint_carries_the_seed(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path)
    try:
        runner.run()
        checkpoint_path = _latest(runner).path
        checkpoint = torch.load(checkpoint_path, weights_only=False)
    finally:
        runner._cleanup()

    assert checkpoint["run_identity"]["seed"] == PACK_SEED
    assert set(checkpoint) == DEMO_CHECKPOINT_KEYS


def test_checkpoint_save_requires_initialized_components_before_flushing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _make_runner(tmp_path)
    flushed = False

    def _record_flush() -> None:
        nonlocal flushed
        flushed = True

    monkeypatch.setattr(runner, "flush_all_agents", _record_flush)
    try:
        with pytest.raises(RuntimeError, match="No genuine native boundary"):
            runner.save_checkpoint()
    finally:
        runner._cleanup()

    assert flushed is False
    assert not runner.checkpoint_dir.exists()


def test_checkpoint_load_requires_initialized_components_even_without_files(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="env, population, and curriculum"):
            runner.load_checkpoint()
    finally:
        runner._cleanup()


@pytest.mark.parametrize("schema_change", ("missing", "unknown"))
def test_runner_load_refuses_outer_schema_change_before_mutation(tmp_path: Path, schema_change: str) -> None:
    runner = _make_runner(tmp_path)
    try:
        runner.run()
        checkpoint_path = _latest(runner).path
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        if schema_change == "missing":
            checkpoint.pop("epsilon")
        else:
            checkpoint["legacy_epsilon"] = 0.5
        directory = tmp_path / "invalid-schema"
        write_unbound_checkpoint(runner, checkpoint_path, checkpoint, directory)
        runner.checkpoint_dir = directory
        runner.current_episode = 99

        with pytest.raises(ValueError, match="Demo checkpoint key set mismatch"):
            runner.load_checkpoint()

        assert runner.current_episode == 99
    finally:
        runner._cleanup()


def test_runner_refuses_malformed_curriculum_before_population_mutation(tmp_path: Path, monkeypatch) -> None:
    with _make_runner(tmp_path) as producer:
        producer.run()
        path = _latest(producer).path
        checkpoint = torch.load(path, weights_only=False)
        checkpoint["curriculum_state"]["completion"].pop("lanes")
        directory = tmp_path / "invalid-curriculum"
        write_unbound_checkpoint(producer, path, checkpoint, directory)

    with _new_checkpoint_receiver(producer) as target:
        target.checkpoint_dir = directory
        load = target.load_checkpoint
        before = {}

        def observe_load():
            population = target.population
            assert target.env.world_phase == "fresh-bound"
            before["weights"] = {name: value.detach().clone() for name, value in population.q_network.state_dict().items()}
            before["identity"] = (population._checkpoint_revision, target.current_episode)
            return load()

        monkeypatch.setattr(target, "load_checkpoint", observe_load)
        with pytest.raises(ValueError, match="Invalid current completion schema"):
            target.run()
        assert (target.population._checkpoint_revision, target.current_episode) == before["identity"]
        for name, value in target.population.q_network.state_dict().items():
            assert torch.equal(value, before["weights"][name])


@pytest.mark.parametrize("failpoint", ["serialize", "link"])
def test_checkpoint_publication_survives_interrupted_save(completed, tmp_path, monkeypatch, failpoint):
    run_id = completed.training_run.run_id
    latest = _latest(completed)
    original = latest.path.read_bytes(), latest.path.with_suffix(".pt.sha256").read_bytes()
    capture = completed._last_native_checkpoint
    for root, prior in ((completed.checkpoint_dir, latest), (tmp_path / "fresh", None)):
        expected = 1 if prior is None else prior.sequence + 1
        dest = checkpoint_path(root, run_id=run_id, sequence=expected)
        link = os.link

        def interrupt(*args, **kwargs):
            raise OSError("injected publication interruption")

        def fail_payload(source, target):
            if target == dest:
                interrupt()
            return link(source, target)

        with monkeypatch.context() as patch:
            if failpoint == "serialize":
                patch.setattr(torch.Tensor, "__reduce_ex__", interrupt)
            else:
                patch.setattr(os, "link", fail_payload)
            with pytest.raises(OSError, match="injected publication interruption"):
                publish_next_checkpoint(root, capture, run_id=run_id, save_reason="manual")
        assert select_latest_checkpoint(root, run_id=run_id) == prior
        assert not dest.exists()
        result = publish_next_checkpoint(root, capture, run_id=run_id, save_reason="manual")
        assert result.sequence == expected and result.next_episode == latest.next_episode
        assert select_latest_checkpoint(root, run_id=run_id) == result
        if root == completed.checkpoint_dir:
            assert _latest(completed) == result
        saved = load_checkpoint_for_mode(result.path, source_run_id=run_id, requested_mode="learned_fresh_episode")
        assert saved["timestamp"] == capture["timestamp"]
    assert (latest.path.read_bytes(), latest.path.with_suffix(".pt.sha256").read_bytes()) == original
    authoritative = _latest(completed)
    assert authoritative.sequence == latest.sequence + 1
    with DemoRunner(
        config_dir=completed.config_dir,
        db_path=completed.db_path,
        checkpoint_dir=completed.checkpoint_dir,
        max_episodes=7,
        world_roster=completed.world_roster,
        level_name=LEVEL,
    ) as receiver:
        receiver.run()
        assert receiver.current_episode == latest.next_episode
        assert receiver._loaded_model.checkpoint == authoritative


def test_checkpoint_reader_and_writers_share_publication_lock(completed, monkeypatch):
    root, run_id = completed.checkpoint_dir, completed.training_run.run_id
    original = _latest(completed)
    next_path = checkpoint_path(root, run_id=run_id, sequence=original.sequence + 1)
    sidecar_published, release = Event(), Event()
    reader_waiting, writer_waiting = Event(), Event()
    replace, flock = Path.replace, fcntl.flock

    def pause_after_sidecar(staged, target):
        result = replace(staged, target)
        if target == next_path.with_suffix(".pt.sha256"):
            sidecar_published.set()
            assert release.wait(20)
        return result

    def observe_lock(fd, operation):
        if sidecar_published.is_set():
            (reader_waiting if operation == fcntl.LOCK_SH else writer_waiting).set()
        return flock(fd, operation)

    def publish():
        return publish_next_checkpoint(root, completed._last_native_checkpoint, run_id=run_id, save_reason="manual")

    monkeypatch.setattr(Path, "replace", pause_after_sidecar)
    monkeypatch.setattr(fcntl, "flock", observe_lock)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(publish)
        try:
            assert sidecar_published.wait(20)
            reader = pool.submit(select_latest_checkpoint, root, run_id=run_id)
            second = pool.submit(publish)
            assert reader_waiting.wait(20) and writer_waiting.wait(20)
            assert not reader.done() and not second.done() and not next_path.exists()
        finally:
            release.set()
        one, two = first.result(), second.result()
        assert reader.result() in (one, two)
    assert (one.sequence, two.sequence) == (original.sequence + 1, original.sequence + 2)
    assert select_latest_checkpoint(root, run_id=run_id) == two
    assert _latest(completed) == two
    for ref in [original, one, two]:
        assert (
            load_checkpoint_for_mode(ref.path, source_run_id=run_id, requested_mode="inference")["checkpoint_boundary"][
                "checkpoint_sequence"
            ]
            == ref.sequence
        )


@pytest.mark.parametrize("creation_mask,repeat_mask", [(0o022, 0o077), (0o077, 0o022)])
def test_checkpoint_preserves_individual_access_modes(completed, tmp_path, creation_mask, repeat_mask):
    root, run_id = tmp_path / "publications", completed.training_run.run_id

    def publish():
        return publish_next_checkpoint(root, completed._last_native_checkpoint, run_id=run_id, save_reason="manual").path

    original_mask = os.umask(creation_mask)
    try:
        first = publish()
        digest = first.with_suffix(".pt.sha256")
        assert [S_IMODE(p.stat().st_mode) for p in (first, digest)] == [0o666 & ~creation_mask] * 2
        first.chmod(0o600)
        digest.chmod(0o640)
        os.umask(repeat_mask)
        second = publish()
    finally:
        os.umask(original_mask)
    for path in (first, second):
        assert (S_IMODE(path.stat().st_mode), S_IMODE(path.with_suffix(".pt.sha256").stat().st_mode)) == (0o600, 0o640)
        assert load_checkpoint_for_mode(path, source_run_id=run_id, requested_mode="inference")["run_id"] == run_id


def test_checkpoint_access_setup_refuses_before_publication(completed, monkeypatch):
    root, run_id = completed.checkpoint_dir, completed.training_run.run_id
    latest = _latest(completed)
    path = latest.path
    digest = path.with_suffix(".pt.sha256")
    path.chmod(0o640)
    digest.chmod(0o600)
    before = [(p.read_bytes(), p.stat().st_ino, p.stat().st_mode) for p in (path, digest)]
    folder = run_directory(root, run_id)
    entries = set(folder.iterdir())
    next_digest = checkpoint_path(root, run_id=run_id, sequence=latest.sequence + 1).with_suffix(".pt.sha256")
    chmod = Path.chmod

    def fail_mode(staged, mode):
        if staged.name == next_digest.name:
            raise PermissionError("injected digest permission failure")
        return chmod(staged, mode)

    monkeypatch.setattr(Path, "chmod", fail_mode)
    with pytest.raises(PermissionError, match="injected digest permission failure"):
        publish_next_checkpoint(root, completed._last_native_checkpoint, run_id=run_id, save_reason="manual")
    assert set(folder.iterdir()) == entries
    assert [(p.read_bytes(), p.stat().st_ino, p.stat().st_mode) for p in (path, digest)] == before
    assert _latest(completed) == latest
