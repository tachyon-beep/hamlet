"""DemoRunner seeds the run from training config (hamlet-834108b55a).

The seed is declared in training.yaml (required field), the runner pushes it
through the single seeding door at construction — before anything random is
built — and the checkpoint carries it via the persisted training config, so a
run is reproducible from its own artifact.
"""

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_townlet.integration.test_live_inference_checkpoint_identity import _copy_pack
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.database import DemoDatabase
from townlet.demo.runner import DemoRunner
from townlet.determinism import seed_all
from townlet.training.checkpoint_utils import DEMO_CHECKPOINT_KEYS, persist_checkpoint_digest

LEVEL = "L0_test"
PACK_SEED = 42  # declared in configs/test/model_config/levels/L0_test/training.yaml


def _make_runner(tmp_path: Path) -> DemoRunner:
    return DemoRunner(
        config_dir=_copy_pack(tmp_path, "pack"),
        world_roster=WorldRosterDeclaration(tuple(f"seed-world-{lane}" for lane in range(8))),
        db_path=tmp_path / "test.db",
        checkpoint_dir=tmp_path / "checkpoints",
        max_episodes=7,
        level_name=LEVEL,
    )


def test_runner_init_seeds_every_stream_from_training_config(tmp_path: Path) -> None:
    """After construction, all three RNG streams sit in the seed_all(seed) state."""
    # Deliberately scramble every stream so a runner that fails to seed cannot pass.
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    runner = _make_runner(tmp_path)
    try:
        observed = (random.random(), float(np.random.rand()), torch.rand(4).tolist())
    finally:
        runner._cleanup()

    seed_all(PACK_SEED)
    expected = (random.random(), float(np.random.rand()), torch.rand(4).tolist())
    assert observed == expected


def test_checkpoint_carries_the_seed(tmp_path: Path) -> None:
    runner = _make_runner(tmp_path)
    try:
        runner.run()
        checkpoint_path = next((tmp_path / "checkpoints").glob("checkpoint_ep*.pt"))
        checkpoint = torch.load(checkpoint_path, weights_only=False)
    finally:
        runner._cleanup()

    assert checkpoint["training_config"]["seed"] == PACK_SEED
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
    assert list((tmp_path / "checkpoints").glob("checkpoint_ep*.pt")) == []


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
        checkpoint_path = next((tmp_path / "checkpoints").glob("checkpoint_ep*.pt"))
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        if schema_change == "missing":
            checkpoint.pop("epsilon")
        else:
            checkpoint["legacy_epsilon"] = 0.5
        torch.save(checkpoint, checkpoint_path)
        persist_checkpoint_digest(checkpoint_path)
        runner.current_episode = 99

        with pytest.raises(ValueError, match="Demo checkpoint key set mismatch"):
            runner.load_checkpoint()

        assert runner.current_episode == 99
    finally:
        runner._cleanup()


def test_runner_refuses_malformed_curriculum_before_population_mutation(tmp_path: Path, monkeypatch) -> None:
    with _make_runner(tmp_path) as producer:
        producer.run()
        path = producer.checkpoint_dir / "checkpoint_ep00007.pt"
        checkpoint = torch.load(path, weights_only=False)
        checkpoint["curriculum_state"]["completion"]["config"].pop("reward_mode")
        torch.save(checkpoint, path)
        persist_checkpoint_digest(path)

    with DemoRunner(
        config_dir=producer.config_dir,
        db_path=tmp_path / "receiver.db",
        checkpoint_dir=path.parent,
        max_episodes=7,
        world_roster=producer.world_roster,
        level_name=LEVEL,
    ) as receiver:
        load = receiver.load_checkpoint
        before = {}

        def observe_load():
            population = receiver.population
            before["weights"] = {name: value.detach().clone() for name, value in population.q_network.state_dict().items()}
            before["revision"] = population._checkpoint_revision
            return load()

        monkeypatch.setattr(receiver, "load_checkpoint", observe_load)
        with pytest.raises(ValueError, match="Curriculum configuration mismatch"):
            receiver.run()
        assert receiver.population._checkpoint_revision == before["revision"]
        for name, value in receiver.population.q_network.state_dict().items():
            assert torch.equal(value, before["weights"][name])


def test_checkpoint_publication_survives_interrupted_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from townlet.training.checkpoint_utils import verify_checkpoint_digest

    with _make_runner(tmp_path) as producer:
        producer.run()
        # run() closes its database after the final save. Reopen it for the retry.
        producer.db = DemoDatabase(producer.db_path)
        path = producer.checkpoint_dir / "checkpoint_ep00007.pt"
        sidecar = path.with_suffix(".pt.sha256")
        original = path.read_bytes(), sidecar.read_bytes()
        timestamp = producer._last_native_checkpoint["timestamp"]
        producer._last_native_checkpoint["timestamp"] = timestamp + 1

        def interrupt(*args, **kwargs):
            raise OSError("injected serialization interruption")

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "__reduce_ex__", interrupt)
            with pytest.raises(OSError, match="serialization interruption"):
                producer.save_checkpoint()
            assert (path.read_bytes(), sidecar.read_bytes()) == original
            assert verify_checkpoint_digest(path)
            assert torch.load(path, weights_only=False)["timestamp"] == timestamp
            fresh = tmp_path / "fresh"
            fresh.mkdir()
            patch.setattr(producer, "checkpoint_dir", fresh)
            with pytest.raises(OSError, match="serialization interruption"):
                producer.save_checkpoint()
            assert list(fresh.iterdir()) == []

        replace = Path.replace

        def refuse_payload(staged, target):
            if target.name == path.name:
                raise OSError("injected publication interruption")
            return replace(staged, target)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", refuse_payload)
            with pytest.raises(OSError, match="publication interruption"):
                producer.save_checkpoint()
            patch.setattr(producer, "checkpoint_dir", fresh)
            with pytest.raises(OSError, match="publication interruption"):
                producer.save_checkpoint()
            assert list(fresh.iterdir()) == []
        assert (path.read_bytes(), sidecar.read_bytes()) == original
        producer.save_checkpoint()
        assert verify_checkpoint_digest(path)
        assert torch.load(path, weights_only=False)["timestamp"] == timestamp + 1

    with DemoRunner(
        config_dir=producer.config_dir,
        db_path=tmp_path / "receiver.db",
        checkpoint_dir=path.parent,
        max_episodes=7,
        world_roster=producer.world_roster,
        level_name=LEVEL,
    ) as receiver:
        receiver.run()
        assert receiver.current_episode == 7


def test_checkpoint_reader_and_writers_share_publication_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import fcntl
    from concurrent.futures import ThreadPoolExecutor
    from stat import S_IMODE
    from threading import Event

    from townlet.training.checkpoint_utils import load_verified_demo_checkpoint, publish_demo_checkpoint

    path = tmp_path / "checkpoint_ep00001.pt"
    publish_demo_checkpoint({"value": 1}, path)
    digest = path.with_suffix(".pt.sha256")
    path.chmod(0o600)
    digest.chmod(0o640)
    sidecar_published, release = Event(), Event()
    reader_waiting, writer_waiting = Event(), Event()
    replace, flock = Path.replace, fcntl.flock

    def pause_after_sidecar(staged, target):
        result = replace(staged, target)
        if target == path.with_suffix(".pt.sha256") and not sidecar_published.is_set():
            sidecar_published.set()
            assert release.wait(10)
        return result

    def observe_lock(fd, operation):
        if sidecar_published.is_set():
            (reader_waiting if operation == fcntl.LOCK_SH else writer_waiting).set()
        return flock(fd, operation)

    monkeypatch.setattr(Path, "replace", pause_after_sidecar)
    monkeypatch.setattr(fcntl, "flock", observe_lock)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(publish_demo_checkpoint, {"value": 2}, path)
        try:
            assert sidecar_published.wait(10)
            reader = pool.submit(load_verified_demo_checkpoint, path)
            second = pool.submit(publish_demo_checkpoint, {"value": 3}, path)
            assert reader_waiting.wait(10) and writer_waiting.wait(10)
            assert not reader.done() and not second.done()
        finally:
            release.set()
        first.result()
        second.result()
        assert reader.result()["value"] in {2, 3}
    assert load_verified_demo_checkpoint(path)["value"] == 3
    assert (S_IMODE(path.stat().st_mode), S_IMODE(digest.stat().st_mode)) == (0o600, 0o640)


@pytest.mark.parametrize("creation_mask,repeat_mask", [(0o022, 0o077), (0o077, 0o022)])
def test_checkpoint_preserves_individual_access_modes(tmp_path: Path, creation_mask: int, repeat_mask: int) -> None:
    import os
    import stat

    from townlet.training.checkpoint_utils import load_verified_demo_checkpoint, publish_demo_checkpoint

    path = tmp_path / "checkpoint_ep00001.pt"
    sidecar = path.with_suffix(".pt.sha256")
    original_mask = os.umask(creation_mask)
    try:
        reference = tmp_path / "reference.pt"
        torch.save({"value": 0}, reference)
        persist_checkpoint_digest(reference)
        publish_demo_checkpoint({"value": 1}, path)
        assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)
        assert stat.S_IMODE(sidecar.stat().st_mode) == stat.S_IMODE(reference.with_suffix(".pt.sha256").stat().st_mode)
        path.chmod(0o600)
        sidecar.chmod(0o640)
        os.umask(repeat_mask)
        publish_demo_checkpoint({"value": 2}, path)
    finally:
        os.umask(original_mask)
    assert load_verified_demo_checkpoint(path)["value"] == 2
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(sidecar.stat().st_mode) == 0o640


def test_checkpoint_access_setup_refuses_before_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from townlet.training.checkpoint_utils import load_verified_demo_checkpoint, publish_demo_checkpoint

    path = tmp_path / "checkpoint_ep00001.pt"
    digest = path.with_suffix(".pt.sha256")
    publish_demo_checkpoint({"value": 1}, path)
    path.chmod(0o640)
    digest.chmod(0o600)
    before = [(p.read_bytes(), p.stat().st_ino, p.stat().st_mode) for p in (path, digest)]
    chmod = Path.chmod

    def refuse_digest_mode(staged, mode):
        if staged.name == digest.name:
            raise PermissionError("injected digest permission failure")
        return chmod(staged, mode)

    monkeypatch.setattr(Path, "chmod", refuse_digest_mode)
    with pytest.raises(PermissionError, match="digest permission failure"):
        publish_demo_checkpoint({"value": 2}, path)
    assert [(p.read_bytes(), p.stat().st_ino, p.stat().st_mode) for p in (path, digest)] == before
    assert set(tmp_path.iterdir()) == {path, digest}
    assert load_verified_demo_checkpoint(path)["value"] == 1
