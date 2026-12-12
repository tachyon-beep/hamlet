"""VFS identity and digest checks on completed demo checkpoints."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tests.test_townlet.integration.test_checkpointing import write_unbound_checkpoint
from tests.test_townlet.integration.test_live_inference_checkpoint_identity import LEVEL, _copy_pack
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo import live_inference
from townlet.demo import runner as runner_module
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.runner import DemoRunner
from townlet.training import checkpoint_utils
from townlet.training.checkpoint_utils import assert_checkpoint_identity, persist_checkpoint_digest
from townlet.training.load_modes import select_latest_checkpoint


@pytest.fixture
def completed_runner(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pack = _copy_pack(tmp_path, "pack")
    with DemoRunner(
        config_dir=pack,
        db_path=tmp_path / "run.db",
        checkpoint_dir=tmp_path / "checkpoints",
        max_episodes=7,
        world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
        level_name=LEVEL,
    ) as runner:
        runner.run()
        latest = select_latest_checkpoint(runner.checkpoint_dir, run_id=runner.training_run.run_id)
        assert latest is not None and latest.next_episode == 7
        yield runner, latest.path


def test_runner_checkpoint_vfs_hash_mismatch(completed_runner, tmp_path, monkeypatch):
    runner, path = completed_runner
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["vfs_hash"] = "deadbeef" * 8
    directory = tmp_path / "invalid-vfs"
    write_unbound_checkpoint(runner, path, payload, directory)
    monkeypatch.setattr(runner, "checkpoint_dir", directory)
    episode = runner.current_episode
    with pytest.raises(ValueError, match="vfs_hash mismatch"):
        runner.load_checkpoint()
    assert runner.current_episode == episode


def test_checkpoint_with_recomputed_checksum_still_refuses_wrong_identity(completed_runner):
    runner, path = completed_runner
    before = runner.db_path.read_bytes()
    episode, revision = runner.current_episode, runner.population._checkpoint_revision
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["vfs_hash"] = "deadbeef" * 8
    torch.save(payload, path)
    persist_checkpoint_digest(path)
    with pytest.raises(ValueError, match="vfs_hash mismatch"):
        runner.load_checkpoint()
    assert (runner.current_episode, runner.population._checkpoint_revision) == (episode, revision)
    assert runner.db_path.read_bytes() == before


@pytest.mark.asyncio
async def test_both_checkpoint_consumers_call_the_shared_identity_guard(completed_runner):
    runner, path = completed_runner
    server = LiveInferenceServer(
        config_dir=runner.config_dir,
        checkpoint_dir=runner.checkpoint_dir,
        level_name=LEVEL,
        world_roster=runner.world_roster,
        source_run_id=runner.training_run.run_id,
    )
    server._initialize_components()
    for consumer in (runner_module, live_inference):
        assert consumer.assert_checkpoint_identity is assert_checkpoint_identity
        with patch.object(consumer, "assert_checkpoint_identity", wraps=assert_checkpoint_identity) as guard:
            if consumer is runner_module:
                with DemoRunner(
                    config_dir=runner.config_dir,
                    db_path=runner.db_path,
                    checkpoint_dir=runner.checkpoint_dir,
                    max_episodes=7,
                    world_roster=runner.world_roster,
                    level_name=LEVEL,
                ) as receiver:
                    receiver.run()
                    assert receiver.current_episode == 7
                    universe = receiver.compiled
            else:
                assert await server._check_and_load_checkpoint()
                universe = server.compiled_universe
            guard.assert_called_once()
            checkpoint, compiled, level_name = guard.call_args.args
            assert checkpoint["checkpoint_boundary"]["next_episode"] == 7 and compiled is universe
            assert level_name == LEVEL
            assert not guard.call_args.kwargs
    await server.shutdown()


def test_runner_requires_checkpoint_digest_before_pickle_load(completed_runner):
    runner, path = completed_runner
    Path(str(path) + ".sha256").unlink()
    with patch.object(checkpoint_utils, "safe_torch_load") as loader:
        with pytest.raises(ValueError, match="Missing checksum file"):
            runner.load_checkpoint()
        loader.assert_not_called()
