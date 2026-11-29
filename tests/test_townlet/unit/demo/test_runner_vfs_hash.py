"""VFS identity and digest checks on completed demo checkpoints."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tests.test_townlet.integration.test_live_inference_checkpoint_identity import LEVEL, _copy_pack, _make_server
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo import live_inference
from townlet.demo import runner as runner_module
from townlet.demo.runner import DemoRunner
from townlet.training import checkpoint_utils
from townlet.training.checkpoint_utils import assert_checkpoint_identity, persist_checkpoint_digest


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
        yield runner, runner.checkpoint_dir / "checkpoint_ep00007.pt"


@pytest.mark.parametrize("force", [False, True])
def test_runner_checkpoint_vfs_hash_mismatch(completed_runner, force):
    runner, path = completed_runner
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["vfs_hash"] = "deadbeef" * 8
    torch.save(payload, path)
    persist_checkpoint_digest(path)
    runner.force_new_vfs = force
    episode = runner.current_episode
    if force:
        assert runner.load_checkpoint() is None
    else:
        with pytest.raises(ValueError, match="vfs_hash mismatch.*--force-new-vfs"):
            runner.load_checkpoint()
    assert runner.current_episode == episode


@pytest.mark.asyncio
async def test_both_checkpoint_consumers_call_the_shared_identity_guard(completed_runner):
    runner, path = completed_runner
    server = _make_server(runner.config_dir, path.parent)
    for consumer in (runner_module, live_inference):
        assert consumer.assert_checkpoint_identity is assert_checkpoint_identity
        with patch.object(consumer, "assert_checkpoint_identity", wraps=assert_checkpoint_identity) as guard:
            if consumer is runner_module:
                with DemoRunner(
                    config_dir=runner.config_dir,
                    db_path=path.parent.parent / "resume.db",
                    checkpoint_dir=path.parent,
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
            checkpoint, compiled = guard.call_args.args
            assert checkpoint["episode"] == 7 and compiled is universe
            assert guard.call_args.kwargs == {"force_new_vfs": False}


def test_runner_requires_checkpoint_digest_before_pickle_load(completed_runner):
    runner, path = completed_runner
    Path(str(path) + ".sha256").unlink()
    with patch.object(checkpoint_utils, "safe_torch_load") as loader:
        with pytest.raises(FileNotFoundError, match="Missing checksum file"):
            runner.load_checkpoint()
        loader.assert_not_called()
