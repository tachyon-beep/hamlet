"""Integration tests for live inference WebSocket protocol."""

import pytest

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.live_inference import LiveInferenceServer

LEVEL_NAME = "L0_test"


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["none", "adaptive_rnd"])
async def test_build_substrate_metadata_grid2d(tmp_path, test_config_pack_path, strategy):
    """Test _build_substrate_metadata returns correct metadata for Grid2D."""
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()

    # Use a writable copy for the no-curiosity declaration.
    import shutil

    from tests.test_townlet.helpers.config_builder import mutate_learner_yaml

    config_copy = tmp_path / "config_pack"
    shutil.copytree(test_config_pack_path, config_copy)
    if strategy == "none":
        mutate_learner_yaml(config_copy, lambda data: data["learner"].update(intrinsic={"strategy": "none"}))

    server = LiveInferenceServer(
        source_run_id="viewer-test-run",
        world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
        checkpoint_dir=checkpoint_dir,
        port=8767,  # Different port to avoid conflicts
        step_delay=0.01,
        total_episodes=100,
        config_dir=config_copy,
        level_name=LEVEL_NAME,
    )

    # Initialize components (creates environment with substrate)
    await server.startup()

    try:
        assert server.curiosity_bank.policy.strategy == strategy
        assert server.population.exploration is server.exploration
        assert server.curiosity_bank.policy.to_dict() == server.compiled_universe.exploration_policy_for_level(server.level_name).to_dict()
        assert server.curiosity_bank.world_ids == server.env.world_ids == server.world_roster.world_ids
        assert server.curiosity_bank.descriptor.action_dim == server.env.action_dim

        # Test substrate metadata extraction
        metadata = server._build_substrate_metadata()

        assert metadata["kind"] == "grid"
        assert metadata["rank"] == 2
        assert len(metadata["sizes"]) == 2 and all(size > 0 for size in metadata["sizes"])
        assert metadata["topology"] == "square"
    finally:
        await server.shutdown()


@pytest.mark.asyncio
async def test_build_substrate_metadata_before_env_created(tmp_path, test_config_pack_path):
    """Test _build_substrate_metadata returns no description before the environment exists."""
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()

    server = LiveInferenceServer(
        source_run_id="viewer-test-run",
        world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
        checkpoint_dir=checkpoint_dir,
        port=8768,
        step_delay=0.01,
        total_episodes=100,
        config_dir=test_config_pack_path,
        level_name=LEVEL_NAME,
    )

    # Don't call startup() - env should be None
    metadata = server._build_substrate_metadata()

    assert metadata is None
