"""Integration tests for topology metadata propagation.

Tests end-to-end flow: config → factory → substrate → WebSocket metadata.
"""

import shutil
import tempfile
from pathlib import Path

import yaml

from tests.test_townlet._fixtures.declaration_docs import geometry_only_arena
from townlet.config.stratum_config import SubstrateConfig
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.live_inference import LiveInferenceServer
from townlet.substrate.factory import SubstrateFactory
from townlet.universe.compiler import UniverseCompiler


class MockEnv:
    """Mock environment for testing metadata building."""

    def __init__(self, substrate):
        self.substrate = substrate


LEVEL_NAME = "L0_test"


def test_topology_propagates_from_config_to_websocket_metadata_grid2d():
    """Integration test: topology flows from config → factory → substrate → metadata."""
    # Step 1: Create substrate.yaml config
    config_data = {"type": "grid", "grid": {"topology": "square", "distance_metric": "manhattan", "diagonals": True}}
    arena = geometry_only_arena(axes=[{"size": size, "boundary": "clamp"} for size in [8, 8]])

    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "substrate.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        # Step 2: Load config
        with open(config_path) as f:
            loaded_data = yaml.safe_load(f)
        config = SubstrateConfig(**loaded_data)
        assert config.grid.topology == "square"

        # Step 3: Build substrate via factory
        substrate = SubstrateFactory.build(config, arena)
        assert hasattr(substrate, "topology")
        assert substrate.topology == "square"

        # Step 4: Build WebSocket metadata
        server = LiveInferenceServer(
            source_run_id="viewer-test-run",
            world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
            checkpoint_dir="",
            port=8766,
            step_delay=0.2,
            total_episodes=1,
            config_dir=TEST_CONFIG_DIR,
            level_name=LEVEL_NAME,
        )
        server.env = MockEnv(substrate)

        metadata = server._build_substrate_metadata()

        # Step 5: Verify topology in metadata
        assert metadata["topology"] == "square"
        assert metadata["kind"] == "grid"


def test_topology_propagates_from_config_to_websocket_metadata_gridnd():
    """Integration test: GridND topology flows through entire pipeline."""
    # Step 1: Create substrate.yaml config for GridND
    config_data = {"type": "gridnd", "gridnd": {"distance_metric": "manhattan", "topology": "hypercube", "rank": 7}}
    arena = geometry_only_arena(axes=[{"size": size, "boundary": "clamp"} for size in [5, 5, 5, 5, 5, 5, 5]])

    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "substrate.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        # Step 2: Load config
        with open(config_path) as f:
            loaded_data = yaml.safe_load(f)
        config = SubstrateConfig(**loaded_data)
        assert config.gridnd.topology == "hypercube"

        # Step 3: Build substrate via factory
        substrate = SubstrateFactory.build(config, arena)
        assert hasattr(substrate, "topology")
        assert substrate.topology == "hypercube"

        # Step 4: Build WebSocket metadata
        server = LiveInferenceServer(
            source_run_id="viewer-test-run",
            world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
            checkpoint_dir="",
            port=8766,
            step_delay=0.2,
            total_episodes=1,
            config_dir=TEST_CONFIG_DIR,
            level_name=LEVEL_NAME,
        )
        server.env = MockEnv(substrate)

        metadata = server._build_substrate_metadata()

        # Step 5: Verify topology in metadata
        assert metadata["topology"] == "hypercube"
        assert metadata["kind"] == "grid"
        assert metadata["rank"] == 7


def test_continuous_substrate_has_no_topology_in_metadata():
    """Integration test: Continuous substrates omit topology throughout pipeline."""
    # Step 1: Create substrate.yaml config for Continuous2D
    config_data = {
        "type": "continuous",
        "continuous": {
            "dimensions": 2,
            "movement_delta": 0.5,
            "interaction_radius": 0.8,
            "distance_metric": "euclidean",
            "action_discretization": {"num_directions": 8, "num_magnitudes": 3},
        },
    }
    arena = geometry_only_arena(bounds=[[0.0, 10.0], [0.0, 10.0]], boundary="clamp")

    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "substrate.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        # Step 2: Load config
        with open(config_path) as f:
            loaded_data = yaml.safe_load(f)
        config = SubstrateConfig(**loaded_data)
        assert not hasattr(config.continuous, "topology")

        # Step 3: Build substrate via factory
        substrate = SubstrateFactory.build(config, arena)
        assert not hasattr(substrate, "topology")

        # Step 4: Build WebSocket metadata
        server = LiveInferenceServer(
            source_run_id="viewer-test-run",
            world_roster=WorldRosterDeclaration(tuple(f"viewer-{i}" for i in range(8))),
            checkpoint_dir="",
            port=8766,
            step_delay=0.2,
            total_episodes=1,
            config_dir=TEST_CONFIG_DIR,
            level_name=LEVEL_NAME,
        )
        server.env = MockEnv(substrate)

        metadata = server._build_substrate_metadata()

        # Step 5: Verify topology NOT in metadata
        assert "topology" not in metadata
        assert metadata["kind"] == "continuous"


# Action Label Integration Tests for N-Dimensional Substrates


def test_gridnd_overrides_address_compiled_movement_and_custom_action_ids(tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(TEST_CONFIG_DIR / "gridnd_4d_pack", pack, ignore=shutil.ignore_patterns(".compiled"))
    labels = {0: "TRANS_X_NEG", 1: "TRANS_X_POS", 6: "ROT_ROLL_NEG", 7: "ROT_ROLL_POS", 9: "HOLD"}
    (pack / "action_labels.yaml").write_text(yaml.safe_dump({"action_labels": {"custom": labels}}))
    level = UniverseCompiler().compile(pack, use_cache=False).get_level("L0_test")
    metadata = level.action_metadata
    expected = [f"DIM{axis}_{sign}" for axis in range(4) for sign in ("NEG", "POS")] + ["INTERACT", "WAIT"]
    assert [(a.id, a.name) for a in level.runtime_action_space.actions] == list(enumerate(expected))
    assert metadata.total_actions == len(expected)
    assert metadata.labels == dict(enumerate(expected)) | labels


TEST_CONFIG_DIR = Path("configs/test")
