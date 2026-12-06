from pathlib import Path

from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.live_inference import LiveInferenceServer
from townlet.substrate.aspatial import AspatialSubstrate
from townlet.substrate.continuous import Continuous2DSubstrate
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.substrate.grid3d import Grid3DSubstrate
from townlet.substrate.gridnd import GridNDSubstrate


class MockEnv:
    """Mock environment for testing metadata building."""

    def __init__(self, substrate):
        self.substrate = substrate


LEVEL_NAME = "L0_test"


def test_metadata_includes_grid2d_topology():
    """WebSocket metadata should include topology for Grid2D."""
    substrate = Grid2DSubstrate(
        width=8,
        height=8,
        boundaries=("clamp",) * 2,
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=True,
        blocked=(),
    )

    # Mock the server just enough to test _build_substrate_metadata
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

    assert metadata["kind"] == "grid"
    assert metadata["topology"] == "square"
    assert metadata["rank"] == 2
    assert metadata["sizes"] == [8, 8]


def test_metadata_includes_grid3d_topology():
    """WebSocket metadata should include topology for Grid3D."""
    substrate = Grid3DSubstrate(
        width=8,
        height=8,
        depth=3,
        boundaries=("clamp",) * 3,
        distance_metric="manhattan",
        topology="cubic",
        enable_diagonals=True,
        blocked=(),
    )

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

    assert metadata["kind"] == "grid"
    assert metadata["topology"] == "cubic"
    assert metadata["rank"] == 3
    assert metadata["sizes"] == [8, 8, 3]


def test_metadata_includes_gridnd_topology():
    """WebSocket metadata should include topology for GridND."""
    substrate = GridNDSubstrate(
        dimension_sizes=[5, 5, 5, 5, 5, 5, 5],
        boundaries=("clamp",) * 7,
        distance_metric="manhattan",
        topology="hypercube",
        blocked=(),
    )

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

    assert metadata["kind"] == "grid"
    assert metadata["topology"] == "hypercube"
    assert metadata["rank"] == 7
    assert metadata["sizes"] == [5, 5, 5, 5, 5, 5, 5]


def test_metadata_omits_topology_for_continuous():
    """WebSocket metadata should omit topology for Continuous substrates."""
    substrate = Continuous2DSubstrate(
        min_x=0.0,
        max_x=10.0,
        min_y=0.0,
        max_y=10.0,
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.8,
        action_discretization={"num_directions": 8, "num_magnitudes": 3},
        distance_metric="euclidean",
    )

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

    assert metadata["kind"] == "continuous"
    assert "topology" not in metadata  # Should be omitted, not None
    assert metadata["rank"] == 2


def test_metadata_omits_topology_for_aspatial():
    """WebSocket metadata should omit topology for Aspatial substrate."""
    substrate = AspatialSubstrate()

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

    assert metadata["kind"] == "aspatial"
    assert "topology" not in metadata  # Should be omitted, not None
    assert metadata["rank"] == 0


def test_metadata_topology_respects_substrate_attribute():
    """WebSocket metadata should read topology from substrate, not hardcode."""
    # This test verifies we're reading from substrate.topology, not hardcoding
    substrate = Grid2DSubstrate(
        width=8,
        height=8,
        boundaries=("clamp",) * 2,
        distance_metric="manhattan",
        topology="square",
        enable_diagonals=True,  # Explicitly provided,
        blocked=(),
    )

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

    # Should read from substrate.topology, not hardcode "square"
    assert metadata["topology"] == substrate.topology


TEST_CONFIG_DIR = Path("configs/test")
