"""Tests for SubstrateFactory."""

from tests.test_townlet._fixtures.declaration_docs import geometry_only_arena
from townlet.config.stratum_config import AspatialConfig, ContinuousConfig, GridConfig, GridNDConfig, SubstrateConfig
from townlet.substrate.aspatial import AspatialSubstrate
from townlet.substrate.continuous import Continuous2DSubstrate
from townlet.substrate.factory import SubstrateFactory
from townlet.substrate.grid2d import Grid2DSubstrate
from townlet.substrate.grid3d import Grid3DSubstrate
from townlet.substrate.gridnd import GridNDSubstrate


def test_factory_propagates_grid2d_topology():
    """Factory should pass topology from config to Grid2D substrate."""
    config = SubstrateConfig(
        type="grid",
        grid=GridConfig(topology="square", distance_metric="manhattan", diagonals=True),
    )
    arena = geometry_only_arena(axes=[{"size": size, "boundary": "clamp"} for size in [8, 8]])
    substrate = SubstrateFactory.build(config, arena)
    assert isinstance(substrate, Grid2DSubstrate)
    assert substrate.topology == "square"


def test_factory_propagates_grid3d_topology():
    """Factory should pass topology from config to Grid3D substrate."""
    config = SubstrateConfig(
        type="grid",
        grid=GridConfig(topology="cubic", distance_metric="manhattan", diagonals=True),
    )
    arena = geometry_only_arena(axes=[{"size": size, "boundary": "clamp"} for size in [8, 8, 3]])
    substrate = SubstrateFactory.build(config, arena)
    assert isinstance(substrate, Grid3DSubstrate)
    assert substrate.topology == "cubic"


def test_factory_propagates_gridnd_topology():
    """Factory should pass topology from config to GridND substrate."""
    config = SubstrateConfig(
        type="gridnd",
        gridnd=GridNDConfig(distance_metric="manhattan", topology="hypercube", rank=len([5, 5, 5, 5])),
    )
    arena = geometry_only_arena(axes=[{"size": size, "boundary": "clamp"} for size in [5, 5, 5, 5]])
    substrate = SubstrateFactory.build(config, arena)
    assert isinstance(substrate, GridNDSubstrate)
    assert substrate.topology == "hypercube"


def test_factory_continuous_substrates_have_no_topology():
    """Factory should create continuous substrates without topology attribute."""
    config = SubstrateConfig(
        type="continuous",
        continuous=ContinuousConfig(
            dimensions=2,
            movement_delta=0.5,
            interaction_radius=0.8,
            distance_metric="euclidean",
            action_discretization={"num_directions": 8, "num_magnitudes": 3},
        ),
    )
    arena = geometry_only_arena(bounds=[(0.0, 10.0), (0.0, 10.0)], boundary="clamp")
    substrate = SubstrateFactory.build(config, arena)
    assert isinstance(substrate, Continuous2DSubstrate)
    assert not hasattr(substrate, "topology")


def test_factory_aspatial_substrate_has_no_topology():
    """Factory should create aspatial substrate without topology attribute."""
    config = SubstrateConfig(
        type="aspatial",
        aspatial=AspatialConfig(),
    )
    arena = None
    substrate = SubstrateFactory.build(config, arena)
    assert isinstance(substrate, AspatialSubstrate)
    assert not hasattr(substrate, "topology")
