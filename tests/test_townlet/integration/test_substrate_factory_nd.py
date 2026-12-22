"""Tests for SubstrateFactory support of GridND and ContinuousND substrates."""

import tempfile
from pathlib import Path

from tests.test_townlet._fixtures.declaration_docs import geometry_only_arena
from townlet.config.stratum_config import SubstrateConfig
from townlet.substrate.continuousnd import ContinuousNDSubstrate
from townlet.substrate.factory import SubstrateFactory
from townlet.substrate.gridnd import GridNDSubstrate


class TestFactoryYAMLLoading:
    """Test factory loading substrates from YAML files."""

    def test_gridnd_from_yaml(self):
        """Test loading GridND substrate from YAML file."""
        import yaml

        yaml_content = """
type: gridnd
gridnd:
  rank: 4
  distance_metric: manhattan
  topology: hypercube
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            f.flush()
            config_path = Path(f.name)

        try:
            with open(config_path) as f:
                loaded_data = yaml.safe_load(f)
            config = SubstrateConfig(**loaded_data)
            arena = geometry_only_arena(axes=[{"size": 8, "boundary": "clamp"}] * 4)
            substrate = SubstrateFactory.build(config, arena)

            assert isinstance(substrate, GridNDSubstrate)
            assert substrate.dimension_sizes == [8, 8, 8, 8]
            assert substrate.boundaries == ("clamp",) * 4
        finally:
            config_path.unlink()

    def test_continuousnd_from_yaml(self):
        """Test loading ContinuousND substrate from YAML file."""
        import yaml

        yaml_content = """
type: continuousnd
continuous:
  dimensions: 4
  movement_delta: 0.5
  interaction_radius: 1.0
  distance_metric: euclidean
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            f.flush()
            config_path = Path(f.name)

        try:
            with open(config_path) as f:
                loaded_data = yaml.safe_load(f)
            config = SubstrateConfig(**loaded_data)
            arena = geometry_only_arena(bounds=[[0, 10]] * 4, boundary="wrap")
            substrate = SubstrateFactory.build(config, arena)

            assert isinstance(substrate, ContinuousNDSubstrate)
            assert substrate.position_dim == 4
            assert substrate.boundary == "wrap"
        finally:
            config_path.unlink()


class TestFactoryEdgeCases:
    """Test factory behavior with edge cases and boundary conditions."""

    def test_gridnd_max_dimensions(self):
        """Test GridND with the maximum rank (BASE_POSITION_WIDTH, the widest token position)."""
        from townlet.config.stratum_config import BASE_POSITION_WIDTH

        config_dict = {
            "type": "gridnd",
            "gridnd": {"distance_metric": "manhattan", "topology": "hypercube", "rank": len([2] * BASE_POSITION_WIDTH)},
        }
        arena = geometry_only_arena(axes=[{"size": size, "boundary": "clamp"} for size in [2] * BASE_POSITION_WIDTH])
        config = SubstrateConfig(**config_dict)
        substrate = SubstrateFactory.build(config, arena)

        assert substrate.position_dim == BASE_POSITION_WIDTH
        assert len(substrate.get_default_actions()) == 2 * BASE_POSITION_WIDTH + 1

    def test_continuousnd_max_dimensions(self):
        """Test ContinuousND with the maximum rank (BASE_POSITION_WIDTH)."""
        from townlet.config.stratum_config import BASE_POSITION_WIDTH

        bounds = [(0.0, 1.0)] * BASE_POSITION_WIDTH
        config_dict = {
            "type": "continuousnd",
            "continuous": {
                "dimensions": BASE_POSITION_WIDTH,
                "movement_delta": 0.01,
                "interaction_radius": 0.1,
                "distance_metric": "euclidean",
            },
        }
        arena = geometry_only_arena(bounds=bounds, boundary="clamp")
        config = SubstrateConfig(**config_dict)
        substrate = SubstrateFactory.build(config, arena)

        assert substrate.position_dim == BASE_POSITION_WIDTH

    def test_gridnd_boundary_modes(self):
        """Test GridND with all boundary modes."""
        for boundary_mode in ["clamp", "wrap", "bounce", "sticky"]:
            config_dict = {"type": "gridnd", "gridnd": {"distance_metric": "manhattan", "topology": "hypercube", "rank": 4}}
            arena = geometry_only_arena(axes=[{"size": size, "boundary": boundary_mode} for size in [8, 8, 8, 8]])
            config = SubstrateConfig(**config_dict)
            substrate = SubstrateFactory.build(config, arena)
            assert substrate.boundaries == (boundary_mode,) * 4

    def test_continuousnd_boundary_modes(self):
        """Test ContinuousND with all boundary modes."""
        for boundary_mode in ["clamp", "wrap", "bounce", "sticky"]:
            config_dict = {
                "type": "continuousnd",
                "continuous": {"dimensions": 4, "movement_delta": 0.5, "interaction_radius": 1.0, "distance_metric": "euclidean"},
            }
            arena = geometry_only_arena(bounds=[(0.0, 10.0)] * 4, boundary=boundary_mode)
            config = SubstrateConfig(**config_dict)
            substrate = SubstrateFactory.build(config, arena)
            assert substrate.boundary == boundary_mode

    def test_gridnd_distance_metrics(self):
        """Test GridND with all distance metrics."""
        for metric in ["manhattan", "euclidean", "chebyshev"]:
            config_dict = {"type": "gridnd", "gridnd": {"distance_metric": metric, "topology": "hypercube", "rank": 4}}
            arena = geometry_only_arena(axes=[{"size": size, "boundary": "clamp"} for size in [8, 8, 8, 8]])
            config = SubstrateConfig(**config_dict)
            substrate = SubstrateFactory.build(config, arena)
            assert substrate.distance_metric == metric

    def test_continuousnd_distance_metrics(self):
        """Test ContinuousND with all distance metrics."""
        for metric in ["euclidean", "manhattan", "chebyshev"]:
            config_dict = {
                "type": "continuousnd",
                "continuous": {"dimensions": 4, "movement_delta": 0.5, "interaction_radius": 1.0, "distance_metric": metric},
            }
            arena = geometry_only_arena(bounds=[(0.0, 10.0)] * 4, boundary="clamp")
            config = SubstrateConfig(**config_dict)
            substrate = SubstrateFactory.build(config, arena)
            assert substrate.distance_metric == metric
