"""Strict authoring tests for level grid geometry."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.test_townlet._fixtures.declaration_docs import level_document_path, yaml_document
from townlet.config.arena_config import ArenaConfig, GridArena, GridAxis
from townlet.config.stratum_config import StratumConfig, SubstrateConfig


@pytest.mark.parametrize("level,size", [("L0_0_minimal", 3), ("L0_5_dual_resource", 7), ("L1_full_observability", 8)])
def test_shipped_grid_geometry_is_explicit_per_level(level, size):
    pack = Path("configs/default_curriculum")
    stratum = StratumConfig.model_validate(yaml_document(pack / "stratum.yaml"))
    arena = ArenaConfig.model_validate(yaml_document(level_document_path(pack / "levels" / level, "arena.yaml"))).arena
    assert isinstance(arena, GridArena)
    assert stratum.stratum.substrate.rank == 2
    assert arena.sizes == (size, size)
    assert [axis.boundary for axis in arena.axes] == ["clamp", "clamp"]


@pytest.mark.parametrize(
    "axis",
    [
        {"size": 0, "boundary": "clamp"},
        {"size": -1, "boundary": "clamp"},
        {"size": 3, "boundary": "hex"},
        {"size": 3},
        {"boundary": "wrap"},
    ],
)
def test_grid_axis_is_complete_and_valid(axis):
    with pytest.raises(ValidationError):
        GridAxis.model_validate(axis)


@pytest.mark.parametrize(
    ("key", "value"), [("observation_mode", "relative"), ("width", 8), ("height", 4), ("depth", 4), ("boundary", "clamp")]
)
def test_kind_of_space_refuses_geometry_and_removed_keys(key, value):
    grid = {"topology": "square", "distance_metric": "manhattan", "diagonals": False, key: value}
    with pytest.raises(ValidationError, match=key):
        SubstrateConfig.model_validate({"type": "grid", "grid": grid})


@pytest.mark.parametrize("missing", ["topology", "distance_metric", "diagonals"])
def test_grid_kind_cannot_default_behavior(missing):
    grid = {"topology": "square", "distance_metric": "manhattan", "diagonals": False}
    del grid[missing]
    with pytest.raises(ValidationError, match=missing):
        SubstrateConfig.model_validate({"type": "grid", "grid": grid})
