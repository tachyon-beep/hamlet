"""Tests for universe DTOs."""

import pytest

from townlet.universe.dto import (
    AffordanceInfo,
    AffordanceMetadata,
    UniverseMetadata,
)


class TestAffordanceMetadata:
    """Affordance metadata helpers."""

    def test_lookup(self):
        metadata = AffordanceMetadata(affordances=(AffordanceInfo(id="bed", name="Bed"),))
        assert metadata.get_affordance_by_name("Bed").id == "bed"
        with pytest.raises(KeyError):
            metadata.get_affordance_by_name("Shower")


def test_universe_metadata_instantiation():
    """UniverseMetadata stores summary fields."""
    metadata = UniverseMetadata(
        universe_name="L0_0_minimal",
        schema_version="1.0",
        primary_level="L0_0_minimal",
        substrate_type="grid",
        position_dim=2,
        affordance_count=1,
        affordance_ids=("Bed",),
        affordance_id_to_index={"Bed": 0},
        action_count=5,
        observation_dim=42,
        grid_cells=9,
        ticks_per_day=24,
        config_version="1.0",
        compiler_version="0.1.0",
        compiled_at="2025-11-07T12:00:00Z",
        config_hash="abc123",
        provenance_id="prov",
        compiler_git_sha="deadbeef",
        python_version="3.11.0",
        torch_version="2.1.0",
        pydantic_version="2.6.0",
    )
    assert "grid_size" not in UniverseMetadata.__dataclass_fields__
    assert metadata.observation_dim == 42
