"""Tests for universe DTOs."""

import copy
import dataclasses

import pytest

from townlet.universe.dto import (
    AffordanceInfo,
    AffordanceMetadata,
    LevelSummary,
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
    """UniverseMetadata stores pack-scope facts and provenance, nothing projected from one level."""
    metadata = UniverseMetadata(
        universe_name="default_curriculum",
        schema_version="1.0",
        substrate_type="grid",
        position_dim=2,
        config_version="1.0",
        compiler_version="0.1.0",
        compiled_at="2025-11-07T12:00:00Z",
        config_hash="abc123",
        config_mtime=0.0,
        provenance_id="prov",
        compiler_git_sha="deadbeef",
        python_version="3.11.0",
        torch_version="2.1.0",
        pydantic_version="2.6.0",
    )
    assert metadata.position_dim == 2
    level_fields = {field.name for field in dataclasses.fields(LevelSummary)} | {"primary_level", "grid_size"}
    assert not level_fields & set(UniverseMetadata.__dataclass_fields__)
    with pytest.raises(TypeError):
        UniverseMetadata(universe_name="incomplete", schema_version="1.0")  # type: ignore[call-arg]


def test_level_summary_is_immutable_all_the_way_down():
    """A level's summary is read-only, so an environment clone may share it."""
    source = {"Bed": 0}
    summary = LevelSummary(
        level_name="L0_0_minimal",
        affordance_count=1,
        affordance_ids=["Bed"],  # type: ignore[arg-type]
        affordance_id_to_index=source,
        action_count=6,
        observation_dim=42,
        grid_cells=9,
        ticks_per_day=0,
    )
    source["Shower"] = 1
    assert summary.affordance_ids == ("Bed",)
    assert dict(summary.affordance_id_to_index) == {"Bed": 0}
    with pytest.raises(TypeError):
        summary.affordance_id_to_index["Shower"] = 1  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        summary.action_count = 7  # type: ignore[misc]
    assert copy.deepcopy(summary) is summary
