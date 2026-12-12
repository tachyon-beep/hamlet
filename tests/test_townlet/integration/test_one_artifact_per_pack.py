"""A pack compiles to one artifact that privileges no level.

Every level's products live in ``all_levels``; ``metadata`` is pack-scope and provenance
only, and a level's public shape comes from ``level_summary(name)``. The cache holds one
content-addressed artifact per pack, and a successful write removes every other one, so
no stale artifact (an old per-level ``universe-<level>.msgpack`` included) survives a
compile. A level is chosen only where one runs, e.g. the checkpoint stamp.
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import pytest
import yaml

from townlet.identity import identity
from townlet.training.checkpoint_utils import CHECKPOINT_FORMAT_VERSION, assert_checkpoint_identity, attach_universe_metadata
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.compilers.expressions import resolve_expressions
from townlet.universe.dto import LevelSummary
from townlet.universe.raw_configs_v21 import RawConfigsV21

PACK = Path("configs/default_curriculum")
LEVELS = (
    "L0_0_minimal",
    "L0_5_dual_resource",
    "L1_full_observability",
    "L2_partial_observability",
    "L3_temporal_mechanics",
)
LEVEL_FIELDS = {field.name for field in dataclasses.fields(LevelSummary)} | {"primary_level"}
# The identity of one level's products, as far as a caller can observe it.
IDENTITY_HASHES = (
    "observation_schema_hash",
    "variable_schema_hash",
    "action_schema_hash",
    "transition_graph_hash",
    "vfs_hash",
    "drive_hash",
    "token_type_schema_hash",
    "layout_hash",
)


def _pack(tmp_path: Path, name: str = "pack") -> Path:
    target = tmp_path / name
    shutil.copytree(PACK, target, ignore=shutil.ignore_patterns(".compiled"))
    return target


def test_artifact_carries_no_level_projection_and_every_level_summarizes(tmp_path: Path) -> None:
    universe = UniverseCompiler().compile(_pack(tmp_path), use_cache=False)
    payload = universe.to_dict()

    assert set(universe.all_levels) == set(LEVELS)
    assert not LEVEL_FIELDS & set(payload["metadata"]), sorted(LEVEL_FIELDS & set(payload["metadata"]))
    assert not LEVEL_FIELDS & set(payload), sorted(LEVEL_FIELDS & set(payload))
    assert "brain_hash" not in payload and "authored_brain_hash" not in payload

    restored = CompiledUniverse.from_dict(payload)
    for name, level in universe.all_levels.items():
        summary = universe.level_summary(name)
        assert summary == restored.level_summary(name)
        assert summary.level_name == name
        assert summary.observation_dim == level.token_spec.total_dims
        assert summary.action_count == level.action_metadata.total_actions
        assert summary.affordance_ids == tuple(affordance.id for affordance in level.affordance_metadata.affordances)
        assert summary.affordance_count == len(summary.affordance_ids)
        assert summary.grid_cells == level.substrate.get_capacity()
    assert universe.level_summary("L0_0_minimal").grid_cells == 9
    assert universe.level_summary("L1_full_observability").grid_cells == 64
    assert universe.level_summary("L3_temporal_mechanics").ticks_per_day > 0
    assert universe.level_summary("L1_full_observability").ticks_per_day == 0


def test_a_payload_whose_metadata_carries_a_level_projection_is_refused(tmp_path: Path) -> None:
    """Zero backwards compatibility: a metadata block from the primary-level era is not read."""
    payload = UniverseCompiler().compile(_pack(tmp_path), use_cache=False).to_dict()
    payload["metadata"]["primary_level"] = "L1_full_observability"

    with pytest.raises(ValueError, match=r"'metadata' must carry exactly .* unknown \['primary_level'\]"):
        CompiledUniverse.from_dict(payload)


def test_compile_keeps_one_artifact_and_removes_stale_ones(tmp_path: Path, monkeypatch) -> None:
    pack = _pack(tmp_path)
    cache_dir = pack / ".compiled"
    cache_dir.mkdir()
    stale = cache_dir / "universe-L1_full_observability.msgpack"
    stale.write_bytes(b"an artifact from the per-level cache era")
    compiler = UniverseCompiler()

    first = compiler.compile(pack, use_cache=True)

    artifact = compiler.cache_artifact_path(pack, first.metadata.provenance_id)
    assert artifact.name == f"universe-{first.metadata.provenance_id[:16]}.msgpack"
    assert list(cache_dir.glob("universe-*.msgpack")) == [artifact]

    def refuse_recompile(*args):
        raise AssertionError("a fresh artifact must be served from the cache")

    with monkeypatch.context() as patch:
        patch.setattr(UniverseCompiler, "_log_stage", refuse_recompile)
        second = UniverseCompiler().compile(pack, use_cache=True)
    assert second.to_dict() == first.to_dict()


def test_the_cached_artifact_serves_every_level_its_own_products(tmp_path: Path) -> None:
    """A cache hit holds every level, each identical to a fresh compile of the same level."""
    cached_pack, fresh_pack = _pack(tmp_path, "cached"), _pack(tmp_path, "fresh")
    compiler = UniverseCompiler()
    compiler.compile(cached_pack, use_cache=True)

    cached = compiler.compile(cached_pack, use_cache=True)
    fresh = compiler.compile(fresh_pack, use_cache=False)

    for name in LEVELS:
        for field in IDENTITY_HASHES:
            assert getattr(cached.get_level(name), field) == getattr(fresh.get_level(name), field), (name, field)
        assert cached.level_summary(name) == fresh.level_summary(name)
        assert cached.resume_hash_for_level(name) == fresh.resume_hash_for_level(name)


def test_yaml_edit_reaches_its_level_through_the_cache(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    compiler = UniverseCompiler()
    before = compiler.compile(pack, use_cache=True)
    old_artifact = compiler.cache_artifact_path(pack, before.metadata.provenance_id)

    path = pack / "levels" / "L2_partial_observability" / "curriculum.yaml"
    document = yaml.safe_load(path.read_text())
    block = document["curriculum"]
    assert block["active_vision"] == "partial"
    block["active_vision"] = "global"
    block["vision_range"] = None
    path.write_text(yaml.safe_dump(document, sort_keys=False))

    after = compiler.compile(pack, use_cache=True)

    edited, untouched = "L2_partial_observability", "L1_full_observability"
    assert after.get_level(edited).curriculum.curriculum.active_vision == "global"
    assert after.get_level(edited).curriculum_hash != before.get_level(edited).curriculum_hash
    assert after.resume_hash_for_level(untouched) == before.resume_hash_for_level(untouched)
    assert not old_artifact.exists()
    assert list((pack / ".compiled").glob("universe-*.msgpack")) == [compiler.cache_artifact_path(pack, after.metadata.provenance_id)]


def test_checkpoint_is_stamped_with_the_selected_level(tmp_path: Path) -> None:
    universe = UniverseCompiler().compile(_pack(tmp_path), use_cache=False)

    stamps = {}
    for level in ("L0_0_minimal", "L1_full_observability"):
        checkpoint: dict = {}
        attach_universe_metadata(checkpoint, universe, level)
        assert checkpoint["level_name"] == level
        assert checkpoint["brain_hash"] == universe.get_level(level).brain_hash
        assert "primary_level" not in checkpoint
        stamps[level] = checkpoint
    assert stamps["L0_0_minimal"]["drive_hash"] != stamps["L1_full_observability"]["drive_hash"]


def test_a_sibling_level_identical_in_every_product_is_told_apart_only_by_the_level_stamp(tmp_path: Path) -> None:
    """A copied level shares every gated hash with its source; only the stamped level refuses the swap.

    The collision is asserted live (vacuity guard): if a product hash ever separates the two, the level
    gate is no longer the only refusal and this test should be revisited. Both legs (another level's
    stamp, and no stamp) must refuse; with the level gate neutralised neither raises.
    """
    pack = _pack(tmp_path)
    source, sibling = "L1_full_observability", "L1_sibling"
    shutil.copytree(pack / "levels" / source, pack / "levels" / sibling)
    run_path = pack / "levels" / sibling / "run.yaml"
    run = yaml.safe_load(run_path.read_text())
    run["run"]["envelope"]["output_subdir"] = sibling
    run_path.write_text(yaml.safe_dump(run, sort_keys=False))
    universe = UniverseCompiler().compile(pack, use_cache=False)

    stamps = {}
    for level in (source, sibling):
        stamps[level] = {"version": CHECKPOINT_FORMAT_VERSION}
        attach_universe_metadata(stamps[level], universe, level)
    assert {key for key in stamps[source] if stamps[source][key] != stamps[sibling][key]} == {"level_name"}
    assert universe.resume_hash_for_level(source) == universe.resume_hash_for_level(sibling)

    checkpoint = stamps[source]
    assert assert_checkpoint_identity(checkpoint, universe, source)
    with pytest.raises(ValueError, match=f"Checkpoint level mismatch: checkpoint={source}, selected={sibling}"):
        assert_checkpoint_identity(checkpoint, universe, sibling)
    del checkpoint["level_name"]
    with pytest.raises(ValueError, match="Checkpoint missing level_name"):
        assert_checkpoint_identity(checkpoint, universe, source)


def test_every_level_checks_a_pack_operand_to_one_identity(tmp_path: Path) -> None:
    """The pack family hashes one operand table, so a pack operand must check the same at every level.

    Each level checks it in a namespace that differs only in the affordances it deploys, and deployment
    only refuses. This pins that: if a level fact ever reached a checked form, the one table would
    silently carry the first level's.
    """
    pack = _pack(tmp_path)
    actions = pack / "actions.yaml"
    document = yaml.safe_load(actions.read_text())
    (wait,) = document["actions"]["custom_actions"]
    wait["when"] = "energy > 0.1"  # reads a pack variable at every level
    actions.write_text(yaml.safe_dump(document, sort_keys=False))
    raw = RawConfigsV21.from_experiment_dir(pack)
    checked = resolve_expressions(raw, raw.source_map)

    assert "actions:WAIT:when" in checked.pack_operands
    for key, expr in checked.pack_operands.items():
        seen = {name: identity(table[key]) for name, table in checked.levels.items()}
        assert set(seen) == set(LEVELS), key
        assert set(seen.values()) == {identity(expr)}, key
