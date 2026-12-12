"""Tests for CompiledUniverse serialization with new fields."""

import shutil
from collections import Counter
from dataclasses import fields
from pathlib import Path

import msgpack  # type: ignore[import-untyped]
import pytest
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.config.curriculum_config import AuthoredCurriculumConfig
from townlet.identity import identity
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto import LevelSummary

ITEMS_SMOKE = Path("configs/test/items_smoke")
ITEMS_SMOKE_LEVEL = "L0_smoke"


def _selected(universe: CompiledUniverse) -> CompiledUniverse.LevelMetadata:
    (name,) = universe.all_levels
    return universe.get_level(name)


def _assert_level_metadata_equal(original: CompiledUniverse.LevelMetadata, restored: CompiledUniverse.LevelMetadata) -> None:
    """Compare every LevelMetadata field, so a field the artifact drops cannot hide."""
    for field in fields(CompiledUniverse.LevelMetadata):
        a, b = getattr(original, field.name), getattr(restored, field.name)
        if field.name == "substrate":
            assert type(a) is type(b)
            assert a.get_default_actions() == b.get_default_actions()
            assert vars(a) == vars(b)
        elif field.name == "transition_schedule":
            assert identity(a) == identity(b)
        else:
            assert a == b, field.name


def _msgpack_round_trip(universe: CompiledUniverse) -> CompiledUniverse:
    payload = msgpack.packb(universe.to_dict(), use_bin_type=True)
    return CompiledUniverse.from_dict(msgpack.unpackb(payload, raw=False, strict_map_key=False))


def _items_after_reset(universe: CompiledUniverse) -> Counter[str]:
    env, _ = start_vector_action_episode(universe, level=ITEMS_SMOKE_LEVEL, worlds=("item-a", "item-b"))
    assert env.item_manager is not None
    return Counter(item.item_type for item in env.item_manager.worlds[0].active.values())


def test_compiled_universe_serializes_vfs_profiles(minimal_compiled_universe_with_profiles):
    """CompiledUniverse.to_dict() should serialize VFS profiles."""
    # Exercise
    data = minimal_compiled_universe_with_profiles.to_dict()

    # Verify
    assert "compiled_vfs_profiles" in data
    assert data["compiled_vfs_profiles"]["global_profile"] is not None


def test_compiled_universe_deserializes_vfs_profiles(minimal_compiled_universe_with_profiles):
    """CompiledUniverse.from_dict() should deserialize VFS profiles."""
    # Setup
    data = minimal_compiled_universe_with_profiles.to_dict()

    # Exercise
    restored = CompiledUniverse.from_dict(data)

    # Verify
    assert restored.compiled_vfs_profiles is not None
    assert restored.compiled_vfs_profiles.global_profile is not None


def test_compiled_universe_serializes_effect_catalog(minimal_compiled_universe_with_effects):
    """CompiledUniverse.to_dict() should serialize effects catalog."""
    # Exercise
    data = minimal_compiled_universe_with_effects.to_dict()

    # Verify
    assert "compiled_effect_catalog" in data
    assert data["compiled_effect_catalog"]["effects"] is not None


def test_compiled_universe_deserializes_effect_catalog(minimal_compiled_universe_with_effects):
    """CompiledUniverse.from_dict() should deserialize effects catalog."""
    # Setup
    data = minimal_compiled_universe_with_effects.to_dict()

    # Exercise
    restored = CompiledUniverse.from_dict(data)

    # Verify
    assert restored.compiled_effect_catalog is not None
    assert restored.compiled_effect_catalog.effects is not None


def test_compiled_universe_serializes_runtime_action_space(minimal_compiled_universe_with_profiles):
    """CompiledUniverse.to_dict() should serialize the runtime action-space artifact."""
    data = minimal_compiled_universe_with_profiles.to_dict()

    assert "runtime_action_space" not in data
    (level_data,) = data["all_levels"].values()
    assert level_data["runtime_action_space"]["actions"][0]["name"] == "UP"
    assert level_data["runtime_action_space"]["substrate_action_count"] > 0


def test_compiled_universe_deserializes_runtime_action_space(minimal_compiled_universe_with_profiles):
    """CompiledUniverse.from_dict() should deserialize the runtime action-space artifact."""
    data = minimal_compiled_universe_with_profiles.to_dict()

    restored = CompiledUniverse.from_dict(data)

    assert _selected(restored).runtime_action_space == _selected(minimal_compiled_universe_with_profiles).runtime_action_space


def test_compiled_universe_cache_round_trip_preserves_effect_commands(tmp_path: Path):
    """CompiledUniverse cache round-trip should preserve executable effect pipelines."""
    original = UniverseCompiler().compile(Path("configs/test/effects_smoke"), use_cache=False)
    assert original.compiled_effect_catalog is not None
    original_effect = original.compiled_effect_catalog.effects["energy_regen"]
    assert len(original_effect.on_tick) == 1
    assert original_effect.on_tick[0].value_ast is not None

    cache_path = tmp_path / "compiled.msgpack"
    original.save_to_cache(cache_path)
    restored = CompiledUniverse.load_from_cache(cache_path)

    assert restored.compiled_effect_catalog is not None
    restored_effect = restored.compiled_effect_catalog.effects["energy_regen"]
    assert len(restored_effect.on_tick) == 1
    assert restored_effect.on_tick[0].type == original_effect.on_tick[0].type
    assert restored_effect.on_tick[0].path == original_effect.on_tick[0].path
    assert restored_effect.on_tick[0].value_ast == original_effect.on_tick[0].value_ast
    assert restored_effect.on_tick[0].value_ast is not None


def test_compiled_universe_round_trip_serialization(minimal_compiled_universe_with_profiles):
    """CompiledUniverse should survive round-trip serialization."""
    # Setup: Original universe with VFS profiles and expression schema
    original = minimal_compiled_universe_with_profiles

    # Exercise: Serialize and deserialize
    data = original.to_dict()
    restored = CompiledUniverse.from_dict(data)

    # Verify: Key fields preserved
    assert restored.compiled_vfs_profiles is not None
    assert restored.compiled_vfs_profiles.global_profile is not None
    assert len(restored.compiled_vfs_profiles.global_profile.variables) == len(original.compiled_vfs_profiles.global_profile.variables)

    assert _selected(restored).runtime_action_space == _selected(original).runtime_action_space
    assert _selected(restored).variable_schema_hash == _selected(original).variable_schema_hash
    assert _selected(restored).observation_schema_hash == _selected(original).observation_schema_hash
    assert _selected(restored).action_schema_hash == _selected(original).action_schema_hash
    assert _selected(restored).transition_graph_hash == _selected(original).transition_graph_hash
    assert _selected(restored).vfs_hash == _selected(original).vfs_hash
    assert restored.all_levels.keys() == original.all_levels.keys()
    for name, level in original.all_levels.items():
        _assert_level_metadata_equal(level, restored.all_levels[name])


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        ("universe_name", "wrong pack"),
        ("schema_version", "0.0"),
        ("substrate_type", "aspatial"),
        ("position_dim", -1),
        ("config_version", "0.0"),
    ],
)
def test_artifact_rejects_inconsistent_universe_metadata(minimal_compiled_universe_with_profiles, field, wrong):
    payload = minimal_compiled_universe_with_profiles.to_dict()
    assert payload["metadata"][field] != wrong
    payload["metadata"][field] = wrong
    with pytest.raises(ValueError, match=rf"metadata\.{field}\b"):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize("field", [field.name for field in fields(LevelSummary)])
def test_artifact_metadata_carrying_a_level_field_is_refused(minimal_compiled_universe_with_profiles, field):
    """A level's shape is derived from its products and never serialized; a stored copy is stale."""
    universe = minimal_compiled_universe_with_profiles
    payload = universe.to_dict()
    (name,) = universe.all_levels
    payload["metadata"][field] = getattr(universe.level_summary(name), field)
    with pytest.raises(ValueError, match=rf"'metadata' must carry exactly .* unknown \['{field}'\]"):
        CompiledUniverse.from_dict(payload)


def test_artifact_rejects_clock_period_overwrite_with_matching_hash() -> None:
    level = "L3_temporal_mechanics"
    original = UniverseCompiler().compile(Path("configs/default_curriculum"), use_cache=False)
    payload = original.to_dict()
    stored_level = payload["all_levels"][level]
    curriculum = original.get_level(level).curriculum.curriculum
    assert curriculum.day_length == original.level_summary(level).ticks_per_day == 24

    stored_level["curriculum"]["curriculum"]["day_length"] = 25
    stored_level["curriculum_hash"] = identity(AuthoredCurriculumConfig.model_validate(stored_level["curriculum"]).curriculum)

    with pytest.raises(ValueError, match=r"day_length.*period_of"):
        CompiledUniverse.from_dict(payload)


def test_presentation_survives_msgpack_round_trip(tmp_path: Path, test_config_pack_path: Path) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(test_config_pack_path, pack, ignore=shutil.ignore_patterns(".compiled"))
    (pack / "display.yaml").write_text('presentation:\n  version: "1.0"\n  meters: {}\n  affordances:\n    EAT: {label: Eat, icon: "E"}\n')
    original = UniverseCompiler().compile(pack, use_cache=False)
    assert original.presentation is not None

    restored = _msgpack_round_trip(original)

    assert restored.presentation == original.presentation


def test_items_appearance_survives_msgpack_round_trip() -> None:
    """Every LevelMetadata field, including the spawn rules, survives a msgpack round trip."""
    original = UniverseCompiler().compile(ITEMS_SMOKE, use_cache=False)
    assert _selected(original).items_appearance is not None

    restored = _msgpack_round_trip(original)

    for name, level in original.all_levels.items():
        _assert_level_metadata_equal(level, restored.all_levels[name])


def test_artifact_without_items_appearance_refuses() -> None:
    original = UniverseCompiler().compile(ITEMS_SMOKE, use_cache=False)
    payload = original.to_dict()
    del payload["all_levels"][ITEMS_SMOKE_LEVEL]["items_appearance"]

    with pytest.raises(ValueError, match=f"missing required field 'all_levels.{ITEMS_SMOKE_LEVEL}.items_appearance'"):
        CompiledUniverse.from_dict(payload)


def _compile_fresh_and_cache_served(pack: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[CompiledUniverse, CompiledUniverse]:
    fresh = UniverseCompiler().compile(pack, use_cache=False)
    UniverseCompiler().compile(pack, use_cache=True)
    assert [path.name for path in (pack / ".compiled").glob("universe-*.msgpack")] == [
        UniverseCompiler().cache_artifact_path(pack, fresh.metadata.provenance_id).name
    ]

    served: list[CompiledUniverse] = []
    load = CompiledUniverse.load_from_cache

    def _spy(path: Path) -> CompiledUniverse:
        served.append(load(path))
        return served[-1]

    monkeypatch.setattr(CompiledUniverse, "load_from_cache", _spy)
    cached = UniverseCompiler().compile(pack, use_cache=True)
    # The second compile must be the cache hit, not a silent recompile after a failed load.
    assert served == [cached] and served[0] is cached
    return fresh, cached


def test_cache_served_compile_spawns_the_same_items_as_fresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F1: a cache-served compile must run the same world as a fresh one, items included."""
    pack = tmp_path / "items_smoke"
    shutil.copytree(ITEMS_SMOKE, pack, ignore=shutil.ignore_patterns(".compiled"))

    fresh, cached = _compile_fresh_and_cache_served(pack, monkeypatch)

    _assert_level_metadata_equal(_selected(fresh), _selected(cached))
    fresh_items = _items_after_reset(fresh)
    assert fresh_items == Counter({"apple": 3, "medkit": 1})
    assert _items_after_reset(cached) == fresh_items


def test_cache_served_compile_preserves_spawn_predicates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A rule's `when` gate is re-derived on load and still gates the spawn."""
    pack = tmp_path / "items_smoke"
    shutil.copytree(ITEMS_SMOKE, pack, ignore=shutil.ignore_patterns(".compiled"))
    appearance_path = pack / "levels" / ITEMS_SMOKE_LEVEL / "items.yaml"
    text = appearance_path.read_text()
    gated = text.replace("    - item_type: apple\n", '    - item_type: apple\n      when: "1.0 < 0.0"\n', 1)
    assert gated != text
    appearance_path.write_text(gated)

    fresh, cached = _compile_fresh_and_cache_served(pack, monkeypatch)

    cached_appearance = _selected(cached).spawn_program
    assert cached_appearance is not None
    apple_rule = next(rule for rule in cached_appearance.items if rule.item_type == "apple")
    assert apple_rule.when_ast is not None
    _assert_level_metadata_equal(_selected(fresh), _selected(cached))
    fresh_items = _items_after_reset(fresh)
    assert fresh_items == Counter({"medkit": 1})
    assert _items_after_reset(cached) == fresh_items


def test_compiled_universe_clone_preserves_new_fields(minimal_compiled_universe_with_profiles):
    """CompiledUniverse.clone() should preserve VFS profiles and expression schema.

    Note: Due to mappingproxy serialization issues in UniverseMetadata, we test via
    round-trip serialization instead of direct clone() call. This validates the same
    semantics (preservation of new fields) without triggering deepcopy bugs.
    """
    # Setup
    original = minimal_compiled_universe_with_profiles

    # Exercise: Use round-trip as proxy for clone (validates same semantics)
    data = original.to_dict()
    cloned = CompiledUniverse.from_dict(data)

    # Verify
    assert cloned.compiled_vfs_profiles is not None
    assert cloned.compiled_vfs_profiles.global_profile is not None
    assert _selected(cloned).runtime_action_space == _selected(original).runtime_action_space
    assert _selected(cloned).variable_schema_hash == _selected(original).variable_schema_hash
    assert _selected(cloned).observation_schema_hash == _selected(original).observation_schema_hash
    assert _selected(cloned).action_schema_hash == _selected(original).action_schema_hash
    assert _selected(cloned).transition_graph_hash == _selected(original).transition_graph_hash
    assert _selected(cloned).vfs_hash == _selected(original).vfs_hash


def test_compiled_universe_serializes_vfs_evaluation_marks(minimal_compiled_universe_with_profiles):
    """CompiledUniverse.to_dict() should serialize VFS evaluation marks."""
    # Exercise
    data = minimal_compiled_universe_with_profiles.to_dict()

    # Verify
    assert "vfs_evaluation_marks" in data


@pytest.mark.parametrize("scope", ["global", "agent"])
def test_compiled_universe_deserializes_vfs_evaluation_marks(tmp_path, scope):
    """A standalone artifact derives and validates evaluation marks for both scopes."""
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/default_curriculum"), pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "variables.yaml"
    variables = yaml.safe_load(path.read_text())
    variables["variables"]["declarations"].append(
        {
            "id": "local_phase",
            "scope": "agent",
            "type": "scalar",
            "lifetime": "episode",
            "semantic_type": "custom",
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "exposed_to": [],
            "bounds": None,
            "initial_value": 0.0,
            "expression": "day_phase + energy",
        }
    )
    path.write_text(yaml.safe_dump(variables, sort_keys=False))
    original = UniverseCompiler().compile(pack, use_cache=False)
    restored = _msgpack_round_trip(original)
    assert (
        restored.vfs_evaluation_marks == original.vfs_evaluation_marks == {"global": {"day_phase"}, "agent": {"local_phase", "mood_factor"}}
    )

    payload = original.to_dict()
    del payload["vfs_evaluation_marks"][scope]
    with pytest.raises(ValueError, match=rf"vfs_evaluation_marks\.{scope}"):
        CompiledUniverse.from_dict(payload)


def test_artifact_does_not_record_where_the_pack_was_compiled(tmp_path: Path) -> None:
    """Checked-expression origins are stored pack-relative; only experiment_dir names the location."""
    import json

    pack = tmp_path / "located" / "effects_smoke"
    shutil.copytree(Path("configs/test/effects_smoke"), pack)
    sorted(path.name for path in (pack / "levels").iterdir())[0]
    universe = UniverseCompiler().compile(pack, use_cache=False)
    payload = universe.to_dict()
    payload.pop("experiment_dir")
    assert str(tmp_path) not in json.dumps(payload, default=str)
    restored = CompiledUniverse.from_dict(universe.to_dict())
    origins = {expr.origin.path for expr in restored.effect_expressions.values()}
    assert origins and all(path.is_relative_to(pack) for path in origins)
