"""Canonical item declarations compile to persistent internal item products."""

from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
import yaml

from tests.test_townlet.helpers.config_builder import TEST_LEVEL_NAME, prepare_config_dir
from tests.test_townlet.helpers.meter_variables import keep_pack_meters
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError


def _item_variable(profile: str, identifier: str, initial: float) -> dict:
    return {
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "id": identifier,
        "scope": "item",
        "item_profile": profile,
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "exposed_to": [],
        "bounds": None,
        "initial_value": initial,
    }


def _write_variables(pack: Path, profiles: list[str], declarations: list[dict]) -> None:
    payload = {"variables": {"version": "1.0", "traits": {}, "item_profiles": profiles, "declarations": declarations}}
    (pack / "variables.yaml").write_text(yaml.safe_dump(keep_pack_meters(pack, payload), sort_keys=False))


def _item(identifier: str, profile: str) -> dict:
    return {
        "id": identifier,
        "name": identifier,
        "icon": "item",
        "exclusive": True,
        "item_profile": profile,
        "duration": None,
        "cooldown": None,
        "interactions": {"local_commands": [], "inventory_commands": [], "on_pickup": [], "on_use": [], "on_drop": []},
    }


def _write_items(pack: Path, items: list[dict]) -> None:
    (pack / "items.yaml").write_text(
        yaml.safe_dump({"items": {"version": "1.0", "max_items_per_agent": 3, "max_items_in_world": 10, "item_types": items}})
    )


@pytest.mark.parametrize("cached", [False, True])
def test_compiler_compiles_item_profiles(tmp_path: Path, cached: bool) -> None:
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")
    _write_variables(
        experiment_dir,
        ["food_stats", "weapon_stats"],
        [
            _item_variable("food_stats", "calories", 100.0),
            _item_variable("food_stats", "freshness", 1.0),
            _item_variable("weapon_stats", "damage", 50.0),
            _item_variable("weapon_stats", "durability", 1.0),
        ],
    )
    _write_items(experiment_dir, [_item("apple", "food_stats")])
    compiled = UniverseCompiler().compile(experiment_dir, use_cache=False)
    if cached:
        artifact = tmp_path / "world.msgpack"
        compiled.save_to_cache(artifact)
        restored = CompiledUniverse.load_from_cache(artifact)
        assert restored.resume_hash_for_level(TEST_LEVEL_NAME) == compiled.resume_hash_for_level(TEST_LEVEL_NAME)
        assert restored.get_level(TEST_LEVEL_NAME).vfs_hash == compiled.get_level(TEST_LEVEL_NAME).vfs_hash
        compiled = restored
    assert compiled.items_catalog.item_types[0].item_profile == "food_stats"
    declarations = compiled.to_dict()["variables"]["declarations"]
    assert [row["item_profile"] for row in declarations if row["scope"] == "item"] == [
        "food_stats",
        "food_stats",
        "weapon_stats",
        "weapon_stats",
    ]
    assert all("semantic_type" not in row for row in declarations if row["scope"] == "item")
    assert compiled.compiled_vfs_profiles is not None
    profiles = compiled.compiled_vfs_profiles.item_profiles
    assert set(profiles) == {"food_stats", "weapon_stats"}
    assert [(var.name, var.initial_value) for var in profiles["food_stats"].variables] == [("calories", 100.0), ("freshness", 1.0)]
    assert [(var.name, var.initial_value) for var in profiles["weapon_stats"].variables] == [("damage", 50.0), ("durability", 1.0)]
    assert all(var.lifetime == "episode" and var.semantic_type is None for profile in profiles.values() for var in profile.variables)


def test_compiler_rejects_unknown_item_profile_at_the_binding_line(tmp_path: Path) -> None:
    """An undeclared `item_profile` is a reference refusal located at the item type's binding, not a bare ValueError."""
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")
    _write_variables(experiment_dir, ["food_stats"], [_item_variable("food_stats", "calories", 100.0)])
    _write_items(experiment_dir, [_item("apple", "food_stats"), _item("ghost_item", "missing_profile")])
    items_path = experiment_dir / "items.yaml"
    binding_line = next(
        number for number, text in enumerate(items_path.read_text().splitlines(), 1) if "item_profile: missing_profile" in text
    )
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(experiment_dir, use_cache=False)
    (issue,) = refusal.value.issues
    assert issue.code == "UAC-RES-ITEM"
    assert issue.location == f"{items_path}:{binding_line}"
    assert "'ghost_item' binds item_profile 'missing_profile'" in issue.message
    assert "declared item profiles: ['food_stats']" in issue.message


def test_compiler_handles_empty_item_profile_inventory(tmp_path: Path) -> None:
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")
    _write_variables(
        experiment_dir,
        [],
        [
            {
                "readable_by": ["engine", "agent"],
                "writable_by": ["engine"],
                "id": "day_count",
                "scope": "global",
                "type": "scalar",
                "lifetime": "persistent",
                "expression": None,
                "exposed_to": [],
                "bounds": None,
                "initial_value": 0.0,
            }
        ],
    )
    compiled = UniverseCompiler().compile(experiment_dir, use_cache=False)
    assert compiled.compiled_vfs_profiles is not None
    assert compiled.compiled_vfs_profiles.item_profiles == {}


@pytest.mark.parametrize(
    ("family", "old_key"),
    [("variables", "profile"), ("items", "vfs_profile"), ("variables", "item_profle"), ("items", "item_profle")],
)
def test_old_and_misspelled_profile_fields_refuse_at_the_authored_line(tmp_path: Path, family: str, old_key: str) -> None:
    pack = prepare_config_dir(tmp_path)
    _write_variables(pack, ["fruit"], [_item_variable("fruit", "age", 0)])
    _write_items(pack, [_item("apple", "fruit")])
    source = pack / f"{family}.yaml"
    source.write_text(source.read_text().replace("item_profile: fruit", f"{old_key}: fruit"))
    line = next(index for index, text in enumerate(source.read_text().splitlines(), 1) if f"{old_key}: fruit" in text)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(issue.location == f"{source}:{line}" and old_key in issue.message for issue in caught.value.issues)
    assert any("item_profile" in issue.message for issue in caught.value.issues)
    if old_key in {"profile", "vfs_profile"}:
        assert any(issue.location == f"{source}:{line}" and "variables.item_profiles" in issue.message for issue in caught.value.issues)


@pytest.mark.parametrize("field", ["item_profile", "semantic_type"])
def test_invalid_variable_field_points_at_the_merged_fragment_line(tmp_path: Path, field: str) -> None:
    pack = prepare_config_dir(tmp_path)
    _write_variables(pack, ["fruit"], [])
    row = _item_variable("fruit", "age", 0)
    row[field] = "no_such_profile" if field == "item_profile" else "custom"
    fragment = pack / "z_more.yml"
    fragment.write_text(yaml.safe_dump({"variables": {"traits": {}, "declarations": [row]}}, sort_keys=False))
    line = next(index for index, text in enumerate(fragment.read_text().splitlines(), 1) if f"{field}:" in text)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(issue.location == f"{fragment}:{line}" and field in issue.message for issue in caught.value.issues)


@pytest.mark.parametrize("mutation", ["profile", "vfs_profile", "semantic_type"])
def test_cache_refuses_obsolete_authored_fields(tmp_path: Path, mutation: str) -> None:
    pack = prepare_config_dir(tmp_path)
    _write_variables(pack, ["fruit"], [_item_variable("fruit", "age", 0)])
    _write_items(pack, [_item("apple", "fruit")])
    payload = UniverseCompiler().compile(pack, use_cache=False).to_dict()
    item = payload["items_catalog"]["item_types"][0]
    variable = next(row for row in payload["variables"]["declarations"] if row["scope"] == "item")
    if mutation == "semantic_type":
        variable[mutation] = "temporal"
    else:
        row = item if mutation == "vfs_profile" else variable
        row[mutation] = row.pop("item_profile")
    with pytest.raises(ValueError, match=mutation):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize("profile", ["food", None])
def test_non_item_profile_points_at_the_binding_line_even_when_null(tmp_path: Path, profile: str | None) -> None:
    pack = copytree("configs/test/items_smoke", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    path = pack / "variables.yaml"
    data = yaml.safe_load(path.read_text())
    row = next(row for row in data["variables"]["declarations"] if row["scope"] == "agent")
    row["item_profile"] = profile
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    line = next(i for i, text in enumerate(path.read_text().splitlines(), 1) if "item_profile:" in text)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    (issue,) = caught.value.issues
    assert issue.location == f"{path}:{line}"
    assert "item_profile" in issue.message and "item scope" in issue.message


@pytest.mark.parametrize(
    "binding",
    [{"profile": "food"}, {"item_profle": "food"}, {"item_profile": None}, {"item_profile": ""}, {"item_profile": "foo.bar"}],
)
def test_malformed_item_bindings_do_not_create_spurious_duplicate_variables(tmp_path: Path, binding: dict) -> None:
    pack = copytree("configs/test/items_smoke", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    path = pack / "variables.yaml"
    data = yaml.safe_load(path.read_text())
    rows = [row for row in data["variables"]["declarations"] if row["id"] == "condition"]
    assert len({row["item_profile"] for row in rows}) >= 2
    for row in rows:
        del row["item_profile"]
        row.update(binding)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert not any(issue.code == "DECLARATION_COLLISION" for issue in caught.value.issues)
    assert any("item_profile" in issue.message for issue in caught.value.issues)
    if "profile" in binding:
        assert any("Replace profile with item_profile" in issue.message for issue in caught.value.issues)


def test_valid_repeated_item_binding_still_reports_the_qualified_duplicate(tmp_path: Path) -> None:
    pack = prepare_config_dir(tmp_path)
    row = _item_variable("fruit", "age", 0)
    _write_variables(pack, ["fruit"], [row, row.copy()])
    with pytest.raises(CompilationError, match="Duplicate variables identifier 'fruit:age'"):
        UniverseCompiler().compile(pack, use_cache=False)


def test_artifact_refuses_undeclared_item_profile_before_expression_binding(tmp_path: Path) -> None:
    pack = copytree("configs/test/items_smoke", tmp_path / "items", ignore=ignore_patterns(".compiled"))
    payload = UniverseCompiler().compile(pack, use_cache=False).to_dict()
    payload["items_catalog"]["item_types"][0]["item_profile"] = "fruit"
    with pytest.raises(ValueError, match=r"items_catalog:item_types\[0\]\.item_profile"):
        CompiledUniverse.from_dict(payload)
