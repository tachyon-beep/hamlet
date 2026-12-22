"""Canonical item declarations compile to persistent internal item products."""

from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
import yaml

from tests.test_townlet.helpers.config_builder import TEST_LEVEL_NAME, prepare_config_dir
from tests.test_townlet.helpers.group_declarations import agent_members, group, object_catalog, simple_behavior
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError


def _item_variable(identifier: str, initial: float) -> dict:
    return {
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "id": identifier,
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "exposed_to": [],
        "bounds": None,
        "initial_value": initial,
    }


def _write_items(pack: Path, members: dict[str, list[dict]], *, extra_behavior: str | None = None) -> None:
    groups_path = pack / "groups.yaml"
    groups = yaml.safe_load(groups_path.read_text())
    agent_members(groups).append({"id": "bag", "type": "collection", "capacity": 3, "holds": list(members)})
    for name, variables in members.items():
        groups["groups"]["groups"].append(group(name, "item", variables, capacity=13, identity="interchangeable"))
    groups_path.write_text(yaml.safe_dump(groups, sort_keys=False))
    items = [simple_behavior(name) for name in members]
    if extra_behavior is not None:
        items.append(simple_behavior(extra_behavior))
    (pack / "items.yaml").write_text(
        yaml.safe_dump({"items": object_catalog(items, ground=10, arena=13, projection="bag")}, sort_keys=False)
    )


@pytest.mark.parametrize("cached", [False, True])
def test_compiler_compiles_item_profiles(tmp_path: Path, cached: bool) -> None:
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")
    _write_items(
        experiment_dir,
        {
            "apple": [_item_variable("calories", 100.0), _item_variable("freshness", 1.0)],
            "sword": [_item_variable("damage", 50.0), _item_variable("durability", 1.0)],
        },
    )
    compiled = UniverseCompiler().compile(experiment_dir, use_cache=False)
    if cached:
        artifact = tmp_path / "world.msgpack"
        compiled.save_to_cache(artifact)
        restored = CompiledUniverse.load_from_cache(artifact)
        assert restored.resume_hash_for_level(TEST_LEVEL_NAME) == compiled.resume_hash_for_level(TEST_LEVEL_NAME)
        assert restored.get_level(TEST_LEVEL_NAME).vfs_hash == compiled.get_level(TEST_LEVEL_NAME).vfs_hash
        compiled = restored
    assert [(item.id, item.item_profile) for item in compiled.items_catalog.item_types] == [("apple", "apple"), ("sword", "sword")]
    declarations = [row for owner in compiled.to_dict()["groups"]["groups"] if owner["kind"] == "item" for row in owner["members"]]
    assert [row["id"] for row in declarations] == ["calories", "freshness", "damage", "durability"]
    assert all(set(row).isdisjoint({"semantic_type", "item_profile", "scope"}) for row in declarations)
    assert compiled.compiled_vfs_profiles is not None
    profiles = compiled.compiled_vfs_profiles.item_profiles
    assert set(profiles) == {"apple", "sword"}
    assert [(var.name, var.initial_value) for var in profiles["apple"].variables] == [("calories", 100.0), ("freshness", 1.0)]
    assert [(var.name, var.initial_value) for var in profiles["sword"].variables] == [("damage", 50.0), ("durability", 1.0)]
    assert all(var.lifetime == "episode" and var.semantic_type is None for profile in profiles.values() for var in profile.variables)


def test_compiler_rejects_unknown_item_group_at_the_binding_line(tmp_path: Path) -> None:
    """An item behaviour without a matching group points to the offending item declaration."""
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")
    _write_items(experiment_dir, {"apple": [_item_variable("calories", 100.0)]}, extra_behavior="ghost_item")
    items_path = experiment_dir / "items.yaml"
    binding_line = next(index for index, text in enumerate(items_path.read_text().splitlines(), 1) if "id: ghost_item" in text)
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(experiment_dir, use_cache=False)
    (issue,) = refusal.value.issues
    assert issue.location == f"{items_path}:{binding_line}"
    assert "missing groups ['ghost_item']" in issue.message


def test_compiler_handles_empty_item_profile_inventory(tmp_path: Path) -> None:
    experiment_dir = prepare_config_dir(tmp_path, name="experiment")
    world = _item_variable("day_count", 0.0)
    world["lifetime"] = "persistent"
    (experiment_dir / "variables.yaml").write_text(yaml.safe_dump({"variables": {"version": "1.0", "traits": {}, "declarations": [world]}}))
    compiled = UniverseCompiler().compile(experiment_dir, use_cache=False)
    assert compiled.compiled_vfs_profiles is not None
    assert compiled.compiled_vfs_profiles.item_profiles == {}


@pytest.mark.parametrize(
    ("family", "old_key"),
    [
        ("groups", "profile"),
        ("items", "vfs_profile"),
        ("groups", "item_profle"),
        ("items", "item_profle"),
        ("groups", "item_profile"),
        ("items", "item_profile"),
    ],
)
def test_old_and_misspelled_profile_fields_refuse_at_the_authored_line(tmp_path: Path, family: str, old_key: str) -> None:
    pack = prepare_config_dir(tmp_path)
    _write_items(pack, {"apple": [_item_variable("age", 0)]})
    source = pack / f"{family}.yaml"
    document = yaml.safe_load(source.read_text())
    row = document["groups"]["groups"][-1]["members"][0] if family == "groups" else document["items"]["item_types"][0]
    row[old_key] = "fruit"
    source.write_text(yaml.safe_dump(document, sort_keys=False))
    line = next(index for index, text in enumerate(source.read_text().splitlines(), 1) if f"{old_key}: fruit" in text)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(issue.location == f"{source}:{line}" and old_key in issue.message for issue in caught.value.issues)
    if old_key in {"profile", "vfs_profile", "item_profile"}:
        assert any(
            issue.location == f"{source}:{line}" and "Replace profiles with kind: item groups" in issue.message
            for issue in caught.value.issues
        )


@pytest.mark.parametrize("field", ["item_profile", "semantic_type"])
def test_invalid_variable_field_points_at_the_merged_fragment_line(tmp_path: Path, field: str) -> None:
    pack = prepare_config_dir(tmp_path)
    groups = pack / "groups.yaml"
    groups.write_text(groups.read_text() + "\n  fragment_order: {groups: 1}\n")
    row = _item_variable("age", 0)
    row[field] = "no_such_profile" if field == "item_profile" else "custom"
    fragment = pack / "z_more.yml"
    fragment.write_text(
        yaml.safe_dump(
            {"groups": {"traits": {}, "member_traits": {}, "groups": [group("apple", "item", [row])], "fragment_order": {"groups": 2}}},
            sort_keys=False,
        )
    )
    line = next(index for index, text in enumerate(fragment.read_text().splitlines(), 1) if f"{field}:" in text)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(issue.location == f"{fragment}:{line}" and field in issue.message for issue in caught.value.issues)


@pytest.mark.parametrize("mutation", ["profile", "vfs_profile", "semantic_type"])
def test_cache_refuses_obsolete_authored_fields(tmp_path: Path, mutation: str) -> None:
    pack = prepare_config_dir(tmp_path)
    _write_items(pack, {"apple": [_item_variable("age", 0)]})
    payload = UniverseCompiler().compile(pack, use_cache=False).to_dict()
    item = payload["items_catalog"]["item_types"][0]
    variable = payload["groups"]["groups"][-1]["members"][0]
    if mutation == "semantic_type":
        variable[mutation] = "temporal"
    else:
        row = item if mutation == "vfs_profile" else variable
        row[mutation] = "fruit"
    with pytest.raises(ValueError, match=mutation):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize("profile", ["food", None])
def test_non_item_profile_points_at_the_binding_line_even_when_null(tmp_path: Path, profile: str | None) -> None:
    pack = copytree("configs/test/items_smoke", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    path = pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    row = agent_members(data)[0]
    row["item_profile"] = profile
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    line = next(i for i, text in enumerate(path.read_text().splitlines(), 1) if "item_profile:" in text)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    (issue,) = caught.value.issues
    assert issue.location == f"{path}:{line}"
    assert "item_profile" in issue.message and "Replace profiles with kind: item groups" in issue.message


@pytest.mark.parametrize(
    "binding",
    [{"profile": "food"}, {"item_profle": "food"}, {"item_profile": None}, {"item_profile": ""}, {"item_profile": "foo.bar"}],
)
def test_malformed_item_bindings_do_not_create_spurious_duplicate_variables(tmp_path: Path, binding: dict) -> None:
    pack = copytree("configs/test/items_smoke", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    path = pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    rows = [row for owner in data["groups"]["groups"] if owner["kind"] == "item" for row in owner["members"] if row["id"] == "condition"]
    assert len(rows) >= 2
    for row in rows:
        row.update(binding)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert not any(issue.code == "DECLARATION_COLLISION" for issue in caught.value.issues)
    assert len(caught.value.issues) == len(rows)
    assert all(next(iter(binding)) in issue.message for issue in caught.value.issues)
    if "profile" in binding:
        assert all("Replace profiles with kind: item groups" in issue.message for issue in caught.value.issues)


def test_repeated_member_in_one_item_group_reports_the_duplicate(tmp_path: Path) -> None:
    pack = prepare_config_dir(tmp_path)
    row = _item_variable("age", 0)
    _write_items(pack, {"fruit": [row, row.copy()]})
    with pytest.raises(CompilationError, match="Duplicate groups identifier 'fruit:age'"):
        UniverseCompiler().compile(pack, use_cache=False)


def test_artifact_refuses_undeclared_item_profile_before_expression_binding(tmp_path: Path) -> None:
    pack = copytree("configs/test/items_smoke", tmp_path / "items", ignore=ignore_patterns(".compiled"))
    payload = UniverseCompiler().compile(pack, use_cache=False).to_dict()
    payload["items_catalog"]["item_types"][0]["id"] = "fruit"
    with pytest.raises(ValueError, match="missing groups.*fruit"):
        CompiledUniverse.from_dict(payload)


@pytest.mark.parametrize("problem", ["missing_behavior", "capacity", "hold"])
def test_item_group_diagnostics_cite_the_broken_field(tmp_path, problem):
    pack = prepare_config_dir(tmp_path)
    _write_items(pack, {"fruit": [_item_variable("age", 0)]})
    path = pack / "groups.yaml"
    if problem == "missing_behavior":
        (pack / "items.yaml").unlink()
        marker = "name: fruit"
        expected = "Missing behaviours ['fruit']"
    elif problem == "capacity":
        marker = "capacity: 14"
        path.write_text(path.read_text().replace("capacity: 13", marker))
        expected = "above the pooled arena"
    else:
        marker = "- missing"
        path.write_text(path.read_text().replace("- fruit", marker))
        expected = "bag.holds"
    line = next(index for index, text in enumerate(path.read_text().splitlines(), 1) if marker in text)
    with pytest.raises(CompilationError) as refusal:
        UniverseCompiler().compile(pack, use_cache=False)
    locations = {f"{path}:{line}"}
    if problem == "capacity":
        catalog = pack / "items.yaml"
        arena_line = next(index for index, text in enumerate(catalog.read_text().splitlines(), 1) if "arena_capacity:" in text)
        locations.add(f"{catalog}:{arena_line}")
    assert {issue.location for issue in refusal.value.issues} == locations
    assert all(expected in issue.message for issue in refusal.value.issues)


def test_item_matching_checks_both_sides_of_a_partial_catalog(tmp_path):
    pack = prepare_config_dir(tmp_path)
    _write_items(pack, {"fruit": []})
    items = pack / "items.yaml"
    items.write_text(items.read_text().replace("id: fruit", "id: melon"))
    groups = pack / "groups.yaml"
    expected = set()
    for path, needle in ((groups, "name: fruit"), (items, "id: melon")):
        line = next(index for index, text in enumerate(path.read_text().splitlines(), 1) if needle in text)
        expected.add(f"{path}:{line}")
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert {issue.location for issue in caught.value.issues} == expected
