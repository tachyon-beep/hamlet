"""Migration of item profile references and hidden variable declarations."""

from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
import yaml

from scripts.migration_0_2_1 import migrate, profiles
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError


def test_migrate_rewrites_only_the_authored_references_and_hidden_metadata(tmp_path: Path) -> None:
    path = tmp_path / "mixed.yml"
    source = (
        "# profile: an author's note\r\n"
        "variables:\r\n"
        "  item_profiles: [fruit]\r\n"
        "  declarations:\r\n"
        "  - id: age\r\n"
        "    scope: item\r\n"
        "    'profile': fruit  # retained\r\n"
        "    semantic_type: custom\r\n"
        "    exposed_to: []\r\n"
        "    description: 'profile: fruit, semantic_type: custom'\r\n"
        "  - {id: time, exposed_to: [agent], semantic_type: temporal, expression: tick}\r\n"
        "items: {item_types: [{id: apple, vfs_profile: fruit, params: {profile: fruit}}]}\r\n"
        "---\r\n"
        "variables: {declarations: [{scope: item, profile: fruit, exposed_to: [agent], semantic_type: custom}]}\r\n"
    )
    path.write_bytes(source.encode())
    profiles.migrate(tmp_path)
    expected = (
        source.replace("'profile': fruit", "'item_profile': fruit")
        .replace("    semantic_type: custom\r\n", "")
        .replace("vfs_profile: fruit", "item_profile: fruit")
        .replace("scope: item, profile:", "scope: item, item_profile:")
    ).encode()
    assert path.read_bytes() == expected
    profiles.migrate(tmp_path)
    assert path.read_bytes() == expected


@pytest.mark.parametrize(
    "record",
    [
        "{semantic_type: temporal, id: n, exposed_to: []}",
        "{id: n, semantic_type: temporal, exposed_to: [],}",
        "{id: n, exposed_to: [], semantic_type: temporal}",
        "semantic_type: temporal  # author note\n    id: n\n    exposed_to: []",
        "id: n\n    exposed_to: []\n    semantic_type: temporal",
        "id: n\n    semantic_type: |-\n      custom\n    exposed_to: []",
        "semantic_type: >-\n      custom\n    id: n\n    exposed_to: []",
    ],
)
def test_removes_the_field_in_any_position(tmp_path: Path, record: str) -> None:
    path = tmp_path / "vars.yaml"
    path.write_text(f"variables:\n  declarations:\n  - {record}")
    profiles.migrate(tmp_path)
    assert yaml.safe_load(path.read_text())["variables"]["declarations"] == [{"id": "n", "exposed_to": []}]


@pytest.mark.parametrize(("family", "key", "old"), [("variables", "declarations", "profile"), ("items", "item_types", "vfs_profile")])
def test_ambiguous_profile_spelling_refuses_before_writing(tmp_path: Path, family: str, key: str, old: str) -> None:
    path = tmp_path / "mixed.yaml"
    source = f"{family}:\n  {key}:\n  - {{scope: item, {old}: a, item_profile: b}}\n"
    path.write_text(source)
    with pytest.raises(ValueError, match=rf"mixed.yaml:3.*{old}.*item_profile"):
        profiles.migrate(tmp_path)
    assert path.read_text() == source


def test_legacy_null_profile_is_inapplicable_outside_item_scope(tmp_path: Path) -> None:
    path = tmp_path / "vars.yaml"
    path.write_text("variables: {declarations: [{scope: global, profile: null}, {scope: item, profile: null}]}")
    profiles.migrate(tmp_path)
    assert yaml.safe_load(path.read_text())["variables"]["declarations"] == [{"scope": "global"}, {"scope": "item", "item_profile": None}]


def test_invalid_hidden_semantics_are_not_laundered_into_valid_declarations(tmp_path: Path) -> None:
    path = tmp_path / "vars.yaml"
    path.write_text("variables: {declarations: [{id: n, exposed_to: [], semantic_type: tempral}]}")
    with pytest.raises(ValueError, match="vars.yaml.*semantic_type"):
        profiles.migrate(tmp_path)


def test_alias_shared_by_a_declaration_and_a_literal_cannot_change_the_literal(tmp_path: Path) -> None:
    path = tmp_path / "shared.yaml"
    source = "other: &literal {scope: item, profile: food}\nvariables: {declarations: [*literal]}\n"
    path.write_text(source)
    profiles.migrate(tmp_path)
    actual = yaml.safe_load(path.read_text())
    assert actual["other"] == {"scope": "item", "profile": "food"}
    assert actual["variables"]["declarations"] == [{"scope": "item", "item_profile": "food"}]


def test_scalar_aliases_preserve_exposed_labels_comments_and_other_documents(tmp_path: Path) -> None:
    path = tmp_path / "shared.yaml"
    untouched = "---\nother: &row {id: x, profile: unrelated}\nagain: *row\n"
    source = (
        "variables:\n"
        "  declarations:\n"
        "  - {id: a, semantic_type: &label custom, exposed_to: []}  # hidden\n"
        "  - {id: b, semantic_type: *label, exposed_to: []}\n"
        "  - {id: c, semantic_type: *label, exposed_to: [agent]}  # visible\n"
    )
    path.write_text(source + untouched)
    profiles.migrate(tmp_path)
    migrated = path.read_text()
    variables, _ = yaml.safe_load_all(migrated)
    assert variables["variables"]["declarations"] == [
        {"id": "a", "exposed_to": []},
        {"id": "b", "exposed_to": []},
        {"id": "c", "semantic_type": "custom", "exposed_to": ["agent"]},
    ]
    assert "# hidden" in migrated and "# visible" in migrated and migrated.endswith(untouched)
    profiles.migrate(tmp_path)
    assert path.read_text() == migrated


def test_co_located_legacy_pack_migrates_to_the_same_resume_and_observation_identity(tmp_path: Path) -> None:
    pack = copytree("configs/test/items_smoke", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    compiler = UniverseCompiler()
    expected = compiler.compile(pack, use_cache=False)
    variables_path = pack / "variables.yaml"
    variables = yaml.safe_load(variables_path.read_text())
    for row in variables["variables"]["declarations"]:
        if row["expression"] is None:
            del row["expression"]
        if not row["exposed_to"]:
            row["semantic_type"] = "temporal"
        if row["scope"] == "item":
            row["profile"] = row.pop("item_profile")
    items_path = pack / "items.yaml"
    items = yaml.safe_load(items_path.read_text())
    for item in items["items"]["item_types"]:
        item["vfs_profile"] = item.pop("item_profile")
        item["tags"] = [item["id"]]
        for field in ("duration", "cooldown"):
            if item[field] is None:
                del item[field]
        item["interactions"] = {key: commands for key, commands in item["interactions"].items() if commands}
    settings = pack / "levels/L0_smoke/run.yaml"
    settings.write_text(settings.read_text().replace("recording: null", "recording: {enabled: false, criteria: null}"))
    variables_path.write_text(yaml.safe_dump({**variables, **items}, sort_keys=False))
    items_path.unlink()
    with pytest.raises(CompilationError, match="item_profile"):
        compiler.compile(pack, use_cache=False)

    converted = tmp_path / "converted"
    migrate(pack, converted)
    migrate(converted, tmp_path / "twice")
    for path in converted.rglob("*.yaml"):
        assert path.read_bytes() == (tmp_path / "twice" / path.relative_to(converted)).read_bytes()
    migrated = compiler.compile(converted, use_cache=False)
    assert migrated.get_level("L0_smoke").run.envelope.recording is None
    artifact = tmp_path / "world.msgpack"
    migrated.save_to_cache(artifact)
    for universe in (migrated, CompiledUniverse.load_from_cache(artifact)):
        assert universe.variables_hash == expected.variables_hash
        assert universe.items_hash == expected.items_hash
        assert universe.resume_hash_for_level("L0_smoke") == expected.resume_hash_for_level("L0_smoke")
        assert universe.get_level("L0_smoke").vfs_hash == expected.get_level("L0_smoke").vfs_hash
        assert universe.get_level("L0_smoke").observation_schema_hash == expected.get_level("L0_smoke").observation_schema_hash


@pytest.mark.parametrize("description", ["Description, reused", "max(1, tick)", "🌗 {phase: [1, 2]}", "yes"])
def test_hidden_flow_rows_retain_shared_descriptions_in_a_real_pack(tmp_path: Path, description: str) -> None:
    pack = copytree("configs/test/items_smoke", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    path = pack / "variables.yaml"
    data = yaml.safe_load(path.read_text())
    rows = [row for row in data["variables"]["declarations"] if row["id"] == "condition"]
    for row in rows:
        row["semantic_type"] = "custom"
        row["description"] = "shared_text"
    text = yaml.safe_dump(data, default_flow_style=True, sort_keys=False, width=2**31 - 1)
    text = text.replace("shared_text", f"&shared '{description}'", 1).replace("shared_text", "*shared")
    path.write_text(text)
    profiles.migrate(pack)
    compiled = UniverseCompiler().compile(pack, use_cache=False)
    restored = compiled.to_dict()["variables"]["declarations"]
    assert [row["description"] for row in restored if row["id"] == "condition"] == [description] * len(rows)


def test_flow_alias_used_as_a_string_key_keeps_its_type(tmp_path: Path) -> None:
    path = tmp_path / "vars.yml"
    path.write_text(
        "variables: {declarations: [{scope: item, profile: fruit}]}\n"
        "other: {key: &key 'on', details: {*key : {description: &desc 'fruit[1], {fresh}'}, copy: *desc}}\n"
    )
    expected = yaml.safe_load(path.read_text())["other"]
    profiles.migrate(tmp_path)
    assert yaml.safe_load(path.read_text())["other"] == expected


@pytest.mark.parametrize("key_style", ["|-", ">-"])
def test_profile_migration_keeps_explicit_key_line_break(tmp_path: Path, key_style: str) -> None:
    path = tmp_path / "items.yaml"
    path.write_text(f"items:\n  item_types:\n  - id: apple\n    ? {key_style}\n      vfs_profile\n    : food\n")
    profiles.migrate(tmp_path)
    assert yaml.safe_load(path.read_text()) == {"items": {"item_types": [{"id": "apple", "item_profile": "food"}]}}
