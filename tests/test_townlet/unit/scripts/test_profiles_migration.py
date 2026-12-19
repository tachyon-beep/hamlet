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


def _restore_profiles(pack: Path) -> None:
    """Author a schema 4 input with the old shared file layout from the current items_smoke fixture."""
    groups = pack / "groups.yaml"
    roster = yaml.safe_load(groups.read_text())["groups"]["groups"]
    variables_file = pack / "variables.yaml"
    variables = yaml.safe_load(variables_file.read_text())
    items_file = pack / "items.yaml"
    items = yaml.safe_load(items_file.read_text())
    names = {"apple": "food", "medkit": "medical", "coin": "currency"}
    variables["variables"]["item_profiles"] = list(names.values())
    declarations = variables["variables"]["declarations"]
    assert not declarations
    affordances = []
    for group in roster:
        if group["kind"] == "affordance":
            affordances.append({"name": group["name"]})
        for member in group["members"]:
            if member["type"] == "collection":
                items["items"]["max_items_per_agent"] = member["capacity"]
                continue
            declaration = {**member, "scope": group["kind"]}
            if group["kind"] == "item":
                declaration["item_profile"] = names[group["name"]]
            declarations.append(declaration)
    catalog = items["items"]
    for name in ("actions", "projection", "arena_capacity"):
        del catalog[name]
    for item in catalog["item_types"]:
        item["item_profile"] = names[item["id"]]
        programs = item.pop("programs")
        assert programs["take"][:2] == [{"insert": "item", "into": "bag", "slot": None}, {"attach": "item", "to": "target"}]
        assert programs["release"][:2] == [{"discard": "item", "from": "bag"}, {"place": "item", "position": "target"}]
        item["exclusive"] = True
        item["interactions"] = {
            "on_pickup": programs["take"][2:],
            "on_use": programs["use"],
            "on_drop": programs["release"][2:],
            "local_commands": [],
            "inventory_commands": [],
        }
    groups.unlink()
    variables_file.write_text(yaml.safe_dump(variables, sort_keys=False))
    items_file.write_text(yaml.safe_dump(items, sort_keys=False))
    (pack / "environment.yaml").write_text(yaml.safe_dump({"environment": {"version": "1.0", "affordances": affordances}}))


def test_co_located_legacy_pack_migrates_to_the_same_resume_and_observation_identity(tmp_path: Path) -> None:
    pack = copytree("configs/test/items_smoke", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    compiler = UniverseCompiler()
    expected = compiler.compile(pack, use_cache=False)
    _restore_profiles(pack)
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
    with pytest.raises(CompilationError, match="groups|environment|item_profile"):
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
    _restore_profiles(pack)
    path = pack / "variables.yaml"
    data = yaml.safe_load(path.read_text())
    rows = [row for row in data["variables"]["declarations"] if row["id"] == "condition"]
    assert len(rows) == 3
    for row in rows:
        row["semantic_type"] = "custom"
        row["description"] = "shared_text"
    text = yaml.safe_dump(data, default_flow_style=True, sort_keys=False, width=2**31 - 1)
    text = text.replace("shared_text", f"&shared '{description}'", 1).replace("shared_text", "*shared")
    path.write_text(text)
    output = tmp_path / "upgraded"
    migrate(pack, output)
    UniverseCompiler().compile(output, use_cache=False)
    roster = yaml.safe_load((output / "groups.yaml").read_text())["groups"]["groups"]
    restored = [row for group in roster for row in group["members"]]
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


@pytest.mark.parametrize("exclusive", [False, True])
def test_migrated_reference_tracks_the_actor_only_if_authored_exclusive(tmp_path: Path, exclusive: bool) -> None:
    from tests.test_townlet.helpers.manual_episode import start_named_action_episode

    pack = copytree("configs/test/items_smoke", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    _restore_profiles(pack)
    path = pack / "items.yaml"
    authored = yaml.safe_load(path.read_text())
    apple = authored["items"]["item_types"][0]
    assert apple["id"] == "apple"
    apple["exclusive"] = exclusive
    apple["interactions"]["on_use"] = [{"spawn_item": "coin", "quantity": 1, "position": "self"}]
    path.write_text(yaml.safe_dump(authored, sort_keys=False))
    level = pack / "levels/L0_smoke"
    path = level / "arena.yaml"
    arena = yaml.safe_load(path.read_text())
    arena["arena"]["spawn"] = {"type": "fixed", "at": [0, 0]}
    path.write_text(yaml.safe_dump(arena, sort_keys=False))
    (level / "items.yaml").write_text("""items_appearance:
  version: '1.0'
  items:
  - item_type: apple
    max_total: 1
    when: null
    spawn_count: 1
    placement: {mode: fixed, fixed_positions: [[0, 0]]}
    schedule: null
""")

    converted = tmp_path / "converted"
    migrate(pack, converted)
    universe = UniverseCompiler().compile(converted, use_cache=False, write_cache=False)
    env, act = start_named_action_episode(CompiledUniverse.from_dict(universe.to_dict()), level="L0_smoke", worlds=("w",))
    (item,) = env.item_manager.items_in_world(0)
    assert env.get_action_masks()[0, env.action_ids["GET"]]
    act("GET")
    assert not env.get_action_masks()[0, env.action_ids["GET"]]
    moved = act("RIGHT")
    assert env.positions[0].tolist() == [1, 0]
    assert env.item_manager.collections.get(0, "bag", 0, owner=None) is item
    assert env.item_manager.is_placed(item) == (not exclusive)
    layout = env.token_spec.compact_layout().get_type("item")
    row = moved.observations[0, layout.start : layout.end].view(layout.capacity, layout.compact_row_width)[item.vfs_index]
    assert row[layout.dynamic_features.index("presence")] == 1
    assert row[layout.dynamic_features.index("position_0")] == (0.25 if exclusive else 0.0)
    assert row[layout.dynamic_features.index("egocentric_0")] == (0.0 if exclusive else -0.25)
    assert row[layout.dynamic_features.index("owner_slot_applicable")] == 1
    act("USE_SLOT_0")
    (coin,) = (entry for entry in env.item_manager.items_in_world(0) if entry.item_type == "coin")
    assert list(coin.position) == ([1, 0] if exclusive else [0, 0])
    act("DROP_SLOT_0")
    assert env.item_manager.collections.get(0, "bag", 0, owner=None) is None
    assert list(item.position) == ([1, 0] if exclusive else [0, 0])
    assert bool(env.get_action_masks()[0, env.action_ids["GET"]]) == exclusive


def test_legacy_spawn_in_a_custom_action_creates_an_item_after_migration(tmp_path: Path) -> None:
    from tests.test_townlet.helpers.manual_episode import start_named_action_episode

    pack = copytree("configs/test/items_smoke", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    _restore_profiles(pack)
    path = pack / "actions.yaml"
    authored = yaml.safe_load(path.read_text())
    command = {"spawn_item": "coin", "position": "target", "quantity": 1}
    authored["actions"]["custom_actions"][0]["commands"] = [command]
    path.write_text(yaml.safe_dump(authored, sort_keys=False))

    converted = tmp_path / "converted"
    migrate(pack, converted)
    actions = yaml.safe_load((converted / path.name).read_text())["actions"]["custom_actions"]
    assert actions[0]["commands"] == [{**command, "do": []}]
    universe = UniverseCompiler().compile(converted, use_cache=False, write_cache=False)
    env, act = start_named_action_episode(CompiledUniverse.from_dict(universe.to_dict()), level="L0_smoke", worlds=("w",))
    assert all(item.item_type != "coin" for item in env.item_manager.items_in_world(0))
    act("WAIT")
    (coin,) = (item for item in env.item_manager.items_in_world(0) if item.item_type == "coin")
    assert list(coin.position) == env.positions[0].tolist()
    assert env.item_manager.is_placed(coin)
    assert env.item_manager.collections.get(0, "bag", 0, owner=None) is None
