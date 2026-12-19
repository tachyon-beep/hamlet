"""Migrate the schema-4 item vocabulary into explicit selectors and per-type programs."""

from pathlib import Path

import pytest
import yaml

from scripts.migration_0_2_1 import migrate, migrate_4_to_5
from townlet.config.items_config import ObjectAction


def _legacy(root: Path, slots=2, ground=3):
    path = root / "old"
    (path / "levels/one").mkdir(parents=True)
    (path / "catalog.yaml").write_text(f"""environment: {{version: '1.0', affordances: []}}
variables: {{version: '1.0', traits: {{}}, item_profiles: [fixed, loose], declarations: []}}
items:
  version: "1.0"
  max_items_per_agent: {slots}
  max_items_in_world: {ground}
  item_types:
  - id: toy
    item_profile: loose
    exclusive: true
    description: "Keep inventory_items literal here"
    interactions:
      on_pickup:
      - {{modify: cash, value: "cash + 1"}}  # keep hook note
      on_use: [{{modify: item.count, value: 'loose.count - 1'}}]
      on_drop: [{{modify: cash, value: "cash - 1"}}]
      local_commands:
      - name: play
        effects:
        - {{modify: mood, value: "mood + 1"}}  # keep verb note
      inventory_commands:
      - name: play
        description: Play with this toy
        effects: [{{modify: mood, value: "mood + 2"}}]
  - id: post
    item_profile: fixed
    exclusive: false
    interactions:
      on_pickup: []
      on_use: []
      on_drop: []
      local_commands: []
      inventory_commands: []
""")
    return path


def _catalog(path):
    return yaml.safe_load((path / "catalog.yaml").read_text())["items"]


def _ground(name, run, where="true"):
    return {"name": name, "description": None, "source": {"type": "ground", "at": "here"}, "where": where, "run": run}


def _held(name, run, slot, description=None):
    return {
        "name": name,
        "description": description,
        "source": {"type": "collection", "path": "bag", "slot": slot},
        "where": "true",
        "run": run,
    }


@pytest.mark.parametrize("convert", [migrate_4_to_5, migrate])
def test_vocabulary_and_effect_order_in_both_migrations(tmp_path, convert):
    source = _legacy(tmp_path)
    dest = tmp_path / "new"
    convert(source, dest)
    catalog = _catalog(dest)
    assert catalog["arena_capacity"] == 5 and catalog["max_items_in_world"] == 3
    assert catalog["projection"] == "bag"
    assert catalog["actions"] == [
        _ground("GET", "take", "count(bag) < capacity(bag) and not contains(bag, item)"),
        _held("USE_SLOT_0", "use", 0),
        _held("DROP_SLOT_0", "release", 0),
        _held("USE_SLOT_1", "use", 1),
        _held("DROP_SLOT_1", "release", 1),
        _ground("ITEM_LOCAL_TOY_PLAY", "ITEM_LOCAL_TOY_PLAY"),
        _held("ITEM_INVENTORY_TOY_PLAY", "ITEM_INVENTORY_TOY_PLAY", None, "Play with this toy"),
    ]
    toy, post = catalog["item_types"]
    for row in toy, post:
        assert not {"item_profile", "exclusive", "interactions"} & row.keys()
    assert toy["programs"] == {
        "take": [
            {"insert": "item", "into": "bag", "slot": None},
            {"attach": "item", "to": "target"},
            {"modify": "cash", "value": "cash + 1"},
        ],
        "use": [{"modify": "item.count", "value": "toy.count - 1"}],
        "release": [{"discard": "item", "from": "bag"}, {"place": "item", "position": "target"}, {"modify": "cash", "value": "cash - 1"}],
        "ITEM_LOCAL_TOY_PLAY": [{"modify": "mood", "value": "mood + 1"}],
        "ITEM_INVENTORY_TOY_PLAY": [{"modify": "mood", "value": "mood + 2"}],
    }
    assert post["programs"] == {
        "take": [{"insert": "item", "into": "bag", "slot": None}],
        "use": [],
        "release": [{"discard": "item", "from": "bag"}],
    }
    assert toy["description"] == "Keep inventory_items literal here"
    rendered = (dest / "catalog.yaml").read_text()
    assert "# keep hook note" in rendered and "# keep verb note" in rendered
    again = tmp_path / "again"
    convert(dest, again)
    assert (again / "catalog.yaml").read_bytes() == (dest / "catalog.yaml").read_bytes()


@pytest.mark.parametrize(("slots", "ground", "projection"), [(0, 4, None), (2, 0, "bag")])
def test_inactive_inventory_keeps_dormant_commands_and_no_synthetic_vocabulary(tmp_path, slots, ground, projection):
    source = _legacy(tmp_path, slots=slots, ground=ground)
    dest = tmp_path / "new"
    migrate_4_to_5(source, dest)
    catalog = _catalog(dest)
    assert catalog["projection"] == projection
    assert catalog["arena_capacity"] == slots + ground
    assert catalog["actions"] == []
    toy = catalog["item_types"][0]
    assert toy["programs"]["use"] == [{"modify": "item.count", "value": "toy.count - 1"}]
    assert toy["programs"]["ITEM_INVENTORY_TOY_PLAY"] == [{"modify": "mood", "value": "mood + 2"}]
    if not slots:
        assert toy["programs"]["take"] == [{"modify": "cash", "value": "cash + 1"}]
        assert toy["programs"]["release"] == [{"modify": "cash", "value": "cash - 1"}]


def test_converts_only_for_each_operands_in_pack_and_level_commands(tmp_path):
    source = _legacy(tmp_path)
    level = source / "levels/one/commands.yml"
    level.write_bytes(b"""effects:
  effect_definitions:
  - description: inventory_items
    on_tick:
    - for_each: 'inventory_items'
      do: [{if: 'true', then: [{for_each: inventory_items, do: []}], else: []}]
    - {for_each: all_agents, do: []}
    - {modify: counter, value: inventory_items}
""".replace(b"\n", b"\r\n"))
    dest = tmp_path / "new"
    migrate_4_to_5(source, dest)
    data = (dest / "levels/one/commands.yml").read_bytes()
    assert b"\n" not in data.replace(b"\r\n", b"")
    effect = yaml.safe_load(data)["effects"]["effect_definitions"][0]
    one, two, three = effect["on_tick"]
    assert one["for_each"] == "bag" and one["do"][0]["then"][0]["for_each"] == "bag"
    assert two["for_each"] == "all_agents"
    assert effect["description"] == three["value"] == "inventory_items"


def test_migrates_existing_single_bag_group_declaration(tmp_path):
    initial = _intermediate(tmp_path)
    new = tmp_path / "new"
    migrate_4_to_5(initial, new)
    assert _catalog(new)["arena_capacity"] == 5
    assert _catalog(new)["projection"] == "bag"
    assert [a["name"] for a in _catalog(new)["actions"]] == [
        "GET",
        "USE_SLOT_0",
        "DROP_SLOT_0",
        "USE_SLOT_1",
        "DROP_SLOT_1",
        "ITEM_LOCAL_TOY_PLAY",
        "ITEM_INVENTORY_TOY_PLAY",
    ]


@pytest.mark.parametrize(
    ("old", "new", "why"),
    [
        ("    exclusive: false", "    exclusive: false\n    programs: {}", "programs"),
        ("  max_items_in_world: 3", "  max_items_in_world: 3\n  actions: []", "actions"),
        ("    exclusive: true", "    exclusive: null", "exclusive"),
        ("      on_drop: []", "      on_drop: []\n      on_break: []", "on_break"),
        ("  max_items_per_agent: 2", "  max_items_per_agent: 257", "capacity"),
    ],
)
def test_ambiguous_or_unrepresentable_item_behavior_refuses_publication(tmp_path, old, new, why):
    source = _legacy(tmp_path)
    path = source / "catalog.yaml"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError, match=why):
        migrate_4_to_5(source, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def _intermediate(tmp_path: Path) -> Path:
    old_root = _legacy(tmp_path)
    root = tmp_path / "single-bag"
    migrate_4_to_5(old_root, root)
    old = _catalog(old_root)
    old.pop("max_items_per_agent")
    for row in old["item_types"]:
        row.pop("item_profile")
    old["item_types"][0]["interactions"]["on_use"][0]["value"] = "toy.count - 1"
    root.joinpath("catalog.yaml").write_text(yaml.safe_dump({"items": old}, sort_keys=False))
    return root


def test_restricted_bag_only_exposes_get_for_accepted_providers(tmp_path):
    root = _intermediate(tmp_path)
    groups = root / "groups.yaml"
    groups.write_text(groups.read_text().replace("holds: [toy, post]", "holds: [toy]"))
    target = tmp_path / "out"
    migrate_4_to_5(root, target)
    toy, post = _catalog(target)["item_types"]
    assert "take" in toy["programs"]
    assert "take" not in post["programs"]
    assert post["programs"]["pickup"] == []


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ("holds: [toy, post]", "holds: [post]", "ITEM_INVENTORY_TOY_PLAY"),
        ("id: bag,", "id: storage,", "projection"),
        ("holds: [toy, post]", "holds: [toy, missing]", "bag.holds"),
    ],
)
def test_cannot_guess_an_old_bag_or_lose_an_inaccessible_custom_verb(tmp_path, before, after, message):
    root = _intermediate(tmp_path)
    groups = root / "groups.yaml"
    assert before in groups.read_text()
    groups.write_text(groups.read_text().replace(before, after))
    with pytest.raises(ValueError, match=message):
        migrate_4_to_5(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_old_inventory_loop_with_no_agent_collection_is_unrepresentable(tmp_path):
    root = _legacy(tmp_path, slots=0)
    (root / "levels/one/commands.yaml").write_text("effects: {effect_definitions: [{on_tick: [{for_each: inventory_items, do: []}]}]}\n")
    with pytest.raises(ValueError, match="inventory_items"):
        migrate_4_to_5(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_unused_word_bag_is_available_for_groups_and_variables_without_a_collection(tmp_path):
    root = _legacy(tmp_path, slots=0)
    file = root / "catalog.yaml"
    file.write_text(file.read_text().replace("declarations: []", "declarations: [{id: bag, scope: agent}]").replace("id: post", "id: bag"))
    target = tmp_path / "out"
    migrate_4_to_5(root, target)
    groups = yaml.safe_load((target / "groups.yaml").read_text())["groups"]["groups"]
    assert groups[0]["members"] == [{"id": "bag"}]
    assert groups[1]["name"] == "bag"


def test_hook_snapshots_and_crlf_survive_a_shared_yaml_anchor(tmp_path):
    root = _legacy(tmp_path)
    file = root / "catalog.yaml"
    before = file.read_text().replace("on_pickup:\n      -", "on_pickup: &gain\n      -", 1)
    before = before.replace("on_pickup: []", "on_pickup: *gain")
    file.write_bytes(before.replace("\n", "\r\n").encode())
    target = tmp_path / "out"
    migrate_4_to_5(root, target)
    data = (target / "catalog.yaml").read_bytes()
    assert b"\n" not in data.replace(b"\r\n", b"")
    toy, post = _catalog(target)["item_types"]
    for item in (toy, post):
        assert item["programs"]["take"][-1] == {"modify": "cash", "value": "cash + 1"}
    assert b"# keep hook note" in data


def test_uppercase_action_collisions_refuse_without_dropping_either_effect(tmp_path):
    root = _legacy(tmp_path)
    file = root / "catalog.yaml"
    data = yaml.safe_load(file.read_text())
    commands = data["items"]["item_types"][0]["interactions"]["local_commands"]
    commands.append({"name": "PLAY", "effects": [{"modify": "mood", "value": "0.25"}]})
    file.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="ITEM_LOCAL_TOY_PLAY"):
        migrate_4_to_5(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_new_fields_keep_version_first_and_original_comments_beside_their_hook(tmp_path):
    source = _legacy(tmp_path)
    path = source / "catalog.yaml"
    path.write_text(path.read_text().replace("      on_drop: [", "      # Refund only on release\n      on_drop: ["))
    target = tmp_path / "out"
    migrate_4_to_5(source, target)
    text = (target / "catalog.yaml").read_text()
    assert next(iter(_catalog(target))) == "version"
    assert text.index("use:") < text.index("# Refund only on release") < text.index("release:")


def test_a_loop_cannot_silently_keep_the_retired_selector_when_there_is_no_catalog(tmp_path):
    root = _legacy(tmp_path, slots=0)
    source = root / "catalog.yaml"
    text = source.read_text().split("items:\n")[0]
    source.write_text(text + "effects: {effect_definitions: [{on_tick: [{for_each: inventory_items, do: []}]}]}\n")
    with pytest.raises(ValueError, match="inventory_items"):
        migrate_4_to_5(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_aliased_loop_and_literal_stay_independent(tmp_path):
    root = _legacy(tmp_path)
    level = root / "levels/one/commands.yaml"
    level.write_text("""effects:
  effect_definitions:
  - description: &old inventory_items
    on_tick:
    - for_each: *old
      do: []
""")
    target = tmp_path / "out"
    migrate_4_to_5(root, target)
    effect = yaml.safe_load((target / "levels/one/commands.yaml").read_text())["effects"]["effect_definitions"][0]
    assert effect["description"] == "inventory_items"
    assert effect["on_tick"][0]["for_each"] == "bag"


@pytest.mark.parametrize("convert", [migrate_4_to_5, migrate])
def test_a_group_and_a_qualified_member_can_share_the_generated_collection_name(tmp_path, convert):
    root = _legacy(tmp_path)
    source = root / "catalog.yaml"
    source.write_text(
        source.read_text()
        .replace("declarations: []", "declarations: [{id: bag, scope: item, item_profile: fixed, expression: null}]")
        .replace("id: post", "id: bag")
    )
    target = tmp_path / "out"
    convert(root, target)
    agent, bag, _ = yaml.safe_load((target / "groups.yaml").read_text())["groups"]["groups"]
    assert agent["members"] == [{"id": "bag", "type": "collection", "capacity": 2, "holds": ["toy", "bag"]}]
    assert bag["name"] == "bag"
    assert bag["members"] == [{"id": "bag", "expression": None}]


@pytest.mark.parametrize("owner", ["agent", "affordance", "world"])
@pytest.mark.parametrize("has_bag", [True, False])
def test_an_existing_bag_variable_conflicts_only_when_the_member_exists(tmp_path, owner, has_bag):
    root = _intermediate(tmp_path)
    path = root / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    groups = doc["groups"]["groups"]
    if not has_bag:
        groups[0]["members"].clear()
    variable = {"id": "bag", "type": "scalar"}
    if owner == "world":
        (root / "world.yaml").write_text("variables: {version: '1.0', traits: {}, declarations: [{id: bag, type: scalar}]}\n")
    elif owner == "agent":
        groups[0]["members"].append(variable)
    else:
        groups.append({"name": "shelf", "kind": "affordance", "capacity": 1, "identity": "observed", "members": [variable]})
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    target = tmp_path / "out"
    if has_bag:
        with pytest.raises(ValueError, match="bag"):
            migrate_4_to_5(root, target)
        assert not target.exists()
    else:
        migrate_4_to_5(root, target)
        assert _catalog(target)["projection"] is None


def test_an_explicit_unplace_program_survives_repeated_migration(tmp_path):
    author = tmp_path / "author"
    migrate_4_to_5(_legacy(tmp_path), author)
    path = author / "catalog.yaml"
    catalog = _catalog(author)
    toy = catalog["item_types"][0]
    assert toy["programs"]["take"][1] == {"attach": "item", "to": "target"}
    toy["programs"]["take"][1] = {"unplace": "item"}
    path.write_text(yaml.safe_dump({"items": catalog}, sort_keys=False))
    target = tmp_path / "out"
    migrate_4_to_5(author, target)
    assert _catalog(target) == catalog


@pytest.mark.parametrize("convert", [migrate_4_to_5, migrate])
def test_spawn_success_bodies_follow_real_command_lists_across_fragments(tmp_path, convert):
    root = _legacy(tmp_path)
    path = root / "catalog.yaml"
    path.write_text(
        path.read_text()
        .replace('{modify: cash, value: "cash + 1"}', "{spawn_item: toy, quantity: 1, position: target}")
        .replace('{modify: mood, value: "mood + 2"}', "{spawn_item: post, quantity: 2, position: self}")
    )
    path = root / "levels/one/pipelines.yml"
    untouched = """---
notes: {spawn_item: toy, quantity: 3, position: self}
"""
    source = """actions:
  custom_actions:
  - name: assemble
    commands:
    - if: 'true'
      then:
      - spawn_item: toy # retain kind
        position: self
        quantity: 1  # retain quantity
      else: [{spawn_item: post, position: self, quantity: 2,}]
    - {sample: uniform, params: {spawn_item: 2}, store_in: amount}
---
effects:
  effect_definitions:
  - on_tick:
    - for_each: all_agents
      do:
      - delay: '2'
        do: [{spawn_item: toy, position: self, quantity: 1}]
  - on_spawn:
    - switch: id
      cases:
      - when: '1'
        do: [{spawn_item: post, position: self, quantity: 2}]
      default:
      - parallel: [{spawn_item: post, position: self, quantity: 1}]
---
affordances:
  affordances:
  - interactions:
      per_tick: [{spawn_item: toy, position: self, quantity: 1}]
""" + untouched
    path.write_bytes(source.replace("\n", "\r\n").encode())
    target = tmp_path / "out"
    convert(root, target)
    programs = _catalog(target)["item_types"][0]["programs"]
    assert programs["take"][-1]["do"] == []
    assert programs["ITEM_INVENTORY_TOY_PLAY"][0]["do"] == []
    result = (target / path.relative_to(root)).read_bytes()
    assert b"\n" not in result.replace(b"\r\n", b"")
    assert b"# retain kind" in result and b"# retain quantity" in result
    assert result.endswith(untouched.replace("\n", "\r\n").encode())
    actions, effects, affordances, notes = yaml.safe_load_all(result)
    conditional, sample = actions["actions"]["custom_actions"][0]["commands"]
    assert conditional["then"][0]["do"] == conditional["else"][0]["do"] == []
    assert sample["params"] == {"spawn_item": 2}
    tick, spawn = effects["effects"]["effect_definitions"]
    assert tick["on_tick"][0]["do"][0]["do"][0]["do"] == []
    switch = spawn["on_spawn"][0]
    assert switch["cases"][0]["do"][0]["do"] == switch["default"][0]["parallel"][0]["do"] == []
    assert affordances["affordances"]["affordances"][0]["interactions"]["per_tick"][0]["do"] == []
    assert "do" not in notes["notes"]
    again = tmp_path / "again"
    convert(target, again)
    assert (again / path.relative_to(root)).read_bytes() == result


def test_spawn_alias_as_a_command_does_not_mutate_its_literal_or_a_success_body(tmp_path):
    current = tmp_path / "groups"
    migrate_4_to_5(_legacy(tmp_path), current)
    path = current / "catalog.yaml"
    path.write_text("""metadata: &example {spawn_item: toy, quantity: 1, position: target}
items:
  version: '1.0'
  arena_capacity: 5
  max_items_in_world: 3
  projection: bag
  actions: []
  item_types:
  - id: toy
    programs:
      spawn_item:
      - *example
      - spawn_item: toy
        position: self
        quantity: 3
        do:
        - {modify: item.count, value: '1.0'}
        - {spawn_item: post, quantity: 1, position: target}
""")
    target = tmp_path / "out"
    migrate_4_to_5(current, target)
    doc = yaml.safe_load((target / "catalog.yaml").read_text())
    assert "do" not in doc["metadata"]
    first, second = doc["items"]["item_types"][0]["programs"]["spawn_item"]
    assert first == {**doc["metadata"], "do": []}
    assert second["do"] == [
        {"modify": "item.count", "value": "1.0"},
        {"spawn_item": "post", "quantity": 1, "position": "target", "do": []},
    ]


@pytest.mark.parametrize("convert", [migrate_4_to_5, migrate])
def test_shared_pickup_warning_names_only_affected_types_and_explains_placement(tmp_path, caplog, convert):
    source = tmp_path / "collection"
    source.mkdir()
    _legacy(source)
    out = tmp_path / "out"
    convert(source, out)
    (message,) = [m for m in caplog.messages if "shared pickup" in m]
    assert message.startswith("old:") and "'post'" in message and "'toy'" not in message
    assert "GET skips" in message
    for option in ("ground", "self", "random", "position: target", "attach: item, to: target", "place: item, position: target"):
        assert option in message
    caplog.clear()
    convert(out, tmp_path / "twice")
    assert not any("shared pickup" in m for m in caplog.messages)


@pytest.mark.parametrize("slots,ground", [(0, 3), (2, 0)])
def test_inactive_shared_pickup_does_not_warn(tmp_path, caplog, slots, ground):
    source = _legacy(tmp_path, slots=slots, ground=ground)
    migrate_4_to_5(source, tmp_path / "out")
    assert not any("shared pickup" in m for m in caplog.messages)


def test_existing_bag_warns_only_for_admitted_shared_types(tmp_path, caplog):
    source = _intermediate(tmp_path)
    path = source / "catalog.yaml"
    path.write_text(path.read_text().replace("exclusive: true", "exclusive: false"))
    groups = source / "groups.yaml"
    groups.write_text(groups.read_text().replace("holds: [toy, post]", "holds: [toy]"))
    caplog.clear()
    migrate_4_to_5(source, tmp_path / "out")
    (message,) = [m for m in caplog.messages if "shared pickup" in m]
    assert "'toy'" in message and "'post'" not in message


@pytest.mark.parametrize("convert", [migrate_4_to_5, migrate])
def test_non_ascii_verbs_keep_public_names_and_distinct_runnable_programs(tmp_path, convert):
    root = _legacy(tmp_path)
    path = root / "catalog.yaml"
    doc = yaml.safe_load(path.read_text())
    hooks = doc["items"]["item_types"][0]["interactions"]
    hooks["local_commands"] = [
        {"name": name, "effects": [{"modify": "mood", "value": value}]}
        for name, value in [("É", "0.1"), ("_U00C9_", "0.2"), ("遊ぶ", "0.3")]
    ]
    hooks["inventory_commands"][0]["name"] = "déjeuner"
    path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    target = tmp_path / "out"
    convert(root, target)
    catalog = _catalog(target)
    actions = [ObjectAction.model_validate(row) for row in catalog["actions"][5:]]
    assert [a.name for a in actions] == ["ITEM_LOCAL_TOY_É", "ITEM_LOCAL_TOY__U00C9_", "ITEM_LOCAL_TOY_遊ぶ", "ITEM_INVENTORY_TOY_DÉJEUNER"]
    programs = catalog["item_types"][0]["programs"]
    assert [programs[a.run] for a in actions] == [verb["effects"] for verb in hooks["local_commands"] + hooks["inventory_commands"]]
    convert(root, tmp_path / "repeat")
    assert _catalog(tmp_path / "repeat") == catalog


@pytest.mark.parametrize("convert", [migrate_4_to_5, migrate])
@pytest.mark.parametrize("name", ["bag", "count", "capacity", "contains", "located", "occupied", "placed"])
def test_migration_refuses_let_names_claimed_by_new_bindings(tmp_path, convert, name):
    root = _legacy(tmp_path)
    path = root / "levels/one/commands.yaml"
    path.write_text(f"""effects:
  effect_definitions:
  - on_tick:
    - if: 'true'
      then:
      - {{let: {name}, value: '1.0'}}
      - {{modify: cash, value: '{name}'}}
      else: []
""")
    with pytest.raises(ValueError, match=rf"commands.yaml:6.*let.*{name}"):
        convert(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("convert", [migrate_4_to_5, migrate])
@pytest.mark.parametrize("name", ["bag", "capacity"])
def test_intermediate_catalog_refuses_let_colliding_with_collection_names(tmp_path, convert, name):
    root = _intermediate(tmp_path)
    path = root / "catalog.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["items"]["item_types"][0]["interactions"]["inventory_commands"][0]["effects"] = [{"let": name, "value": "0.5"}]
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(ValueError, match=rf"catalog.yaml:.*let.*{name}"):
        convert(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("convert", [migrate_4_to_5, migrate])
def test_only_real_let_bindings_conflict_and_bag_stays_available_without_slots(tmp_path, convert):
    root = _legacy(tmp_path, slots=0)
    path = root / "levels/one/commands.yaml"
    path.write_text("""actions:
  custom_actions:
  - source_affordance: null
    writes: []
    commands:
    - {let: bag, value: '1.0'}
    - {sample: uniform, params: {let: count}, store_in: cash}
---
metadata: {let: occupied}
""")
    target = tmp_path / "out"
    convert(root, target)
    assert (target / "levels/one/commands.yaml").read_text() == path.read_text()


@pytest.mark.parametrize("convert", [migrate_4_to_5, migrate])
@pytest.mark.parametrize("owner", ["agent", "world", "item"])
def test_grouped_packs_reserve_new_functions_only_for_bare_variables(tmp_path, convert, owner):
    root = _intermediate(tmp_path)
    groups = root / "groups.yaml"
    doc = yaml.safe_load(groups.read_text())
    if owner == "world":
        # A world without an item catalog also receives the new expression functions.
        (root / "catalog.yaml").write_text("variables: {version: '1.0', traits: {}, declarations: [{id: capacity, type: scalar}]}\n")
        agent = doc["groups"]["groups"][0]
        agent["members"].clear()
        doc["groups"]["groups"] = [agent]
    else:
        group = next(row for row in doc["groups"]["groups"] if row["kind"] == owner)
        group["members"].append({"id": "capacity", "type": "scalar"})
    groups.write_text(yaml.safe_dump(doc, sort_keys=False))
    target = tmp_path / "out"
    if owner == "item":
        convert(root, target)
        assert yaml.safe_load((target / "groups.yaml").read_text()) == doc
    else:
        with pytest.raises(ValueError, match=r"capacity.*reserved"):
            convert(root, target)
        assert not target.exists()
