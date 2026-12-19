"""Schema 4 to 5 moves declarations while preserving the author's other families."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts import migration_0_2_1 as migration


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    root = tmp_path / "old" / "nested" / "pack"
    level = root / "levels" / "one"
    level.mkdir(parents=True)
    (root / "shared.yml").write_text("""# keep pack note
experiment: {experiment_name: toy}
environment: {version: "1.0", affordances: [{name: BED}, {name: OVEN}]}
variables:
  version: '1.0'
  item_profiles: [meal, unused]
  traits:
    important: [energy, day, meal:servings, amount]
  declarations:
  # keep member note
  - id: energy # this is private
    scope: agent
    expression: 'meal.servings + item.servings'
    description: 'meal.servings'
  - {id: day, scope: global, expression: null}
  - id: amount
    scope: affordance
    initial_value: {BED: 1.5, OVEN: 2.25}
  - id: servings
    scope: item
    item_profile: meal
    expression: null
---
brain: {encoder: {type: token_set, slot_identity: learned}}  # keep brain note
""")
    (root / "carry.yaml").write_text("""items:
  version: '1.0'
  max_items_per_agent: 2
  max_items_in_world: 4
  item_types:
  - id: lunchbox
    item_profile: meal
    description: 'meal.servings matters'
    exclusive: true
    interactions:
      inventory_commands: []
      local_commands: []
      on_pickup: []
      on_drop: []
      on_use:
      - {if: 'meal.servings > 0 and completed("meal.servings")', then: []}  # keep my layout
effects:
  effect_definitions: [{id: hungry, scope: agent}]
""")
    (level / "everything.yaml").write_text("""level: {enabled_affordances: [BED, OVEN]}
brain:
  encoder:
    type: token_set
    slot_identity: none
rules:
  rules:
  - when: meal.servings > 0
    writes: [{expression: 'where(meal.servings > 1, 0, item.servings)'}]
""")
    return root


def snapshot(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_dedicated_command_finds_families_by_key_preserves_names_and_layout_and_is_idempotent(pack, tmp_path):
    original = snapshot(pack)
    output = tmp_path / "new"
    result = subprocess.run(
        [sys.executable, "-m", "scripts.migration_0_2_1", "--from-schema", "4", str(tmp_path / "old"), str(output)],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "unused" in result.stderr and "nested/pack" in result.stderr
    assert snapshot(pack) == original
    new = output / "nested/pack"
    source = (new / "shared.yml").read_text()
    first, second = yaml.safe_load_all(source)
    assert first == {
        "experiment": {"experiment_name": "toy"},
        "variables": {"version": "1.0", "traits": {"important": ["day"]}, "declarations": [{"id": "day", "expression": None}]},
    }
    assert second["brain"]["encoder"] == {"type": "token_set", "slot_identity": "learned", "item_join": "coordinates"}
    assert "# keep pack note" in source and "# keep brain note" in source
    assert "- {id: day, expression: null}" in source
    group_text = (new / "groups.yaml").read_text()
    assert "# keep member note" in group_text and "id: energy # this is private" in group_text
    schema = yaml.safe_load(group_text)["groups"]
    assert schema["version"] == "1.0" and schema["traits"] == {}
    assert schema["member_traits"] == {"important": ["agent:energy", "lunchbox:servings", "BED:amount", "OVEN:amount"]}
    agent, lunchbox, bed, oven = schema["groups"]
    assert agent == {
        "name": "agent",
        "kind": "agent",
        "capacity": 1,
        "identity": "observed",
        "members": [
            {"id": "energy", "expression": "lunchbox.servings + item.servings", "description": "meal.servings"},
            {"id": "bag", "type": "collection", "holds": ["lunchbox"], "capacity": 2},
        ],
    }
    assert lunchbox == {
        "name": "lunchbox",
        "kind": "item",
        "capacity": 6,
        "identity": "interchangeable",
        "members": [{"id": "servings", "expression": None}],
    }
    for group, name, value in ((bed, "BED", 1.5), (oven, "OVEN", 2.25)):
        assert group == {
            "name": name,
            "kind": "affordance",
            "capacity": 1,
            "identity": "observed",
            "members": [{"id": "amount", "initial_value": value}],
        }
    carry = (new / "carry.yaml").read_text()
    assert "if: 'lunchbox.servings > 0 and completed(\"meal.servings\")', then: []}  # keep my layout" in carry
    items = yaml.safe_load(carry)
    assert "max_items_per_agent" not in items["items"]
    assert items["items"]["max_items_in_world"] == 4
    assert "item_profile" not in items["items"]["item_types"][0]
    assert items["items"]["item_types"][0]["description"] == "meal.servings matters"
    assert items["effects"]["effect_definitions"][0]["scope"] == "agent"
    local = yaml.safe_load((new / "levels/one/everything.yaml").read_text())
    assert local["brain"]["encoder"]["item_join"] == "coordinates"
    rule = local["rules"]["rules"][0]
    assert rule["when"] == "lunchbox.servings > 0"
    assert rule["writes"][0]["expression"] == "where(lunchbox.servings > 1, 0, item.servings)"
    migration.migrate_4_to_5(output, tmp_path / "again")
    assert snapshot(output) == snapshot(tmp_path / "again")


def test_empty_environment_is_removed_and_flat_brain_is_unchanged(tmp_path):
    root = tmp_path / "flat"
    (root / "levels/L").mkdir(parents=True)
    (root / "registry.yml").write_text('# registry note\nenvironment: {version: "1.0", affordances: []}\n')
    (root / "misc.yml").write_text(
        "{variables: {version: '1.0', item_profiles: [], traits: {}, declarations: [{id: energy, scope: agent}]}, "
        "brain: {encoder: {type: flat_mlp}}}\n"
    )
    output = tmp_path / "out"
    migration.migrate_4_to_5(root, output)
    assert not (output / "registry.yml").exists()
    assert "# registry note" in (output / "groups.yaml").read_text()
    content = yaml.safe_load((output / "misc.yml").read_text())
    assert content["brain"] == {"encoder": {"type": "flat_mlp"}}
    assert content["variables"] == {"version": "1.0", "traits": {}, "declarations": []}
    assert yaml.safe_load((output / "groups.yaml").read_text())["groups"]["groups"][0]["members"] == [{"id": "energy"}]


def test_shared_cli_upgrades_legacy_profile_names_and_zero_bag_on_a_flow_list(tmp_path):
    root = tmp_path / "old"
    (root / "levels/L").mkdir(parents=True)
    (root / "root.yaml").write_text("""environment: {version: '1.0', affordances: []}
variables:
  version: '1.0'
  item_profiles: [cell]
  traits: {}
  declarations: [{id: charge, scope: item, profile: cell}]
items: {version: '1.0', max_items_per_agent: 0, max_items_in_world: 2, item_types: [
  {id: battery, vfs_profile: cell, exclusive: true, interactions: {}}]}
""")
    output = tmp_path / "out"
    migration.migrate(root, output)
    agent, battery = yaml.safe_load((output / "groups.yaml").read_text())["groups"]["groups"]
    assert agent["members"] == []
    assert battery["members"] == [{"id": "charge", "expression": None}]
    assert battery["capacity"] == 2
    assert yaml.safe_load((output / "root.yaml").read_text())["variables"]["declarations"] == []


@pytest.mark.parametrize(
    ("file", "before", "after", "message"),
    [
        ("carry.yaml", "  - id: lunchbox", "  - {id: tin, item_profile: meal}\n  - id: lunchbox", "own roster"),
        ("shared.yml", "id: energy", "id: bag", "bag"),
        ("shared.yml", "BED: 1.5, OVEN: 2.25", "BED: 1.5", "OVEN"),
        ("shared.yml", "scope: agent", "scope: unknown", "scope"),
        ("carry.yaml", "item_profile: meal", "item_profile: other", "other"),
        ("carry.yaml", "id: lunchbox", "id: OVEN", "OVEN"),
        ("carry.yaml", "id: lunchbox", "id: contains", "reserved"),
        ("shared.yml", "name: BED", "name: count", "reserved"),
        ("shared.yml", "name: BED", "name: self", "reserved"),
        ("shared.yml", "energy, day", "energy, who", "who"),
        ("shared.yml", "item_profiles: [meal, unused]", "item_profiles: [meal, meal]", "duplicate"),
    ],
)
def test_migration_refuses_ambiguous_evidence_without_publishing_any_copy(pack, tmp_path, file, before, after, message):
    source = pack / file
    source.write_text(source.read_text().replace(before, after))
    original = snapshot(pack)
    with pytest.raises(ValueError, match=message):
        migration.migrate_4_to_5(pack, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()
    assert snapshot(pack) == original


def test_unallocated_affordance_uses_the_old_bounded_padding_value(pack, tmp_path):
    level = pack / "levels/one/everything.yaml"
    level.write_text(level.read_text().replace("[BED, OVEN]", "[BED]"))
    source = pack / "shared.yml"
    source.write_text(
        source.read_text().replace("initial_value: {BED: 1.5, OVEN: 2.25}", "bounds: [0.3, 3.0]\n    initial_value: {BED: 1.5}")
    )
    output = tmp_path / "new"
    migration.migrate_4_to_5(pack, output)
    _, _, bed, oven = yaml.safe_load((output / "groups.yaml").read_text())["groups"]["groups"]
    assert bed["members"][0]["initial_value"] == 1.5
    assert oven["members"][0]["initial_value"] == 0.3


def test_aliases_crlf_and_inline_notes_survive_relocation(pack, tmp_path):
    source = pack / "shared.yml"
    text = source.read_text()
    text = text.replace("affordances: [{name: BED}, {name: OVEN}]}", "affordances: [{name: BED}, {name: OVEN}]}  # registry order")
    text = text.replace("description: 'meal.servings'", "description: &description 'meal.servings'")
    text = text.replace("scope: global, expression: null", "scope: global, expression: null, description: *description")
    source.write_bytes(text.replace("\n", "\r\n").encode())
    migration.migrate_4_to_5(pack, tmp_path / "out")
    content = (tmp_path / "out" / "shared.yml").read_bytes()
    groups = (tmp_path / "out" / "groups.yaml").read_bytes()
    assert b"# registry order" in groups
    for data in (content, groups):
        assert b"\n" not in data.replace(b"\r\n", b"")
    assert next(yaml.safe_load_all(content))["variables"]["declarations"][0]["description"] == "meal.servings"
    assert yaml.safe_load(groups)["groups"]["groups"][0]["members"][0]["description"] == "meal.servings"


def test_migration_finds_profile_reads_inside_duration_and_preserves_quoted_arguments(pack, tmp_path):
    source = pack / "carry.yaml"
    source.write_text(source.read_text().replace("scope: agent", "scope: agent, duration: 'where(meal.servings > 1, 1, 2)'"))
    output = tmp_path / "new"
    migration.migrate_4_to_5(pack, output)
    duration = yaml.safe_load((output / "carry.yaml").read_text())["effects"]["effect_definitions"][0]["duration"]
    assert duration == "where(lunchbox.servings > 1, 1, 2)"


def test_mixed_schema_is_not_treated_as_a_completed_migration(pack, tmp_path):
    migration.migrate_4_to_5(pack, tmp_path / "new")
    items = tmp_path / "new" / "carry.yaml"
    items.write_text(items.read_text().replace("  max_items_in_world: 4", "  max_items_in_world: 4\n  max_items_per_agent: 2"))
    with pytest.raises(ValueError, match="schema 4"):
        migration.migrate_4_to_5(tmp_path / "new", tmp_path / "mixed")
    assert not (tmp_path / "mixed").exists()


def test_migration_reports_name_that_cannot_become_a_group(pack, tmp_path):
    source = pack / "carry.yaml"
    source.write_text(source.read_text().replace("id: lunchbox", "id: lunch-box"))
    with pytest.raises(ValueError, match="lunch-box"):
        migration.migrate_4_to_5(pack, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()


def test_catalog_fragments_merge_in_transport_order_and_keep_other_families(pack, tmp_path):
    shared = pack / "shared.yml"
    declarations = shared.read_text()
    declarations = declarations.replace("[meal, unused]", "[unused]")
    declarations = declarations.replace("  - id: servings\n    scope: item\n    item_profile: meal\n    expression: null\n", "")
    shared.write_text(declarations)
    (pack / "one.yml").write_text("""variables:
  traits: {warm: [charge]}
  item_profiles: [meal, cell]
  declarations:
  - {id: charge, scope: agent, expression: null}   # first member
  - {id: servings, scope: item, item_profile: meal}
---
items:
  version: '1.0'
  item_types: [{id: battery, item_profile: cell, exclusive: false,
    interactions: {on_pickup: [], on_use: [], on_drop: [], local_commands: [], inventory_commands: []}}]
---
variables:
  traits: {}
  declarations: [{id: charge, scope: item, item_profile: cell}, {id: year, scope: global}]
""")
    (pack / "z.yml").write_text("variables: {traits: {}, declarations: [{id: mass, scope: item, item_profile: meal}]}\n")
    dest = tmp_path / "new"
    migration.migrate_4_to_5(pack, dest)
    groups = yaml.safe_load((dest / "groups.yaml").read_text())["groups"]
    agent, meal, cell, bed, oven = groups["groups"]
    assert [row["id"] for row in agent["members"]] == ["charge", "energy", "bag"]
    assert agent["members"][-1]["holds"] == ["lunchbox", "battery"]
    assert groups["member_traits"]["warm"] == ["agent:charge"]
    assert [row["id"] for row in meal["members"]] == ["servings", "mass"]
    assert cell["members"] == [{"id": "charge"}]
    assert [bed["name"], oven["name"]] == ["BED", "OVEN"]
    assert "# first member" in (dest / "groups.yaml").read_text()
    one, two, three = yaml.safe_load_all((dest / "one.yml").read_text())
    assert one["variables"] == {"traits": {}, "declarations": []}
    assert two["items"] == {
        "version": "1.0",
        "item_types": [
            {
                "id": "battery",
                "programs": {
                    "take": [{"insert": "item", "into": "bag", "slot": None}],
                    "use": [],
                    "release": [{"discard": "item", "from": "bag"}],
                },
            }
        ],
    }
    actions = yaml.safe_load((dest / "carry.yaml").read_text())["items"]["actions"]
    assert [a["name"] for a in actions] == ["GET", "USE_SLOT_0", "DROP_SLOT_0", "USE_SLOT_1", "DROP_SLOT_1"]
    assert three["variables"] == {"traits": {}, "declarations": [{"id": "year"}]}
    migration.migrate_4_to_5(dest, tmp_path / "again")
    assert snapshot(tmp_path / "again") == snapshot(dest)


@pytest.mark.parametrize(
    ("catalog", "conflict"),
    [
        ("variables: {traits: {important: [energy]}}", "important"),
        ("items: {max_items_per_agent: 1}", "max_items_per_agent"),
        ("environment: {version: '1.0', affordances: []}", "environment"),
        ("variables: {declarations: []}", "traits"),
    ],
)
def test_fragment_collisions_do_not_replace_names_or_limits(pack, tmp_path, catalog, conflict):
    extra = pack / "z.yaml"
    extra.write_text(catalog + "\n")
    with pytest.raises(ValueError, match=conflict):
        migration.migrate_4_to_5(pack, tmp_path / "new")
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("migrate", [migration.migrate_4_to_5, migration.migrate])
def test_migration_includes_brain_templates_outside_pack_roots(tmp_path: Path, migrate):
    root = tmp_path / "old"
    pack = root / "nested" / "pack"
    (pack / "levels" / "L0").mkdir(parents=True)
    (pack / "root.yaml").write_text("""environment: {version: '1.0', affordances: []}
variables: {version: '1.0', item_profiles: [], declarations: [], traits: {}}
""")
    templates = root / "benchmarks" / "templates"
    templates.mkdir(parents=True)
    template = templates / "feedforward.yml"
    template.write_text("""# shared template
brain:
  encoder:
    type: token_set
    slot_identity: learned
""")
    flat = templates / "flat.yaml"
    flat.write_text("brain: {encoder: {type: flat_mlp}}\n")
    output = tmp_path / "migrated"
    migrate(root, output)
    changed = output / template.relative_to(root)
    assert yaml.safe_load(changed.read_text())["brain"]["encoder"] == {
        "type": "token_set",
        "slot_identity": "learned",
        "item_join": "coordinates",
    }
    assert "# shared template" in changed.read_text()
    assert (output / flat.relative_to(root)).read_bytes() == flat.read_bytes()
    assert "item_join" not in template.read_text()
    second = tmp_path / "second"
    migration.migrate_4_to_5(output, second)
    assert snapshot(second) == snapshot(output)


@pytest.mark.parametrize("name", ["energy", "day", "amount"])
def test_reserved_count_variable_refuses_before_publishing(pack, tmp_path, name):
    source = pack / "shared.yml"
    source.write_text(source.read_text().replace(name, "count"))
    before = snapshot(pack)
    with pytest.raises(ValueError, match="Rename.*count"):
        migration.migrate_4_to_5(pack, tmp_path / "new")
    assert not (tmp_path / "new").exists()
    assert snapshot(pack) == before


def test_item_count_is_unambiguous_when_qualified(pack, tmp_path):
    for source in (pack / "shared.yml", pack / "carry.yaml", pack / "levels/one/everything.yaml"):
        source.write_text(source.read_text().replace("servings", "count"))
    target = tmp_path / "new"
    migration.migrate_4_to_5(pack, target)
    groups = yaml.safe_load((target / "groups.yaml").read_text())["groups"]
    assert groups["groups"][1]["members"][0]["id"] == "count"
    assert "lunchbox:count" in groups["member_traits"]["important"]


def test_migration_preserves_profile_slot_order_separately_from_behavior_and_bag_order(pack, tmp_path):
    source = pack / "shared.yml"
    source.write_text(
        source.read_text()
        .replace("[meal, unused]", "[drink, unused, meal]")
        .replace("  - id: servings", "  - {id: volume, scope: item, item_profile: drink, expression: null}\n  - id: servings")
    )
    catalog = pack / "carry.yaml"
    flask = """  - id: flask
    item_profile: drink
    exclusive: true
    interactions: {on_pickup: [], on_use: [], on_drop: [], local_commands: [], inventory_commands: []}
"""
    catalog.write_text(catalog.read_text().replace("effects:\n", flask + "effects:\n"))
    target = tmp_path / "new"
    migration.migrate_4_to_5(pack, target)
    groups = yaml.safe_load((target / "groups.yaml").read_text())["groups"]["groups"]
    items = yaml.safe_load((target / "carry.yaml").read_text())["items"]["item_types"]
    assert [row["name"] for row in groups if row["kind"] == "item"] == ["flask", "lunchbox"]
    assert groups[1]["members"][0]["id"] == "volume"
    assert [item["id"] for item in items] == groups[0]["members"][-1]["holds"] == ["lunchbox", "flask"]


def test_refuse_the_first_unrepresentable_registry_observation_order_without_publishing(pack, tmp_path):
    source = pack / "shared.yml"
    source.write_text(
        source.read_text().replace(
            "  - id: energy",
            "  - {id: pressure, scope: global, exposed_to: [agent]}\n  - id: energy\n    exposed_to: [agent]",
        )
    )
    before = snapshot(pack)
    with pytest.raises(ValueError, match="observation.*pressure.*energy"):
        migration.migrate_4_to_5(pack, tmp_path / "new")
    assert not (tmp_path / "new").exists()
    assert snapshot(pack) == before


@pytest.mark.parametrize("profile", ["food:raw", ":"])
def test_member_trait_follows_the_member_when_the_legacy_profile_contains_colons(pack, tmp_path, profile):
    shared = pack / "shared.yml"
    shared.write_text(
        shared.read_text()
        .replace("[meal, unused]", f"['{profile}', unused]")
        .replace("meal:servings", f"'{profile}:servings'")
        .replace("item_profile: meal", f"item_profile: '{profile}'")
    )
    items = pack / "carry.yaml"
    items.write_text(items.read_text().replace("item_profile: meal", f"item_profile: '{profile}'"))
    target = tmp_path / "new"
    migration.migrate_4_to_5(pack, target)
    groups = yaml.safe_load((target / "groups.yaml").read_text())["groups"]
    assert "lunchbox:servings" in groups["member_traits"]["important"]


def test_unused_member_traits_drop_only_retired_carriers_and_warn_about_width(pack, tmp_path, caplog):
    path = pack / "shared.yml"
    path.write_text(
        path.read_text()
        .replace(
            "    important: [energy, day, meal:servings, amount]",
            """    important: [unused:reserve, meal:servings]
    retired: [unused:reserve]""",
        )
        .replace(
            "  - id: servings",
            """  - id: reserve
    scope: item
    item_profile: unused
    exposed_to: [agent]
  - id: servings""",
        )
    )
    dst = tmp_path / "new"
    migration.migrate_4_to_5(pack, dst)
    groups = yaml.safe_load((dst / "groups.yaml").read_text())["groups"]
    assert groups["member_traits"] == {"important": ["lunchbox:servings"]}
    assert "unused:reserve" in caplog.text and "observation width" in caplog.text
    assert "retired" in caplog.text
    variables = next(d["variables"] for d in yaml.safe_load_all((dst / "shared.yml").read_text()) if "variables" in d)
    assert variables["traits"] == {}
