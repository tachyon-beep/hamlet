"""Author mistakes and fragmented catalogs retain precise declaration origins."""

import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members, group, object_catalog, simple_behavior
from townlet.universe.authoring import family_schema
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.declarations import DeclarationStore
from townlet.universe.errors import CompilationError
from townlet.universe.parsed_pack import ParsedPack
from townlet.universe.validation.references import build_symbol_table


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    root = tmp_path / "pack"
    shutil.copytree("configs/default_curriculum", root, ignore=shutil.ignore_patterns(".compiled"))
    return root


@pytest.mark.parametrize("field", ["profile", "variable", "expression", "normalization"])
def test_malformed_clock_shapes_are_structured(pack: Path, field: str) -> None:
    path = pack / "variables.yaml"
    data = yaml.safe_load(path.read_text())
    if field == "profile":
        data["variables"]["declarations"] = {"oops": 1}
    elif field == "variable":
        data["variables"]["declarations"] = ["oops"]
    else:
        next(var for var in data["variables"]["declarations"] if var["id"] == "day_phase")[field] = 1 if field == "expression" else ["oops"]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(CompilationError) as caught:
        ParsedPack.from_experiment_dir(pack)
    assert str(path) in str(caught.value)


def test_optional_catalog_can_be_absent(pack: Path) -> None:
    (pack / "items.yaml").unlink()
    assert ParsedPack.from_experiment_dir(pack).items is None


def test_authoring_schema_distinguishes_ordered_lists_from_keyed_declarations() -> None:
    items = family_schema("items")
    assert items["catalog"]["ordered"] == ["actions", "item_types"]
    positions = items["payload"]["properties"]["fragment_order"]
    assert positions["additionalProperties"] is False
    assert positions["properties"] == {"actions": {"type": "integer"}, "item_types": {"type": "integer"}}
    for family in ("effects", "actions"):
        assert "fragment_order" not in family_schema(family)["payload"].get("properties", {})
    assert family_schema("effects")["catalog"]["ordered"] == []


def _split_rules(pack: Path) -> tuple[Path, Path, list]:
    first = pack / "levels" / "L0_0_minimal" / "rules.yaml"
    second = first.with_name("a_rules.yml")
    data = yaml.safe_load(first.read_text())["rules"]
    rows = data["rules"]
    for file, order, part in ((first, 10, rows[:2]), (second, 20, rows[2:])):
        fragment = {**data, "rules": part, "fragment_order": {"rules": order}}
        file.write_text(yaml.safe_dump({"rules": fragment}, sort_keys=False))
    return first, second, rows


@pytest.mark.parametrize(
    "invalid",
    [None, {}, 2, {"unknown": 20}, {"rules": "20"}, {"rules": True}, {"rules": 1.5}, {"rules": 10}],
)
def test_invalid_fragment_order_is_located(pack: Path, invalid) -> None:
    first, second, _ = _split_rules(pack)
    data = yaml.safe_load(second.read_text())
    data["rules"]["fragment_order"] = invalid
    second.write_text(yaml.safe_dump(data, sort_keys=False))
    lines = second.read_text().splitlines()
    mark = next(i for i, line in enumerate(lines, 1) if "fragment_order:" in line)
    if isinstance(invalid, dict) and invalid:
        mark += 1
    with pytest.raises(CompilationError) as caught:
        DeclarationStore.discover(pack)
    if invalid == {"rules": 10}:
        # Discovery finds a_rules.yml first. The refusal names that origin
        # and points to the second occurrence in rules.yaml.
        first_mark = len(first.read_text().splitlines())
        assert any(issue.location == f"{first}:{first_mark}" and f"{second}:{mark}" in issue.message for issue in caught.value.issues)
    else:
        assert any(issue.location == f"{second}:{mark}" and "fragment_order" in issue.message for issue in caught.value.issues)


@pytest.mark.parametrize("missing", ["one", "both"])
def test_missing_fragment_order_identifies_contributors(pack: Path, missing: str) -> None:
    first, second, _ = _split_rules(pack)
    for path in ((first, second) if missing == "both" else (first,)):
        data = yaml.safe_load(path.read_text())
        del data["rules"]["fragment_order"]
        path.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(CompilationError) as caught:
        DeclarationStore.discover(pack)
    assert "fragment_order" in str(caught.value)
    assert str(first) in str(caught.value)
    assert str(second) in str(caught.value)


def test_empty_fragments_have_no_place_in_the_order(pack: Path) -> None:
    _, second, _ = _split_rules(pack)
    data = yaml.safe_load(second.read_text())
    data["rules"]["rules"] = []
    second.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(CompilationError) as caught:
        DeclarationStore.discover(pack)
    assert "fragment_order" in str(caught.value)
    assert "nonempty" in str(caught.value)
    assert "single" in str(caught.value)


def test_rule_order_and_sources_are_preserved_after_reversed_discovery(pack: Path) -> None:
    level = "L0_0_minimal"
    expected = UniverseCompiler().compile(pack, write_cache=False).get_level(level)
    first, second, rows = _split_rules(pack)
    store = DeclarationStore.discover(pack)
    decl = store.raw_decl("rules", level)
    assert decl is not None and decl.value["rules"] == rows
    assert decl.at("rules[1].writes[0].clamp").path == first
    assert decl.at("rules[2].writes[0].clamp").path == second
    position, origin = store.source_map.fragment_order[f"levels/{level}/rules:rules[2]"]
    assert position == 20 and origin.path == second and origin.pointer == "fragment_order.rules"
    actual = UniverseCompiler().compile(pack, write_cache=False).get_level(level)
    assert actual.transition_graph_hash == expected.transition_graph_hash
    assert actual.family_hashes == expected.family_hashes


def test_item_actions_and_types_can_use_independent_fragment_orders(tmp_path: Path) -> None:
    pack = shutil.copytree("configs/test/items_smoke", tmp_path / "items", ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "items.yaml"
    data = yaml.safe_load(path.read_text())["items"]
    compiler = UniverseCompiler()
    expected = compiler.compile(pack, write_cache=False).get_level("L0_smoke")
    first = {
        **data,
        "actions": data["actions"][2:],
        "item_types": data["item_types"][:1],
        "fragment_order": {"actions": 2, "item_types": 1},
    }
    second = {
        **data,
        "actions": data["actions"][:2],
        "item_types": data["item_types"][1:],
        "fragment_order": {"actions": 1, "item_types": 2},
    }
    path.write_text(yaml.safe_dump_all([{"items": first}, {"items": second}], sort_keys=False))
    actual = compiler.compile(pack, write_cache=False)
    assert actual.get_level("L0_smoke").action_schema_hash == expected.action_schema_hash
    assert [action.name for action in actual.items_catalog.actions] == [row["name"] for row in data["actions"]]
    assert [item.id for item in actual.items_catalog.item_types] == ["apple", "medkit", "coin"]
    second["arena_capacity"] += 1
    path.write_text(yaml.safe_dump_all([{"items": first}, {"items": second}], sort_keys=False))
    with pytest.raises(CompilationError) as caught:
        DeclarationStore.discover(pack)
    assert "arena_capacity" in str(caught.value)
    assert str(caught.value).count(str(path)) == 2


@pytest.mark.parametrize("invalid_fragment", [0, 1])
def test_merged_array_validation_points_to_original_field(pack: Path, invalid_fragment: int) -> None:
    first, second, _ = _split_rules(pack)
    invalid = (first, second)[invalid_fragment]
    doc = yaml.safe_load(invalid.read_text())
    doc["rules"]["rules"][0]["writes"][0]["clamp"] = "oops"
    invalid.write_text(yaml.safe_dump(doc, sort_keys=False))
    line = next(index for index, value in enumerate(invalid.read_text().splitlines(), 1) if "oops" in value)
    store = DeclarationStore.discover(pack)
    with pytest.raises(CompilationError):
        store.load()
    assert store.errors.issues[0].location == f"{invalid}:{line}"


def test_registry_collision_across_scopes_names_both_origins(pack: Path) -> None:
    source = pack / "variables.yaml"
    data = yaml.safe_load(source.read_text())
    variable = {
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "id": "foo",
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "bounds": None,
        "initial_value": 0.0,
        "exposed_to": [],
    }
    data["variables"]["declarations"].append(variable)
    source.write_text(yaml.safe_dump(data, sort_keys=False))
    duplicate = pack / "groups.yaml"
    groups = yaml.safe_load(duplicate.read_text())
    agent_members(groups).append(dict(variable))
    duplicate.write_text(yaml.safe_dump(groups, sort_keys=False))
    with pytest.raises(CompilationError) as caught:
        ParsedPack.from_experiment_dir(pack)
    message = str(caught.value)
    for path in (source, duplicate):
        line = next(index for index, text in enumerate(path.read_text().splitlines(), 1) if "id: foo" in text)
        assert f"{path}:{line}" in message
    assert "identifier 'foo'" in message
    assert "first declared at" in message


def _add_items(pack: Path, owners: list[dict], *, fragmented: bool = False) -> None:
    groups_path = pack / "groups.yaml"
    groups = yaml.safe_load(groups_path.read_text())
    groups["groups"]["groups"].extend(owners[:-1] if fragmented else owners)
    if fragmented:
        groups["groups"]["fragment_order"] = {"groups": 1}
        payload = {"groups": {"groups": owners[-1:], "traits": {}, "member_traits": {}, "fragment_order": {"groups": 2}}}
        (pack / "z_groups.yml").write_text(yaml.safe_dump(payload, sort_keys=False))
    groups_path.write_text(yaml.safe_dump(groups, sort_keys=False))
    items = object_catalog([simple_behavior(owner["name"]) for owner in owners], ground=1, arena=1, projection=None)
    (pack / "items.yaml").write_text(yaml.safe_dump({"items": items}, sort_keys=False))


def _variable(identifier: str) -> dict:
    return {
        "id": identifier,
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "bounds": None,
        "initial_value": 0.0,
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
    }


@pytest.mark.parametrize("fragmented", [False, True])
@pytest.mark.parametrize("first_identity", [(None, "tool_charge"), ("tool_heavy", "charge")])
def test_variable_identity_preserves_profile_and_identifier_components(
    pack: Path, fragmented: bool, first_identity: tuple[str | None, str]
) -> None:
    source = pack / "variables.yaml"
    data = yaml.safe_load(source.read_text())
    identities = (first_identity, ("tool", "charge" if first_identity[0] is None else "heavy_charge"))
    owners = []
    for profile, identifier in identities:
        declaration = _variable(identifier)
        if profile is None:
            data["variables"]["declarations"].append(declaration)
        else:
            owners.append(group(profile, "item", [declaration]))
    source.write_text(yaml.safe_dump(data, sort_keys=False))
    _add_items(pack, owners, fragmented=fragmented)

    raw = ParsedPack.from_experiment_dir(pack)

    assert raw.variables is not None
    discovered = {(variable.item_profile, variable.id) for variable in raw.variables.declarations}
    assert set(identities) <= discovered
    symbols = build_symbol_table(raw, raw.source_map)
    assert len(symbols.item_variables) == len(owners)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    compiled_level = universe.get_level("L0_0_minimal")
    compiled_variables = {(None, variable.id) for variable in compiled_level.vfs_variables}
    assert universe.compiled_vfs_profiles is not None
    assert universe.compiled_vfs_profiles.item_profiles is not None
    compiled_variables.update(
        (profile, variable.name)
        for profile, item_profile in universe.compiled_vfs_profiles.item_profiles.items()
        for variable in item_profile.variables
    )
    assert set(identities) <= compiled_variables


def test_clock_diagnostic_distinguishes_ordinary_variable_from_item_identity(pack: Path) -> None:
    source = pack / "variables.yaml"
    data = yaml.safe_load(source.read_text())
    clock = next(variable for variable in data["variables"]["declarations"] if variable["id"] == "day_phase")
    clock["id"] = "tool:charge"
    _add_items(pack, [group("tool", "item", [_variable("charge")])])
    source.write_text(yaml.safe_dump(data, sort_keys=False))
    clock_line = next(index for index, line in enumerate(source.read_text().splitlines(), 1) if line == "  - id: tool:charge")
    level_path = pack / "levels" / "L3_temporal_mechanics" / "level.yaml"
    level_doc = yaml.safe_load(level_path.read_text())
    level_doc["level"]["day_length"] = 25
    level_path.write_text(yaml.safe_dump(level_doc, sort_keys=False))

    with pytest.raises(CompilationError) as caught:
        ParsedPack.from_experiment_dir(pack)

    assert f"{source}:{clock_line}" in str(caught.value)


@pytest.mark.parametrize("fragmented", [False, True])
def test_duplicate_item_group_preserves_both_origins(pack: Path, fragmented: bool) -> None:
    source = pack / "groups.yaml"
    duplicate = pack / "z_groups.yml" if fragmented else source
    _add_items(pack, [group("tool", "item", [_variable("charge")]) for _ in range(2)], fragmented=fragmented)
    source_line = next(index for index, line in enumerate(source.read_text().splitlines(), 1) if line.strip() == "- name: tool")
    duplicate_line = max(index for index, line in enumerate(duplicate.read_text().splitlines(), 1) if line.strip() == "- name: tool")

    with pytest.raises(CompilationError) as caught:
        DeclarationStore.discover(pack)

    message = str(caught.value)
    assert f"first declared at {source}:{source_line}" in message
    assert f"{duplicate}:{duplicate_line}" in message
    assert "identifier 'tool'" in message


@pytest.mark.parametrize("fragmented", [False, True])
def test_duplicate_item_variable_preserves_both_origins(pack: Path, fragmented: bool) -> None:
    source = pack / "z_groups.yml" if fragmented else pack / "groups.yaml"
    _add_items(pack, [group("tool", "item", [_variable("charge"), _variable("charge")])], fragmented=fragmented)
    first, second = [index for index, line in enumerate(source.read_text().splitlines(), 1) if line.strip() == "- id: charge"]
    with pytest.raises(CompilationError) as caught:
        ParsedPack.from_experiment_dir(pack)
    message = str(caught.value)
    assert f"first declared at {source}:{first}" in message
    assert f"{source}:{second}" in message
    assert "identifier 'tool:charge'" in message


@pytest.mark.parametrize(
    ("family", "header", "value"),
    [
        ("items", "arena_capacity", 13.0),
        ("effects", "max_active_effects", {"global": False, "agent": 0, "item": 4, "affordance": 0}),
    ],
)
def test_duplicate_headers_must_agree_in_type_regardless_of_discovery_order(tmp_path, family, header, value):
    root = shutil.copytree("configs/test/items_smoke", tmp_path / "typed", ignore=shutil.ignore_patterns(".compiled"))
    other = root / "a.yml"
    other.write_text(yaml.safe_dump({family: {header: value}}))
    for name in ("a.yml", "z.yml"):
        if name != other.name:
            other = other.rename(root / name)
        with pytest.raises(CompilationError) as caught:
            UniverseCompiler().compile(root, use_cache=False)
        (conflict,) = [issue for issue in caught.value.issues if issue.code == "DECLARATION_COLLISION"]
        assert header in conflict.message
        assert all(str(path) in conflict.format() for path in (other, root / f"{family}.yaml"))


def test_effect_fragments_accept_equal_budget_headers(tmp_path: Path) -> None:
    root = tmp_path / "effects"
    shutil.copytree("configs/test/effects_smoke", root, ignore=shutil.ignore_patterns(".compiled"))
    path = root / "effects.yaml"
    data = yaml.safe_load(path.read_text())["effects"]
    path.write_text(yaml.safe_dump({"effects": {**data, "effect_definitions": data["effect_definitions"][:1]}}, sort_keys=False))
    (root / "z_effects.yml").write_text(
        yaml.safe_dump({"effects": {**data, "effect_definitions": data["effect_definitions"][1:]}}, sort_keys=False)
    )
    assert len(ParsedPack.from_experiment_dir(root).effects.effect_definitions) == len(data["effect_definitions"])


def test_duplicate_entity_in_one_document_names_both_lines(pack: Path) -> None:
    path = pack / "levels" / "L0_0_minimal" / "rules.yaml"
    data = yaml.safe_load(path.read_text())
    # A distinct mapping avoids representing this as a YAML alias.
    data["rules"]["rules"].append(dict(data["rules"]["rules"][0]))
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(CompilationError) as caught:
        DeclarationStore.discover(pack)
    assert "first declared at" in str(caught.value)
    assert str(path) in str(caught.value)


def test_outside_pack_symlink_directory_is_refused(pack: Path, tmp_path: Path) -> None:
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "ignored.yml").write_text("unknown: true\n")
    linked = pack / "linked"
    linked.symlink_to(outside, target_is_directory=True)
    with pytest.raises(CompilationError) as caught:
        DeclarationStore.discover(pack)
    assert f"{linked}:1" in str(caught.value)


@pytest.mark.parametrize("kind", ["inside_directory", "broken_yaml"])
def test_unreadable_symlink_transports_are_refused(pack: Path, kind: str) -> None:
    linked = pack / "linked.yml"
    if kind == "inside_directory":
        linked.symlink_to(pack / "levels", target_is_directory=True)
    else:
        linked.symlink_to(pack / "missing.yml")
    with pytest.raises(CompilationError) as caught:
        DeclarationStore.discover(pack)
    assert f"{linked}:1" in str(caught.value)


def test_recursive_yaml_alias_is_a_structured_refusal(pack: Path) -> None:
    path = pack / "recursive.yml"
    path.write_text("variables: &recursive\n  - *recursive\n")
    with pytest.raises(CompilationError) as caught:
        DeclarationStore.discover(pack)
    assert str(path) in str(caught.value)


@pytest.mark.parametrize(
    "failure",
    [
        "unknown",
        "wrong_semantic_type",
        "scalar_clock",
        "noncyclical",
        "fractional",
        "boolean",
        "boolean_period",
        "equal_literal",
        "unequal_literal",
        "inactive",
    ],
)
def test_clock_reference_refusals_have_the_authored_origin(pack: Path, failure: str) -> None:
    profile_path = pack / "variables.yaml"
    profiles = yaml.safe_load(profile_path.read_text())
    variable = next(var for var in profiles["variables"]["declarations"] if var["id"] == "day_phase")
    level_path = pack / "levels" / "L3_temporal_mechanics" / "level.yaml"
    level_doc = yaml.safe_load(level_path.read_text())
    if failure == "unknown":
        level_doc["level"]["day_length"] = {"period_of": "missing_clock"}
    elif failure == "wrong_semantic_type":
        variable["semantic_type"] = "custom"
    elif failure == "scalar_clock":
        variable.update(type="scalar", initial_value=0.0)
    elif failure == "noncyclical":
        variable.update(type="scalar", initial_value=0.0)
        variable["normalization"] = {"kind": "minmax", "min": 0.0, "max": 24.0, "clip": False}
    elif failure == "fractional":
        variable["normalization"]["period"] = 24.5
    elif failure == "boolean":
        # A valid hidden boolean is not an ambient cyclical integer clock.
        # Avoid failing the earlier registry-exposure contract instead.
        variable["type"] = "bool"
        variable["initial_value"] = False
        variable["expression"] = "tick > 0"
        variable["exposed_to"] = []
        del variable["normalization"]
        del variable["semantic_type"]
    elif failure == "boolean_period":
        variable["normalization"]["period"] = True
    elif failure in {"equal_literal", "unequal_literal"}:
        level_doc["level"]["day_length"] = 24 if failure == "equal_literal" else 25
    else:
        level_doc["level"]["active_temporal"] = False
    profile_path.write_text(yaml.safe_dump(profiles, sort_keys=False))
    level_path.write_text(yaml.safe_dump(level_doc, sort_keys=False))
    with pytest.raises(CompilationError) as caught:
        ParsedPack.from_experiment_dir(pack)
    message = str(caught.value)
    if failure == "fractional":
        # A fractional period is already invalid for the declared integer publication.
        assert str(profile_path) in message and "positive int64 period" in message
        return
    if failure == "boolean_period":
        # Refused where it is written. It never reaches the level as a period of 1.
        assert str(profile_path) in message and "normalization.period): Input should be a valid number" in message
        return
    assert str(level_path) in message
    if failure in {"wrong_semantic_type", "scalar_clock", "noncyclical", "boolean", "equal_literal", "unequal_literal"}:
        assert str(profile_path) in message


def test_clock_reference_selects_global_identity_among_profiles_and_clocks(pack: Path) -> None:
    path = pack / "variables.yaml"
    profiles = yaml.safe_load(path.read_text())
    second = dict(next(var for var in profiles["variables"]["declarations"] if var["id"] == "day_phase"))
    second.update(id="other_clock", normalization={"kind": "cyclical_sin_cos", "period": 30})
    profiles["variables"]["declarations"].append(second)
    group_path = pack / "groups.yaml"
    groups = yaml.safe_load(group_path.read_text())
    agent_members(groups).append(_variable("agent_clock"))
    group_path.write_text(yaml.safe_dump(groups, sort_keys=False))
    path.write_text(yaml.safe_dump(profiles, sort_keys=False))
    level_path = pack / "levels" / "L3_temporal_mechanics" / "level.yaml"
    level_doc = yaml.safe_load(level_path.read_text())
    level_doc["level"]["day_length"] = {"period_of": "other_clock"}
    level_path.write_text(yaml.safe_dump(level_doc, sort_keys=False))
    raw = ParsedPack.from_experiment_dir(pack)
    assert raw.levels["L3_temporal_mechanics"].settings.day_length == 30


def test_shared_document_preserves_each_wrapper_line(pack: Path) -> None:
    directory = pack / "levels" / "L0_0_minimal"
    source = directory / "mission.yml"
    source.write_text(
        "# introduction\n\n" + (directory / "rules.yaml").read_text() + "\n# boundary\n" + (directory / "drive.yaml").read_text()
    )
    (directory / "rules.yaml").unlink()
    (directory / "drive.yaml").unlink()
    lines = source.read_text().splitlines()
    store = DeclarationStore.discover(pack)
    for family in ("rules", "drive"):
        line = next(index for index, value in enumerate(lines, 1) if value == f"{family}:")
        assert store.source_map.lookup(f"levels/L0_0_minimal/{family}") == f"{source}:{line}"


def test_clock_authority_mutation_changes_both_resolved_consumers(pack: Path) -> None:
    compiler = UniverseCompiler()
    before = compiler.compile(pack, use_cache=False)
    path = pack / "variables.yaml"
    profiles = yaml.safe_load(path.read_text())
    next(var for var in profiles["variables"]["declarations"] if var["id"] == "day_phase")["normalization"]["period"] = 30
    path.write_text(yaml.safe_dump(profiles, sort_keys=False))
    after = compiler.compile(pack, use_cache=False)
    level = after.get_level("L3_temporal_mechanics")
    clock = next(variable for variable in level.vfs_variables if variable.id == "day_phase")
    assert level.settings.day_length == 30
    assert clock.normalization.period == 30
    assert level.level_hash == before.get_level("L3_temporal_mechanics").level_hash
    assert level.observation_schema_hash != before.get_level("L3_temporal_mechanics").observation_schema_hash
    assert after.get_level("L0_0_minimal").settings.day_length is None

    payload = after.to_dict()
    assert payload["all_levels"]["L3_temporal_mechanics"]["level"]["day_length"] == {"period_of": "day_phase"}
    shutil.rmtree(pack)
    restored = CompiledUniverse.from_dict(payload)
    assert restored.get_level("L3_temporal_mechanics").settings.day_length == 30
    assert restored.level_summary("L3_temporal_mechanics").ticks_per_day == 30
