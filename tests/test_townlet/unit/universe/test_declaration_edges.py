"""Author mistakes and fragmented catalogs retain precise declaration origins."""

import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members, group, object_catalog, simple_behavior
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


@pytest.mark.parametrize("invalid_fragment", [0, 1])
def test_merged_array_validation_points_to_original_field(pack: Path, invalid_fragment: int) -> None:
    directory = pack / "levels" / "L0_0_minimal"
    source = directory / "rules.yaml"
    data = yaml.safe_load(source.read_text())["rules"]
    paths = [source, directory / "z_rules.yml"]
    fragments = [{**data, "rules": data["rules"][:1]}, {"version": data["version"], "rules": data["rules"][1:]}]
    fragments[invalid_fragment]["rules"][0]["writes"][0]["clamp"] = "oops"
    for path, fragment in zip(paths, fragments, strict=True):
        path.write_text(yaml.safe_dump({"rules": fragment}, sort_keys=False))
    invalid = paths[invalid_fragment]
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
    groups_path.write_text(yaml.safe_dump(groups, sort_keys=False))
    if fragmented:
        payload = {"groups": {"groups": owners[-1:], "traits": {}, "member_traits": {}}}
        (pack / "z_groups.yml").write_text(yaml.safe_dump(payload, sort_keys=False))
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
    elif failure == "noncyclical":
        variable["normalization"] = {"kind": "minmax", "min": 0.0, "max": 24.0, "clip": False}
    elif failure == "fractional":
        variable["normalization"]["period"] = 24.5
    elif failure == "boolean":
        # A valid hidden boolean is not an ambient cyclical scalar clock.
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
    assert str(level_path) in message
    if failure in {"wrong_semantic_type", "noncyclical", "fractional", "boolean", "boolean_period", "equal_literal", "unequal_literal"}:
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
