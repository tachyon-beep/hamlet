"""Validation diagnostics follow declaration identity rather than YAML filenames."""

from __future__ import annotations

import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import group, object_catalog, simple_behavior
from townlet.config.groups_config import GroupsConfig, WorldVariablesConfig
from townlet.config.items_config import AuthoredItemsConfig, ItemAppearanceRuleConfig, ItemsAppearanceConfig
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError
from townlet.universe.parsed_pack import ParsedPack
from townlet.universe.source_map import SourceMap, variable_location_key
from townlet.universe.symbol_table import UniverseSymbolTable
from townlet.universe.validation import limits
from townlet.universe.validation.references import build_symbol_table, resolve_references
from townlet.universe.validation.semantics import validate_pack_semantics

PACK = Path("configs/test/model_config")
LEVEL = "L0_test"


@pytest.mark.parametrize("filename", ["a.yaml", "z.yaml"])
def test_malformed_fragmented_item_group_reports_its_own_origin(tmp_path, filename):
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack)
    malformed = pack / filename
    groups = pack / "groups.yaml"
    groups.write_text(groups.read_text() + "\n  fragment_order: {groups: 1}\n")
    malformed.write_text("groups:\n  groups:\n    - bad: value\n  traits: {}\n  member_traits: {}\n  fragment_order: {groups: 2}\n")
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    issue = next(issue for issue in caught.value.issues if issue.code == ErrorCode.LOAD_ERROR and ".bad" in issue.message)
    assert issue.location == f"{malformed}:3"


def test_affordance_scope_variable_refuses_in_a_drive_term(tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack)
    variable_path = pack / "groups.yaml"
    variables = yaml.safe_load(variable_path.read_text())
    for owner in variables["groups"]["groups"]:
        if owner["kind"] != "affordance":
            continue
        owner["members"].append(
            dict(
                readable_by=["engine", "agent"],
                writable_by=["engine"],
                id="score",
                type="scalar",
                lifetime="episode",
                expression=None,
                exposed_to=[],
                bounds=None,
                initial_value=1.0,
            )
        )
    variable_path.write_text(yaml.safe_dump(variables))
    drive_path = pack / "levels" / LEVEL / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["extrinsic"][0]["value"] = "1.0 * score"
    drive_path.write_text(yaml.safe_dump(drive))
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    issue = next(issue for issue in caught.value.issues if "'score'" in issue.message)
    assert issue.location.startswith(f"{drive_path}:")
    assert "drive:extrinsic[0].value" in issue.message


def test_semantics_of_loaded_declarations_do_not_recheck_transport_files(tmp_path: Path) -> None:
    raw = ParsedPack.from_experiment_dir(PACK)

    validate_pack_semantics(raw, tmp_path, source_map=SourceMap())


@pytest.mark.parametrize(
    ("mismatch", "family", "declared_by", "code"),
    [
        ("affordances", "affordances", "groups", ErrorCode.AFFORDANCE_VOCAB_MISMATCH),
    ],
)
def test_lockstep_diagnostics_name_both_relocated_declarations(
    tmp_path: Path, mismatch: str, family: str, declared_by: str, code: ErrorCode
) -> None:
    raw = ParsedPack.from_experiment_dir(PACK)
    level = raw.levels[LEVEL]
    if mismatch == "affordances":
        level.affordances.affordances.pop()

    groups_path = tmp_path / "transport" / "vocabulary.yml"
    level_path = tmp_path / "levels" / LEVEL / "rules" / "mechanics.yml"
    source_map = SourceMap()
    source_map.record(declared_by, groups_path, 4)
    source_map.record(f"levels/{LEVEL}/{family}", level_path, 37)

    with pytest.raises(CompilationError) as caught:
        validate_pack_semantics(raw, PACK, source_map)

    issue = next(issue for issue in caught.value.issues if issue.code == code)
    assert issue.location == f"{level_path}:37"
    assert f"{groups_path}:4" in issue.message
    assert ".yaml" not in issue.message


@pytest.mark.parametrize(
    ("limit_name", "family", "code"),
    [
        ("MAX_INDEX_ENTRIES", "groups", ErrorCode.CONFIG_LIMIT_EXCEEDED),
        ("MAX_TENSOR_ELEMENTS", "stratum", ErrorCode.CONFIG_LIMIT_EXCEEDED),
        ("MAX_GRID_AXIS", f"levels/{LEVEL}/arena", ErrorCode.GRID_SIZE_LIMIT_EXCEEDED),
        ("MAX_INDEX_ENTRIES", "items", ErrorCode.ITEM_TYPES_LIMIT_EXCEEDED),
    ],
)
def test_limit_diagnostics_use_relocated_family_origin(tmp_path: Path, monkeypatch, limit_name: str, family: str, code: ErrorCode) -> None:
    raw = ParsedPack.from_experiment_dir(PACK)
    if code == ErrorCode.ITEM_TYPES_LIMIT_EXCEEDED:
        groups = raw.groups.model_dump(exclude_unset=True)
        groups["groups"].append(group("tool", "item", []))
        raw = replace(
            raw,
            family_values={
                **raw.family_values,
                "groups": GroupsConfig.model_validate(groups),
                "items": AuthoredItemsConfig.model_validate(object_catalog([simple_behavior("tool")], ground=1, arena=1, projection=None)),
            },
        )
    monkeypatch.setattr(limits, limit_name, 0)
    origin = tmp_path / "transport" / "declarations.yml"
    source_map = SourceMap()
    source_map.record(family, origin, 19)

    with pytest.raises(CompilationError) as caught:
        limits.validate_pack_limits(raw, PACK, source_map=source_map)

    issue = next(issue for issue in caught.value.issues if issue.code == code)
    assert issue.location == f"{origin}:19"
    assert ".yaml" not in issue.message


def test_drive_term_refusal_uses_relocated_entry_origin(tmp_path: Path) -> None:
    from tests.test_townlet.helpers.drive import lethal_terminal
    from townlet.universe.compilers.rewards import lower_rewards
    from townlet.universe.compilers.terminals import CompiledTerminals

    raw = ParsedPack.from_experiment_dir(PACK)
    raw.levels[LEVEL].drive.extrinsic[0].value = "1.0 * unknown_bar"
    origin = tmp_path / "levels" / LEVEL / "rewards" / "objective.yml"
    source_map = SourceMap()
    source_map.record(f"levels/{LEVEL}/drive:extrinsic[0].value", origin, 29)
    # The pack's terminals: it ends a world at its energy and health low bounds.
    terminals = CompiledTerminals((lethal_terminal("energy"), lethal_terminal("health")), (0, 1))

    with pytest.raises(CompilationError) as caught:
        lower_rewards(raw, LEVEL, terminals, source_map=source_map)

    issue = next(issue for issue in caught.value.issues if "unknown_bar" in issue.message)
    assert issue.location == f"{origin}:29"
    assert f"levels/{LEVEL}/drive:extrinsic[0].value" in issue.message


def test_item_appearance_reference_uses_relocated_family_origin(tmp_path: Path) -> None:
    raw = ParsedPack.from_experiment_dir(PACK)
    raw.levels[LEVEL] = replace(
        raw.levels[LEVEL],
        family_values={
            **raw.levels[LEVEL].family_values,
            "items_appearance": ItemsAppearanceConfig(
                version="1.0",
                items=[
                    ItemAppearanceRuleConfig(
                        item_type="missing_tool", spawn_count=1, placement={"mode": "random"}, max_total=None, when=None, schedule=None
                    )
                ],
            ),
        },
    )
    origin = tmp_path / "levels" / LEVEL / "objects" / "spawns.yml"
    source_map = SourceMap()
    source_map.record(f"levels/{LEVEL}/items_appearance", origin, 7)

    with pytest.raises(CompilationError) as caught:
        resolve_references(raw, build_symbol_table(raw), PACK, source_map)

    issue = next(issue for issue in caught.value.issues if issue.code == ErrorCode.UAC_RES_ITEM)
    assert issue.location == f"{origin}:7"


def test_profile_registration_error_uses_qualified_profile_origin(tmp_path: Path, monkeypatch) -> None:
    """Same-named variables in different profiles never share diagnostic identity."""
    raw = ParsedPack.from_experiment_dir(PACK)

    def variable(identifier: str) -> dict:
        return {
            "readable_by": ["engine", "agent"],
            "writable_by": ["engine"],
            "id": identifier,
            "type": "scalar",
            "bounds": None,
            "initial_value": 0.0,
            "lifetime": "episode",
            "expression": None,
            "exposed_to": [],
        }

    owners = [group("agent", "agent", [variable("agent")])]
    owners.extend(group(name, "item", [variable("shared")]) for name in ("tool", "food"))
    raw = replace(
        raw,
        family_values={
            **raw.family_values,
            "groups": GroupsConfig.model_validate({"version": "1.0", "traits": {}, "member_traits": {}, "groups": owners}),
            "items": AuthoredItemsConfig.model_validate(
                object_catalog([simple_behavior("tool"), simple_behavior("food")], ground=1, arena=1, projection=None)
            ),
            "variables": WorldVariablesConfig.model_validate({"version": "1.0", "traits": {}, "declarations": [variable("world")]}),
        },
    )
    source_map = SourceMap()
    origins = []
    for index, declaration in enumerate(raw.variables.declarations, start=1):
        path = tmp_path / "variables" / f"{index}.yml"
        source_map.record(variable_location_key(declaration.item_profile, declaration.id), path, 8)
        origins.append(f"{path}:8")

    def fail_registration(self, config):
        raise CompilationError("Symbols", ["Injected canonical variable registration failure"])

    monkeypatch.setattr(UniverseSymbolTable, "register_variable", fail_registration)
    with pytest.raises(CompilationError) as caught:
        build_symbol_table(raw, source_map)
    assert [issue.location for issue in caught.value.issues] == origins


@pytest.mark.parametrize("failure", ["limit", "affordance_meter", "drive_term"])
def test_compiler_validation_keeps_origins_after_transport_relocation(tmp_path: Path, monkeypatch, failure: str) -> None:
    config_dir = tmp_path / "relocated_pack"
    shutil.copytree(PACK, config_dir)
    groups_path = config_dir / "groups.yaml"
    level_dir = config_dir / "levels" / LEVEL
    if failure == "limit":
        family = "groups"
        code = ErrorCode.CONFIG_LIMIT_EXCEEDED
        monkeypatch.setattr(limits, "MAX_INDEX_ENTRIES", 0)
    elif failure == "affordance_meter":
        family = "affordances"
        code = ErrorCode.EFFECT_COMPILE
        path = level_dir / "affordances.yaml"
        document = yaml.safe_load(path.read_text())
        document["affordances"]["affordances"][0]["interactions"]["on_start"].append({"modify": "unknown_meter", "value": "0.1"})
        path.write_text(yaml.safe_dump(document, sort_keys=False))
    else:
        family = "drive"
        code = ErrorCode.DRIVE_TERM
        path = level_dir / "drive.yaml"
        document = yaml.safe_load(path.read_text())
        document["drive"]["extrinsic"][0]["value"] = "1.0 * unknown_meter"
        path.write_text(yaml.safe_dump(document, sort_keys=False))

    relocated_groups = config_dir / "vocabulary" / "meters.yml"
    relocated_groups.parent.mkdir()
    groups_path.rename(relocated_groups)
    relocated_variables = config_dir / "state" / "world.yml"
    relocated_variables.parent.mkdir()
    (config_dir / "variables.yaml").rename(relocated_variables)
    if family == "groups":
        relocated = relocated_groups
    else:
        relocated = level_dir / "mechanics" / "declarations.yml"
        relocated.parent.mkdir()
        (level_dir / f"{family}.yaml").rename(relocated)

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(config_dir, use_cache=False)

    assert code in {issue.code for issue in caught.value.issues}, str(caught.value)
    issue = next(issue for issue in caught.value.issues if issue.code == code)
    assert re.fullmatch(rf"{re.escape(str(relocated))}:\d+", issue.location or ""), str(caught.value)


@pytest.mark.parametrize("scope", ["pack", "level"])
def test_a_bars_declaration_refuses_naming_where_meters_went(tmp_path: Path, scope: str) -> None:
    """A meter is a bounded variable: a `bars` document is not a declaration family, and the
    refusal names the families that now carry what it used to declare."""
    config_dir = tmp_path / "pack"
    shutil.copytree(PACK, config_dir, ignore=shutil.ignore_patterns(".compiled"))
    target = config_dir if scope == "pack" else config_dir / "levels" / LEVEL
    (target / "bars.yaml").write_text(yaml.safe_dump({"bars": {"version": "2.0", "meters": [{"name": "energy"}]}}, sort_keys=False))

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(config_dir, use_cache=False)

    issue = next(issue for issue in caught.value.issues if issue.code == ErrorCode.DECLARATION_UNKNOWN)
    assert re.fullmatch(rf"{re.escape(str(target / 'bars.yaml'))}:\d+", issue.location or ""), str(caught.value)
    for family in ("'groups'", "'rules'", "'terminals'"):
        assert family in issue.message, issue.message


@pytest.mark.parametrize("problem", ["missing_member", "type", "initial_value"])
def test_affordance_column_mismatch_cites_the_offending_group(tmp_path, problem):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    path = pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    owners = [owner for owner in data["groups"]["groups"] if owner["kind"] == "affordance"]
    for owner in owners:
        owner["members"].append(
            {
                "id": "lit",
                "type": "bool",
                "initial_value": False,
                "expression": None,
                "lifetime": "episode",
                "bounds": None,
                "exposed_to": [],
                "readable_by": ["engine"],
                "writable_by": ["engine"],
            }
        )
    if problem == "missing_member":
        owners[-1]["members"].clear()
        marker = "members: []"
        expected = "must repeat the variable roster"
    elif problem == "type":
        owners[-1]["members"][0].update(type="scalar", initial_value=0.0)
        marker = "type: scalar"
        expected = "same schema"
    else:
        owners[-1]["members"][0]["initial_value"] = True
        marker = "initial_value: true"
        expected = "Only scalar"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    line = max(number for number, text in enumerate(path.read_text().splitlines(), 1) if marker in text)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    (issue,) = caught.value.issues
    assert expected in issue.message
    assert issue.location == f"{path}:{line}"


def test_variable_limit_can_be_crossed_in_a_world_fragment(tmp_path, monkeypatch):
    pack = shutil.copytree(PACK, tmp_path / "pack")
    raw = ParsedPack.from_experiment_dir(pack)
    count = len(raw.variables.declarations)
    monkeypatch.setattr(limits, "MAX_INDEX_ENTRIES", count)
    path = pack / "world.yml"
    row = {
        "id": "extra",
        "type": "scalar",
        "initial_value": 0.0,
        "expression": None,
        "lifetime": "episode",
        "bounds": None,
        "exposed_to": [],
        "readable_by": ["engine"],
        "writable_by": ["engine"],
    }
    path.write_text(yaml.safe_dump({"variables": {"traits": {}, "declarations": [row]}}, sort_keys=False))
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    # The same small test budget also overflows the independent affordance index.
    assert len(caught.value.issues) == 2
    offer, state = caught.value.issues
    assert offer.code == state.code == ErrorCode.CONFIG_LIMIT_EXCEEDED
    assert "Affordance name index" in offer.message and "VFS declaration index" in state.message
    name = raw.groups.affordances[count].name
    groups = pack / "groups.yaml"
    line = next(i for i, text in enumerate(groups.read_text().splitlines(), 1) if f"name: {name}" in text)
    assert offer.location == f"{groups}:{line}"
    assert state.location.startswith(f"{path}:")
