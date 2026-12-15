"""Validation diagnostics follow declaration identity rather than YAML filenames."""

from __future__ import annotations

import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from townlet.config.items_config import ItemAppearanceRuleConfig, ItemsAppearanceConfig, ItemsCatalogConfig, ItemTypeConfig
from townlet.config.variables_config import VariablesConfig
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
def test_malformed_fragmented_item_profile_reports_its_own_origin(tmp_path, filename):
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack)
    malformed = pack / filename
    malformed.write_text("variables:\n  item_profiles:\n    - bad: value\n")
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    issue = next(issue for issue in caught.value.issues if issue.code == ErrorCode.LOAD_ERROR and "item_profiles" in issue.message)
    assert issue.location == f"{malformed}:3"


def test_affordance_scope_variable_refuses_in_a_drive_term(tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(PACK, pack)
    variable_path = pack / "variables.yaml"
    variables = yaml.safe_load(variable_path.read_text())
    variables["variables"]["declarations"].append(
        dict(
            readable_by=["engine", "agent"],
            writable_by=["engine"],
            id="score",
            scope="affordance",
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
        ("affordances", "affordances", "environment", ErrorCode.AFFORDANCE_VOCAB_MISMATCH),
    ],
)
def test_lockstep_diagnostics_name_both_relocated_declarations(
    tmp_path: Path, mismatch: str, family: str, declared_by: str, code: ErrorCode
) -> None:
    raw = ParsedPack.from_experiment_dir(PACK)
    level = raw.levels[LEVEL]
    if mismatch == "affordances":
        level.affordances.affordances.pop()

    environment_path = tmp_path / "transport" / "vocabulary.yml"
    level_path = tmp_path / "levels" / LEVEL / "rules" / "mechanics.yml"
    source_map = SourceMap()
    source_map.record(declared_by, environment_path, 4)
    source_map.record(f"levels/{LEVEL}/{family}", level_path, 37)

    with pytest.raises(CompilationError) as caught:
        validate_pack_semantics(raw, PACK, source_map)

    issue = next(issue for issue in caught.value.issues if issue.code == code)
    assert issue.location == f"{level_path}:37"
    assert f"{environment_path}:4" in issue.message
    assert ".yaml" not in issue.message


@pytest.mark.parametrize(
    ("limit_name", "family", "code"),
    [
        ("MAX_AFFORDANCES", "environment", ErrorCode.CONFIG_LIMIT_EXCEEDED),
        ("MAX_VARIABLES", "variables", ErrorCode.CONFIG_LIMIT_EXCEEDED),
        ("MAX_ACTIONS", "actions", ErrorCode.CONFIG_LIMIT_EXCEEDED),
        ("MAX_GRID_CELLS", f"levels/{LEVEL}/arena", ErrorCode.GRID_SIZE_LIMIT_EXCEEDED),
        ("MAX_ITEM_TYPES", "items", ErrorCode.ITEM_TYPES_LIMIT_EXCEEDED),
    ],
)
def test_limit_diagnostics_use_relocated_family_origin(tmp_path: Path, monkeypatch, limit_name: str, family: str, code: ErrorCode) -> None:
    raw = ParsedPack.from_experiment_dir(PACK)
    if limit_name == "MAX_ITEM_TYPES":
        item_type = ItemTypeConfig.model_validate(
            {
                "id": "tool",
                "name": "Tool",
                "icon": "t",
                "exclusive": True,
                "item_profile": "tool",
                "duration": None,
                "cooldown": None,
                "interactions": {"on_pickup": [], "on_use": [], "on_drop": [], "local_commands": [], "inventory_commands": []},
            }
        )
        raw = replace(
            raw,
            family_values={
                **raw.family_values,
                "items": ItemsCatalogConfig(version="1.0", item_types=[item_type], max_items_per_agent=1, max_items_in_world=1),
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
    terminals = CompiledTerminals((lethal_terminal("energy"), lethal_terminal("health")))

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
    declarations = [
        {
            "readable_by": ["engine", "agent"],
            "writable_by": ["engine"],
            "id": identifier,
            "scope": scope,
            "type": "scalar",
            "bounds": None,
            "initial_value": 0.0,
            "lifetime": "episode",
            "expression": None,
            "exposed_to": [],
            **({"item_profile": profile} if profile is not None else {}),
        }
        for identifier, scope, profile in (
            ("world", "global", None),
            ("agent", "agent", None),
            ("shared", "item", "tool"),
            ("shared", "item", "food"),
        )
    ]
    raw = replace(
        raw,
        family_values={
            **raw.family_values,
            "variables": VariablesConfig(
                version="1.0",
                traits={},
                item_profiles=["tool", "food"],
                declarations=declarations,
            ),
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
    environment_path = config_dir / "environment.yaml"
    level_dir = config_dir / "levels" / LEVEL
    if failure == "limit":
        family = "variables"
        code = ErrorCode.CONFIG_LIMIT_EXCEEDED
        monkeypatch.setattr(limits, "MAX_VARIABLES", 0)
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

    relocated_environment = config_dir / "vocabulary" / "world.yml"
    relocated_environment.parent.mkdir()
    environment_path.rename(relocated_environment)
    relocated_variables = config_dir / "state" / "meters.yml"
    relocated_variables.parent.mkdir()
    (config_dir / "variables.yaml").rename(relocated_variables)
    if family == "variables":
        relocated = relocated_variables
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
    for family in ("'variables'", "'rules'", "'terminals'"):
        assert family in issue.message, issue.message
