"""Direct tests for extracted universe compiler stage modules."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from townlet.universe.compiler import UniverseCompiler
from townlet.universe.declarations import DeclarationStore
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError
from townlet.universe.loaders.v21 import load_v21_configs
from townlet.universe.validation.references import build_symbol_table, resolve_references
from townlet.universe.validation.semantics import select_primary_level, validate_v21_semantics


def _copy_experiment(tmp_path: Path) -> Path:
    source = Path("configs/test/model_config")
    dest = tmp_path / source.name
    shutil.copytree(source, dest)
    return dest


def test_load_v21_configs_returns_raw_configs(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)

    raw = load_v21_configs(config_dir)

    assert "L0_test" in raw.levels


def test_load_v21_configs_loads_root_optional_artifacts(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    (config_dir / "action_labels.yaml").write_text(yaml.safe_dump({"action_labels": {"custom": {0: "PORT"}}}))

    raw = load_v21_configs(config_dir)

    assert raw.variables is not None
    assert raw.effects is not None
    assert raw.action_label_overrides == {0: "PORT"}
    assert raw.variables.declarations
    assert "position" in {var.id for var in raw.variables.declarations}


def test_discovery_checks_optional_document_yaml_syntax(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    (config_dir / "action_labels.yaml").write_text("custom: [broken: yaml")

    with pytest.raises(CompilationError) as caught:
        DeclarationStore.discover(config_dir)

    issue = next(issue for issue in caught.value.issues if issue.code == ErrorCode.YAML_SYNTAX_ERROR)
    assert str(config_dir / "action_labels.yaml") in (issue.location or "")


def test_resolve_references_accepts_valid_pack(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    raw = load_v21_configs(config_dir)
    symbol_table = build_symbol_table(raw)

    resolve_references(raw, symbol_table, config_dir)


def test_resolve_references_validates_dac_bar_references(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    drive_path = config_dir / "levels" / "L0_test" / "drive.yaml"
    drive_doc = yaml.safe_load(drive_path.read_text())
    drive_doc["drive"]["modifiers"]["energy_crisis"]["bar"] = "missing_energy"
    drive_path.write_text(yaml.safe_dump(drive_doc))
    raw = load_v21_configs(config_dir)
    symbol_table = build_symbol_table(raw)

    with pytest.raises(CompilationError, match="Modifier 'energy_crisis' references undefined bar: missing_energy"):
        resolve_references(raw, symbol_table, config_dir)


def test_resolve_references_allows_profile_vfs_variables_in_dac(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    (config_dir / "variables.yaml").write_text(
        yaml.safe_dump(
            {
                "variables": {
                    "version": "1.0",
                    "item_profiles": [],
                    "declarations": [
                        {
                            "readable_by": ["engine", "agent"],
                            "writable_by": ["engine"],
                            "id": "hunger_pressure",
                            "scope": "global",
                            "type": "scalar",
                            "lifetime": "persistent",
                            "semantic_type": "custom",
                            "exposed_to": [],
                            "initial_value": 0.0,
                        }
                    ],
                }
            },
            sort_keys=False,
        )
    )
    drive_path = config_dir / "levels" / "L0_test" / "drive.yaml"
    drive_doc = yaml.safe_load(drive_path.read_text())
    drive_doc["drive"]["extrinsic"]["variable_bonuses"] = [{"variable": "hunger_pressure", "weight": 0.25}]
    drive_path.write_text(yaml.safe_dump(drive_doc, sort_keys=False))

    raw = load_v21_configs(config_dir)
    symbol_table = build_symbol_table(raw)

    resolve_references(raw, symbol_table, config_dir)


def test_discovery_rejects_level_directory_directly(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)

    with pytest.raises(CompilationError, match="Cannot validate level directory directly") as caught:
        DeclarationStore.discover(config_dir / "levels" / "L0_test")

    assert any(issue.code == ErrorCode.SCOPING_LEVEL_DIRECTORY for issue in caught.value.issues)


def test_select_primary_level_rejects_unknown_level() -> None:
    levels = {"L0_test": object()}

    with pytest.raises(ValueError, match="Primary level 'missing' not found"):
        select_primary_level(levels, "missing")


def test_select_primary_level_requires_explicit_level() -> None:
    levels = {"L0_test": object()}

    with pytest.raises(ValueError, match="explicit primary_level"):
        select_primary_level(levels, None)


@pytest.mark.parametrize(("key", "value"), [("costs", {"energy": 1.0}), ("enabled_by_default", False)])
def test_load_v21_configs_rejects_removed_action_fields(tmp_path: Path, key: str, value: object) -> None:
    config_dir = _copy_experiment(tmp_path)
    actions_path = config_dir / "actions.yaml"
    actions_doc = yaml.safe_load(actions_path.read_text())
    actions_doc["actions"]["custom_actions"][0][key] = value
    actions_path.write_text(yaml.safe_dump(actions_doc, sort_keys=False))

    with pytest.raises(CompilationError) as exc_info:
        load_v21_configs(config_dir)

    error_msg = str(exc_info.value)
    assert key in error_msg
    assert "extra" in error_msg.lower() or "not permitted" in error_msg.lower()


@pytest.mark.parametrize("endpoint", ["source", "target"])
def test_level_cascade_rejects_unknown_meter(tmp_path: Path, endpoint: str) -> None:
    config_dir = _copy_experiment(tmp_path)
    bars_path = config_dir / "levels" / "L0_test" / "bars.yaml"
    bars_doc = yaml.safe_load(bars_path.read_text())
    bars_doc["bars"]["cascades"][0][endpoint] = "missing_meter"
    bars_path.write_text(yaml.safe_dump(bars_doc, sort_keys=False))

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(config_dir, primary_level="L0_test", use_cache=False)

    issue = next(issue for issue in caught.value.issues if issue.code == ErrorCode.UAC_RES_CASCADE)
    assert f"unknown {endpoint} meter 'missing_meter'" in issue.message
    assert issue.location is not None and issue.location.startswith(f"{bars_path}:")


def test_level_cascades_reject_cycle(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    bars_path = config_dir / "levels" / "L0_test" / "bars.yaml"
    bars_doc = yaml.safe_load(bars_path.read_text())
    bars_doc["bars"]["cascades"].append({"source": "health", "target": "satiation", "threshold": 0.3, "strength": 0.1})
    bars_path.write_text(yaml.safe_dump(bars_doc, sort_keys=False))

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(config_dir, primary_level="L0_test", use_cache=False)

    issue = next(issue for issue in caught.value.issues if issue.code == ErrorCode.CASCADE_CYCLE)
    assert "satiation" in issue.message and "health" in issue.message
    assert issue.location is not None and issue.location.startswith(f"{bars_path}:")


@pytest.mark.parametrize(("field", "value"), [("bar", "missing_meter"), ("affordances", ["missing_affordance"])])
def test_level_modulation_rejects_unknown_reference(tmp_path: Path, field: str, value: str | list[str]) -> None:
    config_dir = _copy_experiment(tmp_path)
    affordances_path = config_dir / "levels" / "L0_test" / "affordances.yaml"
    affordances_doc = yaml.safe_load(affordances_path.read_text())
    affordances_doc["affordances"]["modulations"][0][field] = value
    affordances_path.write_text(yaml.safe_dump(affordances_doc, sort_keys=False))

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(config_dir, primary_level="L0_test", use_cache=False)

    issue = next(issue for issue in caught.value.issues if issue.code == ErrorCode.MODULATION_INVALID_REFERENCE)
    assert (value if isinstance(value, str) else value[0]) in issue.message
    assert issue.location is not None and issue.location.startswith(f"{affordances_path}:")


def test_level_bars_reject_duplicate_cascade(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    bars_path = config_dir / "levels" / "L0_test" / "bars.yaml"
    bars_doc = yaml.safe_load(bars_path.read_text())
    bars_doc["bars"]["cascades"].append(bars_doc["bars"]["cascades"][0].copy())
    bars_path.write_text(yaml.safe_dump(bars_doc, sort_keys=False))

    with pytest.raises(CompilationError, match="Duplicate.*cascade"):
        UniverseCompiler().compile(config_dir, primary_level="L0_test", use_cache=False)


def test_level_cascades_and_modulations_need_no_pack_declaration(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    level_path = config_dir / "levels" / "L0_test"
    for family, mechanic in (("bars", "cascades"), ("affordances", "modulations")):
        path = level_path / f"{family}.yaml"
        doc = yaml.safe_load(path.read_text())
        doc[family][mechanic] = []
        path.write_text(yaml.safe_dump(doc, sort_keys=False))

    UniverseCompiler().compile(config_dir, primary_level="L0_test", use_cache=False)


def test_validate_v21_semantics_rejects_level_meter_vocab_mismatch(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    bars_path = config_dir / "levels" / "L0_test" / "bars.yaml"
    bars_doc = yaml.safe_load(bars_path.read_text())
    bars_doc["bars"]["meters"] = bars_doc["bars"]["meters"][1:]
    bars_path.write_text(yaml.safe_dump(bars_doc, sort_keys=False))

    raw = load_v21_configs(config_dir)

    with pytest.raises(CompilationError, match="METER_VOCAB_MISMATCH"):
        validate_v21_semantics(raw, config_dir, source_map=None)


def test_validate_v21_semantics_rejects_level_affordance_vocab_mismatch(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    affordances_path = config_dir / "levels" / "L0_test" / "affordances.yaml"
    affordances_doc = yaml.safe_load(affordances_path.read_text())
    affordances_doc["affordances"]["affordances"] = [aff for aff in affordances_doc["affordances"]["affordances"] if aff["name"] != "WORK"]
    affordances_path.write_text(yaml.safe_dump(affordances_doc, sort_keys=False))

    raw = load_v21_configs(config_dir)

    with pytest.raises(CompilationError, match="AFFORDANCE_VOCAB_MISMATCH"):
        validate_v21_semantics(raw, config_dir, source_map=None)


def test_validate_v21_semantics_rejects_affordance_cost_with_unknown_meter(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    affordances_path = config_dir / "levels" / "L0_test" / "affordances.yaml"
    affordances_doc = yaml.safe_load(affordances_path.read_text())
    affordances_doc["affordances"]["affordances"][0]["costs"]["bogus_meter"] = 1.0
    affordances_path.write_text(yaml.safe_dump(affordances_doc, sort_keys=False))

    raw = load_v21_configs(config_dir)

    with pytest.raises(CompilationError, match="AFFORDANCE_INVALID_METER"):
        validate_v21_semantics(raw, config_dir, source_map=None)


def test_validate_v21_semantics_rejects_affordance_interaction_with_unknown_meter(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    affordances_path = config_dir / "levels" / "L0_test" / "affordances.yaml"
    affordances_doc = yaml.safe_load(affordances_path.read_text())
    affordances_doc["affordances"]["affordances"][0]["interactions"]["on_start"][0]["modify"] = "bar.bogus_meter"
    affordances_path.write_text(yaml.safe_dump(affordances_doc, sort_keys=False))

    raw = load_v21_configs(config_dir)

    with pytest.raises(CompilationError, match="AFFORDANCE_INVALID_METER"):
        validate_v21_semantics(raw, config_dir, source_map=None)


def test_validate_v21_semantics_rejects_unknown_enabled_affordance(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    training_path = config_dir / "levels" / "L0_test" / "curriculum.yaml"
    training_doc = yaml.safe_load(training_path.read_text())
    training_doc["curriculum"]["enabled_affordances"].append("BOGUS_JOB")
    training_path.write_text(yaml.safe_dump(training_doc, sort_keys=False))

    raw = load_v21_configs(config_dir)

    with pytest.raises(CompilationError, match="ENABLED_AFFORDANCES_INVALID"):
        validate_v21_semantics(raw, config_dir, source_map=None)


def test_validate_v21_semantics_has_no_fallback_for_required_training_fields(tmp_path: Path) -> None:
    """Schema-erased required fields must fail instead of acquiring compatibility defaults.

    (`population.size` is no longer read here: under S1 the capacity check is per world.)
    """
    config_dir = _copy_experiment(tmp_path)
    raw = load_v21_configs(config_dir)
    del raw.levels["L0_test"].curriculum.curriculum.enabled_affordances

    with pytest.raises(AttributeError, match="enabled_affordances"):
        validate_v21_semantics(raw, config_dir, source_map=None)


def test_validate_v21_semantics_rejects_grid_capacity_exceeded(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    arena_path = config_dir / "levels" / "L0_test" / "arena.yaml"
    arena = yaml.safe_load(arena_path.read_text())
    for axis in arena["arena"]["axes"]:
        axis["size"] = 2
    arena_path.write_text(yaml.safe_dump(arena))

    raw = load_v21_configs(config_dir)

    with pytest.raises(CompilationError, match="GRID_CAPACITY_EXCEEDED"):
        validate_v21_semantics(raw, config_dir, source_map=None)
