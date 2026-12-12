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


def test_level_rules_reject_duplicate_rule(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    rules_path = config_dir / "levels" / "L0_test" / "rules.yaml"
    rules_doc = yaml.safe_load(rules_path.read_text())
    rules_doc["rules"]["rules"].append(rules_doc["rules"]["rules"][0].copy())
    rules_path.write_text(yaml.safe_dump(rules_doc, sort_keys=False))

    with pytest.raises(CompilationError, match="Duplicate.*rule"):
        UniverseCompiler().compile(config_dir, primary_level="L0_test", use_cache=False)


def test_level_rules_need_no_pack_declaration(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    assert not (config_dir / "rules.yaml").exists()
    path = config_dir / "levels" / "L0_test" / "rules.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["rules"]["rules"] = []
    path.write_text(yaml.safe_dump(doc, sort_keys=False))

    UniverseCompiler().compile(config_dir, primary_level="L0_test", use_cache=False)


def test_a_rule_writing_an_undeclared_variable_refuses_at_its_line(tmp_path: Path) -> None:
    """A meter's rates are rules; a rule must write a declared variable (formerly a bars meter naming no variable)."""
    config_dir = _copy_experiment(tmp_path)
    rules_path = config_dir / "levels" / "L0_test" / "rules.yaml"
    rules_doc = yaml.safe_load(rules_path.read_text())
    ghost = {**rules_doc["rules"]["rules"][0], "id": "ghost_rule"}
    ghost["writes"] = [{**ghost["writes"][0], "variable_id": "ghost"}]
    rules_doc["rules"]["rules"].append(ghost)
    rules_path.write_text(yaml.safe_dump(rules_doc, sort_keys=False))

    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(config_dir, primary_level="L0_test", use_cache=False)
    (issue,) = [issue for issue in caught.value.issues if issue.code == "UAC-STATIC-WRITE"]
    assert "'ghost' names no variable" in issue.message
    assert issue.location is not None and issue.location.startswith(f"{rules_path}:")


def test_validate_v21_semantics_rejects_level_affordance_vocab_mismatch(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    affordances_path = config_dir / "levels" / "L0_test" / "affordances.yaml"
    affordances_doc = yaml.safe_load(affordances_path.read_text())
    affordances_doc["affordances"]["affordances"] = [aff for aff in affordances_doc["affordances"]["affordances"] if aff["name"] != "WORK"]
    affordances_path.write_text(yaml.safe_dump(affordances_doc, sort_keys=False))

    raw = load_v21_configs(config_dir)

    with pytest.raises(CompilationError, match="AFFORDANCE_VOCAB_MISMATCH"):
        validate_v21_semantics(raw, config_dir, source_map=None)


def test_validate_v21_semantics_rejects_affordance_interaction_with_unknown_meter(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    affordances_path = config_dir / "levels" / "L0_test" / "affordances.yaml"
    affordances_doc = yaml.safe_load(affordances_path.read_text())
    affordances_doc["affordances"]["affordances"][0]["interactions"]["on_start"][0]["modify"] = "bogus_meter"
    affordances_path.write_text(yaml.safe_dump(affordances_doc, sort_keys=False))

    # A write target is a variable: the one namespace refuses an unknown one at reference resolution.
    with pytest.raises(CompilationError, match="'bogus_meter' names no variable"):
        UniverseCompiler().compile(config_dir, primary_level="L0_test", use_cache=False)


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
