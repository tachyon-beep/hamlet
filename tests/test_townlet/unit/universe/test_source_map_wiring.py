"""Tests for SourceMap wiring: compile diagnostics carry file:line provenance."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
import yaml

from townlet.universe.compiler import UniverseCompiler
from townlet.universe.declarations import DeclarationStore
from townlet.universe.errors import CompilationError


def _copy_experiment(tmp_path: Path) -> Path:
    source = Path("configs/test/model_config")
    dest = tmp_path / source.name
    shutil.copytree(source, dest)
    return dest


def test_build_pack_source_map_records_affordance_lines() -> None:
    source_map = DeclarationStore.discover(Path("configs/test/model_config")).source_map

    located = source_map.lookup("levels/L0_test/affordances:EAT")
    assert located is not None
    path, _, line = located.rpartition(":")
    assert path.endswith("affordances.yaml")
    assert line.isdigit() and int(line) > 0


def test_build_pack_source_map_records_drive_modifier_lines() -> None:
    source_map = DeclarationStore.discover(Path("configs/test/model_config")).source_map

    located = source_map.lookup("levels/L0_test/drive:modifiers.energy_crisis")
    assert located is not None
    assert re.search(r"drive\.yaml:\d+$", located)


def test_build_pack_source_map_records_cascade_lines() -> None:
    """A cascade is a rule; its condition is located at its own line."""
    source_map = DeclarationStore.discover(Path("configs/test/model_config")).source_map
    rules_doc = yaml.safe_load(Path("configs/test/model_config/levels/L0_test/rules.yaml").read_text())
    cascades = [index for index, rule in enumerate(rules_doc["rules"]["rules"]) if rule["id"].startswith("cascade_")]
    assert cascades, "test pack must declare at least one cascade rule"
    index = cascades[0]
    key = f"levels/L0_test/rules:rules[{index}].condition"

    origin = source_map.lookup_origin(key)
    assert origin is not None
    assert origin.pointer == f"rules[{index}].condition"
    assert origin.line is not None
    expected = f"condition: {rules_doc['rules']['rules'][index]['condition']}"
    assert origin.path.read_text().splitlines()[origin.line - 1].strip() == expected


def test_drive_term_error_carries_drive_line(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    drive_path = config_dir / "levels" / "L0_test" / "drive.yaml"
    drive_doc = yaml.safe_load(drive_path.read_text())
    drive_doc["drive"]["intrinsic"]["weight"] = "where(missing_energy >= 0.2, 1.0, 0.0)"
    drive_path.write_text(yaml.safe_dump(drive_doc))

    with pytest.raises(CompilationError) as excinfo:
        UniverseCompiler().compile(config_dir, primary_level="L0_test", use_cache=False)

    message = str(excinfo.value)
    assert "DRIVE-TERM" in message and "missing_energy" in message
    line = re.search(r"drive\.yaml:(\d+)", message)
    assert line, message
    assert drive_path.read_text().splitlines()[int(line.group(1)) - 1].strip().startswith("weight:")


def test_affordance_semantic_error_carries_affordances_line(tmp_path: Path) -> None:
    config_dir = _copy_experiment(tmp_path)
    aff_path = config_dir / "levels" / "L0_test" / "affordances.yaml"
    aff_doc = yaml.safe_load(aff_path.read_text())
    aff_doc["affordances"]["affordances"][0]["interactions"]["on_start"].append({"modify": "ghost_meter", "value": "1.0"})
    aff_path.write_text(yaml.safe_dump(aff_doc))

    with pytest.raises(CompilationError) as excinfo:
        UniverseCompiler().compile(config_dir, primary_level="L0_test", use_cache=False)

    message = str(excinfo.value)
    assert "EFFECT-COMPILE" in message and "ghost_meter" in message
    assert re.search(r"affordances\.yaml:\d+", message), message
