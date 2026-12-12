"""Tests for the `python -m townlet.universe` CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from scripts import validate_compiler_cli
from tests.test_townlet.helpers.meter_variables import keep_pack_meters_text
from townlet.universe import __main__ as compiler_cli
from townlet.universe.compiler import UniverseCompiler


def _copy_experiment(tmp_path: Path) -> Path:
    """Create a temporary copy of a v2.1 experiment pack for CLI tests."""
    source = Path("configs/test/model_config")
    dest = tmp_path / "model_config"
    shutil.copytree(source, dest)
    return dest


def _cache_path(config_dir: Path) -> Path:
    (path,) = (config_dir / ".compiled").glob("universe-*.msgpack")
    return path


def _level_rows(out: str) -> list[str]:
    """The level names of the per-level table that compile, validate and inspect print."""
    lines = out.splitlines()
    start = lines.index("Levels:") + 2  # skip the title and the column header
    rows = []
    for line in lines[start:]:
        if not line.startswith("  "):
            break
        rows.append(line.split()[0])
    return rows


def test_cli_compile_creates_cache(tmp_path, capsys) -> None:
    config_dir = _copy_experiment(tmp_path)

    exit_code = compiler_cli.main(["compile", str(config_dir)])

    assert exit_code == 0
    cache_path = _cache_path(config_dir)
    compiled = UniverseCompiler().compile(config_dir)
    assert cache_path == UniverseCompiler().cache_artifact_path(config_dir, compiled.metadata.provenance_id)

    out = capsys.readouterr().out
    assert "Compilation succeeded" in out
    assert "Universe" in out
    assert f"Cache artifact: {cache_path}" in out
    assert _level_rows(out) == compiled.available_levels


def test_cli_inspect_displays_metadata(tmp_path, capsys) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler_cli.main(["compile", str(config_dir)])
    capsys.readouterr()  # Clear compile output

    exit_code = compiler_cli.main(["inspect", str(_cache_path(config_dir))])

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Artifact path" in out
    assert "Config Hash" in out
    assert _level_rows(out) == ["L0_test"]


def test_cli_inspect_json_output(tmp_path, capsys) -> None:
    config_dir = _copy_experiment(tmp_path)
    compiler_cli.main(["compile", str(config_dir)])
    capsys.readouterr()

    exit_code = compiler_cli.main(["inspect", str(_cache_path(config_dir)), "--format", "json"])

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["metadata"]["universe_name"] == "Model Config (Test)"
    assert "primary_level" not in payload["metadata"]
    assert set(payload["levels"]) == {"L0_test"}
    assert payload["levels"]["L0_test"]["summary"]["level_name"] == "L0_test"

    assert compiler_cli.main(["inspect", str(config_dir), "--level", "L0_test", "--format", "json"]) == 0
    level_payload = json.loads(capsys.readouterr().out)
    assert level_payload["level"] == "L0_test"
    assert level_payload["token_census"] == payload["levels"]["L0_test"]["token_census"]


def test_cli_validate_skips_cache(tmp_path, capsys) -> None:
    config_dir = _copy_experiment(tmp_path)
    before = sorted((config_dir / ".compiled").glob("*"))

    exit_code = compiler_cli.main(["validate", str(config_dir)])

    assert exit_code == 0
    assert sorted((config_dir / ".compiled").glob("*")) == before
    out = capsys.readouterr().out
    assert "Validation succeeded" in out
    assert _level_rows(out) == ["L0_test"]


def test_cli_validate_prints_one_row_per_level(capsys) -> None:
    pack = Path("configs/default_curriculum")

    assert compiler_cli.main(["validate", str(pack)]) == 0

    assert _level_rows(capsys.readouterr().out) == UniverseCompiler().compile(pack, use_cache=False).available_levels


def test_cli_validate_reports_vfs_domain_errors_without_traceback(tmp_path, capsys) -> None:
    config_dir = _copy_experiment(tmp_path)
    (config_dir / "variables.yaml").write_text(
        keep_pack_meters_text(
            config_dir,
            """
variables:
  version: '1.0'
  traits: {}
  item_profiles: []
  declarations:
    - id: first
      readable_by: [engine, agent]
      writable_by: [engine]
      scope: global
      lifetime: persistent
      semantic_type: custom
      type: scalar
      exposed_to: []
      initial_value: 0.0
      bounds: null
      expression: second + 1
    - id: second
      readable_by: [engine, agent]
      writable_by: [engine]
      scope: global
      lifetime: persistent
      semantic_type: custom
      type: scalar
      exposed_to: []
      initial_value: 0.0
      bounds: null
      expression: first + 1
""",
        )
    )

    exit_code = compiler_cli.main(["validate", str(config_dir)])

    captured = capsys.readouterr()
    combined_output = captured.out + captured.err
    assert exit_code == 1
    assert "Compilation failed:" in captured.err
    assert "Circular dependency detected" in captured.err
    assert "Traceback" not in combined_output


def test_validate_compiler_script_validates_the_whole_pack(monkeypatch) -> None:
    captured: dict[str, list[str]] = {}

    def fake_run(cmd, cwd):
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(validate_compiler_cli.subprocess, "run", fake_run)

    validate_compiler_cli.run_cli_validate(Path("configs/test/model_config"))

    assert captured["cwd"] == validate_compiler_cli.REPO_ROOT
    assert captured["cmd"][-2:] == ["validate", str(Path("configs/test/model_config"))]
