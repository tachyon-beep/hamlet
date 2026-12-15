"""Success, validation errors and caching through the public compile result API."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pytest

from townlet.universe.__main__ import main
from townlet.universe.authoring import compile_result
from townlet.universe.error_codes import ErrorCode
from townlet.universe.stages import CompilationStage


def _copy(tmp_path: Path, name: str) -> Path:
    return Path(shutil.copytree(Path("configs/test") / name, tmp_path / name, ignore=shutil.ignore_patterns(".compiled")))


@pytest.mark.parametrize("name", ["items_smoke", "token_sums_only", "vfs_type_mismatch", "vfs_undefined_var", "vfs_circular_dependency"])
def test_result_matches_cli_validation_without_cache_io(name, tmp_path, capsys):
    pack = _copy(tmp_path, name)
    result = compile_result(pack, cache="off")
    assert (result.universe is not None) == (main(["validate", str(pack)]) == 0)
    output = capsys.readouterr()
    assert not (pack / ".compiled").exists()
    json.dumps([asdict(diagnostic) for diagnostic in result.diagnostics])
    for diagnostic in result.diagnostics:
        assert diagnostic.stage in {stage.label for stage in CompilationStage}
        assert diagnostic.message
    if name.startswith("vfs_"):
        assert result.universe is None
        errors = [issue for issue in result.diagnostics if issue.severity == "error"]
        assert errors
        for issue in errors:
            assert issue.stage in output.err
            assert issue.code and issue.code in output.err
            assert issue.location and issue.location in output.err
    else:
        assert result.universe is not None
        assert result.universe.available_levels
        assert all(issue.severity != "error" for issue in result.diagnostics)
        if name == "token_sums_only":
            assert any(issue.severity == "warning" and issue.help_ref for issue in result.diagnostics)


def test_missing_directory_returns_a_located_preflight_diagnostic(tmp_path):
    pack = tmp_path / "missing"
    result = compile_result(pack, cache="off")
    assert result.universe is None
    issue = result.diagnostics[0]
    assert (issue.code, issue.location, issue.severity, issue.stage) == (
        ErrorCode.CONFIG_PATH_INVALID,
        f"{pack}:1",
        "error",
        CompilationStage.PREFLIGHT.label,
    )
    assert not pack.exists()


def test_cache_modes_do_not_confuse_read_only_with_no_access(tmp_path, monkeypatch):
    from townlet.universe.compiled import CompiledUniverse
    from townlet.universe.raw_configs_v21 import RawConfigsV21

    pack = _copy(tmp_path, "token_sums_only")
    assert compile_result(pack, cache="read").universe is not None
    assert not (pack / ".compiled").exists()
    built = compile_result(pack, cache="read_write")
    (artifact,) = (pack / ".compiled").iterdir()
    before = artifact.read_bytes(), artifact.stat().st_mtime_ns

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected cache read or repeated lowering")

    with monkeypatch.context() as scoped:
        scoped.setattr(RawConfigsV21, "from_declarations", unexpected)
        warm = compile_result(pack, cache="read")
        assert warm.universe is not None and warm.diagnostics == built.diagnostics
    with monkeypatch.context() as scoped:
        scoped.setattr(CompiledUniverse, "load_from_cache", unexpected)
        assert compile_result(pack, cache="off").diagnostics == built.diagnostics
    assert before == (artifact.read_bytes(), artifact.stat().st_mtime_ns)
    artifact.write_bytes(b"unreadable")
    assert compile_result(pack, cache="read").universe is not None
    assert artifact.read_bytes() == b"unreadable"
    assert compile_result(pack, cache="read_write").universe is not None
    assert CompiledUniverse.load_from_cache(artifact).available_levels


def test_argument_and_engine_errors_do_not_masquerade_as_source_diagnostics(tmp_path, monkeypatch):
    from townlet.universe.compiler import UniverseCompiler

    pack = _copy(tmp_path, "items_smoke")
    with pytest.raises(ValueError, match="cache"):
        compile_result(pack, cache="unknown")

    def defect(*args, **kwargs):
        raise RuntimeError("broken compiler")

    monkeypatch.setattr(UniverseCompiler, "compile", defect)
    with pytest.raises(RuntimeError, match="broken compiler"):
        compile_result(pack, cache="off")
