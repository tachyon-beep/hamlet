"""A 0.3.0 pack loses the settings that nothing read. The tool leaves the rest of it alone."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.migration_0_2_1 import migrate
from scripts.migration_0_2_1.current import remaining
from scripts.validate_compiler_cli import CONFIGS_ROOT
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

#: How the packs of 0.3.0 wrote the field, among the lines that stay.
FORMS = {
    "block": (
        """\
# keep pack note
experiment:
  version: "1.0"
  experiment_name: "Simple"
  # keep metadata note
  metadata: {name: Simple, description: A pack}  # keep inline note
""",
        """\
# keep pack note
experiment:
  version: "1.0"
  # keep metadata note
  metadata: {name: Simple, description: A pack}  # keep inline note
""",
    ),
    "first": (
        "experiment:\n  experiment_name: Simple\n  version: '1.0'\n  metadata: {name: Simple, description: A pack}\n",
        "experiment:\n  version: '1.0'\n  metadata: {name: Simple, description: A pack}\n",
    ),
    "flow": (
        "experiment: {version: '1.0', experiment_name: Simple, metadata: {name: Simple, description: A pack}}\n",
        "experiment: {version: '1.0', metadata: {name: Simple, description: A pack}}\n",
    ),
}


def _pack(tmp_path: Path, experiment: str) -> Path:
    """A shipped pack is current in every other family, as a 0.3.0 pack is."""
    pack = tmp_path / "old"
    shutil.copytree(CONFIGS_ROOT / "simple", pack, ignore=shutil.ignore_patterns(".compiled"))
    (pack / "experiment.yaml").write_text(experiment)
    return pack


def _files(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("form", sorted(FORMS))
def test_a_0_3_0_pack_loses_only_the_experiment_name(tmp_path: Path, form: str) -> None:
    before, after = FORMS[form]
    source, target = _pack(tmp_path, before), tmp_path / "new"
    with pytest.raises(CompilationError, match="Remove experiment_name"):
        UniverseCompiler().compile(source, use_cache=False, write_cache=False)
    result = subprocess.run([sys.executable, "-m", "scripts.migration_0_2_1", str(source), str(target)], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"Migrated configurations to {target}.\nValidate each pack before training.\n"
    assert _files(target) == {**_files(source), "experiment.yaml": after.encode()}
    assert remaining(target) == {}
    UniverseCompiler().compile(target, use_cache=False, write_cache=False)

    migrate(target, tmp_path / "again")
    assert _files(tmp_path / "again") == _files(target)


def test_a_0_3_0_pack_with_a_direct_head_becomes_the_shipped_pack(tmp_path: Path) -> None:
    shipped, source, target = CONFIGS_ROOT / "test/model_config", tmp_path / "old", tmp_path / "new"
    shutil.copytree(shipped, source, ignore=shutil.ignore_patterns(".compiled"))
    current = _files(source)
    for name, line, retired in (
        ("experiment.yaml", "experiment:\n", "  experiment_name: Model config\n"),
        ("brain.yaml", "  head:\n", "    activation: relu\n    layer_norm: true\n    dropout: 0.0\n"),
    ):
        text = (source / name).read_text()
        assert text.count(line) == 1
        (source / name).write_text(text.replace(line, line + retired))
    with pytest.raises(CompilationError, match="No layer would use it") as refused:
        UniverseCompiler().compile(source, use_cache=False, write_cache=False)
    assert len(refused.value.issues) == 4
    migrate(source, target)
    assert _files(target) == current
    assert remaining(target) == {}
    UniverseCompiler().compile(target, use_cache=False, write_cache=False)


def test_a_name_that_another_field_borrows_is_refused(tmp_path: Path) -> None:
    source = _pack(
        tmp_path,
        "experiment:\n  version: '1.0'\n  experiment_name: &name Simple\n  metadata: {name: *name, description: A pack}\n",
    )
    with pytest.raises(ValueError, match=r"old/experiment\.yaml: .*Expand shared YAML aliases"):
        migrate(source, tmp_path / "new")
    assert not (tmp_path / "new").exists()
    assert yaml.safe_load((source / "experiment.yaml").read_text())["experiment"]["metadata"]["name"] == "Simple"
