"""End-to-end checks for the shared configuration migration."""

import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.migration_0_2_1 import migrate


def _files(root: Path) -> dict[Path, bytes]:
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def source(tmp_path: Path) -> Path:
    source = tmp_path / "packs"
    pack = source / "nested" / "example"
    level = pack / "levels" / "L1"
    level.mkdir(parents=True)
    (pack / ".compiled").mkdir()
    (pack / ".compiled" / "universe.msgpack").write_bytes(b"obsolete")
    (pack / "README.md").write_text("Do not edit other files.\n")
    (pack / "shared.yml").write_text(
        "brain: {head: {type: q, hidden: [32]}}  # shared\n"
        "---\n"
        "curriculum:\n"
        "  enabled_actions: null\n"
        "  day_length: {period_of: day_phase}\n"
    )
    (level / "layout.yaml").write_text(
        "arena:\n"
        "  boundary: [wrap, clamp]\n"
        '  map: {rows: ["#..#"], legend: {"#": blocked, ".": free}}\n'
        "  placement: {resample: never, affordances: {}}\n"
        "  spawn: {type: fixed, at: [1, 0]}\n"
    )
    return source


def test_cli_handles_all_steps_without_changing_input_and_is_idempotent(source: Path, tmp_path: Path) -> None:
    original = _files(source)
    target = tmp_path / "converted"
    result = subprocess.run([sys.executable, "-m", "scripts.migration_0_2_1", str(source), str(target)], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert _files(source) == original
    pack = target / "nested" / "example"
    level = pack / "levels" / "L1"
    assert not (pack / ".compiled").exists()
    assert (pack / "README.md").read_bytes() == original[Path("nested/example/README.md")]
    shared = (pack / "shared.yml").read_text()
    assert "# shared" in shared
    assert yaml.safe_load(shared) == {
        "brain": {"head": {"type": "q", "hidden": [32], "activation": "relu", "layer_norm": True, "dropout": 0.0}}
    }
    assert yaml.safe_load((level / "level.yaml").read_text()) == {
        "level": {"enabled_actions": {"custom": []}, "day_length": {"period_of": "day_phase"}}
    }
    assert yaml.safe_load((level / "layout.yaml").read_text())["arena"]["max_structure_regions"] == 1
    repeated = tmp_path / "repeated"
    migrate(target, repeated)
    assert _files(target) == _files(repeated)


def test_failing_final_step_leaves_no_partial_tree(source: Path, tmp_path: Path) -> None:
    layout = source / "nested/example/levels/L1/layout.yaml"
    layout.write_text(layout.read_text().replace("#..#", "#?.#"))
    original = _files(source)
    with pytest.raises(ValueError, match=r"(?s)layout\.yaml.*unknown map character"):
        migrate(source, tmp_path / "converted")
    assert list(tmp_path.iterdir()) == [source]
    assert _files(source) == original


def test_refuses_duplicate_yaml_keys_before_any_edit(source: Path, tmp_path: Path) -> None:
    (source / "dup.yaml").write_text("brain: {head: {type: q, type: dueling_q}}\n")
    with pytest.raises(ValueError, match=r"dup\.yaml.*Duplicate declaration key 'type'"):
        migrate(source, tmp_path / "converted")
    assert list(tmp_path.iterdir()) == [source]


def test_refuses_existing_or_nested_destinations(source: Path, tmp_path: Path) -> None:
    existing = tmp_path / "converted"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        migrate(source, existing)
    with pytest.raises(ValueError, match="inside"):
        migrate(source, source / "nested/copy")
    assert not (source / "nested/copy").exists()
    dangling = tmp_path / "link"
    dangling.symlink_to(tmp_path / "absent")
    with pytest.raises(FileExistsError):
        migrate(source, dangling)
    assert dangling.is_symlink() and not dangling.exists()


def test_refuses_links_in_input_without_writing_through_them(source: Path, tmp_path: Path) -> None:
    external = tmp_path / "external.yml"
    external.write_text("brain: {head: {type: q, hidden: []}}\n")
    (source / "other.yml").symlink_to(external)
    with pytest.raises(ValueError, match="other.yml"):
        migrate(source, tmp_path / "converted")
    assert external.read_text() == "brain: {head: {type: q, hidden: []}}\n"
    assert not (tmp_path / "converted").exists()


def test_require_a_pack_root_or_tree_of_packs(source: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pack root"):
        migrate(source / "nested/example/levels/L1", tmp_path / "converted")
    assert not (tmp_path / "converted").exists()


def test_cli_error_points_back_to_the_input_not_the_temporary_copy(source: Path, tmp_path: Path):
    layout = source / "nested/example/levels/L1/layout.yaml"
    layout.write_text(layout.read_text().replace("#..#", "#?.#"))
    target = tmp_path / "converted"
    result = subprocess.run([sys.executable, "-m", "scripts.migration_0_2_1", str(source), str(target)], text=True, capture_output=True)
    assert result.returncode == 2
    assert str(layout) in result.stderr and "unknown map character" in result.stderr
    assert "Traceback" not in result.stderr and not target.exists()


def test_empty_levels_directory_does_not_count_as_a_pack(tmp_path: Path) -> None:
    source = tmp_path / "empty"
    (source / "levels/.editor").mkdir(parents=True)
    (source / "brain.yml").write_text("brain: {head: {type: q, hidden: []}}\n")
    with pytest.raises(ValueError, match="pack root"):
        migrate(source, tmp_path / "converted")
    assert list(tmp_path.iterdir()) == [source]


def test_collision_reports_the_authors_files_without_overwriting_anything(source: Path, tmp_path: Path) -> None:
    conflict = source / "nested/example/levels/L1/level.yaml"
    conflict.write_text("level: {enabled_actions: {custom: [WAIT]}}\n")
    before = _files(source)
    with pytest.raises(FileExistsError) as caught:
        migrate(source, tmp_path / "converted")
    assert str(conflict) in str(caught.value)
    assert str(source / "nested/example/shared.yml") in str(caught.value)
    assert not (tmp_path / "converted").exists()
    assert _files(source) == before


def test_read_only_pack_can_be_migrated_without_changing_its_permissions(source: Path, tmp_path: Path) -> None:
    pack = source / "nested/example"
    shared = pack / "shared.yml"
    level = pack / "levels/L1"
    original = _files(source)
    target = tmp_path / "converted"
    shared.chmod(0o444)
    level.chmod(0o555)
    try:
        migrate(pack, target)
        assert (target / "levels/L1/level.yaml").is_file()
        assert yaml.safe_load((target / "shared.yml").read_text())["brain"]["head"]["activation"] == "relu"
        assert stat.S_IMODE(shared.stat().st_mode) == 0o444
        assert stat.S_IMODE(level.stat().st_mode) == 0o555
        assert _files(source) == original
    finally:
        level.chmod(0o755)
        shared.chmod(0o644)
