"""Authoring transport never selects a declaration's meaning."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError

CONFIGS = Path(__file__).parents[4] / "configs"
LEVEL = "L3_temporal_mechanics"


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    destination = tmp_path / "pack"
    shutil.copytree(CONFIGS / "default_curriculum", destination, ignore=shutil.ignore_patterns(".compiled"))
    return destination


def semantic_hashes(universe) -> dict[str, str | None]:
    payload = universe.to_dict()
    result = {key: value for key, value in payload.items() if key.endswith("_hash")}
    for level, metadata in payload["all_levels"].items():
        result.update({f"{level}.{key}": value for key, value in metadata.items() if key.endswith("_hash")})
    return result


def test_drive_can_move_to_nested_arbitrary_filename(pack: Path) -> None:
    compiler = UniverseCompiler()
    before = compiler.compile(pack, use_cache=False)
    origin = pack / "drive.yaml"
    destination = origin.parent / "weather" / "mission.yml"
    destination.parent.mkdir()
    origin.rename(destination)
    after = compiler.compile(pack, use_cache=False)
    assert semantic_hashes(before) == semantic_hashes(after)
    assert before.metadata.config_hash != after.metadata.config_hash


def test_multiple_yaml_documents_can_share_one_file(pack: Path) -> None:
    compiler = UniverseCompiler()
    before = compiler.compile(pack, use_cache=False)
    directory = pack / "levels" / LEVEL
    sections = [yaml.safe_load(path.read_text()) for path in (pack / "drive.yaml", directory / "level.yaml")]
    (directory / "mission.yaml").write_text(yaml.safe_dump_all(sections, sort_keys=False))
    (directory / "level.yaml").unlink()
    after = compiler.compile(pack, use_cache=False)
    assert semantic_hashes(before) == semantic_hashes(after)


def test_unknown_document_is_refused_with_origin(pack: Path) -> None:
    origin = pack / "unused.yaml"
    origin.write_text("unrecognised_mechanic: true\n")
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert f"{origin}:1" in str(caught.value)
    assert "declaration" in str(caught.value).lower()


def test_duplicate_drive_names_both_origins(pack: Path) -> None:
    origin = pack / "levels/L0_0_minimal/drive.yaml"
    duplicate = origin.with_name("duplicate.yaml")
    shutil.copyfile(origin, duplicate)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert f"{origin}:1" in str(caught.value)
    assert f"{duplicate}:1" in str(caught.value)


def test_missing_drive_names_declaration_instead_of_filename(pack: Path) -> None:
    (pack / "drive.yaml").unlink()
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(
        issue.code == ErrorCode.DECLARATION_MISSING
        and issue.location == f"{pack}:1"
        and LEVEL in issue.message
        and "drive declaration" in issue.message
        for issue in caught.value.issues
    )
    assert len(caught.value.issues) == 1
    assert "drive.yaml" not in str(caught.value)


def test_original_items_smoke_refuses_every_ignored_file(tmp_path: Path) -> None:
    pack = tmp_path / "original_items_smoke"
    shutil.copytree(CONFIGS / "test" / "items_smoke", pack, ignore=shutil.ignore_patterns(".compiled"))
    strays = Path(__file__).parents[2] / "fixtures" / "declaration_store" / "items_smoke_strays"
    for stray in strays.iterdir():
        shutil.copyfile(stray, pack / stray.name)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    message = str(caught.value)
    for filename in ("substrate.yaml", "drive_as_code.yaml", "bars.yaml", "affordances.yaml", "training.yaml"):
        assert str(pack / filename) in message
    assert "experiment.yaml" not in message


def test_clock_period_reference_preserves_compiled_semantics(pack: Path) -> None:
    compiler = UniverseCompiler()
    before = compiler.compile(pack, use_cache=False)
    origin = pack / "levels" / LEVEL / "level.yaml"
    data = yaml.safe_load(origin.read_text())
    data["level"]["day_length"] = {"period_of": "day_phase"}
    origin.write_text(yaml.safe_dump(data, sort_keys=False))
    after = compiler.compile(pack, use_cache=False)
    assert after.get_level(LEVEL).settings.day_length == 24
    assert semantic_hashes(before) == semantic_hashes(after)


def test_duplicate_mapping_key_in_a_pack_file_refuses_naming_both_lines(pack: Path) -> None:
    from townlet.universe.error_codes import ErrorCode

    origin = pack / "levels" / LEVEL / "level.yaml"
    lines = origin.read_text().splitlines()
    first = lines.index("  vision_range: null") + 1
    lines.insert(first, "  vision_range: 0.75")
    origin.write_text("\n".join(lines) + "\n")
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    message = f"Duplicate declaration key 'vision_range' at lines {first} and {first + 1}"
    assert any(
        issue.code == ErrorCode.YAML_SYNTAX_ERROR and issue.location.startswith(f"{origin}:") and message in issue.message
        for issue in caught.value.issues
    ), caught.value.issues


def test_old_level_wrapper_names_the_migration_even_in_a_renamed_file(pack: Path) -> None:
    old = (pack / "levels" / LEVEL / "level.yaml").rename(pack / "levels" / LEVEL / "stage.yml")
    old.write_text(old.read_text().replace("level:", "curriculum:", 1))
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(
        issue.code == ErrorCode.DECLARATION_UNKNOWN
        and issue.location == f"{old}:1"
        and "curriculum:" in issue.message
        and "level.yaml" in issue.message
        and "level:" in issue.message
        for issue in caught.value.issues
    )


def test_each_level_must_declare_its_own_settings(pack: Path) -> None:
    directory = pack / "levels" / LEVEL
    misplaced = (directory / "level.yaml").rename(pack / "defaults.yml")
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(issue.code == ErrorCode.DECLARATION_SCOPE and issue.location == f"{misplaced}:1" for issue in caught.value.issues)
    assert any(
        issue.code == ErrorCode.DECLARATION_MISSING and issue.location == f"{directory}:1" and "level declaration" in issue.message
        for issue in caught.value.issues
    )


def test_level_is_a_singleton_across_transports(pack: Path) -> None:
    first = pack / "levels" / LEVEL / "level.yaml"
    second = first.with_name("more.yml")
    shutil.copyfile(first, second)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, use_cache=False)
    (issue,) = caught.value.issues
    assert issue.code == ErrorCode.DECLARATION_COLLISION
    assert issue.location == f"{second}:1"
    assert f"{first}:1" in issue.message
