"""The level migration preserves authored references, formatting and unrelated files."""

from pathlib import Path

import pytest
import yaml

from scripts.migration_0_2_1.levels import migrate


@pytest.mark.parametrize("previous", ["null", "~", ""])
def test_level_migration_preserves_comments_and_normalizes_no_actions(tmp_path: Path, previous: str) -> None:
    directory = tmp_path / "sample/levels/L0"
    directory.mkdir(parents=True)
    old = directory / "curriculum.yaml"
    text = (
        "# curriculum: a note\r\n"
        "curriculum: # a stage\r\n"
        "  day_length: {period_of: 'day_phase'}  # clock\r\n"
        f"  enabled_actions: {previous}  # no custom actions\r\n"
    )
    old.write_bytes(text.encode())
    unrelated = directory / "drive.yaml"
    unrelated.write_bytes(b"drive: {} # curriculum: a note\n")
    migrate(tmp_path)
    assert not old.exists()
    expected = (
        "# curriculum: a note\r\n"
        "level: # a stage\r\n"
        "  day_length: {period_of: 'day_phase'}  # clock\r\n"
        "  enabled_actions: {custom: []}  # no custom actions\r\n"
    )
    assert (directory / "level.yaml").read_bytes() == expected.encode()
    migrate(tmp_path)
    assert (directory / "level.yaml").read_bytes() == expected.encode()
    assert unrelated.read_bytes() == b"drive: {} # curriculum: a note\n"


def test_level_migration_keeps_enabled_names_in_authored_order(tmp_path: Path) -> None:
    directory = tmp_path / "test/sample/levels/L1"
    directory.mkdir(parents=True)
    body = "  enabled_actions: {custom: [WAIT, LEFT, GET]}  # complete set\n"
    (directory / "curriculum.yaml").write_text("curriculum:\n" + body)
    migrate(tmp_path)
    assert (directory / "level.yaml").read_text() == "level:\n" + body


def test_level_migration_never_overwrites_an_existing_document(tmp_path: Path) -> None:
    levels = tmp_path / "pack/levels"
    for name in ("A", "B"):
        (levels / name).mkdir(parents=True)
        (levels / name / "curriculum.yaml").write_text("curriculum:\n  enabled_actions: null\n")
    existing = levels / "B/level.yaml"
    existing.write_text("# keep me\n")
    with pytest.raises(FileExistsError, match="level.yaml"):
        migrate(tmp_path)
    assert existing.read_text() == "# keep me\n"
    assert (levels / "A/curriculum.yaml").is_file()
    assert (levels / "B/curriculum.yaml").is_file()


def test_renamed_declaration_moves_out_of_a_shared_document(tmp_path: Path) -> None:
    level = tmp_path / "levels/L0"
    path = level / "nested/scene.yml"
    path.parent.mkdir(parents=True)
    run = 'run: {name: "curriculum"} # leave this alone\n'
    path.write_text(run + "curriculum: # level settings\n  enabled_actions: null\n" + "drive: {}\n")
    migrate(tmp_path)
    assert path.read_text() == run + "drive: {}\n"
    assert (level / "level.yaml").read_text() == "level: # level settings\n  enabled_actions: {custom: []}\n"


def test_pack_default_is_materialized_only_where_inherited(tmp_path: Path) -> None:
    pack = tmp_path / "nested/pack"
    levels = [pack / "levels" / name for name in ("A", "B", "C")]
    for level in levels:
        level.mkdir(parents=True)
    defaults = pack / "mechanics/defaults.yml"
    defaults.parent.mkdir()
    first = 'drive: {description: "not a curriculum: declaration"}\n'
    last = "---\nvariables: {} # other document\n"
    defaults.write_text(first + "---\ncurriculum:\n  day_length: {period_of: day_phase}\n  enabled_actions: null\n" + last)
    override = levels[1] / "replacement.yaml"
    override.write_text("curriculum: {day_length: 8, enabled_actions: {custom: [WAIT]}}\n")
    migrate(tmp_path)
    assert defaults.read_text() == first + last
    assert not override.exists()
    inherited = {"level": {"day_length": {"period_of": "day_phase"}, "enabled_actions": {"custom": []}}}
    for level in (levels[0], levels[2]):
        assert yaml.safe_load((level / "level.yaml").read_text()) == inherited
    assert yaml.safe_load((levels[1] / "level.yaml").read_text()) == {"level": {"day_length": 8, "enabled_actions": {"custom": ["WAIT"]}}}
    before = {p: p.read_bytes() for p in pack.rglob("*") if p.is_file()}
    migrate(tmp_path)
    assert before == {p: p.read_bytes() for p in pack.rglob("*") if p.is_file()}


@pytest.mark.parametrize("second", ["curriculum", "level"])
def test_migration_rejects_duplicate_wrappers_before_changing_other_packs(tmp_path: Path, second: str) -> None:
    first = tmp_path / "A/levels/first/curriculum.yaml"
    old = tmp_path / "B/levels/second/nested/scene.yml"
    for path in first, old:
        path.parent.mkdir(parents=True)
        path.write_text("curriculum: {enabled_actions: null}\n")
    duplicate = old.parent / "something.yaml"
    duplicate.write_text(f"{second}: {{enabled_actions: null}}\n")
    with pytest.raises((ValueError, FileExistsError)) as caught:
        migrate(tmp_path)
    assert str(old) in str(caught.value) and str(duplicate) in str(caught.value)
    assert first.is_file() and old.is_file() and duplicate.is_file()
    assert not list(tmp_path.rglob("level.yaml"))


def test_relative_configs_path_migrates_every_level(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    directory = Path("configs/pack/levels/one")
    directory.mkdir(parents=True)
    (directory / "curriculum.yaml").write_text("curriculum: {enabled_actions: null}\n")
    migrate(Path("configs"))
    assert (directory / "level.yaml").read_text() == "level: {enabled_actions: {custom: []}}\n"


def test_pack_with_no_level_cannot_lose_its_default(tmp_path: Path) -> None:
    (tmp_path / "levels").mkdir()
    old = tmp_path / "defaults.yml"
    old.write_text("curriculum: {enabled_actions: null}\n")
    with pytest.raises(ValueError, match="no levels"):
        migrate(tmp_path)
    assert old.is_file()


def test_existing_filename_with_old_wrapper_is_edited_in_place(tmp_path: Path) -> None:
    source = tmp_path / "levels/L0/level.yaml"
    source.parent.mkdir(parents=True)
    source.write_text("run: {} # preserve this\ncurriculum: {enabled_actions: null}\n")
    migrate(tmp_path)
    assert source.read_text() == "run: {} # preserve this\nlevel: {enabled_actions: {custom: []}}\n"


def test_cross_wrapper_alias_cannot_leave_a_broken_source(tmp_path: Path) -> None:
    source = tmp_path / "levels/L0/mixed.yaml"
    source.parent.mkdir(parents=True)
    text = "curriculum: {episode: {time_limit: &limit 10}, enabled_actions: null}\nrun: {identity: {episodes: *limit}}\n"
    source.write_text(text)
    with pytest.raises(ValueError, match="alias"):
        migrate(tmp_path)
    assert source.read_text() == text
    assert not source.with_name("level.yaml").exists()


def test_single_space_before_implicit_null_comment_is_kept(tmp_path: Path) -> None:
    source = tmp_path / "levels/L0/old.yaml"
    source.parent.mkdir(parents=True)
    source.write_text("curriculum:\n  enabled_actions: # none\n")
    migrate(tmp_path)
    assert source.with_name("level.yaml").read_text() == "level:\n  enabled_actions: {custom: []} # none\n"


def test_shared_flow_mapping_ignores_commas_in_comments(tmp_path: Path) -> None:
    source = tmp_path / "levels/L0/shared.yaml"
    source.parent.mkdir(parents=True)
    source.write_text("{run: {}, # note, keep this\n curriculum: {enabled_actions: null}, drive: {}}\n")
    migrate(tmp_path)
    assert "# note, keep this" in source.read_text()
    assert yaml.safe_load(source.read_text()) == {"run": {}, "drive": {}}
    assert yaml.safe_load(source.with_name("level.yaml").read_text()) == {"level": {"enabled_actions": {"custom": []}}}


def test_nested_levels_folder_inside_a_pack_is_transport(tmp_path: Path) -> None:
    pack = tmp_path / "run"
    level = pack / "levels/one"
    level.mkdir(parents=True)
    default = pack / "mechanics/levels/slices/default.yml"
    default.parent.mkdir(parents=True)
    default.write_text("curriculum: {enabled_actions: null}\n")
    ignored = tmp_path / ".archive/levels/one/settings.yml"
    ignored.parent.mkdir(parents=True)
    ignored.write_text("curriculum: {enabled_actions: null}\n")
    migrate(tmp_path)
    assert (level / "level.yaml").read_text() == "level: {enabled_actions: {custom: []}}\n"
    assert not default.exists()
    assert not default.with_name("level.yaml").exists()
    assert ignored.read_text() == "curriculum: {enabled_actions: null}\n"


@pytest.mark.parametrize(
    "text",
    [
        "{curriculum: {enabled_actions}}\n",
        "{curriculum: {'enabled_actions'}}\n",
        "{curriculum: {? enabled_actions}}\n",
        "? curriculum\n: {enabled_actions: null}\n",
        "curriculum:\n  ? enabled_actions",
        "curriculum:\n  ? enabled_actions\n  :\n",
        "curriculum:\n  ? enabled_actions # no actions\n  active_temporal: false\n",
        "curriculum:\n  ? enabled_actions\n  : null\n",
    ],
)
def test_implicit_null_and_explicit_yaml_keys(tmp_path: Path, text: str) -> None:
    source = tmp_path / "levels/L0/scene.yml"
    source.parent.mkdir(parents=True)
    source.write_text(text)
    settings = yaml.safe_load(text)["curriculum"]
    assert settings["enabled_actions"] is None
    migrate(tmp_path)
    result = source.with_name("level.yaml").read_text()
    assert yaml.safe_load(result) == {"level": {**settings, "enabled_actions": {"custom": []}}}
    if "# no actions" in text:
        assert "# no actions" in result


def test_shared_flow_mapping_with_an_explicit_key(tmp_path: Path) -> None:
    source = tmp_path / "levels/L0/scene.yaml"
    source.parent.mkdir(parents=True)
    source.write_text("{run: {}, ? curriculum: {? enabled_actions}, drive: {}}\n")
    migrate(tmp_path)
    assert yaml.safe_load(source.read_text()) == {"run": {}, "drive": {}}
    assert yaml.safe_load(source.with_name("level.yaml").read_text()) == {"level": {"enabled_actions": {"custom": []}}}


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\x85", "\u2028", "\u2029"])
def test_inline_settings_in_a_shared_mapping_use_yaml_line_breaks(tmp_path: Path, newline: str) -> None:
    source = tmp_path / "levels/L0/scene.yaml"
    source.parent.mkdir(parents=True)
    source.write_bytes(newline.join(["run: {}", "curriculum: {enabled_actions: null}", "drive: {}", ""]).encode())
    migrate(tmp_path)
    assert source.read_bytes() == newline.join(["run: {}", "drive: {}", ""]).encode()
    assert source.with_name("level.yaml").read_bytes() == ("level: {enabled_actions: {custom: []}}" + newline).encode()
