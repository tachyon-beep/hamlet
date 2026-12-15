"""Preserve recording behaviour when upgrading old run declarations."""

from pathlib import Path

import pytest
import yaml

from scripts.migration_0_2_1 import migrate
from townlet.config.run_config import RecordingConfig


def _source(tmp_path: Path, text: str) -> Path:
    source = tmp_path / "source"
    level = source / "levels/A"
    level.mkdir(parents=True)
    (level / "settings.yml").write_text(text, encoding="utf-8", newline="")
    return source


@pytest.mark.parametrize("enabled", [True, False])
def test_recording_migration_preserves_the_declared_policy(tmp_path, enabled):
    text = (
        "# retain this comment\r\nlevel: {episode: {time_limit: 10}}\r\n"
        "---\r\nrun:\r\n  envelope:\r\n    recording:\r\n"
        "      output_dir: saved\r\n"
        f"      enabled: {str(enabled).lower()}\r\n"
        "      max_queue_size: 2\r\n      compression: none\r\n"
        "      criteria: {periodic: {interval: 3}}\r\n      lane: 1\r\n"
        "    checkpoint_interval: 7  # cadence\r\n"
    )
    source = _source(tmp_path, text)
    output = tmp_path / "converted"
    migrate(source, output)
    relative = Path("levels/A/settings.yml")
    actual = (output / relative).read_text(encoding="utf-8", newline="")
    assert actual.startswith(text.split("run:")[0])
    assert actual.endswith("    checkpoint_interval: 7  # cadence\r\n")
    _, run = yaml.safe_load_all(actual)
    recording = run["run"]["envelope"]["recording"]
    if enabled:
        parsed = RecordingConfig.model_validate(recording)
        assert parsed.criteria.periodic.interval == 3
        assert parsed.lane == 1 and parsed.output_dir == "saved"
    else:
        assert recording is None
    assert (source / relative).read_text(encoding="utf-8", newline="") == text
    migrate(output, tmp_path / "again")
    assert (tmp_path / "again" / relative).read_bytes() == actual.encode()


@pytest.mark.parametrize(
    ("recording", "expected"),
    [
        ("{enabled: false, criteria: null}", None),
        ("{enabled: true, lane: 0, criteria: {periodic: {interval: 7}},}", {"lane": 0, "criteria": {"periodic": {"interval": 7}}}),
        ("{lane: 2, enabled: true}", {"lane": 2}),
        ("null", None),
    ],
)
def test_flow_migration_handles_shared_anchors_without_changing_other_declarations(tmp_path, recording, expected):
    text = f"other: &sink {recording}\nrun: {{envelope: {{recording: *sink, checkpoint_interval: 2}}}}\n"
    source = _source(tmp_path, text)
    migrate(source, tmp_path / "out")
    result = yaml.safe_load((tmp_path / "out/levels/A/settings.yml").read_text())
    assert result == {"other": yaml.safe_load(recording), "run": {"envelope": {"recording": expected, "checkpoint_interval": 2}}}


def test_malformed_switch_cannot_silently_enable_or_drop_the_recording(tmp_path):
    source = _source(tmp_path, "run: {envelope: {recording: {enabled: bogus, lane: 1}}}\n")
    with pytest.raises(ValueError, match=r"settings.yml.*recording.enabled"):
        migrate(source, tmp_path / "converted")
    assert not (tmp_path / "converted").exists()


@pytest.mark.parametrize(
    ("envelope", "expected"),
    [
        ("{recording: {enabled: true, lane: 2}}", {"lane": 2}),
        ("{recording: {lane: 2, enabled: true, output_dir: rec}}", {"lane": 2, "output_dir": "rec"}),
        ("{recording: {lane: 2, enabled: false}}", None),
        ("{recording: {lane: 2, enabled: *switch}}", {"lane": 2}),
    ],
)
def test_inline_run_keeps_other_values_and_comments(tmp_path, envelope, expected):
    source = _source(tmp_path, f"--- {{other: &switch true, run: {{envelope: {envelope}}}}}  # another declaration\n")
    migrate(source, tmp_path / "out")
    text = (tmp_path / "out/levels/A/settings.yml").read_text()
    assert yaml.safe_load(text) == {"other": True, "run": {"envelope": {"recording": expected}}}
    assert text.startswith("--- {other: &switch true, ") and text.endswith("  # another declaration\n")


def test_aliased_recording_used_by_another_family_remains_intact(tmp_path):
    text = "run:\n  envelope:\n    recording: &settings {enabled: false, criteria: null}\n" "other: *settings  # another declaration\n"
    source = _source(tmp_path, text)
    migrate(source, tmp_path / "out")
    actual = (tmp_path / "out/levels/A/settings.yml").read_text()
    assert yaml.safe_load(actual) == {
        "run": {"envelope": {"recording": None}},
        "other": {"enabled": False, "criteria": None},
    }
    assert "# another declaration" in actual


def test_disabled_settings_preserve_adjacent_comments_and_unrelated_aliases(tmp_path):
    other = "other: &unrelated {enabled: true}\ncopy: *unrelated\n"
    cadence = "    # Save every two completed episodes.\n    checkpoint_interval: 2\n"
    source = _source(tmp_path, other + "run:\n  envelope:\n    recording:\n      enabled: false\n      criteria: null\n" + cadence)
    migrate(source, tmp_path / "out")
    assert (tmp_path / "out/levels/A/settings.yml").read_text() == other + "run:\n  envelope:\n    recording: null\n" + cadence


def test_block_scalar_switch_does_not_reindent_following_settings(tmp_path):
    source = _source(
        tmp_path, "run:\n  envelope:\n    recording:\n      enabled: |-\n        true\n      lane: 1\n      output_dir: saved\n"
    )
    migrate(source, tmp_path / "out")
    assert (
        tmp_path / "out/levels/A/settings.yml"
    ).read_text() == "run:\n  envelope:\n    recording:\n      lane: 1\n      output_dir: saved\n"


@pytest.mark.parametrize("directory", ["foo[bar]", "results/{episode, lane}", "🌿/day[0]", "false"])
def test_directory_alias_is_one_string_in_a_flow_mapping(tmp_path: Path, directory: str) -> None:
    source = _source(
        tmp_path,
        f"other: &dir '{directory}'\nrun: {{envelope: {{recording: {{enabled: true, output_dir: *dir, lane: 1}}}}}}\n",
    )
    migrate(source, tmp_path / "out")
    actual = yaml.safe_load((tmp_path / "out/levels/A/settings.yml").read_text())
    assert actual["other"] == directory
    assert actual["run"]["envelope"]["recording"] == {"output_dir": directory, "lane": 1}
