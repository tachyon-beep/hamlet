"""Fields deleted as dead config refuse at parse, naming the authored file and line.

Each of these was once required by the no-defaults DTOs while no code read it, so
authors wrote dead config that was never validated (a cue on a meter that does not
exist, a bogus affordance category, an unread checkpoint retention count). They are deleted; an old
pack that still declares one fails as an extra field at the line that declares it.
``RecordingConfig`` used to be ``extra="allow"``, so a typo'd recording key entered
``old training digest``; it now refuses like every neighbour.

Built from ``configs/test/model_config_4meter`` (the ``dead_fields`` scratch pack of the
2026-10-24 review, rebuilt against the current branch).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from townlet.universe.errors import CompilationError
from townlet.universe.parsed_pack import ParsedPack

SOURCE_PACK = Path("configs/test/model_config_4meter")
LEVEL = "L0_4meter"
RUN = f"levels/{LEVEL}/run.yaml"
LEARNER = f"levels/{LEVEL}/learner.yaml"


@dataclass(frozen=True)
class DeadField:
    """Insert ``lines`` directly after the first line equal to ``anchor`` in ``file``."""

    file: str
    anchor: str
    lines: tuple[str, ...]
    field_path: str


DEAD_FIELDS = {
    "experiment.metadata.author": DeadField("experiment.yaml", "  metadata:", ('    author: "someone"',), "metadata.author"),
    "experiment.metadata.created": DeadField("experiment.yaml", "  metadata:", ('    created: "2025-11-15"',), "metadata.created"),
    "experiment.metadata.tags": DeadField("experiment.yaml", "  metadata:", ("    tags: [a, b]",), "metadata.tags"),
    "experiment.curriculum_levels": DeadField(
        "experiment.yaml", "experiment:", ("  curriculum_levels:", "    - BOGUS_LEVEL"), "curriculum_levels"
    ),
    "experiment.experiment_name": DeadField("experiment.yaml", "experiment:", ('  experiment_name: "pack"',), "experiment_name"),
    "groups.affordances.category": DeadField("groups.yaml", "    - name: EAT", ("      category: NOT_A_CATEGORY",), "groups[1].category"),
    "groups.affordances.description": DeadField(
        "groups.yaml", "    - name: EAT", ('      description: "Eat food"',), "groups[1].description"
    ),
    "groups.cues": DeadField(
        "groups.yaml",
        "groups:",
        ("  cues:", "    - name: x", "      trigger: {bar: NO_SUCH_METER, threshold: 0.1, direction: below}"),
        "cues",
    ),
    "learner.update.evaluation": DeadField(
        LEARNER, "  update:", ("    evaluation:", "      interval: 999999", "      num_episodes: 1"), "update.evaluation"
    ),
    "run.envelope.keep_last": DeadField(RUN, "  envelope:", ("    keep_last: 999999",), "envelope.keep_last"),
    "recording.typo_key": DeadField(RUN, "  envelope:", (), "envelope.recording.typo_key_that_should_refuse"),
}


def _inject(pack: Path, dead: DeadField) -> range:
    """Insert the dead field; return the 1-based lines the inserted text occupies."""
    path = pack / dead.file
    content = path.read_text()
    if dead.file == "groups.yaml":
        content = content.replace(
            "    - {name: EAT, kind: affordance, capacity: 1, identity: observed, members: []}",
            "    - name: EAT\n      kind: affordance\n      capacity: 1\n      identity: observed\n      members: []",
        )
    lines = content.split("\n")
    anchor_index = lines.index(dead.anchor)
    lines[anchor_index + 1 : anchor_index + 1] = list(dead.lines)
    path.write_text("\n".join(lines))
    return range(anchor_index + 2, anchor_index + 2 + len(dead.lines))


def _append_recording_typo(pack: Path) -> range:
    path = pack / RUN
    lines = path.read_text().splitlines()
    anchor = lines.index("    recording: null")
    patch = [
        "    recording:",
        "      output_dir: recordings",
        "      max_queue_size: 1000",
        "      compression: lz4",
        "      criteria: {periodic: {interval: 1}}",
        "      lane: 0",
        "      typo_key_that_should_refuse: 1",
    ]
    lines[anchor : anchor + 1] = patch
    path.write_text("\n".join(lines) + "\n")
    return range(anchor + len(patch), anchor + len(patch) + 1)


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    target = tmp_path / "pack"
    shutil.copytree(SOURCE_PACK, target, ignore=shutil.ignore_patterns(".compiled"))
    return target


def test_unmodified_source_pack_parses(pack: Path) -> None:
    raw = ParsedPack.from_experiment_dir(pack)
    assert list(raw.levels) == [LEVEL]


@pytest.mark.parametrize("name", sorted(DEAD_FIELDS))
def test_deleted_field_refuses_at_parse_with_file_and_line(pack: Path, name: str) -> None:
    dead = DEAD_FIELDS[name]
    inserted = _append_recording_typo(pack) if name == "recording.typo_key" else _inject(pack, dead)

    with pytest.raises(CompilationError) as raised:
        ParsedPack.from_experiment_dir(pack)

    matching = [issue for issue in raised.value.issues if f"({dead.field_path})" in issue.message]
    assert matching, [issue.message for issue in raised.value.issues]
    assert len(raised.value.issues) == 1, [str(issue) for issue in raised.value.issues]
    issue = matching[0]
    assert "Extra inputs are not permitted" in issue.message
    # The location names the authored file and a line inside the dead declaration (a
    # block mapping value is located at its first child line, a scalar at its own line).
    assert issue.location is not None
    file_part, _, line_part = issue.location.rpartition(":")
    assert file_part == str(pack / dead.file)
    assert int(line_part) in inserted, (issue.location, list(inserted))


def test_an_old_experiment_name_is_refused_with_the_field_to_keep(pack: Path) -> None:
    document = pack / "experiment.yaml"
    (line,) = _inject(pack, DEAD_FIELDS["experiment.experiment_name"])

    with pytest.raises(CompilationError) as raised:
        ParsedPack.from_experiment_dir(pack)

    (issue,) = raised.value.issues
    assert issue.location == f"{document}:{line}"
    assert issue.message == (
        "Invalid experiment declaration (experiment_name): Extra inputs are not permitted. "
        "Remove experiment_name. Nothing read it, and metadata.name names the universe"
    )
