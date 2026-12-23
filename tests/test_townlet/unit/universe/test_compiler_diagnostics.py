"""Compiler diagnostics report a cause once at the authored site."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from townlet.universe import errors
from townlet.universe.__main__ import main
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError
from townlet.universe.stages import CompilationStage


def _pack(tmp_path: Path, sample: str = "test/model_config") -> Path:
    return shutil.copytree(Path("configs") / sample, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))


def _change(path: Path, before: str, after: str) -> str:
    source = path.read_text()
    line = source[: source.index(before)].count("\n") + 1
    path.write_text(source.replace(before, after, 1))
    return f"{path}:{line}"


def _field(path: Path, spelling: str) -> str:
    line = next(index for index, value in enumerate(path.read_text().splitlines(), 1) if spelling in value)
    return f"{path}:{line}"


def _refusal(pack: Path) -> CompilationError:
    with pytest.raises(CompilationError) as exc:
        UniverseCompiler().compile(pack, use_cache=False)
    return exc.value


@pytest.mark.parametrize(
    ("source", "code", "line"),
    [
        ("# invalid\nbrain: ]\n", ErrorCode.YAML_SYNTAX_ERROR, 2),
        ("brain:\n  encoder: {}\n  encoder: {}\n", ErrorCode.YAML_SYNTAX_ERROR, 3),
        ("", ErrorCode.DECLARATION_UNKNOWN, 1),
        ("# unknown\nbrian: {}\n", ErrorCode.DECLARATION_UNKNOWN, 2),
    ],
)
def test_unattributed_document_softens_one_shared_miss(tmp_path: Path, source: str, code: ErrorCode, line: int) -> None:
    pack = _pack(tmp_path)
    shutil.copytree(pack / "levels/L0_test", pack / "levels/L1")
    path = (pack / "brain.yaml").rename(pack / "unrelated.yml")
    path.write_text(source)
    failure = _refusal(pack)
    assert failure.stage == CompilationStage.PREFLIGHT.label
    (issue,) = failure.issues
    assert (issue.code, issue.location) == (code, f"{path}:{line}")
    (hint,) = failure.hints
    assert "brain" in hint and "L0_test" in hint and "L1" in hint


def test_declaration_read_failure_is_located_in_the_api_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pack = _pack(tmp_path)
    path = pack / "brain.yaml"
    original_open = Path.open

    def open_document(self: Path, *args, **kwargs):
        if self == path:
            raise PermissionError("cannot read file")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_document)
    failure = _refusal(pack)
    error, hint = failure.diagnostics
    assert failure.stage == CompilationStage.PREFLIGHT.label
    assert (error.code, error.location) == (ErrorCode.DECLARATION_READ_ERROR, f"{path}:1")
    assert error.severity == "error" and "cannot read file" in error.message
    assert hint.severity == "hint" and "brain" in hint.message
    assert main(["validate", str(pack)]) == 1
    output = capsys.readouterr().err
    assert failure.stage in output and error.format() in output
    assert "DECLARATION_MISSING" not in output


@pytest.mark.parametrize(("family", "field"), [("drive", "extrinsic"), ("level", "day_length")])
def test_required_level_fields_fail_once_during_parse(tmp_path: Path, family: str, field: str) -> None:
    pack = _pack(tmp_path)
    origin = pack / f"levels/L0_test/{family}.yaml"
    doc = yaml.safe_load(origin.read_text())
    if family == "drive":
        del doc[family][field]
    else:
        doc[family].update(active_temporal=True, day_length=None)
    origin.write_text(yaml.safe_dump(doc, sort_keys=False))

    failure = _refusal(pack)
    assert failure.stage == CompilationStage.PARSE.label
    (issue,) = failure.issues
    assert issue.code == ErrorCode.LEVEL_LOAD_ERROR
    line = 1
    if family == "level":
        line = next(i for i, text in enumerate(origin.read_text().splitlines(), 1) if text.strip() == "day_length: null")
    assert issue.location == f"{origin}:{line}"
    assert field in issue.message


def test_missing_baseline_names_only_levels_that_need_it(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    for name in ("L1", "L2"):
        shutil.copytree(pack / "levels/L0_test", pack / "levels" / name)
    (pack / "brain.yaml").rename(pack / "levels/L1/override.yml")
    (issue,) = _refusal(pack).issues
    assert issue.code == ErrorCode.DECLARATION_MISSING
    assert issue.location == f"{pack}:1"
    assert "brain" in issue.message and "L0_test" in issue.message and "L2" in issue.message and "L1" not in issue.message


def test_malformed_known_wrapper_does_not_excuse_an_independent_miss(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = pack / "brain.yaml"
    path.write_text("# malformed payload\nbrain: []\n")
    (pack / "stratum.yaml").unlink()
    malformed, absent = _refusal(pack).issues
    assert (malformed.code, malformed.location) == (ErrorCode.LOAD_ERROR, f"{path}:2")
    assert absent.code == ErrorCode.DECLARATION_MISSING and "stratum" in absent.message


def test_unreadable_level_only_softens_missing_wrappers_in_that_scope(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    other = shutil.copytree(pack / "levels/L0_test", pack / "levels/L1")
    (other / "run.yaml").unlink()
    path = pack / "levels/L0_test/run.yaml"
    path.write_text("# broken\nrun: ]")
    location = _change(pack / "actions.yaml", "preset: gaming", "unknown_preset: gaming")
    failure = _refusal(pack)
    assert failure.stage == CompilationStage.PREFLIGHT.label
    assert [(issue.code, issue.location) for issue in failure.issues if issue.code == ErrorCode.DECLARATION_MISSING] == [
        (ErrorCode.DECLARATION_MISSING, f"{other}:1")
    ]
    assert any(issue.location == location and "unknown_preset" in issue.message for issue in failure.issues)
    assert any("run" in hint and "L0_test" in hint for hint in failure.hints)


@pytest.mark.parametrize(("before", "after"), [("type: int", "type: bad"), ("expression: tick", "expression: typo")])
def test_bad_variables_do_not_manufacture_clock_errors(tmp_path: Path, before: str, after: str) -> None:
    pack = _pack(tmp_path, "default_curriculum")
    location = _change(pack / "variables.yaml", before, after)
    (issue,) = _refusal(pack).issues
    assert issue.code != ErrorCode.CLOCK_REFERENCE
    assert issue.location == location


def test_one_unusable_clock_preserves_an_unrelated_bad_reference(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "default_curriculum")
    clock = _change(pack / "variables.yaml", "expression: tick", "expression: typo")
    path = pack / "levels/L3_temporal_mechanics/level.yaml"
    reference = _change(path, "period_of: day_phase", "period_of: unknown")
    failure = _refusal(pack)
    assert failure.stage == CompilationStage.PARSE.label
    assert [(issue.code, issue.location) for issue in failure.issues] == [
        (ErrorCode.VFS_PROFILE_COMPILE, clock),
        (ErrorCode.CLOCK_REFERENCE, reference),
    ]


@pytest.mark.parametrize(
    ("active", "length", "reason"),
    [
        ("true", "null", "required"),
        ("true", "0", "positive"),
        ("true", "[]", "positive"),
        ("true", "9223372036854775808", "int64"),
        ("false", "24", "must be null"),
    ],
)
def test_invalid_day_length_is_reported_once_at_the_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], active: str, length: str, reason: str
) -> None:
    pack = _pack(tmp_path)
    path = pack / "levels/L0_test/level.yaml"
    _change(path, "active_temporal: false", f"active_temporal: {active}")
    location = _change(path, "day_length: null", f"day_length: {length}")
    failure = _refusal(pack)
    assert failure.stage == CompilationStage.PARSE.label
    (issue,) = failure.issues
    assert (issue.code, issue.location) == (ErrorCode.LEVEL_LOAD_ERROR, location)
    assert "(day_length)" in issue.message and reason in issue.message
    assert main(["validate", str(pack)]) == 1
    output = capsys.readouterr().err
    assert issue.format() in output and output.count("[LEVEL_LOAD_ERROR]") == 1


def test_malformed_clock_reference_preserves_each_authored_error(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = pack / "levels/L0_test/level.yaml"
    _change(path, "active_temporal: false", "active_temporal: true")
    _change(path, "day_length: null", "day_length:\n    period_of: []\n    extra: 1")
    reference, unknown = _refusal(pack).issues
    assert reference.location == f"{path}:12" and "(day_length.period_of)" in reference.message
    assert unknown.location == f"{path}:13" and "(day_length.extra)" in unknown.message


def test_independent_level_checks_each_use_their_own_field(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = pack / "levels/L0_test/level.yaml"
    vision = _change(path, "vision_range: null", "vision_range: 0.5")
    day = _change(path, "day_length: null", "day_length: 10")
    radius, length = _refusal(pack).issues
    assert radius.location == vision and "declare vision_range: null" in radius.message
    assert length.location == day and "active_temporal=false" in length.message


def test_invalid_variable_type_cannot_hide_an_authored_field_of_the_same_name(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = pack / "groups.yaml"
    kind = _change(path, "type: scalar", "type: readable_by")
    readers = _change(path, "readable_by: [engine, agent]", "readable_by: [engine, bad]")
    wrong_type, wrong_reader = _refusal(pack).issues
    assert wrong_type.location == kind
    assert wrong_reader.location == readers and "(groups[0].members[0].readable_by[1])" in wrong_reader.message


def test_rule_write_load_error_is_reported_once_without_losing_a_sibling(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = pack / "levels/L0_test/rules.yaml"
    first = _change(path, "composition: additive_delta", "composition: missing")
    second = _change(path, "variable_id: satiation", "variable_id: []")
    failure = _refusal(pack)
    assert failure.stage == CompilationStage.PARSE.label
    assert [(issue.code, issue.location) for issue in failure.issues] == [
        (ErrorCode.LEVEL_LOAD_ERROR, first),
        (ErrorCode.LEVEL_LOAD_ERROR, second),
    ]


def test_multiline_rule_reports_each_invalid_field_at_its_own_line(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = pack / "levels/L0_test/rules.yaml"
    path.write_text("""rules:
  version: '1.0'
  rules:
  - id: invalid
    phase: tick
    condition: " "
    writes:
    - variable_id: energy
      expression: energy
      composition: overwrite
      condition: " "
      clamp: [2, 1]
      telemetry_label: null
      priority: null
      phase: null
    priority: null
""")
    failure = _refusal(pack)
    assert [(issue.code, issue.location) for issue in failure.issues] == [
        (ErrorCode.LEVEL_LOAD_ERROR, f"{path}:{line}") for line in (6, 11, 12)
    ]


def test_split_catalog_collision_uses_identifier_lines_even_when_they_are_not_first(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = pack / "levels/L0_test/rules.yaml"
    _change(path, "- id: move_cost\n    priority: null", "- priority: null\n    id: move_cost")
    path.write_text(path.read_text() + "\n  fragment_order: {rules: 0}\n")
    other = path.with_name("second.yml")
    other.write_text("""rules:
  version: '1.0'
  rules:
  - phase: after_movement
    id: move_cost
    condition: null
    priority: null
    writes:
    - variable_id: energy
      expression: energy
      composition: overwrite
      condition: null
      priority: null
      phase: null
      clamp: null
      telemetry_label: null
  fragment_order: {rules: 1}
""")
    (issue,) = _refusal(pack).issues
    assert (issue.code, issue.location) == (ErrorCode.DECLARATION_COLLISION, f"{other}:5")
    assert f"{path}:6" in issue.message


def test_collision_uses_registered_id_even_when_display_name_matches(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "test/items_smoke")
    path = pack / "items.yaml"
    _change(path, "- id: medkit", "- name: apple")
    location = _change(path, "name: Medkit", "id: apple")
    (issue,) = _refusal(pack).issues
    assert (issue.code, issue.location) == (ErrorCode.DECLARATION_COLLISION, location)


def test_duplicate_rule_is_not_repeated_by_the_dto(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = pack / "levels/L0_test/rules.yaml"
    location = _change(path, "id: interact_cost", "id: move_cost")
    (issue,) = _refusal(pack).issues
    assert (issue.code, issue.location) == (ErrorCode.DECLARATION_COLLISION, location)
    assert "first declared" in issue.message


@pytest.mark.parametrize(
    ("filename", "before", "after"),
    [
        ("groups.yaml", "name: medkit", "name: apple"),
        ("groups.yaml", "id: health", "id: energy"),
        ("items.yaml", "id: medkit", "id: apple"),
        ("effects.yaml", 'id: "item_degradation"', 'id: "wear_and_tear"'),
    ],
)
def test_catalog_collisions_keep_the_later_member_origin(tmp_path: Path, filename: str, before: str, after: str) -> None:
    pack = _pack(tmp_path, "test/items_smoke")
    location = _change(pack / filename, before, after)
    (issue,) = _refusal(pack).issues
    assert (issue.code, issue.location) == (ErrorCode.DECLARATION_COLLISION, location)


def test_duplicate_members_do_not_hide_independent_validation_failures(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = pack / "levels/L0_test/affordances.yaml"
    duplicate = _change(path, "name: SLEEP", "name: EAT")
    invalid = _change(path, "version: '1.0'", "version: '9.0'")
    assert [(issue.code, issue.location) for issue in _refusal(pack).issues] == [
        (ErrorCode.DECLARATION_COLLISION, duplicate),
        (ErrorCode.LEVEL_LOAD_ERROR, invalid),
    ]


def test_empty_writes_still_refuse(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = pack / "levels/L0_test/rules.yaml"
    path.write_text(
        "rules:\n  version: '1.0'\n  rules:\n    - id: empty\n      phase: tick\n"
        "      condition: null\n      writes: []\n      priority: null\n"
    )
    (issue,) = _refusal(pack).issues
    assert (issue.code, issue.location) == (ErrorCode.LEVEL_LOAD_ERROR, f"{path}:7")


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("size: 8", "size: -1"),
        ("type: random, zone: null", "type: random, zone: []"),
        ("type: random, zone: null", "type: fixed, at: [bad, 3]"),
        ("type: random, zone: null", "type: typo, zone: null"),
        ("zones: {}", "zones: {home: {cells: [[one, 2]]}}"),
    ],
)
def test_only_the_authored_arena_branch_refuses(tmp_path: Path, before: str, after: str) -> None:
    pack = _pack(tmp_path)
    path = pack / "levels/L0_test/arena.yaml"
    location = _change(path, before, after)
    (issue,) = _refusal(pack).issues
    assert (issue.code, issue.location) == (ErrorCode.LEVEL_LOAD_ERROR, location)
    assert "ContinuousArena" not in issue.message and "BoxZone" not in issue.message


def test_continuous_arena_preserves_independent_problems(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "test/action_space/continuous1d")
    path = pack / "levels/L0/arena.yaml"
    bounds = _change(path, "10.0", "bad")
    _change(path, "Bed: {type: fixed, at: [0]}", "Bed:\n        type: fixed\n        at: [bad]")
    problems = _refusal(pack).issues
    assert len(problems) == 2 and {issue.location for issue in problems} == {bounds, f"{path}:10"}
    assert all("GridArena" not in issue.message for issue in problems)


@pytest.mark.parametrize("tag", ["typo", "1", "null"])
def test_malformed_placement_tag_uses_the_field_origin(tmp_path: Path, tag: str) -> None:
    pack = _pack(tmp_path)
    path = pack / "levels/L0_test/arena.yaml"
    _change(path, "EAT: {type: random, zone: null}", f"EAT:\n        type: {tag}\n        zone: null")
    (issue,) = _refusal(pack).issues
    assert (issue.code, issue.location) == (ErrorCode.LEVEL_LOAD_ERROR, _field(path, f"        type: {tag}"))


@pytest.mark.parametrize("case", ["extra", "absent", "disabled"])
def test_roster_points_to_offending_entry_or_roster_for_absence(tmp_path: Path, case: str) -> None:
    pack = _pack(tmp_path)
    path = pack / "levels/L0_test/arena.yaml"
    if case == "extra":
        location = _change(path, "      EAT:", "      EXTRA: {type: fixed, at: [1, 1]}\n      EAT:")
    elif case == "disabled":
        _change(path.with_name("level.yaml"), "    - EAT\n", "")
        location = _field(path, "      EAT:")
    else:
        _change(path, "      EAT: {type: random, zone: null}\n", "")
        location = _field(path, "    affordances:")
    (issue,) = _refusal(pack).issues
    assert (issue.code, issue.location) == (ErrorCode.ARENA_PLACEMENT_ROSTER, location)


def test_vision_points_to_the_selected_mode(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "test/action_space/aspatial")
    path = pack / "levels/L0/level.yaml"
    location = _change(path, "active_vision: global", "active_vision: partial")
    _change(path, "vision_range: null", "vision_range: 0.5")
    (issue,) = _refusal(pack).issues
    assert (issue.code, issue.location) == (ErrorCode.VISION_INCOMPATIBLE, location)
    assert issue.severity == "error"
    assert issue.help_ref == "docs/compiler-diagnostics.md#vision"
    assert issue.suggested_edit is not None
    # The suggested YAML patch should make this pack compile.
    data = yaml.safe_load(path.read_text())
    data["level"].update(yaml.safe_load(issue.suggested_edit))
    path.write_text(yaml.safe_dump(data))
    UniverseCompiler().compile(pack, use_cache=False)


def test_a_level_clock_needs_a_stratum_that_keeps_time(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pack = _pack(tmp_path, "test/action_space/aspatial")
    assert yaml.safe_load((pack / "stratum.yaml").read_text())["stratum"]["temporal_support"] == "disabled"
    path = pack / "levels/L0/level.yaml"
    location = _change(path, "active_temporal: false", "active_temporal: true")
    _change(path, "day_length: null", "day_length: 24")
    failure = _refusal(pack)
    assert failure.stage == CompilationStage.SEMANTICS.label
    (issue,) = failure.issues
    assert (issue.code, issue.location, issue.severity) == (ErrorCode.CLOCK_INCOMPATIBLE, location, "error")
    assert "level.active_temporal" in issue.message and "stratum.temporal_support" in issue.message
    assert issue.help_ref == "docs/compiler-diagnostics.md#clock"
    # A pack that is refused leaves no artifact, so nothing can report its ticks per day.
    assert main(["compile", str(pack)]) == 1
    output = capsys.readouterr()
    assert issue.format() in output.err and "per day" not in output.out + output.err
    assert not list(pack.rglob("*.msgpack"))
    # Either setting can give way: the suggested edit, or a stratum that keeps time.
    authored = path.read_text()
    assert issue.suggested_edit is not None
    data = yaml.safe_load(authored)
    data["level"].update(yaml.safe_load(issue.suggested_edit))
    path.write_text(yaml.safe_dump(data))
    UniverseCompiler().compile(pack, use_cache=False)
    path.write_text(authored)
    _change(pack / "stratum.yaml", "temporal_support: disabled", "temporal_support: enabled")
    UniverseCompiler().compile(pack, use_cache=False)


def test_shared_appearance_points_to_the_unknown_item_once(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "test/items_smoke")
    level = pack / "levels/L0_smoke"
    path = (level / "items.yaml").rename(pack / "appearance.yml")
    location = _change(path, "item_type: coin", "item_type: missing")
    shutil.copytree(level, pack / "levels/L1")
    (issue,) = _refusal(pack).issues
    assert (issue.code, issue.location) == (ErrorCode.UAC_RES_ITEM, location)


def test_source_affordance_uses_the_action_field_in_a_renamed_file(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = (pack / "actions.yaml").rename(pack / "verbs.yml")
    location = _change(path, "source_affordance: null", "source_affordance: mystery")
    failure = _refusal(pack)
    assert failure.stage == CompilationStage.RESOLVE.label
    (issue,) = failure.issues
    assert (issue.code, issue.location) == (ErrorCode.UAC_RES_AFFORDANCE, location)
    assert "source_affordance" in issue.message and "mystery" in issue.message
    assert issue.suggested_edit is None
    assert issue.help_ref == "docs/compiler-diagnostics.md#affordances"


def test_hints_have_severity_and_keep_their_cli_text(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    path = pack / "brain.yaml"
    path.write_text("# unknown wrapper\nbrian: {}\n")
    failure = _refusal(pack)
    issue, hint = failure.diagnostics
    assert [issue] == failure.issues
    assert (issue.severity, hint.severity) == ("error", "hint")
    assert hint.code == ErrorCode.DECLARATION_UNRESOLVED
    assert hint.help_ref == issue.help_ref == "docs/compiler-diagnostics.md#declarations"
    assert [hint.message] == failure.hints
    assert str(failure).count(hint.message) == 1
    assert issue.suggested_edit is None and hint.suggested_edit is None


def test_cache_refusal_has_a_pipeline_stage_and_structured_hint(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    (pack / ".compiled").write_text("occupied")
    with pytest.raises(CompilationError) as exc:
        UniverseCompiler().compile(pack)
    assert exc.value.stage == CompilationStage.EMIT.label
    error, hint = exc.value.diagnostics
    assert (error.code, error.severity) == (ErrorCode.CACHE_WRITE_FAILED, "error")
    assert hint.severity == "hint" and "--no-cache" in hint.message
    assert "--no-cache" in str(exc.value)


def test_success_advisories_preserve_locations_on_a_cache_hit(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    pack = _pack(tmp_path, "test/token_sums_only")
    brain = (pack / "brain.yaml").rename(pack / "encoding.yml")
    location = _field(brain, "mode: linear")
    # Raise the token count above the mean pooling advisory threshold.
    path = pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    declarations = agent_members(data)
    declarations.extend({**declarations[0], "id": f"extra_{i}"} for i in range(65))
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    compiler = UniverseCompiler()
    first = compiler.compile(pack)
    diagnostics = errors.compilation_advisories(first, compiler.source_map)
    estimates = [issue for issue in diagnostics if issue.code == ErrorCode.RESOURCE_ESTIMATE]
    assert len(estimates) == len(first.available_levels) and all(issue.severity == "hint" for issue in estimates)
    notices = [issue for issue in diagnostics if issue.code != ErrorCode.RESOURCE_ESTIMATE]
    assert notices and all(issue.severity == "warning" and issue.suggested_edit is None for issue in notices)
    assert all(issue.help_ref == "docs/compiler-diagnostics.md#token-encoding" for issue in notices)
    assert {issue.code for issue in notices} == {ErrorCode.TOKEN_BINDING_DEGRADED, ErrorCode.TOKEN_CENSUS}
    assert all(issue.location == location for issue in notices if issue.code == ErrorCode.TOKEN_BINDING_DEGRADED)
    assert all(issue.location == _field(brain, "type: mean") for issue in notices if issue.code == ErrorCode.TOKEN_CENSUS)
    with pytest.raises(CompilationError):
        compiler.compile(pack / "absent")
    assert compiler.source_map is None
    with caplog.at_level(logging.INFO, logger="townlet.universe.compiler"):
        second = compiler.compile(pack)
    assert "Loading compiled universe from cache" in caplog.text
    assert [message for message in caplog.messages if message.startswith("Stage ")] == [CompilationStage.PREFLIGHT.label]
    assert errors.compilation_advisories(second, compiler.source_map) == diagnostics


def test_first_stage_is_logged_even_on_a_preflight_failure(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="townlet.universe.compiler"):
        failure = _refusal(tmp_path / "missing")
    assert caplog.messages == [CompilationStage.PREFLIGHT.label] == [failure.stage]


@pytest.mark.parametrize(
    ("expression", "advice"),
    [
        ('acted("WAIT")', "transition rule"),
        ('completed("EAT")', "agent expression variable"),
        ('in_range("EAT", 0.25)', "agent expression variable"),
        ("lag(energy, 1) > 0.0", "agent expression variable"),
    ],
)
def test_resolution_recommends_only_contexts_that_can_serve_the_call(tmp_path: Path, expression: str, advice: str) -> None:
    pack = _pack(tmp_path)
    location = _change(pack / "actions.yaml", 'when: "true"', f"when: '{expression}'")
    failure = _refusal(pack)
    assert failure.stage == CompilationStage.RESOLVE.label
    (issue,) = failure.issues
    assert issue.location == location
    assert advice in issue.message and "global or agent" not in issue.message


@pytest.mark.parametrize(
    ("sample", "filename", "original", "expression"),
    [
        ("items_smoke", "items.yaml", "energy + 0.3", "lag(item.freshness, 1)"),
        ("items_smoke", "items.yaml", "energy + 0.3", "lag(item.freshness + 1, 1)"),
        ("items_smoke", "items.yaml", "energy + 0.3", "lag(has_food, 1)"),
        ("items_smoke", "items.yaml", "energy + 0.3", "lag(energy, 0)"),
        ("items_smoke", "effects.yaml", "item.condition - (1.0 * intensity)", "delta(intensity)"),
        ("affordance_yield", "affordances.yaml", "energy + yield_amount", "moving_average(yield_amount, 2)"),
        ("model_config", "levels/L0_test/rules.yaml", "acted_movement()", "lag(agent_id, 1) > 0"),
    ],
)
def test_history_advice_does_not_move_unavailable_reads_into_a_profile(
    tmp_path: Path, sample: str, filename: str, original: str, expression: str
) -> None:
    pack = _pack(tmp_path, f"test/{sample}")
    location = _change(pack / filename, original, expression)
    failure = _refusal(pack)
    assert failure.stage == CompilationStage.RESOLVE.label
    assert all(issue.location == location and "Declare" not in issue.message for issue in failure.issues)
    assert any("temporal history" in issue.message and "tick" in issue.message for issue in failure.issues)


@pytest.mark.parametrize(("source", "scope"), [("tick", "global"), ("energy", "agent")])
def test_history_advice_names_a_profile_that_can_supply_the_read(tmp_path: Path, source: str, scope: str) -> None:
    pack = _pack(tmp_path, "test/items_smoke")
    hook = pack / "items.yaml"
    expression = f"lag({source}, 1)"
    location = _change(hook, "energy + 0.3", expression)
    (issue,) = _refusal(pack).issues
    assert issue.location == location
    assert f"{scope} expression variable" in issue.message and "episode" in issue.message
    _change(hook, expression, "previous")
    path = pack / ("variables.yaml" if scope == "global" else "groups.yaml")
    variables = yaml.safe_load(path.read_text())
    members = variables["variables"]["declarations"] if scope == "global" else agent_members(variables)
    members.append(
        {
            "id": "previous",
            "type": "scalar",
            "lifetime": "episode",
            "readable_by": ["engine"],
            "writable_by": ["engine"],
            "exposed_to": [],
            "initial_value": 0.0,
            "bounds": None,
            "expression": expression,
        }
    )
    path.write_text(yaml.safe_dump(variables, sort_keys=False))
    compiled = UniverseCompiler().compile(pack, use_cache=False)
    assert compiled.vfs_history_spec == {f"vfs.{source}": 1}


def test_aspatial_call_has_no_impossible_workaround(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "test/action_space/aspatial")
    path = pack / "actions.yaml"
    data = yaml.safe_load(path.read_text())
    data["actions"]["custom_actions"][0]["when"] = 'in_range("Bed", 0.25)'
    path.write_text(yaml.safe_dump(data))
    (issue,) = _refusal(pack).issues
    assert issue.code == ErrorCode.EXPRESSION_POSITION_ASPATIAL
    assert "expression variable" not in issue.message


def test_static_authorization_is_a_located_resolution_failure(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    _change(pack / "groups.yaml", "writable_by: [engine]", "writable_by: []")
    failure = _refusal(pack)
    assert failure.stage == CompilationStage.RESOLVE.label
    assert all(issue.code == ErrorCode.UAC_STATIC_WRITE for issue in failure.issues)
    assert len({issue.location for issue in failure.issues}) > 1


@pytest.mark.parametrize(
    ("family", "episodes", "limit", "minimum", "predicate", "expected"),
    [
        ("feedforward", 1, 499, 500, "energy > 0.0", "496 retained transitions"),
        ("feedforward", 1, 500, 500, "energy >= 0.0", "1 transition"),
        ("feedforward", 1, 500, 500, "energy > 0.0", None),
        ("feedforward", 4, 500, 4, "energy >= 0.0", None),
        ("recurrent", 4, 500, 4, "1.0 >= energy", "3 retained transitions"),
        ("recurrent", 4, 500, 3, "1.0 >= energy", None),
    ],
)
def test_training_opportunity_at_the_last_usable_tick(tmp_path, family, episodes, limit, minimum, predicate, expected):
    """The same initially true predicate may be forced by bounds, or become false after a write."""
    from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents

    pack = _pack(tmp_path, f"test/brain_variants/{family}")
    level = pack / "levels/L0_0_minimal"
    docs = read_level_documents(level)
    docs["run"]["identity"].update(worlds=1, episodes=episodes)
    docs["run"]["envelope"]["checkpoint_interval"] = 1
    docs["level"]["episode"]["time_limit"] = limit
    docs["learner"]["replay"].update(min_size=minimum, batch_size=1)
    docs["learner"]["update"]["train_frequency"] = 4
    write_level_documents(level, docs)
    path = level / "terminals.yaml"
    stops = yaml.safe_load(path.read_text())
    stops["terminals"]["conditions"][0]["when"] = predicate
    stops["terminals"]["conditions"].append({"id": "always_recorded", "when": "health >= 0.0"})
    path.write_text(yaml.safe_dump(stops, sort_keys=False))
    if expected is None:
        UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
        return
    refusal = str(_refusal(pack))
    assert expected in refusal and "train_frequency (4)" in refusal and f"min_size ({minimum})" in refusal
    if limit == 500:
        assert predicate in refusal and "terminals.yaml:" in refusal and "energy_lethal_min" in refusal
