"""A practice plan and a candidate rule compile without code, and each fault is refused at the author's line."""

from __future__ import annotations

import json
import re
from shutil import copytree, ignore_patterns

import pytest

from tests.test_townlet.helpers.practice import (
    COUNTERS,
    LEVEL,
    LEVEL_FILES,
    compile_pack,
    copy_counters,
    edit,
    line_of,
    refusals,
    refused_at,
)
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.error_codes import ErrorCode
from townlet.universe.inspection import execution_lines, execution_summary

PRACTICE = f"{LEVEL_FILES}/practice.yaml"
CANDIDATE = f"{LEVEL_FILES}/candidate.yaml"
LEARNER = f"{LEVEL_FILES}/learner.yaml"
TO_FAR = '{from: near, to: far, order: 1, when: "window_count == 10 and window_sum >= 8.0"}'
TO_NEAR = '{from: far, to: near, order: 1, when: "window_count == 10 and window_sum <= 3.0"}'
FAR = "{name: far, set: {open_counter: 1}}"


@pytest.fixture
def pack(tmp_path):
    return copy_counters(tmp_path)


def test_both_directions_compile(pack):
    level = compile_pack(pack).get_level(LEVEL)
    program = level.practice_program
    assert program is not None and level.practice is not None and level.candidate_program is not None
    assert program.stage_names == ("near", "far") and program.initial_stage == 0
    assert [(entry.source, entry.target, entry.order) for entry in program.transitions] == [(0, 1, 1), (1, 0, 1)]
    assert [entry.location for entry in program.transitions] == [
        line_of(pack, PRACTICE, "from: near"),
        line_of(pack, PRACTICE, "from: far"),
    ]
    assert program.settings[0].variable == "open_counter" and program.settings[0].values == (0, 1)
    assert program.eligible_stages(0) is None and program.eligible_stages(1) is None
    up = program.next_stage(0, window=[1.0] * 8 + [0.0] * 2, batches_at_stage=2, samples_at_stage=10)
    down = program.next_stage(1, window=[1.0] * 3 + [0.0] * 7, batches_at_stage=2, samples_at_stage=10)
    assert up is not None and up.target == 1
    assert down is not None and down.target == 0


@pytest.mark.parametrize(
    ("old", "new", "marker", "says"),
    [
        ("initial: near", "initial: start", "initial:", "Unknown stage 'start'"),
        ("to: far, order", "to: distant, order", "to: distant", "Unknown stage 'distant'"),
        ("from: far, to", "from: distant, to", "from: distant", "Unknown stage 'distant'"),
        ("from: far, to: near", "from: far, to: far", 'to: far, order: 1, when: "window_count == 10 and window_sum <=', "itself"),
        (TO_NEAR, TO_NEAR + '\n    - {from: near, to: far, order: 1, when: "true"}', 'when: "true"', "share order 1"),
        (FAR, "{name: near, set: {open_counter: 1}}", "open_counter: 1}", "declared twice"),
        ("    - " + TO_FAR + "\n", "", "name: far", "never practised"),
        (FAR, "{name: far, set: {}}", "name: far", r"does not set \['open_counter'\]"),
        (FAR, "{name: far, set: {open_counter: 1, other: 2}}", "name: far", "sets 'other'"),
        ("size: 10", "size: 0", "window: {", "greater than 0"),
        ("on_change: clear", "on_change: forget", "window: {", "clear"),
        ('    eligible: "true"', '    # eligible: "true"', "replay:", "eligible"),
        ("    priority: null", "    # priority: null", "replay:", "priority"),
        ("    keep_reward_scale: null", "    # keep_reward_scale: null", "replay:", "keep_reward_scale"),
    ],
)
def test_a_broken_plan_is_refused_where_it_breaks(pack, old, new, marker, says):
    edit(pack, PRACTICE, old, new)
    found = refused_at(pack, PRACTICE, marker)
    assert any(re.search(says, issue.message) for issue in found), refusals(pack)


@pytest.mark.parametrize(
    ("rule", "says"),
    [
        ("tick > 5", "'tick' belongs to a world"),
        ("served > 0.5", "served"),
        ("collected_stage == 0", "collected_stage"),
        ("bernoulli(0.5)", "bernoulli"),
        ("window_sum", "bool"),
    ],
)
def test_a_transition_reads_only_its_evidence(pack, rule, says):
    edit(pack, PRACTICE, "window_count == 10 and window_sum >= 8.0", rule)
    found = refused_at(pack, PRACTICE, "from: near")
    assert found and all(issue.code == ErrorCode.PRACTICE for issue in found), refusals(pack)
    assert any(says in issue.message for issue in found), found


@pytest.mark.parametrize("rule", ["tick == 0", "window_count > 1", "collected_stage"])
def test_an_eligibility_rule_reads_only_the_two_stages(pack, rule):
    edit(pack, PRACTICE, 'eligible: "true"', f'eligible: "{rule}"')
    assert [issue.code for issue in refused_at(pack, PRACTICE, "eligible:")] == [ErrorCode.PRACTICE]


def test_an_eligibility_rule_without_a_value_names_the_stages(pack):
    edit(pack, PRACTICE, 'eligible: "true"', 'eligible: "1 / (active_stage + collected_stage) > 0.0"')
    (found,) = refused_at(pack, PRACTICE, "eligible:")
    assert "active_stage is 'near'" in found.message and "collected_stage is 'near'" in found.message


def test_eligibility_is_decided_for_every_pair_of_stages(pack):
    edit(pack, PRACTICE, 'eligible: "true"', 'eligible: "collected_stage >= active_stage"')
    program = compile_pack(pack).get_level(LEVEL).practice_program
    assert program.eligible_stages(0) is None
    assert program.eligible_stages(1) == (False, True)


def test_priorities_need_a_decision_exactly_when_they_exist(pack):
    edit(pack, PRACTICE, "priority: null", 'priority: "max_priority"')
    (useless,) = refused_at(pack, PRACTICE, " priority:")
    assert "has no priorities" in useless.message and line_of(pack, LEARNER, "type: uniform") in useless.message
    edit(
        pack,
        LEARNER,
        "type: uniform",
        "type: prioritized\n    priority_alpha: 0.6\n    priority_beta: 0.4\n    priority_beta_annealing: false\n"
        "    sampling_mode: independent_with_replacement",
    )
    assert refusals(pack) == []
    edit(pack, PRACTICE, 'priority: "max_priority"', "priority: null")
    (missing,) = refused_at(pack, PRACTICE, " priority:")
    assert "samples by priority" in missing.message and line_of(pack, LEARNER, "type: prioritized") in missing.message


def test_a_running_scale_needs_a_decision_exactly_when_it_exists(pack):
    edit(pack, PRACTICE, "keep_reward_scale: null", 'keep_reward_scale: "active_stage > previous_stage"')
    (useless,) = refused_at(pack, PRACTICE, "keep_reward_scale:")
    assert "no running scale" in useless.message
    edit(pack, LEARNER, "type: none", "type: running_scale\n    min_scale: 0.01")
    program = compile_pack(pack).get_level(LEVEL).practice_program
    assert program.keeps_reward_scale(0, 1) is True and program.keeps_reward_scale(1, 0) is False
    edit(pack, PRACTICE, 'keep_reward_scale: "active_stage > previous_stage"', "keep_reward_scale: null")
    (missing,) = refused_at(pack, PRACTICE, "keep_reward_scale:")
    assert "running scale" in missing.message


@pytest.mark.parametrize(
    ("old", "new", "says"),
    [
        ("id: open_counter", "id: other_counter", "not a declared variable"),
        ("lifetime: episode\n    readable_by: [engine]\n", "lifetime: persistent\n    readable_by: [engine]\n", "lifetime"),
        ("expression: null\n    type: int", 'expression: "1"\n    type: int', "computed by"),
        ("writable_by: [engine]\n    exposed_to: []", "writable_by: []\n    exposed_to: []", "denies the engine write"),
    ],
)
def test_a_setting_that_cannot_hold_is_refused_at_the_stage(pack, old, new, says):
    edit(pack, "variables.yaml", old, new)
    found = [issue for issue in refused_at(pack, PRACTICE, "name: far") if issue.code == ErrorCode.PRACTICE]
    assert found and re.search(says, found[0].message), refusals(pack)


@pytest.mark.parametrize(("value", "fits"), [("0.5", True), ("0.75", False), ("0.500000001", False), ("true", False)])
def test_a_scalar_value_must_lie_inside_the_bounds_as_stored(pack, value, fits):
    edit(pack, "variables.yaml", "type: int", "type: scalar")
    edit(pack, "variables.yaml", "initial_value: 0\n    bounds: null", "initial_value: 0.0\n    bounds: [0.0, 0.5]")
    edit(pack, PRACTICE, FAR, f"{{name: far, set: {{open_counter: {value}}}}}")
    found = refused_at(pack, PRACTICE, "name: far")
    assert bool(found) is not fits, refusals(pack)


@pytest.mark.parametrize("name", ["served", "far_is_open"])
def test_only_a_stored_world_value_can_be_a_setting(pack, name):
    path = pack / PRACTICE
    path.write_text(path.read_text().replace("open_counter", name))
    found = [issue for issue in refused_at(pack, PRACTICE, "name: near") if issue.code == ErrorCode.PRACTICE]
    assert found and name in found[0].message, refusals(pack)


@pytest.mark.parametrize("value", ["true", "0.5", "9223372036854775808"])
def test_a_value_must_fit_the_declared_type(pack, value):
    edit(pack, PRACTICE, FAR, f"{{name: far, set: {{open_counter: {value}}}}}")
    assert refused_at(pack, PRACTICE, "name: far"), refusals(pack)


def test_a_plan_needs_a_progress_measure(pack):
    edit(pack, f"{LEVEL_FILES}/level.yaml", "progress_measure: goal_rate", "progress_measure: null")
    (found,) = refused_at(pack, f"{LEVEL_FILES}/level.yaml", "progress_measure")
    assert found.code == ErrorCode.PRACTICE and line_of(pack, PRACTICE, "practice:") in found.message


@pytest.mark.parametrize(
    ("old", "new", "marker", "says"),
    [
        ("measure: goal_rate", "measure: missing", "measure:", "missing"),
        ("every: 1", "every: 0", "every:", "greater than 0"),
        ("compare_within: run", "compare_within: level", "compare_within:", "stage"),
        ("score > best_score", "score > best_score + tick", "replace:", "'tick' belongs to a world"),
        ("score > best_score", "window_sum > 1.0", "replace:", "window_sum"),
        ("score > best_score", "score", "replace:", "bool"),
        ("  min_samples: 1\n", "", "candidate:", "min_samples"),
    ],
)
def test_a_broken_candidate_is_refused_where_it_breaks(pack, old, new, marker, says):
    edit(pack, CANDIDATE, old, new)
    found = refused_at(pack, CANDIDATE, marker)
    assert found and any(says in issue.message for issue in found), refusals(pack)


VISION = "  active_vision: global\n  vision_range: null"


def test_a_setting_cannot_be_named_in_a_fixed_field(pack):
    edit(pack, f"{LEVEL_FILES}/level.yaml", VISION, "  active_vision: partial\n  vision_range: open_counter")
    found = refused_at(pack, f"{LEVEL_FILES}/level.yaml", "vision_range")
    text = " ".join(issue.message for issue in found)
    assert "fixed when the pack compiles" in text, refusals(pack)
    assert f"practice setting 'open_counter' ({line_of(pack, PRACTICE, 'name: near')}" in text
    assert "level.vision_range" in text


def test_partial_vision_that_no_setting_reaches_is_permitted(pack):
    """What the worker sees changes as it walks. The rules of its vision do not change."""
    edit(pack, LEVEL_FILES + "/level.yaml", "active_vision: global", "active_vision: partial")
    edit(pack, LEVEL_FILES + "/level.yaml", "vision_range: null", "vision_range: 0.4")
    assert compile_pack(pack).get_level(LEVEL).practice_program is not None


@pytest.mark.parametrize("value", ["far_is_open", "far_is_open * 0.5"])
def test_an_indirect_path_to_vision_is_refused_with_every_step(pack, value):
    edit(pack, f"{LEVEL_FILES}/level.yaml", VISION, f'  active_vision: partial\n  vision_range: "{value}"')
    found = refused_at(pack, f"{LEVEL_FILES}/level.yaml", "vision_range")
    text = " ".join(issue.message for issue in found)
    setting = text.index("practice setting 'open_counter'")
    formula = text.index("'far_is_open' = 'where(open_counter == 1, 1.0, 0.0)'")
    field = text.index("level.vision_range")
    assert setting < formula < field
    assert line_of(pack, "variables.yaml", "where(open_counter") in text


@pytest.mark.parametrize(
    ("file", "old", "new", "marker", "field"),
    [
        ("level.yaml", "active_vision: global", "active_vision: open_counter", "active_vision", "level.active_vision"),
        ("level.yaml", "time_limit: 12", "time_limit: open_counter", "time_limit", "level.episode.time_limit"),
        ("level.yaml", "active_temporal: false", 'active_temporal: "open_counter == 1"', "active_temporal", "level.active_temporal"),
        ("arena.yaml", "max_structure_regions: 0", "max_structure_regions: open_counter", "max_struct", "arena.max_structure_regions"),
        ("arena.yaml", "{size: 6,", "{size: open_counter,", "size:", "arena.axes[0].size"),
        ("../../variables.yaml", "exposed_to: [agent]", "exposed_to: open_counter", "exposed_to: open", "declarations[1].exposed_to"),
        (
            "../../groups.yaml",
            "name: agent\n      kind: agent\n      capacity: 1",
            "name: agent\n      kind: agent\n      capacity: open_counter",
            "capacity: open",
            "groups.groups[0].capacity",
        ),
    ],
)
def test_every_kind_of_fixed_setting_names_the_path(pack, file, old, new, marker, field):
    edit(pack, f"{LEVEL_FILES}/{file}", old, new)
    path = (pack / LEVEL_FILES / file).resolve().relative_to(pack).as_posix()
    text = " ".join(issue.message for issue in refused_at(pack, path, marker))
    assert "practice setting 'open_counter'" in text and field in text, refusals(pack)


def test_a_formula_under_an_unknown_key_keeps_the_plain_message(pack):
    edit(pack, f"{LEVEL_FILES}/terminals.yaml", "    when: served >= 1.0", "    when: served >= 1.0\n    wen: open_counter == 1")
    found = refused_at(pack, f"{LEVEL_FILES}/terminals.yaml", "wen:")
    assert found and all("fixed when the pack compiles" not in issue.message for issue in found)


def test_a_misspelt_keyword_keeps_the_plain_message(pack):
    edit(pack, f"{LEVEL_FILES}/level.yaml", "active_vision: global", "active_vision: globl")
    found = refused_at(pack, f"{LEVEL_FILES}/level.yaml", "active_vision")
    assert found and all("fixed when the pack compiles" not in issue.message for issue in found)


def test_the_clock_names_the_path_from_a_setting(pack):
    edit(
        pack,
        f"{LEVEL_FILES}/level.yaml",
        "active_temporal: false\n  day_length: null",
        "active_temporal: true\n  day_length: {period_of: far_is_open}",
    )
    text = " ".join(issue.message for issue in refused_at(pack, f"{LEVEL_FILES}/level.yaml", "day_length"))
    assert "practice setting 'open_counter'" in text and "level.day_length.period_of" in text, refusals(pack)


@pytest.mark.parametrize(("corrupt", "field"), [("practice_program", "window_size"), ("candidate_program", "every")])
def test_loading_rebuilds_both_programs(pack, corrupt, field):
    payload = compile_pack(pack).to_dict()
    level = payload["levels"][LEVEL] if "levels" in payload else payload["all_levels"][LEVEL]
    level[corrupt][field] = 7
    with pytest.raises(ValueError, match=corrupt):
        CompiledUniverse.from_dict(payload)


def test_a_loaded_artifact_answers_alike(pack):
    compiled = compile_pack(pack)
    loaded = CompiledUniverse.from_dict(compiled.to_dict())
    before, after = compiled.get_level(LEVEL), loaded.get_level(LEVEL)
    assert before.practice_program == after.practice_program and before.candidate_program == after.candidate_program
    assert before.practice == after.practice and before.candidate == after.candidate


def test_inspection_says_which_stage_opens_what_and_who_reads_the_setting(pack):
    compiled = compile_pack(pack)
    summary = execution_summary(compiled, LEVEL)
    near, far = summary["practice"]["stages"]
    assert (near["opens"], near["closes"]) == (["NEAR_COUNTER"], ["FAR_COUNTER"])
    assert (far["opens"], far["closes"]) == (["FAR_COUNTER"], ["NEAR_COUNTER"])
    readers = {(tuple(entry["via"]), entry["reader"]) for entry in summary["practice"]["readers"]}
    assert readers == {
        ((), "variable far_is_open"),
        (("far_is_open",), "agent observation"),
        ((), "affordances:affordances[0].available_when"),
        ((), "affordances:affordances[1].available_when"),
    }
    json.dumps(summary)
    text = "\n".join(execution_lines(summary))
    assert "Stage near (open_counter = 0) opens NEAR_COUNTER; closes FAR_COUNTER" in text
    assert "Training candidate scored on goal_rate" in text


def test_which_hashes_a_change_moves(pack):
    first = compile_pack(pack)
    edit(pack, CANDIDATE, "score > best_score", "score >= best_score")
    second = compile_pack(pack)
    a, b = first.get_level(LEVEL), second.get_level(LEVEL)
    assert a.candidate_hash != b.candidate_hash
    assert a.practice_hash == b.practice_hash
    assert first.resume_hash_for_level(LEVEL) == second.resume_hash_for_level(LEVEL)
    edit(pack, PRACTICE, "window_sum >= 8.0", "window_sum >= 7.0")
    third = compile_pack(pack)
    assert third.get_level(LEVEL).practice_hash != b.practice_hash
    assert third.get_level(LEVEL).candidate_hash == b.candidate_hash
    assert third.resume_hash_for_level(LEVEL) != second.resume_hash_for_level(LEVEL)
    for level in (b, third.get_level(LEVEL)):
        assert level.token_type_schema_hash == a.token_type_schema_hash
        assert level.layout_hash == a.layout_hash and level.vfs_hash == a.vfs_hash


def test_a_pack_without_a_plan_has_none(pack):
    (pack / PRACTICE).unlink()
    (pack / CANDIDATE).unlink()
    level = compile_pack(pack).get_level(LEVEL)
    assert level.practice is level.practice_program is level.candidate is level.candidate_program is None


SETTING_WRITE = '{modify: open_counter, value: "1"}'
ACTION_WRITE = (
    "{telemetry_label: opens, phase: main, priority: 0, variable_id: open_counter, expression: '1', "
    "composition: overwrite, condition: null, clamp: null}"
)

RULE_WRITE = ACTION_WRITE.replace("telemetry_label: opens, phase: main, priority: 0", "telemetry_label: null, phase: null, priority: null")


def _action_write(pack):
    edit(pack, "actions.yaml", "    writes: []", f"    writes:\n    - {ACTION_WRITE}")
    return "actions.yaml", "variable_id: open_counter"


def _action_command(pack):
    edit(pack, "actions.yaml", "    commands: []", f"    commands:\n    - {SETTING_WRITE}")
    return "actions.yaml", "modify: open_counter"


def _rule_write(pack):
    (pack / "rules.yaml").write_text(
        "rules:\n  version: '1.0'\n  rules:\n  - id: opens\n    priority: null\n    phase: tick\n    condition: null\n"
        f"    writes:\n    - {RULE_WRITE}\n"
    )
    return "rules.yaml", "variable_id: open_counter"


def _affordance_command(pack):
    file = f"{LEVEL_FILES}/affordances.yaml"
    text = (pack / file).read_text()
    (pack / file).write_text(text.replace("      on_start:\n", f"      on_start:\n      - {SETTING_WRITE}\n", 1))
    return file, "modify: open_counter"


def _effect(pack, command):
    edit(
        pack,
        "effects.yaml",
        "  effect_definitions: []",
        "  max_active_effects: {global: 1, agent: 0, item: 0, affordance: 0}\n  effect_definitions:\n"
        "  - id: opener\n    scope: global\n    duration: 2\n    reapply_policy: stack\n    observable: false\n"
        "    subject_disclosure: null\n    on_spawn: []\n    on_despawn: []\n    on_interrupt: []\n"
        f"    on_tick:\n    - {command}",
    )
    return "effects.yaml", "open_counter"


@pytest.mark.parametrize(
    "write",
    [
        _action_write,
        _action_command,
        _rule_write,
        _affordance_command,
        lambda pack: _effect(pack, SETTING_WRITE),
        lambda pack: _effect(pack, '{sample: uniform, params: {min: "0", max: "1"}, store_in: open_counter}'),
        lambda pack: _effect(pack, f'{{if: "true", then: [{SETTING_WRITE}], else: []}}'),
    ],
    ids=["action write", "action command", "rule", "affordance", "effect", "sample", "nested command"],
)
def test_nothing_in_the_world_may_write_a_setting(pack, write):
    file, marker = write(pack)
    found = [issue for issue in refused_at(pack, file, marker) if issue.code == ErrorCode.PRACTICE_SETTING_WRITE]
    assert found, refusals(pack)
    assert line_of(pack, PRACTICE, "name: near") in found[0].message


def test_an_item_program_may_not_write_a_setting(tmp_path):
    pack = copytree(COUNTERS.parents[1] / "reference/lunchbox", tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    declared = (COUNTERS / "variables.yaml").read_text()
    edit(pack, "world.yaml", 'variables:\n  version: "1.0"\n  traits: {}\n  declarations: []\n', "")
    (pack / "variables.yaml").write_text(declared)
    (pack / "practice.yaml").write_text((COUNTERS / PRACTICE).read_text())
    assert refusals(pack) == []
    edit(pack, "meal.yaml", "      use: []", f"      use:\n        - {SETTING_WRITE}")
    (found,) = refused_at(pack, "meal.yaml", "modify: open_counter")
    assert found.code == ErrorCode.PRACTICE_SETTING_WRITE


def test_loading_refuses_a_write_the_compiler_would_refuse(pack, monkeypatch):
    _rule_write(pack)
    monkeypatch.setattr("townlet.universe.validation.static_access.validate_static_write_targets", lambda *args: None)
    payload = compile_pack(pack).to_dict()
    with pytest.raises(ValueError, match="writes 'open_counter', which the practice plan sets"):
        CompiledUniverse.from_dict(payload)


def test_loading_refuses_a_plan_the_compiler_would_refuse(pack, monkeypatch):
    edit(pack, PRACTICE, "priority: null", 'priority: "priority"')
    monkeypatch.setattr("townlet.universe.validation.references.validate_practice", lambda *args: None)
    payload = compile_pack(pack).to_dict()
    with pytest.raises(ValueError, match="has no priorities"):
        CompiledUniverse.from_dict(payload)
