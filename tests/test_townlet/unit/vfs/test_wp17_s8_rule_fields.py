"""Transition-rule fields are derived or deleted.

A rule used to compile and run with `reads: [no_such_variable]`
while its expression read something else, and that `kind` changed only a telemetry prefix.
Now a rule's reads are derived from its expression and condition ASTs, a rule has no kind,
telemetry names the rule by its id, and the family is `rules`. The old spellings
(`reads`, `kind`, a `social_residue:` document) fail at parse with the author's `file:line`.
"""

from __future__ import annotations

import dataclasses
import shutil
from dataclasses import replace
from pathlib import Path
from textwrap import indent
from types import SimpleNamespace

import pytest
import yaml

from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.config.rules_config import TransitionRuleConfig
from townlet.identity import identity
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.action_metadata import RuntimeAction
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError
from townlet.universe.raw_configs_v21 import RawConfigsV21
from townlet.vfs import compile_vtc_transition_rules
from townlet.vfs.schema import VariableScope, WriteSpec
from townlet.vfs.vtc import VTCWriteRefusalError, VTCWriteTarget

WITNESS = Path(__file__).resolve().parents[4] / "configs" / "static_epistemic_access"
LEVEL = "L0_simple"
PHASE = "after_effects"


def _target(scope: VariableScope, var_type: str = "scalar", *, meter: bool = False) -> VTCWriteTarget:
    return VTCWriteTarget(scope, var_type, (), bounds=(0.0, 1.0) if meter else None, expression=None)


TARGETS = {
    "gsum": _target(VariableScope.GLOBAL),
    "energy": _target(VariableScope.AGENT, meter=True),
    "state": _target(VariableScope.AGENT),
    "flag": _target(VariableScope.AGENT, "bool"),
}


def _rule(expression: str, *, condition: str | None = None, label: str | None = None, rule_id: str = "r", target: str = "state") -> dict:
    write = {
        "variable_id": target,
        "expression": expression,
        "composition": "additive_delta",
        "condition": None,
        "clamp": None,
        "phase": None,
        "priority": None,
        "telemetry_label": label,
    }
    return {"id": rule_id, "phase": PHASE, "condition": condition, "priority": None, "writes": [write]}


# --- derived reads ------------------------------------------------------------------------


def test_derived_reads_are_the_variables_and_meters_the_asts_read() -> None:
    """Expression and condition reads, through `x` and `x`, resolve to storage names, sorted."""
    program = compile_vtc_transition_rules([_rule("state + gsum", condition="flag and energy > 0.5")], TARGETS)
    (rule,) = program.rules
    assert rule.reads == ("energy", "flag", "gsum", "state")


def test_a_literal_rule_reads_nothing() -> None:
    (rule,) = compile_vtc_transition_rules([_rule("1.0", target="gsum")], TARGETS).rules
    assert rule.reads == ()


def test_an_expression_naming_nothing_declared_refuses_at_compile() -> None:
    """A rule cannot declare reads it does not make: the only way to claim a read is to read, and an unknown name refuses."""
    with pytest.raises(VTCWriteRefusalError, match="no_such_variable"):
        compile_vtc_transition_rules([_rule("no_such_variable")], TARGETS)


@pytest.mark.parametrize("field,value", [("reads", ["gsum"]), ("kind", "social_residue")])
def test_a_mapping_source_carrying_a_deleted_field_is_refused(field: str, value: object) -> None:
    """The compiler's raw-mapping path (serialized sources, tests) refuses the deleted fields too."""
    with pytest.raises(ValueError, match=field):
        compile_vtc_transition_rules([{**_rule("1.0"), field: value}], TARGETS)


# --- telemetry -----------------------------------------------------------------------------


def test_telemetry_label_is_explicit_or_derived_from_rule_id_and_variable() -> None:
    program = compile_vtc_transition_rules(
        [_rule("1.0", label="pressure_delta", rule_id="labelled"), _rule("1.0", rule_id="bare")],
        TARGETS,
    )
    assert sorted(rule.telemetry_label for rule in program.rules) == ["bare:state", "pressure_delta"]
    assert not any(hasattr(rule, "kind") for rule in program.rules)


# --- hashing --------------------------------------------------------------------------------


def _program(expression: str):
    return compile_vtc_transition_rules([_rule(expression, condition="energy > 0.5")], TARGETS)


def test_hash_is_stable_under_whitespace_and_moves_with_the_expression() -> None:
    def digest(expression: str) -> str:
        return identity(_program(expression))

    assert digest("state + 1.0") == digest("state   +   1.0") == digest("(state + 1.0)")
    assert digest("state + 1.0") != digest("state + 2.0")
    assert digest("state + 1.0") != digest("energy + 1.0")


def test_hash_payload_carries_no_authored_reads_or_kind() -> None:
    """Derived reads are not identity (the ASTs are); kind no longer exists."""
    (rule,) = _program("state + 1.0").rules
    assert not hasattr(rule, "kind")
    assert identity(rule) == identity(replace(rule, reads=("other",), telemetry_label="renamed"))
    assert identity(rule) != identity(replace(rule, rule_id="other"))


def test_rule_identity_distinguishes_shared_and_write_local_draws() -> None:
    predicate = "uniform(0.0, 1.0) > 0.5"
    shared = _rule("1.0", condition=predicate)
    per_write = _rule("1.0")
    per_write["writes"][0]["condition"] = predicate
    (rule,) = compile_vtc_transition_rules([shared], TARGETS).rules
    (write,) = compile_vtc_transition_rules([per_write], TARGETS).rules
    assert (rule.rule_condition_draws, write.rule_condition_draws) == (1, 0)
    assert identity(rule.authored_condition_ast) == identity(write.authored_condition_ast)
    assert rule.draw_site == write.draw_site
    assert identity(rule) != identity(write)


# --- parse refusals with file:line ----------------------------------------------------------


def _pack(tmp_path: Path, name: str, document: str) -> Path:
    pack = tmp_path / name
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))
    # The witness level's own rules (its meters' dynamics) would replace this pack-scope
    # declaration whole; these tests are about the declaration alone.
    (pack / "levels" / LEVEL / "rules.yaml").unlink()
    (pack / "rules.yaml").write_text(document)
    return pack


def _rules(document: str) -> str:
    return "rules:\n" + indent(document, "  ")


WRITE = """      - variable_id: public_state
        expression: "1.0"
        composition: additive_delta
        condition: null
        clamp: null
        phase: null
        priority: null
        telemetry_label: null
"""


def _issues(pack: Path) -> list:
    with pytest.raises(CompilationError) as refusal:
        RawConfigsV21.from_experiment_dir(pack)
    return refusal.value.issues


def test_authored_reads_fails_at_parse_with_location(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        "reads",
        _rules(
            'version: "1.0"\nrules:\n  - id: inc\n    priority: null\n    phase: '
            + PHASE
            + "\n    reads: [no_such_variable]\n    condition: null\n    writes:\n"
            + WRITE
        ),
    )
    (issue,) = _issues(pack)
    assert issue.code == ErrorCode.LOAD_ERROR
    assert "reads" in issue.message and "Extra inputs are not permitted" in issue.message
    assert issue.location is not None and issue.location.startswith(f"{pack / 'rules.yaml'}:")


def test_authored_kind_fails_at_parse_with_location(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        "kind",
        _rules(
            'version: "1.0"\nrules:\n  - id: inc\n    kind: institutional_rule\n    priority: null\n    phase: '
            + PHASE
            + "\n    condition: null\n    writes:\n"
            + WRITE
        ),
    )
    (issue,) = _issues(pack)
    assert issue.code == ErrorCode.LOAD_ERROR
    assert "kind" in issue.message and "Extra inputs are not permitted" in issue.message
    assert issue.location is not None and issue.location.startswith(f"{pack / 'rules.yaml'}:")


def test_old_family_name_fails_at_parse_with_location(tmp_path: Path) -> None:
    """A `social_residue:` document matches no family: unknown declaration, not an alias."""
    pack = _pack(
        tmp_path,
        "old_family",
        'version: "1.0"\nsocial_residue:\n  - id: inc\n    priority: null\n    phase: '
        + PHASE
        + "\n    condition: null\n    writes:\n"
        + WRITE,
    )
    (issue,) = _issues(pack)
    assert issue.code == ErrorCode.DECLARATION_UNKNOWN
    assert "social_residue" in issue.message
    assert issue.location == f"{pack / 'rules.yaml'}:1"


def test_new_family_compiles_and_runs_with_derived_reads(tmp_path: Path) -> None:
    pack = _pack(
        tmp_path,
        "new_family",
        _rules(
            'version: "1.0"\nrules:\n  - id: inc\n    priority: null\n    phase: '
            + PHASE
            + '\n    condition: "immutable_scale > 0.0"\n    writes:\n'
            + WRITE
        ),
    )
    universe = UniverseCompiler().compile(pack, use_cache=False)
    (rule,) = universe.get_level(LEVEL).transition_schedule.transition_rule_program.rules
    assert rule.rule_id == "inc" and rule.reads == ("immutable_scale",) and rule.telemetry_label == "inc:public_state"
    artifact = universe.to_dict()
    (source,) = artifact["all_levels"][LEVEL]["rules"]["rules"]
    assert "transition_schedule" not in artifact["all_levels"][LEVEL]
    assert "reads" not in source and "kind" not in source
    restored = CompiledUniverse.from_dict(artifact)
    assert restored.get_level(LEVEL).family_hashes["rules_hash"] == universe.get_level(LEVEL).family_hashes["rules_hash"]


def test_transition_rules_participate_in_native_world_identity(tmp_path: Path) -> None:
    document = _rules(
        'version: "1.0"\nrules:\n  - id: inc\n    priority: null\n    phase: ' + PHASE + "\n    condition: null\n    writes:\n" + WRITE
    )
    before, after = (
        UniverseCompiler().compile(_pack(tmp_path, name, source), use_cache=False)
        for name, source in (("before", document), ("after", document.replace('expression: "1.0"', 'expression: "2.0"')))
    )
    assert before.get_level(LEVEL).family_hashes["rules_hash"] != after.get_level(LEVEL).family_hashes["rules_hash"]
    assert before.resume_hash_for_level(LEVEL) != after.resume_hash_for_level(LEVEL)


def _overwrite(value: float, label: str) -> dict:
    return {
        "variable_id": "public_state",
        "expression": str(value),
        "composition": "overwrite",
        "priority": None,
        "phase": None,
        "condition": None,
        "clamp": None,
        "telemetry_label": label,
    }


def _overwrite_rule(rule_id: str, *writes: dict) -> dict:
    return {
        "id": rule_id,
        "phase": PHASE,
        "condition": None,
        "priority": None,
        "writes": list(writes),
    }


def _compile_rules(tmp_path: Path, name: str, rules: list[dict]) -> CompiledUniverse:
    source = yaml.safe_dump({"rules": {"version": "1.0", "rules": rules}}, sort_keys=False)
    return UniverseCompiler().compile(_pack(tmp_path, name, source), use_cache=False)


def _value_after_step(universe: CompiledUniverse, action: str) -> float:
    env, step = start_named_action_episode(universe, level=LEVEL, worlds=("witness",))
    step(action)
    return env.vfs_registry.get("public_state", reader="engine").item()


def test_two_storing_rules_with_null_priorities_refuse_naming_both(tmp_path: Path) -> None:
    """Both rules read one snapshot, so which one stores last would be an implicit order: refused."""
    rules = [_overwrite_rule("first", _overwrite(1.0, "a")), _overwrite_rule("second", _overwrite(2.0, "b"))]
    with pytest.raises(CompilationError) as refused:
        _compile_rules(tmp_path, "implicit", rules)
    message = str(refused.value)
    assert ErrorCode.VTC_WRITE_ORDER.value in message
    assert "rules `first` (" in message and "and `second` (" in message
    assert f"both store `public_state` in `{PHASE}`" in message
    assert "if both fire, `second` replaces `first` and `first`'s change is lost" in message


def test_decode_refuses_implicit_write_order_even_with_the_same_resolved_priorities(tmp_path: Path) -> None:
    rules = [
        {**_overwrite_rule("first", _overwrite(1.0, "a")), "priority": 0},
        {**_overwrite_rule("second", _overwrite(2.0, "b")), "priority": 1},
    ]
    payload = _compile_rules(tmp_path, "explicit", rules).to_dict()
    CompiledUniverse.from_dict(payload)
    for rule in payload["all_levels"][LEVEL]["rules"]["rules"]:
        rule["priority"] = None
    with pytest.raises(ValueError, match=rf"{LEVEL}.*{ErrorCode.VTC_WRITE_ORDER.value}.*public_state"):
        CompiledUniverse.from_dict(payload)


def test_derived_priority_must_fit_the_runtime_integer(tmp_path: Path) -> None:
    second = {**_overwrite(2.0, "b"), "composition": "priority_write"}
    rule = _overwrite_rule("order", _overwrite(1.0, "a"), second)
    maximum = 2**63 - 1
    with pytest.raises(CompilationError, match="priority"):
        _compile_rules(tmp_path, "overflow", [{**rule, "priority": maximum}])
    valid = _compile_rules(tmp_path, "upper", [{**rule, "priority": maximum - 1}])
    assert _value_after_step(CompiledUniverse.from_dict(valid.to_dict()), "WAIT") == 2.0
    second["priority"] = 0
    TransitionRuleConfig.model_validate({**rule, "priority": maximum})


def test_authored_rule_priorities_bind_declaration_order(tmp_path: Path) -> None:
    rules = [
        {**_overwrite_rule("first", _overwrite(1.0, "a")), "priority": 0},
        {**_overwrite_rule("second", _overwrite(2.0, "b")), "priority": 0},
    ]
    before = _compile_rules(tmp_path, "before", rules)
    after = _compile_rules(tmp_path, "after", rules[::-1])
    assert [_value_after_step(u, "WAIT") for u in (before, after)] == [2.0, 1.0]
    assert before.get_level(LEVEL).family_hashes["rules_hash"] != after.get_level(LEVEL).family_hashes["rules_hash"]
    assert before.resume_hash_for_level(LEVEL) != after.resume_hash_for_level(LEVEL)


def test_numeric_and_derived_rule_priority_and_phase_have_one_identity(tmp_path: Path) -> None:
    implicit = _overwrite_rule("first", _overwrite(1.0, "a"))
    baseline = _compile_rules(tmp_path, "implicit", [implicit])
    explicit_rule = _compile_rules(tmp_path, "rule", [{**implicit, "priority": 0}])
    explicit_write = _compile_rules(tmp_path, "write", [{**implicit, "writes": [{**implicit["writes"][0], "phase": PHASE, "priority": 0}]}])
    for other in (explicit_rule, explicit_write):
        assert baseline.get_level(LEVEL).family_hashes["rules_hash"] == other.get_level(LEVEL).family_hashes["rules_hash"]
        assert baseline.resume_hash_for_level(LEVEL) == other.resume_hash_for_level(LEVEL)


def _compile_tied_overwrites(tmp_path: Path, name: str, kind: str, writes: list[dict]) -> CompiledUniverse:
    if kind == "rule_writes":
        return _compile_rules(tmp_path, name, [_overwrite_rule("both", *writes)])
    if kind == "rules":
        return _compile_rules(tmp_path, name, [_overwrite_rule(f"rule_{write['expression'][0]}", write) for write in writes])
    pack = tmp_path / name
    shutil.copytree(WITNESS, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "actions.yaml"
    payload = yaml.safe_load(path.read_text())
    action = next(action for action in payload["actions"]["custom_actions"] if action["name"] == "ADVANCE")
    action["writes"] = [{**write, "phase": "after_completions"} for write in writes]
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return UniverseCompiler().compile(pack, use_cache=False)


def _gating_hashes(universe: CompiledUniverse) -> dict:
    level = universe.get_level(LEVEL)
    return {
        **universe.resume_family_hashes_for_level(LEVEL),
        "resume_hash": universe.resume_hash_for_level(LEVEL),
        "action_schema_hash": level.action_schema_hash,
        "transition_graph_hash": level.transition_graph_hash,
        "vfs_hash": level.vfs_hash,
        "token_type_schema_hash": level.token_type_schema_hash,
        "layout_hash": level.layout_hash,
    }


@pytest.mark.parametrize("kind", ["action", "rule_writes", "rules"])
def test_tied_overwrites_ignore_labels_but_follow_declaration_order(tmp_path: Path, kind: str) -> None:
    writes = [{**_overwrite(1.0, "a"), "priority": 0}, {**_overwrite(2.0, "b"), "priority": 0}]
    baseline = _compile_tied_overwrites(tmp_path, "baseline", kind, writes)
    renamed_writes = [{**writes[0], "telemetry_label": "z"}, writes[1]]
    renamed = _compile_tied_overwrites(tmp_path, "renamed", kind, renamed_writes)
    swapped = _compile_tied_overwrites(tmp_path, "swapped", kind, writes[::-1])
    action = "ADVANCE" if kind == "action" else "WAIT"
    assert _value_after_step(baseline, action) == _value_after_step(renamed, action) == 2.0
    assert _value_after_step(swapped, action) == 1.0
    before, after = _gating_hashes(baseline), _gating_hashes(swapped)
    assert before == _gating_hashes(renamed)
    expected_movers = {"resume_hash", "transition_graph_hash", "vfs_hash"}
    expected_movers.update({"actions_hash", "action_schema_hash"} if kind == "action" else {"rules_hash"})
    assert {key for key in before if before[key] != after[key]} == expected_movers


@pytest.mark.parametrize("kind", ["action", "rule_writes", "rules"])
def test_overwrite_clamp_field_bounds_the_result_and_changes_identity(tmp_path: Path, kind: str) -> None:
    writes = [{**_overwrite(1.0, "a"), "priority": 0}, {**_overwrite(2.0, "b"), "priority": 0}]
    baseline = _compile_tied_overwrites(tmp_path, "baseline", kind, writes)
    bounded = _compile_tied_overwrites(tmp_path, "bounded", kind, [writes[0], {**writes[1], "clamp": [-0.5, 0.75]}])
    action = "ADVANCE" if kind == "action" else "WAIT"
    assert [_value_after_step(u, action) for u in (baseline, bounded)] == [2.0, 0.75]
    assert baseline.resume_hash_for_level(LEVEL) != bounded.resume_hash_for_level(LEVEL)


# --- ActionConfig.reads -------------------------------------------------------------------


def test_runtime_action_has_no_reads_field() -> None:
    """`ActionConfig.reads` and its `RuntimeAction` mirror are deleted: nothing consumed them."""
    assert "reads" not in {field.name for field in dataclasses.fields(RuntimeAction)}


@pytest.mark.parametrize("effect", [None, "old_label"])
def test_mapping_write_refuses_deleted_effect_even_with_a_label(effect):
    source = _rule("1.0", label="chosen")
    source["writes"][0]["effect"] = effect
    with pytest.raises(ValueError, match=r"\beffect\b"):
        compile_vtc_transition_rules([source], TARGETS)


def test_null_ordering_fields_and_label_request_derivation():
    sources = [_rule("1.0", rule_id="r"), _rule("1.0", rule_id="s")]
    sources[0]["priority"] = 5
    for source in sources:
        source["writes"].append({**source["writes"][0], "telemetry_label": "explicit"})
    program = compile_vtc_transition_rules(sources, TARGETS)
    assert [(rule.phase, rule.priority, rule.telemetry_label) for rule in program.rules] == [
        (PHASE, 1, "s:state"),
        (PHASE, 2, "explicit"),
        (PHASE, 5, "r:state"),
        (PHASE, 6, "explicit"),
    ]


@pytest.mark.parametrize("field", ["priority", "phase", "telemetry_label"])
def test_mapping_write_cannot_omit_derived_fields(field):
    source = _rule("1.0")
    del source["writes"][0][field]
    with pytest.raises(ValueError, match=field):
        compile_vtc_transition_rules([source], TARGETS)


def test_write_telemetry_label_locates_the_failed_write():
    source = _rule("1.0", target="missing", label="chosen")
    with pytest.raises(VTCWriteRefusalError, match="write 'chosen'.*missing"):
        compile_vtc_transition_rules([source], TARGETS)


@pytest.mark.parametrize("field", ["reads", "kind", "effect"])
def test_attribute_objects_cannot_bypass_deleted_field_checks(field: str) -> None:
    source = _rule("1.0")
    if field == "effect":
        source["writes"] = [SimpleNamespace(**source["writes"][0], effect="ignored")]
        candidate = source
    else:
        candidate = SimpleNamespace(**source, **{field: "ignored"})
    with pytest.raises(ValueError, match="valid dictionary or instance"):
        compile_vtc_transition_rules([candidate], TARGETS)


@pytest.mark.parametrize("value", [False, True, "0", 1.0, 2**63])
def test_only_integer_priorities_can_order_overlapping_writes(value: object) -> None:
    rule = _rule("1.0")
    with pytest.raises(ValueError, match="priority"):
        compile_vtc_transition_rules([{**rule, "priority": value}], TARGETS)
    write = rule["writes"][0]
    write["priority"] = value
    with pytest.raises(ValueError, match="priority"):
        compile_vtc_transition_rules([rule], TARGETS)
    with pytest.raises(ValueError, match="priority"):
        WriteSpec.model_validate({**write, "phase": PHASE, "telemetry_label": "amount"})


@pytest.mark.parametrize("typed", [True, False])
def test_rule_compiler_revalidates_typed_writes(typed):
    rule = TransitionRuleConfig.model_validate(_rule("1.0"))
    rule.writes[0].composition = "last_write_wins"
    source = rule if typed else {**_rule("1.0"), "writes": rule.writes}
    with pytest.raises(ValueError, match="composition"):
        compile_vtc_transition_rules([source], TARGETS)


def test_padded_rule_identifier_keeps_its_source_location(tmp_path: Path) -> None:
    rule = _overwrite_rule(" heat1 ", _overwrite(1.0, "a"))
    rule["writes"][0]["phase"] = "unknown_phase"
    with pytest.raises(CompilationError) as error:
        _compile_rules(tmp_path, "padded", [rule])
    (issue,) = error.value.issues
    assert issue.location == f"{tmp_path / 'padded' / 'rules.yaml'}:4"
