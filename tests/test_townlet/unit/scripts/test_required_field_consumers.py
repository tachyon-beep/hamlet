"""Contracts of the required-field consumer report (scripts/required_field_consumers.py).

The toy family under ``tests/test_townlet/fixtures/required_field_consumers`` has one field
for each way a field can be consumed. Each test names the weakening of the tracer it guards.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[4]
_SCRIPT = _ROOT / "scripts" / "required_field_consumers.py"
_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "required_field_consumers"


def _load_module():
    spec = importlib.util.spec_from_file_location("required_field_consumers", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


consumers = _load_module()

_TOY_SINKS = {"hashing.py::digest": "identity", "Diagnostic": "message"}
_TOY_ACCESSORS = {"FamilyAccessor": 1}


def _toy_family(sinks: dict[str, str], accessors: dict[str, int]):
    return consumers.Family(
        name="toy",
        scan_root="toy",
        declaration_classes=("ToyConfig", "ToyStepConfig"),
        registry=consumers.Registry(sinks=sinks, accessors=accessors),
    )


@pytest.fixture(scope="module")
def toy():
    report = consumers.build_report(_toy_family(_TOY_SINKS, _TOY_ACCESSORS), _FIXTURES)
    assert report.converged
    return {(field.owner, field.name): field for field in report.fields}


def _kinds(field) -> set[str]:
    return {item.kind for item in field.evidence}


def test_a_field_the_compiler_branches_on_is_behavioural(toy):
    # Guards: dropping "control" from the behavioural kinds.
    field = toy["ToyStepConfig", "name"]
    assert field.classification == consumers.BEHAVIOURAL
    assert field.basis == "branch test or sort key"
    assert "control" in _kinds(field)


def test_a_field_read_only_through_a_compiled_product_is_behavioural(toy):
    # Guards: not following a constructor argument into the product field it fills.
    field = toy["ToyStepConfig", "amount"]
    assert field.classification == consumers.BEHAVIOURAL
    assert field.copied_into == ["CompiledStep.delta"]
    via_product = [item for item in field.evidence if item.kind == "control"]
    assert via_product and all(item.path == "runtime.py" and item.chain[0].startswith("CompiledStep.delta") for item in via_product)


def test_a_field_nothing_reads_has_no_consumer(toy):
    # Guards: matching reads by attribute name. ``unrelated`` branches on ``thing.spare``,
    # where ``thing`` has no class, so it is listed as an open item and is not a read.
    field = toy["ToyStepConfig", "spare"]
    assert field.classification == consumers.NONE
    assert field.evidence == []
    assert [path for path, _ in field.untyped_same_name_reads] == ["runtime.py"]


def test_a_field_copied_into_a_product_field_nothing_reads_has_no_consumer(toy):
    # Guards: counting the copy itself as a use.
    field = toy["ToyStepConfig", "parked"]
    assert field.classification == consumers.NONE
    assert field.copied_into == ["CompiledStep.unused_slot"]


def test_a_field_read_only_as_a_sort_key_through_a_compiled_product_is_behavioural(toy):
    # Guards: dropping "order" from the behavioural kinds, and not typing a sort-key lambda.
    field = toy["ToyStepConfig", "rank"]
    assert field.classification == consumers.BEHAVIOURAL
    assert field.copied_into == ["CompiledStep.order"]
    assert _kinds(field) == {"order"}


def test_a_field_only_formatted_into_a_refusal_is_metadata(toy):
    # Guards four weakenings, each of which makes this field behavioural:
    # treating a tuple return as one value (the message would reach ``target == "alpha"``),
    # treating ``refusal is not None`` as a test of the text inside the message,
    # counting a raised message as behaviour, and reading an exception's
    # ``super().__init__(text)`` as a call the tracer cannot see into.
    field = toy["ToyStepConfig", "note"]
    assert field.classification == consumers.METADATA_ONLY
    assert _kinds(field) == {"message"}
    assert field.identity_marker is False


def test_a_field_only_logged_through_a_compiled_product_is_metadata(toy):
    # Guards: losing the hop for a metadata field, which would report it as unused, and
    # reading the construction of a built-in exception as a call the tracer cannot see into.
    field = toy["ToyStepConfig", "badge"]
    assert field.classification == consumers.METADATA_ONLY
    assert field.copied_into == ["CompiledStep.caption"]
    assert _kinds(field) == {"log", "message"}


def test_a_field_only_hashed_is_identity_only(toy):
    field = toy["ToyStepConfig", "stamp"]
    assert field.classification == consumers.METADATA_ONLY
    assert _kinds(field) == {"identity"}


def test_an_undeclared_hash_function_reads_as_behaviour():
    # Guards: the registry. The digest branches on its argument, so without the
    # declaration the tracer follows the value into that test.
    report = consumers.build_report(_toy_family({"Diagnostic": "message"}, _TOY_ACCESSORS), _FIXTURES)
    stamp = next(field for field in report.fields if field.name == "stamp")
    assert stamp.classification == consumers.BEHAVIOURAL


def test_a_value_stored_in_a_declared_diagnostic_record_is_metadata(toy):
    field = toy["ToyStepConfig", "hint"]
    assert field.classification == consumers.METADATA_ONLY
    assert _kinds(field) == {"message"}


def test_an_undeclared_diagnostic_record_reads_as_behaviour():
    # Guards: the registry, for a class. ``Diagnostic.wraps`` branches on the stored text.
    report = consumers.build_report(_toy_family({"hashing.py::digest": "identity"}, _TOY_ACCESSORS), _FIXTURES)
    hint = next(field for field in report.fields if field.name == "hint")
    assert hint.classification == consumers.BEHAVIOURAL
    assert hint.copied_into == ["Diagnostic.text"]


def test_a_field_read_only_behind_a_registered_accessor_is_behavioural(toy):
    # Guards: ignoring the accessor registry. ``pack.toy`` is a descriptor with a generic
    # ``__get__``, so only the registry gives ``pack.toy.steps`` a class.
    field = toy["ToyStepConfig", "gate"]
    assert field.classification == consumers.BEHAVIOURAL
    assert [(item.kind, item.path) for item in field.evidence] == [("control", "pack.py")]


def test_a_read_behind_an_unregistered_accessor_is_missed():
    # The blind spot the registry closes: the only read of ``gate`` is on a receiver with
    # no class, so the report calls the field unused and lists the read as an open item.
    report = consumers.build_report(_toy_family(_TOY_SINKS, {}), _FIXTURES)
    gate = next(field for field in report.fields if field.name == "gate")
    assert gate.classification == consumers.NONE
    assert [path for path, _ in gate.untyped_same_name_reads] == ["pack.py"]


def test_a_field_read_only_by_its_own_validator_says_so(toy):
    # Guards: reporting a validated-only field as plainly behavioural.
    field = toy["ToyStepConfig", "limit"]
    assert field.classification == consumers.BEHAVIOURAL
    assert field.basis == "declaration validators only"


def test_a_container_of_declarations_takes_the_strongest_class_of_its_members(toy):
    # Guards: classifying a field by its own uses alone. ``steps`` is only iterated.
    field = toy["ToyConfig", "steps"]
    assert field.evidence == []
    assert field.classification == consumers.BEHAVIOURAL
    assert field.basis.startswith("holds ToyStepConfig, whose field ")


def test_a_field_with_a_default_is_left_out():
    report = consumers.build_report(_toy_family(_TOY_SINKS, _TOY_ACCESSORS), _FIXTURES)
    assert report.optional_fields == ["ToyConfig.title"]
    assert ("ToyConfig", "title") not in {(field.owner, field.name) for field in report.fields}


@pytest.mark.parametrize(
    ("source", "required"),
    [
        ("x: int", True),
        ("x: int = Field(description='d')", True),
        ("x: int = Field(...)", True),
        ("x: int = ...", True),
        ("x: int | None = None", False),
        ("x: int = Field(default=3)", False),
        ("x: list[int] = Field(default_factory=list)", False),
        ("x: int = Field(3)", False),
        ("x: Annotated[int, Field(default=3)]", False),
        ("x: int = field(metadata={'identity': False})", True),
    ],
)
def test_required_means_the_author_must_write_it(source, required):
    statement = ast.parse(source).body[0]
    assert isinstance(statement, ast.AnnAssign)
    assert consumers.field_is_required(statement) is required


def test_a_registry_entry_must_name_something_in_the_scan():
    with pytest.raises(ValueError, match="Registry names no function or class"):
        consumers.build_report(_toy_family({"hashing.py::missing": "identity"}, _TOY_ACCESSORS), _FIXTURES)
    with pytest.raises(ValueError, match="Registry names no function or class"):
        consumers.build_report(_toy_family(_TOY_SINKS, {"MissingAccessor": 1}), _FIXTURES)


def test_a_registry_entry_cannot_declare_behaviour_away():
    with pytest.raises(ValueError, match="Registry sink kind must be one of"):
        consumers.build_report(_toy_family({"hashing.py::digest": "control"}, _TOY_ACCESSORS), _FIXTURES)


def test_the_text_report_lists_every_site_of_a_finding(toy):
    report = consumers.build_report(_toy_family(_TOY_SINKS, _TOY_ACCESSORS), _FIXTURES)
    text = consumers.render_text(report, 0)
    assert "| ToyStepConfig | note | identity/metadata only | message |" in text
    assert re.search(r"^  - compiler\.py:\d+ exception message$", text, re.MULTILINE)
    assert "prototype, not a gate" in text


@pytest.fixture(scope="module")
def rules():
    return consumers.build_report(consumers.FAMILIES["rules"], _ROOT)


def test_the_rules_report_covers_exactly_the_fields_pydantic_requires(rules):
    # The report enumerates required fields from source. This checks that reading
    # against the models themselves. It asserts nothing about how a field is consumed:
    # the report is not a gate.
    from townlet.config.rules_config import RulesConfig, TransitionRuleConfig, TransitionRuleWriteConfig

    expected = {
        (model.__name__, name)
        for model in (RulesConfig, TransitionRuleConfig, TransitionRuleWriteConfig)
        for name, info in model.model_fields.items()
        if info.is_required()
    }
    assert {(field.owner, field.name) for field in rules.fields} == expected
    assert rules.optional_fields == []


def test_the_rules_report_reaches_a_fixed_point(rules):
    assert rules.converged
    assert all(field.classification in {consumers.BEHAVIOURAL, consumers.METADATA_ONLY, consumers.NONE} for field in rules.fields)
