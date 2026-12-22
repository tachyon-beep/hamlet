"""An authored number is a YAML number: never a Boolean, and never text that looks like one."""

import re
import shutil
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Annotated, Any

import pytest
from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt, ValidationError

from townlet.config.groups_config import WorldVariablesConfig
from townlet.universe.authoring import CompileResult, compile_result
from townlet.universe.families import FAMILIES
from townlet.universe.parsed_pack import ParsedPack

CONFIGS = Path(__file__).parents[4] / "configs" / "test"
#: Parts of a validation schema that never read an author's value.
_NOT_INPUT = {"metadata", "serialization", "default", "config"}


def _numbers(node: Any, site: str, strict: bool, definitions: dict[str, Any]) -> Iterator[tuple[str, bool]]:
    """Every place where a validation schema reads a number, and whether it converts other values to one."""
    if isinstance(node, list | tuple):
        for child in node:
            yield from _numbers(child, site, strict, definitions)
        return
    if not isinstance(node, Mapping):
        return
    kind = node.get("type")
    if kind == "definitions":
        definitions = {**definitions, **{entry["ref"]: entry for entry in node["definitions"]}}
        yield from _numbers(node["schema"], site, strict, definitions)
        return
    if kind == "definition-ref":
        # Taking the entry out once ends the recursion of a command that holds commands.
        if (entry := definitions.pop(node["schema_ref"], None)) is not None:
            yield from _numbers(entry, site, strict, definitions)
        return
    if kind == "model":
        site, strict = node["cls"].__name__, node.get("config", {}).get("strict", False)
    if kind == "model-fields":
        for name, field in node["fields"].items():
            yield from _numbers(field, f"{site}.{name}", strict, definitions)
        return
    if kind in ("int", "float"):
        yield site, node.get("strict", strict)
    for key, child in node.items():
        if key not in _NOT_INPUT:
            yield from _numbers(child, site, strict, definitions)


def _schema_numbers(schema: type[BaseModel]) -> dict[str, bool]:
    found: dict[str, bool] = {}
    for site, strict in _numbers(schema.__pydantic_core_schema__, "", False, {}):
        found[site] = found.get(site, True) and strict
    return found


def test_the_enumeration_finds_numbers_wherever_a_schema_can_hold_them():
    class Inner(BaseModel):
        model_config = ConfigDict(strict=True)
        exact: int

    class Outer(BaseModel):
        plain: int
        optional: float | None
        listed: list[tuple[int, StrictInt]]
        mapped: dict[str, Annotated[float, "note"]]
        type: StrictFloat
        inner: Inner | None
        text: str
        flag: bool

    assert _schema_numbers(Outer) == {
        "Outer.plain": False,
        "Outer.optional": False,
        "Outer.listed": False,
        "Outer.mapped": False,
        "Outer.type": True,
        "Inner.exact": True,
    }


@pytest.mark.parametrize("family", FAMILIES, ids=lambda family: family.key)
def test_no_family_converts_another_value_to_a_number(family):
    converting = sorted(site for site, strict in _schema_numbers(family.schema).items() if not strict)
    assert not converting, f"{family.key}: declare these with StrictInt or StrictFloat: {converting}"


def test_the_enumeration_reaches_every_numeric_family():
    sites = {family.key: _schema_numbers(family.schema).keys() for family in FAMILIES}
    # One nested site for each way a schema holds a number: a union, a list, a mapping, a custom validator.
    for family, site in (
        ("arena", "GridAxis.size"),
        ("arena", "ContinuousArena.bounds"),
        ("brain", "DuelingStreamConfig.hidden"),
        ("effects", "EffectsConfig.max_active_effects"),
        ("effects", "CommandConfig.quantity"),
        ("groups", "NormalizationSpec.period"),
        ("items_appearance", "PoissonSchedule.rate"),
        ("learner", "CosineScheduleConfig.t_max"),
        ("level", "AuthoredLevelConfig.day_length"),
        ("rules", "TransitionRuleWriteConfig.clamp"),
        ("stratum", "ContinuousConfig.movement_delta"),
    ):
        assert site in sites[family]
    assert {family for family, found in sites.items() if not found} == {
        "experiment",
        "functions",
        "movement",
        "terminals",
        "drive",
        "evaluation_worlds",
    }


def _pack(tmp_path: Path, name: str) -> Path:
    return Path(shutil.copytree(CONFIGS / name, tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled")))


def _write(path: Path, field: str, value: str) -> int:
    """Replace the first number written for ``field`` and return its line."""
    lines = path.read_text().splitlines(keepends=True)
    number = re.compile(rf"(\b{field}: )-?[0-9][0-9.e-]*")
    line = next(index for index, text in enumerate(lines) if number.search(text))
    lines[line] = number.sub(lambda match: match[1] + value, lines[line], count=1)
    path.write_text("".join(lines))
    return line + 1


def _refusals(result: CompileResult) -> list[tuple[str, str | None]]:
    assert result.universe is None
    return [(issue.location, issue.field_path) for issue in result.diagnostics]


L0 = "levels/L0_test"
SMOKE = "levels/L0_smoke"
SITES = [
    ("model_config", f"{L0}/learner.yaml", "batch_size", f"{L0}/learner:replay.batch_size", "integer"),
    ("model_config", f"{L0}/learner.yaml", "train_frequency", f"{L0}/learner:update.train_frequency", "integer"),
    ("model_config", f"{L0}/learner.yaml", "target_sync_updates", f"{L0}/learner:algorithm.target_sync_updates", "integer"),
    ("model_config", f"{L0}/learner.yaml", "gamma", f"{L0}/learner:algorithm.gamma", "number"),
    ("model_config", f"{L0}/run.yaml", "checkpoint_interval", f"{L0}/run:envelope.checkpoint_interval", "integer"),
    ("model_config", f"{L0}/arena.yaml", "size", f"{L0}/arena:axes[0].size", "integer"),
    ("model_config", "brain.yaml", "dropout", "brain:encoder.dropout", "number"),
    ("items_smoke", f"{SMOKE}/items.yaml", "spawn_count", f"{SMOKE}/items_appearance:items[0].spawn_count", "integer"),
    ("action_space/continuous1d", "stratum.yaml", "movement_delta", "stratum:substrate.continuous.movement_delta", "number"),
]


@pytest.mark.parametrize("value", ["true", "false", '"1"'])
@pytest.mark.parametrize(("name", "file", "field", "field_path", "wanted"), SITES, ids=[site[2] for site in SITES])
def test_the_compiler_refuses_a_boolean_and_a_quoted_number_where_it_is_written(tmp_path, name, file, field, field_path, wanted, value):
    pack = _pack(tmp_path, name)
    line = _write(pack / file, field, value)
    result = compile_result(pack, cache="off")
    assert _refusals(result) == [(f"{pack / file}:{line}", field_path)]
    assert f"Input should be a valid {wanted}" in result.diagnostics[0].message


def test_an_integer_field_refuses_a_decimal_point(tmp_path):
    pack = _pack(tmp_path, "model_config")
    path = pack / L0 / "learner.yaml"
    line = _write(path, "batch_size", "32.0")
    assert _refusals(compile_result(pack, cache="off")) == [(f"{path}:{line}", f"{L0}/learner:replay.batch_size")]


@pytest.mark.parametrize(("value", "pointer"), [("true", "max"), ("[true]", "max[0]")])
def test_a_refusal_names_the_authored_field_and_no_branch_of_its_type(tmp_path, value, pointer):
    """``normalization.max`` is a number or a list of them."""
    pack = _pack(tmp_path, "model_config")
    path = pack / "groups.yaml"
    line = _write(path, "max", value)
    fields = {field for location, field in _refusals(compile_result(pack, cache="off")) if location == f"{path}:{line}"}
    normalization = "groups:groups[0].members[0].normalization"
    assert f"{normalization}.{pointer}" in fields
    assert fields <= {f"{normalization}.max", f"{normalization}.{pointer}"}


def test_a_decimal_field_takes_an_integer(tmp_path):
    pack = _pack(tmp_path, "model_config")
    path = pack / L0 / "learner.yaml"
    _write(path, "gamma", "1")
    _write(path, "max_grad_norm", "10")
    learner = ParsedPack.from_experiment_dir(pack).levels["L0_test"].learner
    assert (learner.algorithm.gamma, learner.update.max_grad_norm) == (1.0, 10.0)
    assert type(learner.algorithm.gamma) is type(learner.update.max_grad_norm) is float


@pytest.mark.parametrize(
    ("field", "value", "advice"),
    [
        ("batch_size", '"64"', "Write 64"),
        ("batch_size", '"64.0"', "Write 64"),
        ("capacity", '"9007199254740993"', "Write 9007199254740993"),
        # YAML 1.1 needs a decimal point and a signed exponent, so this is text although it has no quotes.
        ("learning_rate", "1e-4", "Write 0.0001"),
        ("max_grad_norm", "1e5", "Write 100000.0"),
        ("batch_size", '"6.5"', None),
        ("batch_size", '"many"', None),
        ("gamma", '"nan"', None),
        ("gamma", "true", None),
    ],
)
def test_text_that_spells_a_number_is_refused_with_the_number_to_write(tmp_path, field, value, advice):
    pack = _pack(tmp_path, "model_config")
    _write(pack / L0 / "learner.yaml", field, value)
    (issue,) = compile_result(pack, cache="off").diagnostics
    if advice is None:
        assert "YAML reads this as text" not in issue.message
    else:
        assert issue.message.endswith(f". YAML reads this as text. {advice}")


def _variable(**fields: Any) -> WorldVariablesConfig:
    base = {"id": "x", "expression": None, "lifetime": "episode", "bounds": None}
    access = {"readable_by": ["engine"], "writable_by": ["engine"], "exposed_to": []}
    return WorldVariablesConfig.model_validate({"version": "1.0", "traits": {}, "declarations": [{**base, **access, **fields}]})


def test_an_initial_value_follows_its_declared_type():
    assert _variable(type="bool", initial_value=True).declarations[0].initial_value is True
    for kind in ("scalar", "int"):
        for value in (True, "1"):
            with pytest.raises(ValidationError, match="initial_value must be"):
                _variable(type=kind, initial_value=value)
