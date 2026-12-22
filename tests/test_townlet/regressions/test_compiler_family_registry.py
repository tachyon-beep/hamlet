"""Located refusals at the family registry boundary."""

import shutil
from enum import Enum
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, ConfigDict, StrictInt

from tests.test_townlet.helpers.group_declarations import append_members
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError


@pytest.fixture
def pack(tmp_path: Path) -> Path:
    return shutil.copytree("configs/test/episode_lanes", tmp_path / "pack", ignore=shutil.ignore_patterns(".compiled"))


def _compile(pack: Path) -> None:
    UniverseCompiler().compile(pack, use_cache=False)


def _edit(path: Path, old: str, new: str) -> str:
    content = path.read_text()
    assert old in content
    content = content.replace(old, new, 1)
    path.write_text(content)
    line = next(number for number, text in enumerate(content.splitlines(), 1) if new.splitlines()[-1] in text)
    return f"{path}:{line}"


def test_meter_name_refused_at_its_declaration(pack: Path) -> None:
    """A meter's name is its variable id: a non-identifier is refused at the variable's line."""
    location = _edit(pack / "groups.yaml", "- id: energy", "- id: two words")
    with pytest.raises(CompilationError) as raised:
        _compile(pack)
    assert any(issue.location == location and "expression identifier" in issue.message for issue in raised.value.issues)


def test_independent_schema_errors_are_collected(pack: Path) -> None:
    actions = _edit(pack / "actions.yaml", "actions:\n", "actions:\n  unknown_action_field: true\n")
    rules = _edit(pack / "levels/L0_test/rules.yaml", "rules:\n", "rules:\n  unknown_rules_field: true\n")
    with pytest.raises(CompilationError) as raised:
        _compile(pack)
    assert any(issue.location == actions and "unknown_action_field" in issue.message for issue in raised.value.issues)
    assert any(issue.location == rules and "unknown_rules_field" in issue.message for issue in raised.value.issues)


def test_singleton_member_collision_and_other_family_error_are_collected(pack: Path) -> None:
    actions = pack / "actions.yaml"
    document = yaml.safe_load(actions.read_text())
    custom = document["actions"]["custom_actions"]
    wait = next(action for action in custom if action["name"] == "WAIT")
    custom.append(dict(wait))
    source = yaml.safe_dump(document, sort_keys=False)
    actions.write_text(source)
    first, second = (line for line, text in enumerate(source.splitlines(), 1) if text == "  - name: WAIT")
    rules = _edit(pack / "levels/L0_test/rules.yaml", "rules:\n", "rules:\n  unknown_rules_field: true\n")

    with pytest.raises(CompilationError) as raised:
        _compile(pack)
    assert any(issue.location == rules and "unknown_rules_field" in issue.message for issue in raised.value.issues)
    assert any(
        issue.location == f"{actions}:{second}"
        and "Duplicate actions identifier 'WAIT'" in issue.message
        and f"{actions}:{first}" in issue.message
        for issue in raised.value.issues
    )


def test_unknown_rule_target_points_to_its_rule_in_second_fragment(pack: Path) -> None:
    fragment = pack / "levels/L0_test/z_rules.yaml"
    _edit(fragment.with_name("rules.yaml"), "rules:\n", "rules:\n  fragment_order: {rules: 10}\n")
    fragment.write_text(
        "rules:\n  rules:\n    - id: stray\n      phase: tick\n      priority: null\n      condition: null\n      writes:\n"
        "        - {variable_id: unknown_meter, expression: '0.0', composition: overwrite, "
        "condition: null, clamp: null, phase: null, priority: null, telemetry_label: null}\n  fragment_order: {rules: 20}\n"
    )
    with pytest.raises(CompilationError) as raised:
        _compile(pack)
    assert any(issue.location == f"{fragment}:3" and "unknown_meter" in issue.message for issue in raised.value.issues)


def test_deep_expression_refused_at_its_declaration(pack: Path) -> None:
    location = _edit(pack / "actions.yaml", "expression: '0.0'", f"expression: '{'+'.join(['1'] * 2000)}'")
    with pytest.raises(CompilationError) as raised:
        _compile(pack)
    assert any(issue.location == location and "depth limit" in issue.message for issue in raised.value.issues)


@pytest.mark.parametrize(
    ("expression", "over_limit"),
    [("layer_0" + " + 1" * 27, False), ("layer_0" + " + 1" * 28, True), ("layer_19", True)],
)
def test_substitution_depth_checked_at_consuming_action_expression(pack: Path, expression: str, over_limit: bool) -> None:
    declarations = []
    for i in range(20):
        predecessor = "energy" if i == 0 else f"layer_{i - 1}"
        declarations.append(
            dict(
                id=f"layer_{i}",
                type="scalar",
                scope="agent",
                lifetime="tick",
                expression=predecessor + " + 1" * 100,
                readable_by=["engine"],
                writable_by=["engine"],
                exposed_to=[],
                initial_value=0.0,
                bounds=None,
            )
        )
    append_members(pack, declarations)
    location = _edit(pack / "actions.yaml", "expression: '0.0'", f"expression: {expression}")

    if not over_limit:
        _compile(pack)
        return
    with pytest.raises(CompilationError) as raised:
        _compile(pack)
    assert any(
        issue.code == ErrorCode.EXPRESSION_DEPTH
        and issue.location == location
        and "after expression variable substitution" in issue.message
        for issue in raised.value.issues
    ), str(raised.value)


class ClimateBand(Enum):
    TEMPERATE = "temperate"


class ClimateSample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    band: ClimateBand
    interval: tuple[float, float]
    archived: bool | None


class Climate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    humidity: int
    stations: dict[StrictInt, ClimateSample]


CLIMATE = """climate:
  humidity: 60
  stations:
    2: {band: temperate, interval: [1.0, 2.0], archived: null}
"""


@pytest.fixture
def climate_family(monkeypatch: pytest.MonkeyPatch) -> None:
    from townlet.universe import families

    family = families.Family("climate", Climate, families.Scope.PACK, True, families.SINGLETON, families.Role.GATES_RESUME)
    monkeypatch.setattr(families, "FAMILIES", (*families.FAMILIES, family))


@pytest.mark.usefixtures("climate_family")
def test_registered_family_flows_through_compilation(pack: Path) -> None:
    from townlet.training.checkpoint_utils import assert_checkpoint_pack_hashes, attach_universe_metadata
    from townlet.universe.compiled import CompiledUniverse
    from townlet.universe.declarations import DeclarationStore

    path = pack / "arbitrary.yml"
    path.write_text(CLIMATE)
    decl = DeclarationStore.discover(pack).load()[0][None, "climate"]
    origin = decl.origins["humidity"]
    assert (origin.path, origin.line, origin.column, origin.pointer) == (path, 2, 3, "humidity")
    compiler = UniverseCompiler()
    compiled = compiler.compile(pack, use_cache=False)
    encoded = compiled.to_dict()
    restored = CompiledUniverse.from_dict(encoded)
    assert restored.to_dict() == encoded
    assert encoded["climate"]["humidity"] == 60
    before = encoded["climate_hash"]
    path.write_text(CLIMATE.replace("60", "61"))
    changed = compiler.compile(pack, use_cache=False)
    assert changed.to_dict()["climate_hash"] != before
    checkpoint = {}
    attach_universe_metadata(checkpoint, restored, "L0_test")
    with pytest.raises(ValueError, match="climate_hash mismatch"):
        assert_checkpoint_pack_hashes(checkpoint, changed, "L0_test")


@pytest.mark.usefixtures("climate_family")
def test_registered_family_survives_compile_cache(pack: Path) -> None:
    from townlet.universe.compiled import CompiledUniverse

    (pack / "arbitrary.yml").write_text(CLIMATE)
    compiled = UniverseCompiler().compile(pack, use_cache=False)
    path = pack / "climate.msgpack"
    compiled.save_to_cache(path)
    restored = CompiledUniverse.load_from_cache(path)

    climate = restored.family_values["climate"]
    assert isinstance(climate, Climate)
    assert climate == compiled.family_values["climate"]
    assert climate.stations[2].band is ClimateBand.TEMPERATE
    assert climate.stations[2].interval == (1.0, 2.0)
    assert climate.stations[2].model_fields_set == {"band", "interval", "archived"}
    assert restored.to_dict() == compiled.to_dict()


@pytest.mark.parametrize(
    ("file", "source", "wrapper"),
    [
        ("brain.yaml", "encoder: {}\noptimizer: {}\n", "brain"),
        ("levels/L0_test/items.yaml", "version: '1.0'\nitems: []\n", "items_appearance"),
    ],
)
def test_bare_declarations_name_the_wrapper_to_use(pack: Path, file: str, source: str, wrapper: str) -> None:
    path = pack / file
    path.write_text(source)
    with pytest.raises(CompilationError) as raised:
        _compile(pack)
    assert any(issue.location in {f"{path}:1", f"{path}:2"} and f"'{wrapper}:'" in issue.message for issue in raised.value.issues)
