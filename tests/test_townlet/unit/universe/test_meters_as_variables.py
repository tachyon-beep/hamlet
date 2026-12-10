"""Meters are bounded agent variables.

A meter is declared in the pack's ``variables`` with ``bounds``; ``bars`` keeps its rates, cascades
and lethal flags, keyed by the variable id. This file holds the refusals of the old surface and of
bounds, ``fraction()`` over any bounded variable, and what a level that does not deploy an
affordance reads from the affordance functions.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_named_action_episode, start_vector_action_episode, walk_to_affordances
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError
from townlet.vfs.namespace import AGENT_EXPRESSION, GLOBAL_EXPRESSION, TERMINAL_PREDICATE, Namespace, ReadContext
from townlet.vfs.schema import VariableScope

CONFIGS = Path(__file__).resolve().parents[4] / "configs"
TIE = CONFIGS / "test" / "meters_fixtures" / "lethal_tie"
TIE_LEVEL = "L0"
CURRICULUM = CONFIGS / "default_curriculum"
WITHOUT_SHOWER = "L0_5_dual_resource"
WITH_SHOWER = "L1_full_observability"


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text())


def _dump(path: Path, payload: Any) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _copy(tmp_path: Path, source: Path) -> Path:
    pack = tmp_path / "pack"
    shutil.copytree(source, pack, ignore=shutil.ignore_patterns(".compiled"))
    return pack


def _compile(pack: Path, level: str) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, primary_level=level, use_cache=False)


def _refused(pack: Path, level: str, *needles: str) -> str:
    with pytest.raises(CompilationError) as caught:
        _compile(pack, level)
    message = str(caught.value)
    for needle in needles:
        assert needle in message, message
    return message


def _located_line(message: str, code: str) -> str:
    """The source line the refusal with ``code`` points at."""
    match = re.search(rf"\[{re.escape(code)}\] (\S+):(\d+)", message)
    assert match is not None, message
    return Path(match.group(1)).read_text().splitlines()[int(match.group(2)) - 1].strip()


def _variables(pack: Path) -> dict[str, Any]:
    return _yaml(pack / "variables.yaml")


def _edit_variable(pack: Path, var_id: str, **fields: Any) -> None:
    payload = _variables(pack)
    (declaration,) = [d for d in payload["variables"]["declarations"] if d["id"] == var_id]
    declaration.update(fields)
    _dump(pack / "variables.yaml", payload)


def _add_variables(pack: Path, *declarations: dict[str, Any], first: bool = False) -> None:
    payload = _variables(pack)
    roster = payload["variables"]["declarations"]
    payload["variables"]["declarations"] = [*declarations, *roster] if first else [*roster, *declarations]
    _dump(pack / "variables.yaml", payload)


def _decl(var_id: str, *, type_: str = "scalar", scope: str = "agent", bounds: Any = None, **extra: Any) -> dict[str, Any]:
    return {
        "id": var_id,
        "scope": scope,
        "type": type_,
        "lifetime": "episode",
        "semantic_type": "custom",
        "readable_by": ["engine", "agent"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "initial_value": False if type_ == "bool" else 0.0,
        "bounds": bounds,
        **extra,
    }


def _set_drive_value(pack: Path, level: str, value: str) -> None:
    path = pack / "levels" / level / "drive.yaml"
    drive = _yaml(path)
    drive["drive"]["extrinsic"][-1]["value"] = value
    _dump(path, drive)


# -- 1. The old spellings refuse, naming the one to write ----------------------------------------

NAMESPACE = Namespace(
    variables=[
        ("energy", VariableScope.AGENT, "scalar", ()),
        ("day_phase", VariableScope.GLOBAL, "scalar", ()),
    ],
    item_profiles={},
)


@pytest.mark.parametrize(
    ("context", "path", "spelling"),
    [
        (AGENT_EXPRESSION, "bar.energy", "energy"),
        (AGENT_EXPRESSION, "self.bar.energy", "energy"),
        (AGENT_EXPRESSION, "target.bar.energy", "energy"),
        (AGENT_EXPRESSION, "vfs.energy", "energy"),
        (AGENT_EXPRESSION, "env.day_phase", "day_phase"),
        (AGENT_EXPRESSION, "env.tick", "tick"),
        (AGENT_EXPRESSION, "temporal.tick", "tick"),
        (AGENT_EXPRESSION, "global.day_phase", "day_phase"),
        (TERMINAL_PREDICATE, "bar.energy", "energy"),
        (GLOBAL_EXPRESSION, "env.tick", "tick"),
        # any other root the reference grammar refuses
        (AGENT_EXPRESSION, "world.energy", "energy"),
    ],
)
def test_an_old_or_wrong_root_names_the_one_spelling(context: ReadContext, path: str, spelling: str) -> None:
    message = NAMESPACE.refusal(path, context)
    assert message is not None
    assert f"'{path}' is not a spelling" in message and f"write '{spelling}'" in message, message


def test_a_temporal_root_over_no_variable_names_the_engine_clock() -> None:
    message = NAMESPACE.refusal("temporal.time_of_day", AGENT_EXPRESSION)
    assert message is not None
    assert "'temporal.' is no reference root" in message and "'time_of_day' names no variable" in message, message
    assert "The engine's one clock is 'tick'" in message, message


def test_a_meter_root_over_no_variable_says_the_root_is_gone() -> None:
    message = NAMESPACE.refusal("bar.stamina", AGENT_EXPRESSION)
    assert message is not None
    assert "'bar.' is no reference root" in message and "'stamina' names no variable" in message, message


def test_a_bar_spelling_in_a_pack_refuses_at_its_line_naming_the_variable(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    _set_drive_value(pack, TIE_LEVEL, "1.0 + 0.25 * bar.fuel")
    message = _refused(pack, TIE_LEVEL, "'bar.fuel' is not a spelling", "write 'fuel'")
    assert "drive.yaml" in message


@pytest.mark.parametrize("site", ["available_when", "requires", "action when"])
def test_a_bar_spelling_in_a_legality_predicate_refuses_at_its_line(tmp_path: Path, site: str) -> None:
    pack = _copy(tmp_path, CURRICULUM)
    text = "bar.energy >= 0.0"
    if site == "action when":
        path = pack / "actions.yaml"
        actions = _yaml(path)
        actions["actions"]["custom_actions"][0]["when"] = text
        _dump(path, actions)
        line = f"when: {text}"
    else:
        path = pack / "affordances.yaml"
        affordances = _yaml(path)
        (sleep,) = [a for a in affordances["affordances"]["affordances"] if a["name"] == "SLEEP"]
        sleep[site] = text
        _dump(path, affordances)
        line = f"{site}: {text}"
    message = _refused(pack, WITH_SHOWER, "'bar.energy' is not a spelling", "write 'energy'")
    match = re.search(r"\] (\S+\.yaml):(\d+)", message)
    assert match is not None, message
    assert Path(match.group(1)).read_text().splitlines()[int(match.group(2)) - 1].strip() == line, message


def test_the_bare_meter_id_reads_the_meter(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    _add_variables(pack, _decl("fuel_seen", expression="fuel"))
    universe = _compile(pack, TIE_LEVEL)
    env, act = start_named_action_episode(universe, level=TIE_LEVEL, worlds=("w",))
    act("ADVANCE")
    assert env.vfs_registry.get("fuel_seen", reader="engine").tolist() == env.vfs_registry.get("fuel", reader="engine").tolist() == [3.0]


# -- 2. The meter declaration moved: environment.meters and the bars copies refuse ------------------


def test_environment_meters_refuses_naming_the_variables_declaration(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    environment = _yaml(pack / "environment.yaml")
    environment["environment"]["meters"] = [{"name": "fuel", "description": "fuel", "range_type": {"kind": "minmax", "clip": True}}]
    _dump(pack / "environment.yaml", environment)
    _refused(pack, TIE_LEVEL, "environment.meters is deleted", "variables")


@pytest.mark.parametrize(
    ("field", "edit", "replacement"),
    [
        ("initial", lambda meter: meter.update(initial=4.0), "initial_value"),
        ("bounds.min", lambda meter: meter["bounds"].update(min=0.0), "bounds"),
        ("bounds.max", lambda meter: meter["bounds"].update(max=8.0), "bounds"),
    ],
)
def test_a_bars_copy_of_the_variable_declaration_refuses_naming_the_replacement(
    tmp_path: Path, field: str, edit: Any, replacement: str
) -> None:
    pack = _copy(tmp_path, TIE)
    path = pack / "levels" / TIE_LEVEL / "bars.yaml"
    bars = _yaml(path)
    edit(bars["bars"]["meters"][0])
    _dump(path, bars)
    message = _refused(pack, TIE_LEVEL)
    assert replacement in message and "variables" in message, message


@pytest.mark.parametrize(
    ("fields", "needle"),
    [
        ({"bounds": None}, "declares bounds: null; a meter is bounded"),
        ({"exposed_to": [], "normalization": None}, "must be exposed to the agent"),
        ({"scope": "global", "bounds": None}, "must be a stored agent-scope scalar"),
    ],
)
def test_a_bars_meter_must_name_an_exposed_bounded_agent_scalar(tmp_path: Path, fields: dict[str, Any], needle: str) -> None:
    """The fix is on the variable, so the refusal is located at its declaration, under its own code."""
    pack = _copy(tmp_path, TIE)
    _edit_variable(pack, "fuel", **fields)
    message = _refused(pack, TIE_LEVEL, "variable 'fuel' is a bars meter", needle)
    assert _located_line(message, "METER-VARIABLE") == "- id: fuel"


def test_each_meter_variable_problem_is_its_own_diagnostic(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    _edit_variable(pack, "fuel", bounds=None, normalization={"kind": "zscore", "mean": 0.0, "std": 1.0})
    with pytest.raises(CompilationError) as caught:
        _compile(pack, TIE_LEVEL)
    issues = [issue for issue in caught.value.issues if issue.code == "METER-VARIABLE"]
    assert len(issues) == 2, str(caught.value)
    assert {("bounds: null" in issue.message, "is not a meter token type" in issue.message) for issue in issues} == {
        (True, False),
        (False, True),
    }


def test_a_meter_variable_problem_is_reported_once_however_many_levels_name_it(tmp_path: Path) -> None:
    pack = _copy(tmp_path, CURRICULUM)
    _edit_variable(pack, "energy", bounds=None)
    with pytest.raises(CompilationError) as caught:
        _compile(pack, WITHOUT_SHOWER)
    (issue,) = [issue for issue in caught.value.issues if issue.code == "METER-VARIABLE"]
    levels = sorted(path.name for path in (pack / "levels").iterdir() if path.is_dir())
    assert all(f"'{level}'" in issue.message for level in levels), issue.message


def test_a_bars_meter_naming_no_variable_is_located_at_its_bars_entry(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    path = pack / "levels" / TIE_LEVEL / "bars.yaml"
    bars = _yaml(path)
    bars["bars"]["meters"][0]["name"] = "stamina"
    _dump(path, bars)
    message = _refused(pack, TIE_LEVEL, "bars meter 'stamina' names no declared variable")
    assert _located_line(message, "METER_VOCAB_MISMATCH") == "- name: stamina"


def test_presentation_draws_a_bounded_variable_no_bars_drives(tmp_path: Path) -> None:
    """presentation.meters names variables to draw as bars; a bounded agent scalar need not be a meter."""
    pack = _copy(tmp_path, TIE)
    _add_variables(pack, _decl("charge", bounds=[0.0, 4.0]))
    display = {
        "presentation": {
            "version": "1.0",
            "meters": {"charge": {"label": "Charge", "format": {"kind": "plain", "decimals": 1}, "color": "#fbbf24"}},
            "affordances": {},
        }
    }
    _dump(pack / "display.yaml", display)
    _compile(pack, TIE_LEVEL)
    _add_variables(pack, _decl("loose"))
    display["presentation"]["meters"] = {"loose": display["presentation"]["meters"]["charge"]}
    _dump(pack / "display.yaml", display)
    _refused(pack, TIE_LEVEL, "Presentation draws 'loose' as a bar", "no bounded agent-scope scalar 'loose'")


@pytest.mark.parametrize(
    "normalization",
    [
        {"kind": "minmax", "clip": True, "min": 0.0, "max": 8.0},
        {"kind": "log_scaled", "clip": True, "min": 0.0, "max": 8.0},
        {"kind": "cyclical_sin_cos", "period": 24.0},
        {"kind": "binary", "threshold": 0.5},
    ],
    ids=lambda spec: spec["kind"],
)
def test_a_meter_observes_as_one_of_the_two_lane_meter_types(tmp_path: Path, normalization: dict[str, Any]) -> None:
    pack = _copy(tmp_path, TIE)
    _edit_variable(pack, "fuel", normalization=normalization)
    declaration = next(m for m in _compile(pack, TIE_LEVEL).get_level(TIE_LEVEL).meter_declarations if m.name == "fuel")
    assert declaration.normalization.kind == normalization["kind"]


@pytest.mark.parametrize(
    ("normalization", "needle"),
    [
        ({"kind": "none"}, "is not a meter token type"),
        ({"kind": "zscore", "mean": 0.0, "std": 1.0}, "is not a meter token type"),
        ({"kind": "one_hot", "categories": 4}, "is not a meter token type"),
        ({"kind": "minmax", "clip": False, "min": 0.0, "max": 8.0}, "is not a meter token type"),
        ({"kind": "log_scaled", "clip": False, "min": 0.0, "max": 8.0}, "is not a meter token type"),
        ({"kind": "minmax", "clip": True, "min": 0.0, "max": 4.0}, "do not match its declared bounds"),
        ({"kind": "binary", "threshold": float("nan")}, "binary threshold"),
        ({"kind": "cyclical_sin_cos", "period": float("inf")}, "cyclical period"),
    ],
    ids=["none", "zscore", "one_hot", "minmax_unclipped", "log_unclipped", "range_off_bounds", "nan_threshold", "inf_period"],
)
def test_a_meter_type_outside_the_two_lane_vocabulary_refuses(tmp_path: Path, normalization: dict[str, Any], needle: str) -> None:
    pack = _copy(tmp_path, TIE)
    _edit_variable(pack, "fuel", normalization=normalization)
    _refused(pack, TIE_LEVEL, "fuel", needle)


@pytest.mark.parametrize(
    ("normalization", "needle"),
    [
        ({"kind": "minmax", "clip": True, "min": 0.0, "max": 8.0, "period": 24.0}, "minmax accepts min, max, clip"),
        ({"kind": "log_scaled", "clip": True, "min": 0.0, "max": 8.0, "threshold": 0.5}, "log_scaled accepts min, max, clip"),
        ({"kind": "binary", "threshold": 0.5, "clip": True}, "binary accepts threshold"),
        ({"kind": "cyclical_sin_cos", "period": 24.0, "min": 0.0}, "cyclical_sin_cos accepts period"),
    ],
    ids=["minmax_period", "log_threshold", "binary_clip", "cyclical_min"],
)
def test_a_normalization_parameter_its_kind_does_not_take_refuses_at_the_variable(
    tmp_path: Path, normalization: dict[str, Any], needle: str
) -> None:
    pack = _copy(tmp_path, TIE)
    _edit_variable(pack, "fuel", normalization=normalization)
    message = _refused(pack, TIE_LEVEL, f"{normalization['kind']} normalization does not take", needle)
    assert _located_line(message, "LOAD_ERROR") == "normalization:"


@pytest.mark.parametrize("kind", ["minmax", "log_scaled"])
def test_a_range_normalization_without_clip_refuses(tmp_path: Path, kind: str) -> None:
    pack = _copy(tmp_path, TIE)
    _edit_variable(pack, "fuel", normalization={"kind": kind, "min": 0.0, "max": 8.0})
    _refused(pack, TIE_LEVEL, f"{kind} normalization requires an explicit 'clip' parameter")


def test_a_meter_named_twice_in_bars_refuses(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    path = pack / "levels" / TIE_LEVEL / "bars.yaml"
    bars = _yaml(path)
    bars["bars"]["meters"].append(dict(bars["bars"]["meters"][0]))
    _dump(path, bars)
    _refused(pack, TIE_LEVEL, "Duplicate meter names found: ['fuel']")


def test_a_meter_state_refusal_locates_at_the_variable_and_a_dynamics_refusal_at_bars(tmp_path: Path) -> None:
    """Initial value, bounds and type live on the variable; rates on the bars entry. Each refusal points at its owner."""
    state = _copy(tmp_path / "state", TIE)
    _edit_variable(state, "fuel", normalization={"kind": "minmax", "clip": True, "min": 0.0, "max": 4.0})
    assert _located_line(_refused(state, TIE_LEVEL, "do not match its declared bounds"), "TOKEN-SPEC") == "- id: fuel"
    dynamics = _copy(tmp_path / "dynamics", TIE)
    path = dynamics / "levels" / TIE_LEVEL / "bars.yaml"
    bars = _yaml(path)
    bars["bars"]["meters"][0]["depletion"]["passive"] = 1e39
    _dump(path, bars)
    assert _located_line(_refused(dynamics, TIE_LEVEL, "passive_depletion"), "TOKEN-SPEC") == "- name: fuel"


def test_a_bars_meter_naming_no_variable_refuses(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    path = pack / "levels" / TIE_LEVEL / "bars.yaml"
    bars = _yaml(path)
    bars["bars"]["meters"][0]["name"] = "stamina"
    _dump(path, bars)
    _refused(pack, TIE_LEVEL, "bars meter 'stamina' names no declared variable")


def test_a_bounded_exposed_variable_no_bars_names_is_a_variable_not_a_meter(tmp_path: Path) -> None:
    """The level's bars choose its meters; a bounded variable outside them observes as a variable."""
    pack = _copy(tmp_path, TIE)
    before = _compile(pack, TIE_LEVEL).get_level(TIE_LEVEL)
    normalization = {"kind": "minmax", "clip": True, "min": 0.0, "max": 4.0}
    _add_variables(pack, _decl("stamina", bounds=[0.0, 4.0], exposed_to=["agent"], normalization=normalization))
    level = _compile(pack, TIE_LEVEL).get_level(TIE_LEVEL)
    assert [m.name for m in level.meter_declarations] == [m.name for m in before.meter_declarations]
    assert "stamina" not in [m.name for m in level.meter_declarations]
    assert level.token_spec.census["variable_element"] == before.token_spec.census.get("variable_element", 0) + 1


# -- 3. Bounds: required, and refused where they cannot hold ---------------------------------------


def test_bounds_is_required_on_every_declaration(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    payload = _variables(pack)
    del payload["variables"]["declarations"][-1]["bounds"]
    _dump(pack / "variables.yaml", payload)
    _refused(pack, TIE_LEVEL, "bounds", "Field required")


def _random_initial(declaration: dict[str, Any]) -> dict[str, Any]:
    """A random initial value: bounds would hold only if every draw landed inside them, so a bounded variable refuses it."""
    del declaration["initial_value"]
    declaration["initial_value_mode"] = "random_uniform"
    declaration["initial_value_params"] = {"low": 0.0, "high": 1.0}
    return declaration


@pytest.mark.parametrize(
    ("declaration", "needle"),
    [
        (_decl("p", bounds=[1.0, 0.0]), "ordered"),
        (_decl("p", bounds=[0.0, float("inf")]), "finite"),
        (_decl("p", bounds=[1.0, 1.0 + 1e-12]), "float32"),
        (_decl("p", bounds=[0.0, 1.0], initial_value=2.0), "outside its bounds"),
        (_decl("p", type_="bool", bounds=[0.0, 1.0]), "scalar"),
        (_decl("p", type_="vecNf", bounds=[0.0, 1.0], dims=2, initial_value=[0.0, 0.0]), "scalar"),
        (_decl("p", bounds=[float("nan"), 1.0]), "finite"),
        (_decl("p", bounds=[float("-inf"), 1.0]), "finite"),
        (_random_initial(_decl("p", bounds=[0.0, 1.0])), "literal initial_value"),
        (_decl("p", bounds=[-1e39, 1e39]), "overflow float32"),
        (_decl("p", bounds=[-3e38, 3e38]), "overflows float32"),
        (_decl("p", bounds=["0", 1.0]), "two numbers"),
        (_decl("p", bounds=[False, True]), "two numbers"),
    ],
    ids=[
        "unordered",
        "non-finite",
        "float32-collapse",
        "initial-outside",
        "bool",
        "vector",
        "nan",
        "minus-inf",
        "random-initial",
        "float32-bound-overflow",
        "float32-span-overflow",
        "string",
        "boolean-pair",
    ],
)
def test_bounds_that_cannot_hold_refuse(tmp_path: Path, declaration: dict[str, Any], needle: str) -> None:
    pack = _copy(tmp_path, TIE)
    _add_variables(pack, declaration)
    message = _refused(pack, TIE_LEVEL, "bounds")
    assert needle in message, message


def test_the_runtime_definition_holds_the_declarations_bounds_contract() -> None:
    """One bounds contract: a runtime definition refuses what a declaration refuses (equal or overflowing bounds)."""
    from pydantic import ValidationError

    from townlet.vfs.schema import VariableDef

    fields = {
        "id": "p",
        "scope": "agent",
        "type": "scalar",
        "lifetime": "episode",
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "default": 0.0,
        "semantic_type": "custom",
    }
    for bounds, needle in (((0.0, 0.0), "ordered"), ((-3e38, 3e38), "overflows float32")):
        with pytest.raises(ValidationError, match=needle):
            VariableDef(computed=False, **fields, bounds=bounds)


def test_a_bounded_affordance_variable_takes_one_initial_value_per_affordance(tmp_path: Path) -> None:
    """Each affordance starts at its own declared value inside the bounds; a value outside them refuses, naming it."""
    pack = _copy(tmp_path, CURRICULUM)
    names = [entry["name"] for entry in _yaml(pack / "affordances.yaml")["affordances"]["affordances"]]
    initial = {name: 2.0 + index * 0.25 for index, name in enumerate(names)}
    _add_variables(pack, _decl("wear", scope="affordance", bounds=[2.0, 8.0], initial_value=initial))
    universe = _compile(pack, WITHOUT_SHOWER)
    env, _ = start_vector_action_episode(universe, level=WITHOUT_SHOWER, worlds=("a",))
    slots = [affordance.name for affordance in universe.get_level(WITHOUT_SHOWER).affordance_metadata.affordances]
    assert env.vfs_registry.get("wear", reader="engine")[0].tolist() == [initial[name] for name in slots]
    outside = _copy(tmp_path / "outside", CURRICULUM)
    _add_variables(outside, _decl("wear", scope="affordance", bounds=[2.0, 8.0], initial_value={**initial, "SLEEP": 9.0}))
    _refused(outside, WITHOUT_SHOWER, "initial_value for affordance 'SLEEP' 9.0 lies outside its bounds [2.0, 8.0]")


def test_an_undeployed_row_of_a_bounded_affordance_variable_starts_inside_its_bounds(tmp_path: Path) -> None:
    """An affordance the level does not deploy, and the declaration leaves out, starts at the nearest bound."""
    pack = _copy(tmp_path, CURRICULUM)
    # Only the level that leaves SHOWER undeployed, so no level needs SHOWER's value declared.
    for level in (pack / "levels").iterdir():
        if level.name != WITHOUT_SHOWER:
            shutil.rmtree(level)
    names = [entry["name"] for entry in _yaml(pack / "affordances.yaml")["affordances"]["affordances"]]
    initial = {name: 4.0 for name in names if name != "SHOWER"}
    _add_variables(pack, _decl("wear", scope="affordance", bounds=[2.0, 8.0], initial_value=initial))
    universe = _compile(pack, WITHOUT_SHOWER)
    env, _ = start_vector_action_episode(universe, level=WITHOUT_SHOWER, worlds=("a",))
    slots = [affordance.name for affordance in universe.get_level(WITHOUT_SHOWER).affordance_metadata.affordances]
    assert "SHOWER" in slots
    row = env.vfs_registry.get("wear", reader="engine")[0].tolist()
    assert row[slots.index("SHOWER")] == 2.0
    assert all(value == 4.0 for name, value in zip(slots, row, strict=True) if name != "SHOWER")


def test_bounds_on_an_expression_variable_refuse_at_the_declaration(tmp_path: Path) -> None:
    """Bounds hold on stored variables only: an expression's value is recomputed every tick, never clamped."""
    pack = _copy(tmp_path, TIE)
    _add_variables(pack, _decl("p", bounds=[0.0, 1.0], expression="fuel"))
    message = _refused(pack, TIE_LEVEL, "'p' is an expression variable and declares bounds", "Declare bounds: null")
    assert _located_line(message, "LOAD_ERROR") == "- id: p"


# -- 4. fraction() over any bounded variable; refused over an unbounded one -------------------------


def test_fraction_scales_any_bounded_variable_by_its_declared_bounds(tmp_path: Path) -> None:
    """A bounded agent scalar that is not a meter, declared ahead of the meter, reads through fraction().

    The agent state roster is every stored agent scalar in declaration order (the unbounded
    ``progress`` too), so the meter's column is its place there.
    """
    pack = _copy(tmp_path, TIE)
    _add_variables(pack, _decl("charge", bounds=[2.0, 6.0], initial_value=5.0), first=True)
    _add_variables(pack, _decl("charge_fraction", expression="fraction(charge)"), _decl("fuel_fraction", expression="fraction(fuel)"))
    universe = _compile(pack, TIE_LEVEL)
    assert [meter.name for meter in universe.get_level(TIE_LEVEL).meter_metadata.meters] == ["fuel"]
    env, act = start_named_action_episode(universe, level=TIE_LEVEL, worlds=("w",))
    assert env.vfs_registry.agent_state_names == ("charge", "fuel", "progress")
    assert env.meter_name_to_index == {"fuel": 1}
    act("ADVANCE")
    # charge is (5 - 2) / (6 - 2); fuel drains 1.0 a tick from 4.0 within [0, 8], so after one step it is 3 / 8.
    assert env.vfs_registry.get("charge_fraction", reader="engine").tolist() == [0.75]
    assert env.vfs_registry.get("fuel_fraction", reader="engine").tolist() == [0.375]


def _meters_and_observations(universe: CompiledUniverse, level: str) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    """Walk two worlds to an affordance and interact: movement costs, interaction costs and effects all write meters."""
    env, step = start_vector_action_episode(universe, level=level, worlds=("a", "b"))
    observations = []
    walk_to_affordances(env, step, ("SLEEP", "EAT"))
    for _ in range(3):
        result = step(torch.full((2,), env.action_ids["INTERACT"], dtype=torch.long, device=env.device))
        observations.append(result.observations.clone())
    state = env.vfs_registry.agent_state()
    return {name: state[:, column].clone() for name, column in env.meter_name_to_index.items()}, observations


def test_a_stored_agent_scalar_declared_ahead_of_the_meters_joins_the_roster_and_moves_no_meter(tmp_path: Path) -> None:
    """An unexposed, unbounded stored agent scalar declared first takes roster column 0. Every meter keeps its
    value and the observation is unchanged: costs, effects and the meter token reach each meter by its column."""
    base = _copy(tmp_path / "base", CURRICULUM)
    ahead = _copy(tmp_path / "ahead", CURRICULUM)
    _add_variables(ahead, _decl("ledger", initial_value=7.0), first=True)
    before_meters, before_obs = _meters_and_observations(_compile(base, WITHOUT_SHOWER), WITHOUT_SHOWER)
    universe = _compile(ahead, WITHOUT_SHOWER)
    env, _ = start_vector_action_episode(universe, level=WITHOUT_SHOWER, worlds=("a",))
    assert env.vfs_registry.agent_state_names[0] == "ledger"
    assert set(env.meter_name_to_index.values()) == set(range(1, len(env.meter_name_to_index) + 1))
    after_meters, after_obs = _meters_and_observations(universe, WITHOUT_SHOWER)
    assert before_meters.keys() == after_meters.keys()
    for name in before_meters:
        assert torch.equal(before_meters[name], after_meters[name]), name
    for before, after in zip(before_obs, after_obs, strict=True):
        assert torch.equal(before, after)


def test_declaration_order_is_identity(tmp_path: Path) -> None:
    """Declaration order sets the agent state roster and the meter order, so reordering moves variables_hash."""
    pack = _copy(tmp_path / "base", CURRICULUM)
    swapped = _copy(tmp_path / "swapped", CURRICULUM)
    payload = _variables(swapped)
    declarations = payload["variables"]["declarations"]
    declarations[0], declarations[1] = declarations[1], declarations[0]
    _dump(swapped / "variables.yaml", payload)
    before = _compile(pack, WITHOUT_SHOWER)
    after = _compile(swapped, WITHOUT_SHOWER)
    assert before.get_level(WITHOUT_SHOWER).vfs_variables != after.get_level(WITHOUT_SHOWER).vfs_variables
    assert before.variables_hash != after.variables_hash


def test_fraction_of_an_unbounded_variable_refuses(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    _set_drive_value(pack, TIE_LEVEL, "fraction(progress)")
    message = _refused(pack, TIE_LEVEL, "EXPRESSION-FRACTION-UNBOUNDED", "progress")
    assert _located_line(message, "EXPRESSION-FRACTION-UNBOUNDED") == "value: fraction(progress)"


def test_a_write_to_a_bounded_non_meter_variable_clamps(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    _add_variables(pack, _decl("charge", bounds=[0.0, 1.0], initial_value=0.5))
    _dump(
        pack / "levels" / TIE_LEVEL / "rules.yaml",
        {
            "rules": {
                "version": "1.0",
                "rules": [
                    {
                        "id": "overcharge",
                        "phase": "after_effects",
                        "condition": None,
                        "writes": [
                            {
                                "variable_id": "charge",
                                "expression": "0.75",
                                "composition": "additive_delta",
                                "condition": None,
                                "clamp": None,
                                "effect": None,
                            }
                        ],
                    }
                ],
            }
        },
    )
    universe = _compile(pack, TIE_LEVEL)
    env, act = start_named_action_episode(universe, level=TIE_LEVEL, worlds=("w",))
    act("ADVANCE")
    assert env.vfs_registry.get("charge", reader="engine").tolist() == [1.0]


# -- 4b. Bounds at every scope: a write past them clamps, fraction() scales by them -------------------

ITEMS = CONFIGS / "test" / "items_smoke"
ITEMS_LEVEL = "L0_smoke"


def _rule(rule_id: str, phase: str, variable_id: str, expression: str, *, composition: str = "additive_delta") -> dict[str, Any]:
    return {
        "id": rule_id,
        "phase": phase,
        "condition": None,
        "writes": [
            {
                "variable_id": variable_id,
                "expression": expression,
                "composition": composition,
                "condition": None,
                "clamp": None,
                "effect": None,
            }
        ],
    }


def _write_rules(pack: Path, level: str, *rules: dict[str, Any]) -> None:
    _dump(pack / "levels" / level / "rules.yaml", {"rules": {"version": "1.0", "rules": list(rules)}})


# fraction() is served wherever a bounded variable is readable. In the lethal-tie fixture fuel drains
# 1.0 a tick from 4.0 within [0, 8] at the tick phase: 0.5 before it, 0.375 after it on the first step.


def test_fraction_reads_in_an_action_write(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    actions = _yaml(pack / "actions.yaml")
    (advance,) = [action for action in actions["actions"]["custom_actions"] if action["name"] == "ADVANCE"]
    advance["writes"][0]["expression"] = "progress + fraction(fuel)"
    _dump(pack / "actions.yaml", actions)
    env, act = start_named_action_episode(_compile(pack, TIE_LEVEL), level=TIE_LEVEL, worlds=("a", "b"))
    act("ADVANCE")  # the write runs at after_interactions, before the tick drains fuel
    assert env.vfs_registry.get("progress", reader="engine").tolist() == [0.5, 0.5]


def test_fraction_reads_in_a_transition_rule(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    _add_variables(pack, _decl("seen"))
    _write_rules(pack, TIE_LEVEL, _rule("look", "after_effects", "seen", "fraction(fuel)", composition="overwrite"))
    env, act = start_named_action_episode(_compile(pack, TIE_LEVEL), level=TIE_LEVEL, worlds=("a", "b"))
    act("WAIT")
    assert env.vfs_registry.get("seen", reader="engine").tolist() == [0.375, 0.375]


def test_fraction_reads_in_a_terminal_predicate(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    path = pack / "levels" / TIE_LEVEL / "terminals.yaml"
    terminals = _yaml(path)
    (goal,) = [condition for condition in terminals["terminals"]["conditions"] if condition["id"] == "goal"]
    goal["when"] = "fraction(fuel) < 0.3"
    _dump(path, terminals)
    env, act = start_named_action_episode(_compile(pack, TIE_LEVEL), level=TIE_LEVEL, worlds=("a",))
    assert not bool(act("WAIT").dones[0])  # fuel 3: 0.375
    assert bool(act("WAIT").dones[0])  # fuel 2: 0.25, before the tick-4 deadline


def test_fraction_reads_in_an_action_legality_predicate(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    actions = _yaml(pack / "actions.yaml")
    (advance,) = [action for action in actions["actions"]["custom_actions"] if action["name"] == "ADVANCE"]
    advance["when"] = "fraction(fuel) > 0.4"
    _dump(pack / "actions.yaml", actions)
    env, act = start_named_action_episode(_compile(pack, TIE_LEVEL), level=TIE_LEVEL, worlds=("a",))
    advance_id = env.action_ids["ADVANCE"]
    assert bool(env.get_action_masks()[0, advance_id])  # fuel 4: 0.5
    act("WAIT")
    assert not bool(env.get_action_masks()[0, advance_id])  # fuel 3: 0.375


@pytest.mark.parametrize(("initial", "apples"), [(1.0, 3), (0.25, 0)])
def test_fraction_reads_in_an_item_spawn_predicate(tmp_path: Path, initial: float, apples: int) -> None:
    pack = _copy(tmp_path, ITEMS)
    _edit_variable(pack, "energy", initial_value=initial)
    path = pack / "levels" / ITEMS_LEVEL / "items.yaml"
    appearance = _yaml(path)
    (apple,) = [rule for rule in appearance["items_appearance"]["items"] if rule["item_type"] == "apple"]
    apple["when"] = "fraction(energy) > 0.5"
    _dump(path, appearance)
    env, _ = start_vector_action_episode(_compile(pack, ITEMS_LEVEL), level=ITEMS_LEVEL, worlds=("a",))
    assert env.item_manager is not None
    active = env.item_manager.worlds[0].active
    assert sum(1 for item in active.values() if item.item_type == "apple") == apples


@pytest.mark.parametrize("bounds", [None, {}], ids=["no-bounds", "bounds-without-the-variable"])
def test_fraction_evaluated_without_its_bounds_names_the_variable(bounds: dict[str, Any] | None) -> None:
    from townlet.vfs.namespace import bind_reads
    from townlet.world.expression import ExpressionParser
    from townlet.world.expression.context import ExecutionContext
    from townlet.world.expression.evaluator import Evaluator
    from townlet.world.expression.frame import Frame

    frame = Frame(1, ())
    symbols = Namespace(variables=[("fuel", VariableScope.AGENT, "scalar", ())], item_profiles={}).entries(TERMINAL_PREDICATE)
    reads = bind_reads(frame, symbols, {"fuel": torch.tensor([2.0])})
    context = ExecutionContext(
        frame, reads, torch.device("cpu"), None, None, None, None, None, substrate=None, variable_bounds=bounds, interactions=None
    )
    with pytest.raises(RuntimeError, match=r"fraction\(fuel\) was evaluated without the declared bounds of 'fuel'"):
        Evaluator(frame, context).settled(ExpressionParser().parse("fraction(fuel)"))


def test_a_bounded_global_clamps_and_reads_through_fraction_in_a_global_expression(tmp_path: Path) -> None:
    pack = _copy(tmp_path, TIE)
    _add_variables(
        pack,
        _decl("heat", scope="global", bounds=[1.0, 3.0], initial_value=2.0),
        _decl("heat_fraction", scope="global", expression="fraction(heat)"),
    )
    _write_rules(pack, TIE_LEVEL, _rule("cool", "after_effects", "heat", "-5.0"))
    universe = _compile(pack, TIE_LEVEL)
    env, act = start_named_action_episode(universe, level=TIE_LEVEL, worlds=("a", "b"))
    # (2 - 1) / (3 - 1) at reset; the rule's write past the floor holds at it, (1 - 1) / (3 - 1) after.
    assert env.vfs_registry.get("heat_fraction", reader="engine").tolist() == [0.5, 0.5]
    act("ADVANCE")
    assert env.vfs_registry.get("heat", reader="engine").tolist() == [1.0, 1.0]
    assert env.vfs_registry.get("heat_fraction", reader="engine").tolist() == [0.0, 0.0]


def test_a_bounded_variable_nothing_writes_steps_and_reads_through_fraction(tmp_path: Path) -> None:
    """writable_by: [] — no write can carry it outside its bounds, so the bounds phase does not write it either."""
    pack = _copy(tmp_path, TIE)
    _add_variables(
        pack,
        _decl("reserve", bounds=[0.0, 4.0], initial_value=1.0, writable_by=[]),
        _decl("reserve_fraction", expression="fraction(reserve)"),
    )
    env, act = start_named_action_episode(_compile(pack, TIE_LEVEL), level=TIE_LEVEL, worlds=("a",))
    act("ADVANCE")
    assert env.vfs_registry.get("reserve_fraction", reader="engine").tolist() == [0.25]


def test_a_global_expression_reading_a_meter_through_fraction_stays_refused(tmp_path: Path) -> None:
    """fraction() does not widen what a global expression reads: an agent meter is one value per agent."""
    pack = _copy(tmp_path, TIE)
    _add_variables(pack, _decl("fuel_fraction", scope="global", expression="fraction(fuel)"))
    _refused(pack, TIE_LEVEL, "fuel", "is refused")


def test_a_bounded_affordance_variable_clamps_and_reads_through_fraction_in_its_pipeline(tmp_path: Path) -> None:
    """An affordance-scope variable is one row per world and affordance: a rule writing every row past the
    floor is held at it in each, and an affordance's pipeline scales its own row by the declared bounds."""
    pack = _copy(tmp_path, CURRICULUM)
    _add_variables(
        pack,
        _decl("wear", scope="affordance", bounds=[1.0, 3.0], initial_value=2.0),
        _decl("grit", scope="affordance", bounds=[2.0, 6.0], initial_value=3.0),
        _decl("seen", initial_value=0.0),
    )
    affordances = _yaml(pack / "affordances.yaml")
    (sleep,) = [a for a in affordances["affordances"]["affordances"] if a["name"] == "SLEEP"]
    sleep["interactions"]["on_start"].append({"modify": "seen", "value": "fraction(grit)"})
    _dump(pack / "affordances.yaml", affordances)
    _write_rules(pack, WITHOUT_SHOWER, _rule("wear_out", "after_effects", "wear", "-5.0"))
    universe = _compile(pack, WITHOUT_SHOWER)
    env, step = start_vector_action_episode(universe, level=WITHOUT_SHOWER, worlds=("a", "b"))
    step(torch.full((2,), env.action_ids["WAIT"], dtype=torch.long, device=env.device))
    wear = env.vfs_registry.get("wear", reader="engine")
    assert wear.shape[0] == 2 and wear.shape[1] != 2 and bool((wear == 1.0).all())
    walk_to_affordances(env, step, ("SLEEP", "SLEEP"))
    step(torch.full((2,), env.action_ids["INTERACT"], dtype=torch.long, device=env.device))
    # (3 - 2) / (6 - 2)
    assert env.vfs_registry.get("seen", reader="engine").tolist() == [0.25, 0.25]


def test_an_affordance_command_writing_a_bounded_global_is_held_to_its_bounds_when_the_pipeline_ends(tmp_path: Path) -> None:
    """As an interacting agent's meters are: a later phase of the same tick reads the global inside its bounds."""
    pack = _copy(tmp_path, CURRICULUM)
    _add_variables(
        pack,
        _decl("charge", scope="global", bounds=[0.0, 1.0], initial_value=0.5),
        _decl("charge_seen", scope="global", initial_value=0.0),
    )
    affordances = _yaml(pack / "affordances.yaml")
    (sleep,) = [a for a in affordances["affordances"]["affordances"] if a["name"] == "SLEEP"]
    sleep["interactions"]["on_start"].append({"modify": "charge", "value": "charge + 5.0"})
    _dump(pack / "affordances.yaml", affordances)
    _write_rules(pack, WITHOUT_SHOWER, _rule("look", "after_completions", "charge_seen", "charge", composition="overwrite"))
    universe = _compile(pack, WITHOUT_SHOWER)
    env, step = start_vector_action_episode(universe, level=WITHOUT_SHOWER, worlds=("a", "b"))
    walk_to_affordances(env, step, ("SLEEP", "WORK"))
    step(torch.full((2,), env.action_ids["INTERACT"], dtype=torch.long, device=env.device))
    # World 0 slept: its charge met the ceiling before the rule read it. World 1 worked: untouched.
    assert env.vfs_registry.get("charge_seen", reader="engine").tolist() == [1.0, 0.5]


WITNESS = CONFIGS / "static_epistemic_access"
WITNESS_LEVEL = "L0_simple"  # deploys four affordances, SLEEP first


@pytest.fixture(scope="module")
def claim_universe(tmp_path_factory: pytest.TempPathFactory) -> CompiledUniverse:
    """A bounded affordance variable an occupancy claim writes, and a later-phase rule that reads it."""
    pack = _copy(tmp_path_factory.mktemp("claim"), WITNESS)
    _add_variables(
        pack,
        _decl("occupied_by", scope="affordance", bounds=[-1.0, 0.5], initial_value=-1.0),
        _decl("seen_occupied", scope="affordance", initial_value=0.0),
    )
    actions = _yaml(pack / "actions.yaml")
    actions["actions"]["custom_actions"].append(
        {
            "name": "CLAIM_SLEEP",
            "when": "true",
            "description": "claim the bed",
            "source_affordance": "SLEEP",
            "writes": [
                {
                    "variable_id": "occupied_by",
                    "expression": "agent_id",
                    "condition": None,
                    "composition": "claim_if_free",
                    "phase": "resolve_affordance_access_and_occupancy",
                    "priority": 0,
                    "clamp": None,
                    "telemetry_label": "claim_sleep",
                }
            ],
        }
    )
    _dump(pack / "actions.yaml", actions)
    curriculum = _yaml(pack / "levels" / WITNESS_LEVEL / "curriculum.yaml")
    curriculum["curriculum"]["enabled_actions"]["custom"].append("CLAIM_SLEEP")
    _dump(pack / "levels" / WITNESS_LEVEL / "curriculum.yaml", curriculum)
    _write_rules(pack, WITNESS_LEVEL, _rule("look", "after_effects", "seen_occupied", "occupied_by", composition="overwrite"))
    return _compile(pack, WITNESS_LEVEL)


def _claim(universe: CompiledUniverse, worlds: int, claimers: set[int]) -> tuple[torch.Tensor, torch.Tensor]:
    env, step = start_vector_action_episode(universe, level=WITNESS_LEVEL, worlds=tuple(f"room-{i}" for i in range(worlds)))
    actions = torch.full((worlds,), env.action_ids["WAIT"], dtype=torch.long)
    for world in claimers:
        actions[world] = env.action_ids["CLAIM_SLEEP"]
    step(actions)
    registry = env.vfs_registry
    return registry.get("seen_occupied", reader="engine").clone(), registry.get("occupied_by", reader="engine").clone()


@pytest.mark.parametrize("worlds", [1, 2, 4], ids=["one-world", "fewer-worlds-than-affordances", "as-many-as-affordances"])
def test_an_occupancy_claim_on_a_bounded_affordance_variable_clamps_its_own_cell_only(
    claim_universe: CompiledUniverse, worlds: int
) -> None:
    """The claim's payload (the claimant's agent_id) is held to the bounds at the phase commit, in the claimed
    cell only: a later phase reads it inside the bounds, and world 0's claim changes no other world (the
    world-0 differential)."""
    sleep = claim_universe.get_level(WITNESS_LEVEL).affordance_metadata.affordances[0].name
    assert sleep == "SLEEP"
    last = worlds - 1
    seen, occupied = _claim(claim_universe, worlds, {last})
    expected = min(float(last), 0.5)
    assert seen[last, 0].item() == occupied[last, 0].item() == expected
    assert bool((seen[last, 1:] == -1.0).all())
    if worlds > 1:
        seen_with_0, occupied_with_0 = _claim(claim_universe, worlds, {0, last})
        assert torch.equal(seen_with_0[1:], seen[1:]) and torch.equal(occupied_with_0[1:], occupied[1:])


def _item_pack(tmp_path: Path, bounded_profiles: tuple[str, ...]) -> Path:
    pack = _copy(tmp_path, ITEMS)
    payload = _variables(pack)
    for declaration in payload["variables"]["declarations"]:
        if declaration["id"] == "condition" and declaration["profile"] in bounded_profiles:
            declaration["bounds"] = [90.0, 110.0]
    payload["variables"]["declarations"].append(_decl("worn", initial_value=0.0))
    _dump(pack / "variables.yaml", payload)
    effects = _yaml(pack / "effects.yaml")
    (wear,) = [e for e in effects["effects"]["effect_definitions"] if e["id"] == "wear_and_tear"]
    wear["on_tick"].insert(0, {"modify": "worn", "value": "fraction(item.condition)"})
    _dump(pack / "effects.yaml", effects)
    return pack


def test_a_bounded_item_variable_clamps_and_reads_through_fraction_in_an_item_effect(tmp_path: Path) -> None:
    pack = _item_pack(tmp_path, ("food", "medical", "currency"))
    universe = _compile(pack, ITEMS_LEVEL)
    env, step = start_vector_action_episode(universe, level=ITEMS_LEVEL, worlds=("a", "b"))
    medkits = [env.item_manager.spawn_item(world, "medkit", (4, 4), current_tick=0) for world in range(2)]
    assert all(medkit is not None for medkit in medkits)
    rows = [medkit.vfs_index for medkit in medkits]
    env.effect_manager.spawn_effect(
        "wear_and_tear", rows[0], 30.0, env.global_tick, vfs_registry=env.vfs_registry, item_manager=env.item_manager
    )
    step(torch.full((2,), env.action_ids["WAIT"], dtype=torch.long, device=env.device))
    # World 0's medkit wears 30 below 100, past the floor of 90, and holds there; world 1's is untouched.
    conditions = [env.vfs_registry.read_item("medical", "condition", row, reader="engine") for row in rows]
    assert conditions == [90.0, 100.0]
    # The effect read the medkit before wearing it: (100 - 90) / (110 - 90).
    assert env.vfs_registry.get("worn", reader="engine").tolist() == [0.5, 0.0]


def test_the_item_clamp_gathers_rows_once_per_row_map_change(tmp_path: Path) -> None:
    """clamp_item_state reuses its row index until an item spawns, despawns or the map is restored."""
    universe = _compile(_item_pack(tmp_path, ("food", "medical", "currency")), ITEMS_LEVEL)
    env, _ = start_vector_action_episode(universe, level=ITEMS_LEVEL, worlds=("a",))
    registry = env.vfs_registry
    first = registry._bounded_item_rows()
    assert registry._bounded_item_rows() is first  # nothing changed: no new gather
    medkit = env.item_manager.spawn_item(0, "medkit", (4, 4), current_tick=0)
    assert medkit is not None
    rows = registry._bounded_item_rows()
    assert rows is not first and medkit.vfs_index in rows["medical"].tolist()
    registry.write_item("medical", "condition", 500.0, medkit.vfs_index, writer="engine")
    registry.clamp_item_state()
    assert registry.read_item("medical", "condition", medkit.vfs_index, reader="engine") == 110.0
    # A failed admission restores the row map in place: the rows follow it.
    from townlet.effects.admission import _RegistryState

    before = registry._bounded_item_rows()["medical"].tolist()
    snapshot = _RegistryState.capture(registry)
    second = env.item_manager.spawn_item(0, "medkit", (5, 5), current_tick=0)
    assert second is not None and second.vfs_index in registry._bounded_item_rows()["medical"].tolist()
    snapshot.restore()
    assert registry._bounded_item_rows()["medical"].tolist() == before
    # An episode reset clears every item: no rows remain to clamp.
    env.item_manager.reset_state(env.vfs_randomness.context)
    assert registry._bounded_item_rows() == {}


def test_fraction_of_item_state_one_candidate_profile_leaves_unbounded_refuses(tmp_path: Path) -> None:
    """An item-scoped effect can land on an item of any profile, so each must bound the state it scales."""
    pack = _item_pack(tmp_path, ("food", "medical"))
    message = _refused(pack, ITEMS_LEVEL, "EXPRESSION-FRACTION-UNBOUNDED", "'condition' declares bounds: null in an item profile")
    assert _located_line(message, "EXPRESSION-FRACTION-UNBOUNDED") == "value: fraction(item.condition)"


# -- 5. A level that does not deploy an affordance ---------------------------------------------------


def _probe(var_id: str, expression: str, type_: str) -> dict[str, Any]:
    return _decl(var_id, type_=type_, expression=expression, initial_value=False if type_ == "bool" else 0.0)


READ_FALSE = {
    "probe_in_range": 'in_range("SHOWER", 100.0)',
    "probe_interacted": 'interacted("SHOWER")',
    "probe_completed": 'completed("SHOWER")',
}


def _shower_probes(tmp_path: Path) -> Path:
    pack = _copy(tmp_path, CURRICULUM)
    _add_variables(pack, *(_probe(var_id, expression, "bool") for var_id, expression in READ_FALSE.items()))
    return pack


def test_the_pack_omits_shower_at_one_level_only() -> None:
    deployed = {
        level: _yaml(CURRICULUM / "levels" / level / "curriculum.yaml")["curriculum"]["enabled_affordances"]
        for level in (WITHOUT_SHOWER, WITH_SHOWER)
    }
    assert "SHOWER" not in deployed[WITHOUT_SHOWER] and "SHOWER" in deployed[WITH_SHOWER]


@pytest.mark.parametrize("level", [WITHOUT_SHOWER, WITH_SHOWER])
def test_interaction_and_range_reads_compile_at_every_level(tmp_path: Path, level: str) -> None:
    universe = _compile(_shower_probes(tmp_path), level)
    assert set(READ_FALSE) <= {variable.id for variable in universe.get_level(level).vfs_variables}


def test_interaction_and_range_reads_are_false_where_the_affordance_is_not_deployed(tmp_path: Path) -> None:
    universe = _compile(_shower_probes(tmp_path), WITHOUT_SHOWER)
    env, step = start_vector_action_episode(universe, level=WITHOUT_SHOWER, worlds=("a", "b"))
    assert "SHOWER" not in env.affordance_layout.slots
    # Interact with a deployed affordance: the SHOWER reads stay false while another one is used.
    walk_to_affordances(env, step, ("SLEEP", "SLEEP"))
    for action in ("INTERACT", "WAIT", "INTERACT"):
        step(torch.full((2,), env.action_ids[action], dtype=torch.long, device=env.device))
        for var_id in READ_FALSE:
            assert env.vfs_registry.get(var_id, reader="engine").tolist() == [False, False], var_id


def test_in_range_reads_true_where_the_affordance_is_deployed(tmp_path: Path) -> None:
    """The same probe has a value where SHOWER is deployed: a radius covering the arena is in range."""
    universe = _compile(_shower_probes(tmp_path), WITH_SHOWER)
    env, act = start_named_action_episode(universe, level=WITH_SHOWER, worlds=("a", "b"))
    act("WAIT")
    assert env.vfs_registry.get("probe_in_range", reader="engine").tolist() == [True, True]


@pytest.mark.parametrize(
    ("expression", "type_"),
    [('distance_to_affordance("SHOWER")', "scalar"), ('direction_to_affordance("SHOWER")', "vecNf")],
)
def test_a_position_read_has_no_value_there_and_refuses_located(tmp_path: Path, expression: str, type_: str) -> None:
    pack = _copy(tmp_path, CURRICULUM)
    extra: dict[str, Any] = {"dims": 2, "initial_value": [0.0, 0.0]} if type_ == "vecNf" else {}
    probe = _probe("probe_position", expression, type_)
    probe.update(extra)
    _add_variables(pack, probe)
    message = _refused(
        pack,
        WITH_SHOWER,
        "EXPRESSION-AFFORDANCE-UNDEPLOYED",
        f"level '{WITHOUT_SHOWER}' does not deploy 'SHOWER'",
        "curriculum.enabled_affordances",
    )
    assert "training.enabled_affordances" not in message
    assert f"level '{WITH_SHOWER}' does not deploy" not in message
    assert _located_line(message, "EXPRESSION-AFFORDANCE-UNDEPLOYED") == f"expression: {expression}"


def test_interaction_slots_are_empty_for_an_undeployed_affordance(tmp_path: Path) -> None:
    universe = _compile(_shower_probes(tmp_path), WITHOUT_SHOWER)
    env, _ = start_named_action_episode(universe, level=WITHOUT_SHOWER, worlds=("a",))
    assert torch.equal(env.vfs_registry.get("probe_interacted", reader="engine"), torch.zeros(1, dtype=torch.bool))
