"""Where an agent reduction may not appear, and what each refusal says (design part A, tests 1-25).

Each case authors one site in a scratch copy of pack R's skeleton (``tests/test_townlet/helpers/
agent_reductions.py``) and asserts that the compile refuses with a message carrying the quoted
substrings. A reduction is admitted in a global expression variable and in a transition rule on a
global or affordance target; every other context refuses it and names the global expression
variable to declare instead.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from tests.test_townlet.helpers import agent_reductions as ar
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

Edit = Callable[[Path], None]


def _declare(*declarations: dict) -> Edit:
    def apply(pack: Path) -> None:
        ar.edit(pack / "variables.yaml", lambda v: v["variables"]["declarations"].extend(declarations))

    return apply


def _rules(*rules: dict) -> Edit:
    def apply(pack: Path) -> None:
        ar.edit(pack / "rules.yaml", lambda r: r["rules"]["rules"].extend(rules))

    return apply


def _level(name: str, change: Callable[[dict], None]) -> Edit:
    def apply(pack: Path) -> None:
        ar.edit(pack / "levels" / ar.LEVEL / name, change)

    return apply


def _pack(name: str, change: Callable[[dict], None]) -> Edit:
    def apply(pack: Path) -> None:
        ar.edit(pack / name, change)

    return apply


def _items(when: str = "true") -> Edit:
    def apply(pack: Path) -> None:
        ar.add_items(pack, when=when)

    return apply


def _global(var_id: str, expression: str, vtype: str = "scalar", lifetime: str = "episode") -> dict:
    initial = False if vtype == "bool" else 0.0
    return {**ar.var(var_id, "global", vtype, initial, expression=expression), "lifetime": lifetime}


def refusal(tmp_path: Path, *edits: Edit) -> str:
    pack = ar.build(tmp_path / "pack", reductions=False)
    for change in edits:
        change(pack)
    with pytest.raises(CompilationError) as caught:
        UniverseCompiler().compile(pack, primary_level=ar.LEVEL, use_cache=False)
    return str(caught.value)


def assert_contains(message: str, *needles: str, absent: tuple[str, ...] = ()) -> None:
    for needle in needles:
        assert needle in message, f"{needle!r} not in:\n{message}"
    for needle in absent:
        assert needle not in message, f"{needle!r} unexpectedly in:\n{message}"


ROSTER_ADVICE = "Declare the quantity as a global expression variable"
STALE = ("is an agent expression variable", "evaluated before agent expressions", "inside the reduction")


# --- 1-5: the refusals that name the reduction ---------------------------------------------------


def test_01_bare_numeric_agent_read_in_a_global_expression_names_the_numeric_reductions(tmp_path: Path) -> None:
    message = refusal(tmp_path, _declare(_global("x", "energy")))
    assert_contains(
        message, "sum_agents(energy)", "min_agents(energy)", "max_agents(energy)", "mean_agents(energy)", absent=("any_agents",)
    )


def test_02_bare_bool_agent_read_in_a_global_expression_names_any_and_all(tmp_path: Path) -> None:
    message = refusal(tmp_path, _declare(_global("x", "flag", "bool")))
    assert_contains(message, "any_agents(flag)", "all_agents(flag)", absent=("sum_agents",))


def test_03_a_global_expression_agent_shaped_through_a_position_function(tmp_path: Path) -> None:
    message = refusal(tmp_path, _declare(_global("x", 'distance_to_affordance("station")')))
    assert_contains(message, "min_agents(", "scope: agent")


def test_04_a_global_target_rule_writing_an_agent_shaped_value(tmp_path: Path) -> None:
    numeric = refusal(tmp_path / "numeric", _declare(ar.var("x", "global", "scalar", 0.0)), _rules(ar.rule("to_global", "x", "energy")))
    assert_contains(numeric, "sum_agents(")
    conditioned = {**ar.rule("to_global", "x", "1.0"), "condition": "flag"}
    boolean = refusal(tmp_path / "bool", _declare(ar.var("x", "global", "scalar", 0.0)), _rules(conditioned))
    assert_contains(boolean, "any_agents(")


def test_05_a_reduction_in_an_agent_target_rule(tmp_path: Path) -> None:
    target = _declare(ar.var("y", "agent", "scalar", 0.0))
    message = refusal(tmp_path, target, _rules(ar.rule("to_agent", "y", "sum_agents(energy)")))
    assert_contains(message, "sum_agents", "scope 'agent'")
    # The same rule writing the bare argument compiles: the refusal is the reduction's.
    pack = ar.build(tmp_path / "control", reductions=False)
    target(pack)
    _rules(ar.rule("to_agent", "y", "energy"))(pack)
    UniverseCompiler().compile(pack, primary_level=ar.LEVEL, use_cache=False)


# --- 6-15: every context that does not carry the agent roster ---------------------------------------


def _action_write(pack: Path) -> None:
    def change(actions: dict) -> None:
        wait = next(a for a in actions["actions"]["custom_actions"] if a["name"] == "CHARGE")
        wait["writes"][0]["expression"] = "sum_agents(energy) * 0.0"

    ar.edit(pack / "actions.yaml", change)


def test_06_an_action_write(tmp_path: Path) -> None:
    assert_contains(refusal(tmp_path, _action_write), "'sum_agents'", "a transition write or rule", ROSTER_ADVICE)


def test_07_an_agent_variable_expression(tmp_path: Path) -> None:
    message = refusal(tmp_path, _declare(ar.var("x", "agent", "scalar", 0.0, expression="sum_agents(energy)")))
    assert_contains(message, "'sum_agents'", "an agent variable expression", ROSTER_ADVICE)


def test_08_a_terminal_predicate(tmp_path: Path) -> None:
    change = _level("terminals.yaml", lambda t: t["terminals"]["conditions"][0].update(when="ended or sum_agents(energy) > 2.0"))
    assert_contains(refusal(tmp_path, change), "'sum_agents'", "a terminal predicate or reward", ROSTER_ADVICE)


def test_09_an_action_when(tmp_path: Path) -> None:
    change = _pack("actions.yaml", lambda a: a["actions"]["custom_actions"][1].update(when="sum_agents(energy) < 2.0"))
    assert_contains(refusal(tmp_path, change), "'sum_agents'", "an action legality predicate", ROSTER_ADVICE)


INTRINSIC = {
    "strategy": "adaptive_rnd",
    "base_weight": 0.1,
    "weight": "where(sum_agents(energy) >= 0.2, 1.0, 0.0)",
    "scope": "shared",
    "initial_weight": 1.0,
    "rnd_config": {"feature_dim": 16, "learning_rate": 0.0001, "predictor_batch_size": 8},
    "adaptive_config": {"threshold": 100.0, "decay_rate": 0.995, "min_weight": 0.001, "min_survival_fraction": 0.4, "survival_window": 100},
}


@pytest.mark.parametrize("site", ["step term", "intrinsic weight"])
def test_10_a_drive_term_and_the_intrinsic_weight(tmp_path: Path, site: str) -> None:
    if site == "step term":
        change = _level("drive.yaml", lambda d: d["drive"]["extrinsic"][0].update(value="0.01 * sum_agents(energy)"))
    else:
        change = _level("drive.yaml", lambda d: d["drive"].update(intrinsic=INTRINSIC))
    assert_contains(refusal(tmp_path, change), "'sum_agents'", "a drive term", ROSTER_ADVICE)


def test_11_a_drive_potential(tmp_path: Path) -> None:
    potential = {"id": "phi", "kind": "potential", "value": "sum_agents(energy)"}
    change = _level("drive.yaml", lambda d: d["drive"]["shaping"].append(potential))
    assert_contains(refusal(tmp_path, change), "'sum_agents'", "a drive potential", ROSTER_ADVICE)


def test_12_an_item_spawn_predicate(tmp_path: Path) -> None:
    assert_contains(refusal(tmp_path, _items("sum_agents(energy) > 0.5")), "'sum_agents'", "an item spawn predicate", ROSTER_ADVICE)


def _affordance_site(site: str) -> Edit:
    def change(affordances: dict) -> None:
        station = affordances["affordances"]["affordances"][0]
        if site == "available_when":
            station["available_when"] = "sum_agents(energy) >= 0.0"
        elif site == "requires":
            station["requires"] = "sum_agents(energy) >= 0.0"
        else:
            station["interactions"]["on_start"] = [{"modify": "energy", "value": "sum_agents(energy)"}]

    return _pack("affordances.yaml", change)


@pytest.mark.parametrize("site", ["available_when", "requires", "command"])
def test_13_an_affordances_own_pipeline(tmp_path: Path, site: str) -> None:
    assert_contains(refusal(tmp_path, _affordance_site(site)), "'sum_agents'", "an affordance's own pipeline", ROSTER_ADVICE)


def test_14_an_item_interaction_pipeline(tmp_path: Path) -> None:
    on_use = _pack(
        "items.yaml",
        lambda i: i["items"]["item_types"][0]["interactions"].update(on_use=[{"modify": "energy", "value": "sum_agents(energy)"}]),
    )
    assert_contains(refusal(tmp_path, _items(), on_use), "'sum_agents'", "an interaction pipeline", ROSTER_ADVICE)


def _effect(pack: Path) -> None:
    effect = {
        "id": "glow",
        "scope": "agent",
        "duration": 3,
        "reapply_policy": "renew",
        "observable": False,
        "on_spawn": [],
        "on_tick": [{"modify": "energy", "value": "sum_agents(energy)"}],
        "on_despawn": [],
        "on_interrupt": [],
    }
    budget = {"global": 0, "agent": 1, "item": 0, "affordance": 0}
    ar.dump(
        pack / "effects.yaml", {"effects": {"version": "1.0", "traits": {}, "effect_definitions": [effect], "max_active_effects": budget}}
    )


def test_15_an_effect_pipeline(tmp_path: Path) -> None:
    assert_contains(refusal(tmp_path, _effect), "'sum_agents'", "an effect pipeline", ROSTER_ADVICE)


# --- 16-25: the argument grammar ---------------------------------------------------------------


@pytest.mark.parametrize("expression", ["sum_agents(3)", "sum_agents(g)", "sum_agents(max_agents(energy))"])
def test_16_an_argument_that_does_not_vary_per_agent(tmp_path: Path, expression: str) -> None:
    message = refusal(tmp_path, _declare(ar.var("g", "global", "scalar", 1.0), _global("x", expression)))
    assert_contains(message, "reduces nothing that varies per agent")


def test_17_item_state_in_an_argument(tmp_path: Path) -> None:
    assert_contains(refusal(tmp_path, _items(), _declare(_global("x", "sum_agents(item.charge)"))), "bound to no item")


def test_18_an_affordance_scope_read_in_an_argument(tmp_path: Path) -> None:
    wear = ar.var("wear", "affordance", "scalar", {"station": 0.0, "kiosk": 0.0})
    in_global = refusal(tmp_path / "global", _declare(wear, _global("x", "sum_agents(wear)")))
    assert_contains(in_global, "declared scope 'affordance'")
    in_rule = refusal(tmp_path / "rule", _declare(wear), _rules(ar.rule("to_wear", "wear", "sum_agents(wear)")))
    assert_contains(in_rule, "reduces nothing that varies per agent")


def test_19_a_draw_in_an_argument(tmp_path: Path) -> None:
    message = refusal(tmp_path, _declare(_global("x", "sum_agents(energy + uniform(0, 1))")))
    assert_contains(message, "sum_agents", "draw")


def test_20_a_vector_argument(tmp_path: Path) -> None:
    position = ar.var("pos", "agent", "vec2f", [0.0, 0.0])
    message = refusal(tmp_path, _declare(position, _global("x", "sum_agents(pos)")))
    assert_contains(message, "sum_agents", "does not type-check")


def test_21_a_bool_into_a_numeric_reduction_and_a_number_into_a_bool_one(tmp_path: Path) -> None:
    assert_contains(refusal(tmp_path / "sum", _declare(_global("x", "sum_agents(flag)"))), "sum_agents(where(")
    assert_contains(refusal(tmp_path / "any", _declare(_global("x", "any_agents(energy)", "bool"))), "any_agents", "bool")


def test_22_an_old_spelling_inside_an_argument(tmp_path: Path) -> None:
    assert_contains(refusal(tmp_path, _declare(_global("x", "sum_agents(bar.energy)"))), "write 'energy'")


AGENT_EXPRESSION = ar.var("a", "agent", "scalar", 0.0, expression="energy * 2.0")


@pytest.mark.parametrize("site", ["global expression", "global-target rule", "history read"])
def test_23_an_agent_expression_variable_in_an_argument(tmp_path: Path, site: str) -> None:
    if site == "global expression":
        edits = [_declare(AGENT_EXPRESSION, _global("x", "sum_agents(a)"))]
    elif site == "global-target rule":
        edits = [_declare(AGENT_EXPRESSION, ar.var("x", "global", "scalar", 0.0)), _rules(ar.rule("to_x", "x", "sum_agents(a)"))]
    else:
        edits = [_declare(AGENT_EXPRESSION, _global("x", "sum_agents(lag(a, 1))"))]
    assert_contains(refusal(tmp_path, *edits), *STALE)


TICK_GLOBAL = _global("gt", "sum_agents(energy)", lifetime="tick")


def _command_reads_gt(affordances: dict) -> None:
    affordances["affordances"]["affordances"][0]["interactions"]["on_start"] = [{"modify": "energy", "value": "energy + gt * 0.0"}]


@pytest.mark.parametrize("consumer", ["transition rule", "command pipeline", "item spawn predicate"])
def test_24_a_tick_lifetime_reducing_global_read_by_an_inlining_consumer(tmp_path: Path, consumer: str) -> None:
    if consumer == "transition rule":
        edits = [_declare(TICK_GLOBAL, ar.var("x", "global", "scalar", 0.0)), _rules(ar.rule("to_x", "x", "gt"))]
    elif consumer == "command pipeline":
        edits = [_declare(TICK_GLOBAL), _pack("affordances.yaml", _command_reads_gt)]
    else:
        edits = [_declare(TICK_GLOBAL), _items("gt > 0.5")]
    assert_contains(refusal(tmp_path, *edits), "lifetime episode")


def test_25_a_bare_read_beside_a_reduction_of_it(tmp_path: Path) -> None:
    message = refusal(tmp_path, _declare(_global("x", "energy + sum_agents(energy)")))
    # The bare read outside the argument is the refused one.
    assert_contains(message, "sum_agents(energy)", "'energy' names the variable 'energy', declared scope 'agent'")


# --- Regressions found in review -----------------------------------------------------------------

STEP_STATE = {
    "completed": 'completed("station")',
    "interacted": 'interacted("station")',
    "acted": 'acted("CHARGE")',
}
AFFORDANCE_TARGET = _declare(ar.var("xf", "affordance", "scalar", {"station": 0.0, "kiosk": 0.0}))


def _affordance_rule(expression: str, condition: str | None = None) -> dict:
    return {**ar.rule("to_affordance", "xf", expression), "phase": "after_interactions", "condition": condition}


@pytest.mark.parametrize("place", ["value", "condition"])
@pytest.mark.parametrize("fn", list(STEP_STATE))
def test_step_state_inside_a_reduction_on_an_affordance_target(tmp_path: Path, fn: str, place: str) -> None:
    """An affordance-target rule runs on a frame with row axes, which is never served this step's
    interactions or actions: the reduction over them refuses at compile instead of raising at step 1."""
    value = f"sum_agents(where({STEP_STATE[fn]}, 1.0, 0.0))"
    rule = _affordance_rule(value) if place == "value" else _affordance_rule("1.0", condition=f"any_agents({STEP_STATE[fn]})")
    message = refusal(tmp_path, AFFORDANCE_TARGET, _rules(rule))
    assert_contains(message, f"calls {fn}()", "scope 'affordance'", "served only to global-target and agent-target rules")


@pytest.mark.parametrize("fn", list(STEP_STATE))
def test_the_bare_step_state_form_on_an_affordance_target_suggests_no_reduction(tmp_path: Path, fn: str) -> None:
    message = refusal(tmp_path, AFFORDANCE_TARGET, _rules(_affordance_rule(f"where({STEP_STATE[fn]}, 1.0, 0.0)")))
    assert_contains(message, f"calls {fn}()", "global target", absent=("sum_agents", "any_agents"))


@pytest.mark.parametrize("target", ["global", "affordance"])
@pytest.mark.parametrize("expression", ["sum_agents(agent_id)", "max_agents(energy + where(agent_id > 0, 1.0, 0.0))"])
def test_agent_id_inside_a_reduction_argument(tmp_path: Path, expression: str, target: str) -> None:
    """``agent_id`` is the world's batch index today: a reduction over it would store that index in a global."""
    declare = _declare(ar.var("xg", "global", "scalar", 0.0)) if target == "global" else AFFORDANCE_TARGET
    message = refusal(tmp_path, declare, _rules(ar.rule("over_id", "xg" if target == "global" else "xf", expression)))
    assert_contains(message, "over 'agent_id'", "may not read it")
