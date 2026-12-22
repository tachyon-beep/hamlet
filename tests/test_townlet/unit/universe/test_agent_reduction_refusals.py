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
from tests.test_townlet.helpers.execution_limits import STARTING_LIMITS, declare_no_effects
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

Edit = Callable[[Path], None]


def _declare(*declarations: dict) -> Edit:
    def apply(pack: Path) -> None:
        def groups(document: dict) -> None:
            for group in document["groups"]["groups"]:
                for declaration in declarations:
                    if declaration["scope"] != group["kind"]:
                        continue
                    member = dict(declaration)
                    del member["scope"]
                    if isinstance(member.get("initial_value"), dict):
                        member["initial_value"] = member["initial_value"][group["name"]]
                    group["members"].append(member)

        world = [{k: v for k, v in row.items() if k != "scope"} for row in declarations if row["scope"] == "global"]
        ar.edit(pack / "variables.yaml", lambda v: v["variables"]["declarations"].extend(world))
        ar.edit(pack / "groups.yaml", groups)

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
        UniverseCompiler().compile(pack, use_cache=False)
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
        message,
        "sum_over(energy, where: true, empty: 0.0)",
        "min_over(energy, where: true, empty: 0.0)",
        "max_over(energy, where: true, empty: 0.0)",
        "mean_over(energy, where: true, empty: 0.0)",
        absent=("any_over",),
    )


def test_02_bare_bool_agent_read_in_a_global_expression_names_any_and_all(tmp_path: Path) -> None:
    message = refusal(tmp_path, _declare(_global("x", "flag", "bool")))
    assert_contains(message, "any_over(flag, where: true, empty: false)", "all_over(flag, where: true, empty: true)", absent=("sum_over",))


def test_03_a_global_expression_agent_shaped_through_a_position_function(tmp_path: Path) -> None:
    message = refusal(tmp_path, _declare(_global("x", 'distance_to_affordance("station")')))
    assert_contains(message, "min_over(", "Move 'x' to the agent group's members", absent=("scope: agent",))


def test_global_expression_refusal_suggests_typed_fallbacks_for_integer_values(tmp_path: Path) -> None:
    value = 'where(in_range("station", 1.0), 1, 0)'
    message = refusal(tmp_path, _declare(_global("x", value)))
    assert_contains(message, f"sum_over({value}, where: true, empty: 0)", f"mean_over({value}, where: true, empty: 0.0)")


def test_04_a_global_target_rule_writing_an_agent_shaped_value(tmp_path: Path) -> None:
    numeric = refusal(tmp_path / "numeric", _declare(ar.var("x", "global", "scalar", 0.0)), _rules(ar.rule("to_global", "x", "energy")))
    assert_contains(numeric, "sum_over(")
    conditioned = {**ar.rule("to_global", "x", "1.0"), "condition": "flag"}
    boolean = refusal(tmp_path / "bool", _declare(ar.var("x", "global", "scalar", 0.0)), _rules(conditioned))
    assert_contains(boolean, "any_over(")


def test_05_a_reduction_in_an_agent_target_rule(tmp_path: Path) -> None:
    target = _declare(ar.var("y", "agent", "scalar", 0.0))
    message = refusal(tmp_path, target, _rules(ar.rule("to_agent", "y", "sum_over(energy, where: true, empty: 0.0)")))
    assert_contains(message, "sum_over", "scope 'agent'")
    # The same rule writing the bare argument compiles: the refusal is the reduction's.
    pack = ar.build(tmp_path / "control", reductions=False)
    target(pack)
    _rules(ar.rule("to_agent", "y", "energy"))(pack)
    UniverseCompiler().compile(pack, use_cache=False)


# --- 6-15: every context that does not carry the agent roster ---------------------------------------


def _action_write(pack: Path) -> None:
    def change(actions: dict) -> None:
        wait = next(a for a in actions["actions"]["custom_actions"] if a["name"] == "CHARGE")
        wait["writes"][0]["expression"] = "sum_over(energy, where: true, empty: 0.0) * 0.0"

    ar.edit(pack / "actions.yaml", change)


def test_06_an_action_write(tmp_path: Path) -> None:
    assert_contains(refusal(tmp_path, _action_write), "'sum_over'", "a transition write or rule", ROSTER_ADVICE)


def test_07_an_agent_variable_expression(tmp_path: Path) -> None:
    message = refusal(tmp_path, _declare(ar.var("x", "agent", "scalar", 0.0, expression="sum_over(energy, where: true, empty: 0.0)")))
    assert_contains(message, "'sum_over'", "an agent variable expression", ROSTER_ADVICE)


def test_08_a_terminal_predicate(tmp_path: Path) -> None:
    change = _level(
        "terminals.yaml", lambda t: t["terminals"]["conditions"][0].update(when="ended or sum_over(energy, where: true, empty: 0.0) > 2.0")
    )
    assert_contains(refusal(tmp_path, change), "'sum_over'", "a terminal predicate or reward", ROSTER_ADVICE)


def test_09_an_action_when(tmp_path: Path) -> None:
    change = _pack(
        "actions.yaml", lambda a: a["actions"]["custom_actions"][1].update(when="sum_over(energy, where: true, empty: 0.0) < 2.0")
    )
    assert_contains(refusal(tmp_path, change), "'sum_over'", "an action legality predicate", ROSTER_ADVICE)


INTRINSIC = {
    "strategy": "rnd",
    "base_weight": 0.1,
    "weight": "where(sum_over(energy, where: true, empty: 0.0) >= 0.2, 1.0, 0.0)",
    "scope": "shared",
    "initial_weight": 1.0,
    "rnd_config": {"feature_dim": 16, "learning_rate": 0.0001, "predictor_batch_size": 8},
}


@pytest.mark.parametrize("site", ["step term", "intrinsic weight"])
def test_10_a_drive_term_and_the_intrinsic_weight(tmp_path: Path, site: str) -> None:
    if site == "step term":
        change = _level("drive.yaml", lambda d: d["drive"]["extrinsic"][0].update(value="0.01 * sum_over(energy, where: true, empty: 0.0)"))
    else:
        change = _level("learner.yaml", lambda d: d["learner"].update(intrinsic=INTRINSIC))
    assert_contains(refusal(tmp_path, change), "'sum_over'", "a drive term", ROSTER_ADVICE)


def test_11_a_drive_potential(tmp_path: Path) -> None:
    potential = {"id": "phi", "kind": "potential", "value": "sum_over(energy, where: true, empty: 0.0)"}
    change = _level("drive.yaml", lambda d: d["drive"]["shaping"].append(potential))
    assert_contains(refusal(tmp_path, change), "'sum_over'", "a drive potential", ROSTER_ADVICE)


def test_12_an_item_spawn_predicate(tmp_path: Path) -> None:
    assert_contains(
        refusal(tmp_path, _items("sum_over(energy, where: true, empty: 0.0) > 0.5")), "'sum_over'", "an item spawn predicate", ROSTER_ADVICE
    )


def _affordance_site(site: str) -> Edit:
    def change(affordances: dict) -> None:
        station = affordances["affordances"]["affordances"][0]
        if site == "available_when":
            station["available_when"] = "sum_over(energy, where: true, empty: 0.0) >= 0.0"
        elif site == "requires":
            station["requires"] = "sum_over(energy, where: true, empty: 0.0) >= 0.0"
        else:
            station["interactions"]["on_start"] = [{"modify": "energy", "value": "sum_over(energy, where: true, empty: 0.0)"}]

    return _pack("affordances.yaml", change)


@pytest.mark.parametrize("site", ["available_when", "requires", "command"])
def test_13_an_affordances_own_pipeline(tmp_path: Path, site: str) -> None:
    assert_contains(refusal(tmp_path, _affordance_site(site)), "'sum_over'", "an affordance's own pipeline", ROSTER_ADVICE)


def test_14_an_item_interaction_pipeline(tmp_path: Path) -> None:
    on_use = _pack(
        "items.yaml",
        lambda i: i["items"]["item_types"][0]["programs"].update(
            use=[{"modify": "energy", "value": "sum_over(energy, where: true, empty: 0.0)"}]
        ),
    )
    assert_contains(refusal(tmp_path, _items(), on_use), "'sum_over'", "an interaction pipeline", ROSTER_ADVICE)


def _effect(pack: Path) -> None:
    effect = {
        "id": "glow",
        "scope": "agent",
        "duration": 3,
        "reapply_policy": "renew",
        "observable": False,
        "subject_disclosure": None,
        "on_spawn": [],
        "on_tick": [{"modify": "energy", "value": "sum_over(energy, where: true, empty: 0.0)"}],
        "on_despawn": [],
        "on_interrupt": [],
    }
    budget = {"global": 0, "agent": 1, "item": 0, "affordance": 0}
    ar.dump(
        pack / "effects.yaml",
        {
            "effects": {
                "execution_limits": STARTING_LIMITS,
                "version": "1.0",
                "traits": {},
                "effect_definitions": [effect],
                "max_active_effects": budget,
            }
        },
    )


def test_15_an_effect_pipeline(tmp_path: Path) -> None:
    assert_contains(refusal(tmp_path, _effect), "'sum_over'", "an effect pipeline", ROSTER_ADVICE)


# --- 16-25: the argument grammar ---------------------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        "sum_over(3, where: true, empty: 0)",
        "sum_over(g, where: true, empty: 0.0)",
        "sum_over(max_over(energy, where: true, empty: 0.0), where: true, empty: 0.0)",
    ],
)
def test_16_an_argument_that_does_not_vary_per_agent(tmp_path: Path, expression: str) -> None:
    message = refusal(tmp_path, _declare(ar.var("g", "global", "scalar", 1.0), _global("x", expression)))
    assert_contains(message, "reduces nothing that varies per agent")


def test_17_item_state_in_an_argument(tmp_path: Path) -> None:
    assert_contains(
        refusal(tmp_path, _items(), _declare(_global("x", "sum_over(item.charge, where: true, empty: 0.0)"))), "bound to no item"
    )


def test_18_an_affordance_scope_read_in_an_argument(tmp_path: Path) -> None:
    wear = ar.var("wear", "affordance", "scalar", {"station": 0.0, "kiosk": 0.0})
    in_global = refusal(tmp_path / "global", _declare(wear, _global("x", "sum_over(wear, where: true, empty: 0.0)")))
    assert_contains(in_global, "declared scope 'affordance'")
    in_rule = refusal(tmp_path / "rule", _declare(wear), _rules(ar.rule("to_wear", "wear", "sum_over(wear, where: true, empty: 0.0)")))
    assert_contains(in_rule, "reduces nothing that varies per agent")


def test_19_a_draw_in_an_argument(tmp_path: Path) -> None:
    message = refusal(tmp_path, _declare(_global("x", "sum_over(energy + uniform(0, 1), where: true, empty: 0.0)")))
    assert_contains(message, "sum_over", "draw")


def test_20_a_vector_argument(tmp_path: Path) -> None:
    position = ar.var("pos", "agent", "vec2f", [0.0, 0.0])
    message = refusal(tmp_path, _declare(position, _global("x", "sum_over(pos, where: true, empty: 0.0)")))
    assert_contains(message, "sum_over", "does not type-check")


def test_21_a_bool_into_a_numeric_reduction_and_a_number_into_a_bool_one(tmp_path: Path) -> None:
    assert_contains(refusal(tmp_path / "sum", _declare(_global("x", "sum_over(flag, where: true, empty: 0.0)"))), "sum_over(where(")
    assert_contains(
        refusal(tmp_path / "any", _declare(_global("x", "any_over(energy, where: true, empty: false)", "bool"))), "any_over", "bool"
    )


def test_22_an_old_spelling_inside_an_argument(tmp_path: Path) -> None:
    assert_contains(refusal(tmp_path, _declare(_global("x", "sum_over(bar.energy, where: true, empty: 0.0)"))), "write 'energy'")


AGENT_EXPRESSION = ar.var("a", "agent", "scalar", 0.0, expression="energy * 2.0")


@pytest.mark.parametrize("site", ["global expression", "global-target rule", "history read"])
def test_23_an_agent_expression_variable_in_an_argument(tmp_path: Path, site: str) -> None:
    if site == "global expression":
        edits = [_declare(AGENT_EXPRESSION, _global("x", "sum_over(a, where: true, empty: 0.0)"))]
    elif site == "global-target rule":
        edits = [
            _declare(AGENT_EXPRESSION, ar.var("x", "global", "scalar", 0.0)),
            _rules(ar.rule("to_x", "x", "sum_over(a, where: true, empty: 0.0)")),
        ]
    else:
        edits = [_declare(AGENT_EXPRESSION, _global("x", "sum_over(lag(a, 1), where: true, empty: 0.0)"))]
    assert_contains(refusal(tmp_path, *edits), *STALE)


TICK_GLOBAL = _global("gt", "sum_over(energy, where: true, empty: 0.0)", lifetime="tick")


def _command_reads_gt(affordances: dict) -> None:
    affordances["affordances"]["affordances"][0]["interactions"]["on_start"] = [{"modify": "energy", "value": "energy + gt * 0.0"}]


@pytest.mark.parametrize("consumer", ["transition rule", "command pipeline", "item spawn predicate"])
def test_24_a_tick_lifetime_reducing_global_read_by_an_inlining_consumer(tmp_path: Path, consumer: str) -> None:
    if consumer == "transition rule":
        edits = [_declare(TICK_GLOBAL, ar.var("x", "global", "scalar", 0.0)), _rules(ar.rule("to_x", "x", "gt"))]
    elif consumer == "command pipeline":
        edits = [_declare(TICK_GLOBAL), _pack("affordances.yaml", _command_reads_gt), declare_no_effects]
    else:
        edits = [_declare(TICK_GLOBAL), _items("gt > 0.5")]
    assert_contains(refusal(tmp_path, *edits), "lifetime episode")


def test_25_a_bare_read_beside_a_reduction_of_it(tmp_path: Path) -> None:
    message = refusal(tmp_path, _declare(_global("x", "energy + sum_over(energy, where: true, empty: 0.0)")))
    # The bare read outside the argument is the refused one.
    assert_contains(message, "sum_over(energy, where: true, empty: 0.0)", "'energy' names the variable 'energy', declared scope 'agent'")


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
    value = f"sum_over(where({STEP_STATE[fn]}, 1.0, 0.0), where: true, empty: 0.0)"
    rule = (
        _affordance_rule(value)
        if place == "value"
        else _affordance_rule("1.0", condition=f"any_over({STEP_STATE[fn]}, where: true, empty: false)")
    )
    message = refusal(tmp_path, AFFORDANCE_TARGET, _rules(rule))
    assert_contains(message, f"calls {fn}()", "scope 'affordance'", "served only to global-target and agent-target rules")


@pytest.mark.parametrize("fn", list(STEP_STATE))
def test_the_bare_step_state_form_on_an_affordance_target_suggests_no_reduction(tmp_path: Path, fn: str) -> None:
    message = refusal(tmp_path, AFFORDANCE_TARGET, _rules(_affordance_rule(f"where({STEP_STATE[fn]}, 1.0, 0.0)")))
    assert_contains(message, f"calls {fn}()", "global target", absent=("sum_over", "any_over"))


@pytest.mark.parametrize("target", ["global", "affordance"])
@pytest.mark.parametrize(
    "expression", ["sum_over(agent_id, where: true, empty: 0)", "max_over(energy + where(agent_id > 0, 1.0, 0.0), where: true, empty: 0.0)"]
)
def test_agent_id_inside_a_reduction_argument(tmp_path: Path, expression: str, target: str) -> None:
    """``agent_id`` is the world's batch index today: a reduction over it would store that index in a global."""
    declare = _declare(ar.var("xg", "global", "scalar", 0.0)) if target == "global" else AFFORDANCE_TARGET
    message = refusal(tmp_path, declare, _rules(ar.rule("over_id", "xg" if target == "global" else "xf", expression)))
    assert_contains(message, "over 'agent_id'", "may not read it")


def test_a_filter_may_not_read_a_stale_agent_expression(tmp_path: Path) -> None:
    value = "sum_over(energy, where: a > 0.5, empty: 0.0)"
    assert_contains(refusal(tmp_path, _declare(AGENT_EXPRESSION, _global("x", value))), *STALE)


def test_empty_cannot_read_an_agent_only_in_scope_for_the_candidates(tmp_path: Path) -> None:
    value = "sum_over(energy, where: flag, empty: energy)"
    assert_contains(refusal(tmp_path, _declare(_global("x", value))), "declared scope 'agent'")


def test_storage_conversion_cannot_be_authored_as_a_function_or_operator(tmp_path: Path) -> None:
    assert_contains(refusal(tmp_path / "call", _declare(_global("x", "storage_float32(1)"))), "Unknown function 'storage_float32'")
    assert_contains(refusal(tmp_path / "prefix", _declare(_global("x", "storage_float32 1"))), "does not parse")
