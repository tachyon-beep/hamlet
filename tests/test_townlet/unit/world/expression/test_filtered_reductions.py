"""Filtered reductions have one result per world and explicit, typed empty-set behavior."""

import pytest
import torch
from pyparsing import ParseException

from townlet.vfs.namespace import GLOBAL_EXPRESSION, TRANSITION_RULE, Namespace
from townlet.world.expression import Evaluator, ExecutionContext, ExpressionParser
from townlet.world.expression.checked import ExpressionCheckError, Origin, check_expr, split_read_paths
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.frame import Frame

NAMESPACE = Namespace(
    variables=[
        ("x", "agent", "float", ()),
        ("n", "agent", "int", ()),
        ("alive", "agent", "bool", ()),
        ("limit", "global", "float", ()),
        ("backup", "global", "float", ()),
        ("wear", "affordance", "float", ()),
    ],
    item_profiles={},
)
ORIGIN = Origin.synthetic("variables.yaml", "filtered")


def _evaluate(text: str, live: torch.Tensor | None = None) -> torch.Tensor:
    expr = check_expr(text, ORIGIN, GLOBAL_EXPRESSION, NAMESPACE)
    columns = {
        "x": torch.tensor([0.0, 2.0, 3.0, 4.0]),
        "n": torch.tensor([2, -1, 3, 6]),
        "alive": torch.tensor([False, True, True, False]),
        "limit": torch.tensor([0.0, 1.0, 3.0, 1.0]),
        "backup": torch.tensor([5.0, 0.0, 8.0, 9.0]),
    }
    reads = {symbol.spelling: (symbol, columns[symbol.spelling]) for symbol in expr.reads}
    frame = Frame(4, ())
    context = ExecutionContext(
        frame,
        reads,
        torch.device("cpu"),
        None,
        None,
        None,
        None,
        None,
        substrate=None,
        day_length=None,
        variable_bounds=None,
        interactions=None,
        collection_read=None,
    )
    return Evaluator(frame, context).settled_live(expr.ast, site="filtered", live=live)


@pytest.mark.parametrize("fn", ["sum", "min", "max", "mean"])
def test_numeric_filters_read_agent_and_world_dependencies_and_use_each_worlds_fallback(fn: str) -> None:
    text = f"{fn}_over(x, where: alive and x > limit, empty: backup)"
    expr = check_expr(text, ORIGIN, GLOBAL_EXPRESSION, NAMESPACE)
    assert (expr.rows, expr.type) == ("scalar", "float")
    assert {symbol.name for symbol in expr.reads} == {"x", "alive", "limit", "backup"}
    assert split_read_paths(expr.ast) == ({"backup"}, {"alive", "x", "limit"})
    assert _evaluate(text).tolist() == [5.0, 2.0, 8.0, 9.0]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("any_over(n < 0, where: alive, empty: true)", torch.tensor([True, True, False, True])),
        ("all_over(n > 0, where: alive, empty: false)", torch.tensor([False, False, True, False])),
        ("sum_over(n, where: alive, empty: -11)", torch.tensor([-11, -1, 3, -11])),
        ("mean_over(n, where: alive, empty: 0.5)", torch.tensor([0.5, -1.0, 3.0, 0.5])),
        ("min_over(x, where: false, empty: 7.0)", torch.tensor([7.0] * 4)),
        ("sum_over(where(alive, 1, 0), where: true, empty: 0)", torch.tensor([0, 1, 1, 0])),
    ],
)
def test_filtered_results_preserve_the_declared_dtype(text: str, expected: torch.Tensor) -> None:
    result = _evaluate(text)
    assert result.dtype == expected.dtype
    assert torch.equal(result, expected)


def test_domain_errors_in_unselected_values_and_unused_fallbacks_do_not_escape() -> None:
    values = _evaluate("sum_over(1.0 / x, where: x > 0.0, empty: 1.0 / backup)")
    torch.testing.assert_close(values, torch.tensor([0.2, 0.5, 1.0 / 3.0, 0.25]))


@pytest.mark.parametrize(
    "text, worlds",
    [
        ("sum_over(1.0 / x, where: true, empty: 0.0)", (0,)),
        ("mean_over(x, where: 1.0 / x > 1.0, empty: 0.0)", (0,)),
        ("min_over(x, where: false, empty: 1.0 / backup)", (1,)),
    ],
)
def test_selected_domain_errors_are_reported_only_for_live_worlds(text: str, worlds: tuple[int, ...]) -> None:
    with pytest.raises(ExpressionDomainError) as caught:
        _evaluate(text)
    assert caught.value.worlds == worlds
    _evaluate(text, live=torch.tensor([False, False, True, True]))


@pytest.mark.parametrize(
    "call",
    [
        "sum_over(x)",
        "sum_over(x, where: true)",
        "sum_over(x, empty: 1.0)",
        "sum_over(x, true, 0.0)",
        "sum_over(x, empty: 0.0, where: true)",
        "sum_over(x, where: true, where: false, empty: 0.0)",
        "sum_over(x, where: true, absent: 1.0)",
        "sum_over(x, x, where: true, empty: 0.0)",
    ],
)
def test_exactly_one_value_and_the_two_named_clauses_are_required(call: str) -> None:
    with pytest.raises(ExpressionCheckError, match=r"Write sum_over\(value, where: predicate, empty: fallback\)"):
        check_expr(call, ORIGIN, GLOBAL_EXPRESSION, NAMESPACE)


@pytest.mark.parametrize(
    "call, message",
    [
        ("sum_over(x, where: x, empty: 0.0)", "where:.*bool"),
        ("min_over(n, where: true, empty: 0.0)", "empty:.*int"),
        ("mean_over(n, where: true, empty: 0)", "empty:.*float"),
        ("max_over(x, where: true, empty: false)", "empty:.*float"),
        ("all_over(alive, where: true, empty: 1)", "empty:.*bool"),
        ("any_over(alive, where: true, empty: alive)", "empty:.*world"),
        ("mean_over(x, where: wear > 0, empty: 0.0)", "where:.*affordance"),
        ("mean_over(x, where: alive, empty: wear)", "empty:.*world"),
        ("sum_over(x, where: uniform() > 0.0, empty: 0.0)", "draw"),
        ("sum_over(x, where: agent_id == 0, empty: 0.0)", "agent_id"),
        ("sum_over(x, where: true, empty: uniform())", "draw"),
        ("sum_over(x, where: sum_over(limit, where: true, empty: 0.0) > 0, empty: 0.0)", "varies per agent"),
    ],
)
def test_reduction_clauses_are_shape_and_type_checked(call: str, message: str) -> None:
    with pytest.raises(ExpressionCheckError, match=message):
        check_expr(call, ORIGIN, TRANSITION_RULE, NAMESPACE)


@pytest.mark.parametrize("fn", ["sum", "min", "max", "mean", "any", "all"])
def test_old_unfiltered_function_is_unknown(fn: str) -> None:
    with pytest.raises(ExpressionCheckError, match=f"Unknown function '{fn}_agents'"):
        check_expr(f"{fn}_agents(x)", ORIGIN, TRANSITION_RULE, NAMESPACE)


def test_only_reductions_accept_named_clauses() -> None:
    with pytest.raises(ExpressionCheckError, match="only positional arguments"):
        check_expr("where(alive, where: x, empty: 0.0)", ORIGIN, TRANSITION_RULE, NAMESPACE)


def test_nested_reduction_syntax_errors_point_to_the_offending_call() -> None:
    text = "max(0.0, mean_over(x, where: true))"
    with pytest.raises(ParseException, match="Write mean_over") as exc:
        ExpressionParser().parse(text)
    assert exc.value.loc == text.index("mean_over")


def test_a_large_perlin_seed_in_an_excluded_candidate_never_escapes_the_mask() -> None:
    assert _evaluate("sum_over(perlin_noise(x, 0, 100000000000), where: false, empty: 42.0)").tolist() == [42.0] * 4
