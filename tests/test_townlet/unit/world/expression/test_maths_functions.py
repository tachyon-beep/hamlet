"""The core maths functions: values, types, refusals, domains and row purity.

``exp``, ``log``, ``sqrt``, ``sin``, ``cos``, ``floor``, ``ceil``, ``round``, ``sign``,
``lerp``, ``step`` and ``xor``. Each is checked bit for bit against the torch operation it is
specified as, on its declared dtype; the rounding functions and ``sign`` return an int argument
unchanged as an int. ``exp``, ``log`` and ``sqrt`` are partial: a row outside the domain is
marked, raises only when the marked value is used in a live world, and is selected away by
``where`` and ``if``. The others mark nothing of their own, and a marked argument stays marked
through them.

Every function's result for a row is independent of the batch size and the row position, on CPU
and on CUDA (``batch_variant_rows``), over wide columns that include the special values.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.test_townlet.helpers.expression import batch_variant_rows, evaluate_marked_rows, evaluate_rows, expression_context
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import FUNCTION_SPECS, SHAPE_POINTWISE
from townlet.world.expression.history import TemporalHistory
from townlet.world.expression.parser import ExpressionParser
from townlet.world.expression.type_checker import TypeChecker, TypeCheckError

CPU = torch.device("cpu")
DEVICES = [
    pytest.param(torch.device("cpu"), id="cpu"),
    pytest.param(torch.device("cuda"), id="cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")),
]
INF, NAN = math.inf, math.nan

UNARY = ("exp", "log", "sqrt", "sin", "cos", "floor", "ceil", "round", "sign")
ROUNDING = ("floor", "ceil", "round")
PARTIAL = ("exp", "log", "sqrt")
TOTAL = ("sin", "cos", "floor", "ceil", "round", "sign", "lerp", "step", "xor")
ARITY = {**dict.fromkeys(UNARY, 1), "lerp": 3, "step": 2, "xor": 2}
NEW = tuple(ARITY)

FLOATS = torch.tensor(
    [0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 1.0, -1.0, 3.75, -3.75, 1e-30, 1e-38, 87.0, -87.0, 1e4, -1e4, 1e20, 123.456, -7.25]
)
POSITIVE = FLOATS[FLOATS > 0]
INTS = torch.tensor([-7, -1, 0, 1, 2, 9, 1 << 40])
SCHEMA = {"x": "float", "y": "float", "t": "float", "i": "int", "b": "bool", "c": "bool", "v": "vec2f"}


def _bits(value: torch.Tensor) -> torch.Tensor:
    return value.view(torch.int32) if value.dtype == torch.float32 else value


def _assert_same(result: torch.Tensor, expected: torch.Tensor) -> None:
    assert result.dtype == expected.dtype, (result.dtype, expected.dtype)
    assert torch.equal(_bits(result.cpu()), _bits(expected.cpu())), (result.tolist(), expected.tolist())


def _evaluate(expression: str, **columns: torch.Tensor) -> torch.Tensor:
    return evaluate_rows(expression, columns, device=CPU)


def _type(expression: str) -> str:
    return TypeChecker(SCHEMA).check(ExpressionParser().parse(expression))


# --- Values and dtypes -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "column", "reference"),
    [
        ("exp", FLOATS[FLOATS.abs() < 88], torch.exp),
        ("log", POSITIVE, torch.log),
        ("sqrt", FLOATS[FLOATS >= 0], torch.sqrt),
        ("sin", FLOATS, torch.sin),
        ("cos", FLOATS, torch.cos),
        ("floor", FLOATS, torch.floor),
        ("ceil", FLOATS, torch.ceil),
        ("round", FLOATS, torch.round),
    ],
)
def test_a_unary_function_is_its_torch_operation_in_float32(name, column, reference) -> None:
    assert _type(f"{name}(x)") == "float"
    _assert_same(_evaluate(f"{name}(x)", x=column), reference(column))


@pytest.mark.parametrize("name", ["exp", "log", "sqrt", "sin", "cos"])
def test_an_int_argument_to_a_transcendental_function_is_computed_in_float32(name) -> None:
    ints = torch.tensor([1, 2, 3, 9, 40])
    assert _type(f"{name}(i)") == "float"
    _assert_same(_evaluate(f"{name}(i)", i=ints), getattr(torch, name)(ints.to(torch.float32)))


@pytest.mark.parametrize("name", [*ROUNDING, "sign"])
def test_an_int_argument_returns_an_int(name) -> None:
    assert _type(f"{name}(i)") == "int"
    result = _evaluate(f"{name}(i)", i=INTS)
    expected = torch.sign(INTS) if name == "sign" else INTS
    _assert_same(result, expected)


def test_round_takes_a_half_to_the_even_neighbour() -> None:
    halves = torch.tensor([0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, 0.49999997])
    _assert_same(_evaluate("round(x)", x=halves), torch.tensor([0.0, 2.0, 2.0, 4.0, -0.0, -2.0, -2.0, 0.0]))


def test_sign_is_minus_one_zero_or_one_and_both_zeros_give_positive_zero() -> None:
    assert _type("sign(x)") == "float"
    result = _evaluate("sign(x)", x=FLOATS)
    _assert_same(result, torch.sign(FLOATS))
    zeros = _evaluate("sign(x)", x=torch.tensor([0.0, -0.0]))
    assert zeros.view(torch.int32).tolist() == [0, 0]
    assert set(result.tolist()) == {-1.0, 0.0, 1.0}


def test_lerp_is_the_written_formula_in_float32_and_does_not_clamp_t() -> None:
    generator = torch.Generator().manual_seed(3)
    a, b = (torch.randn(512, generator=generator) * 100 for _ in range(2))
    t = torch.rand(512, generator=generator) * 4 - 1.5  # t well outside [0, 1] too
    assert _type("lerp(x, y, t)") == "float"
    _assert_same(_evaluate("lerp(x, y, t)", x=a, y=b, t=t), a + (b - a) * t)
    assert _evaluate("lerp(0.0, 10.0, t)", t=torch.tensor([-1.0, 2.0])).tolist() == [-10.0, 20.0]


def test_lerp_is_not_torch_lerp() -> None:
    """``torch.lerp`` switches to ``b - (b - a) * (1 - t)`` at ``t >= 0.5``; the formula does not."""
    a, b, t = torch.tensor([3.0]), torch.tensor([0.1]), torch.tensor([0.9])
    assert not torch.equal(a + (b - a) * t, torch.lerp(a, b, t))
    _assert_same(_evaluate("lerp(x, y, t)", x=a, y=b, t=t), a + (b - a) * t)


def test_lerp_of_ints_is_float() -> None:
    assert _type("lerp(i, 2, 1)") == "float"
    _assert_same(_evaluate("lerp(i, 10, 0.5)", i=torch.tensor([0, 4])), torch.tensor([5.0, 7.0]))


def test_step_is_one_where_x_reaches_the_edge() -> None:
    x = torch.tensor([-1.0, 0.19999999, 0.2, 0.2000001, 5.0, NAN])
    assert _type("step(0.2, x)") == "float"
    _assert_same(_evaluate("step(0.2, x)", x=x), torch.where(x >= 0.2, 1.0, 0.0))
    assert _evaluate("step(0.2, x)", x=x).tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    _assert_same(_evaluate("step(i, 2)", i=torch.tensor([1, 2, 3])), torch.tensor([1.0, 1.0, 0.0]))


def test_xor_is_true_where_exactly_one_argument_is() -> None:
    b = torch.tensor([False, False, True, True])
    c = torch.tensor([False, True, False, True])
    assert _type("xor(b, c)") == "bool"
    _assert_same(_evaluate("xor(b, c)", b=b, c=c), torch.logical_xor(b, c))
    assert _evaluate("xor(b, c)", b=b, c=c).tolist() == [False, True, True, False]


# --- Properties ---------------------------------------------------------------------------

FINITE = st.floats(min_value=-(2.0**100), max_value=2.0**100, allow_nan=False, allow_infinity=False, width=32)


@settings(max_examples=300, deadline=None)
@given(a=FINITE, b=FINITE)
def test_lerp_endpoints(a: float, b: float) -> None:
    """``t = 1`` is ``a + (b - a)``, within two float32 ulps of ``M = max(|a|, |b|)`` of ``b``.

    Round to nearest errs by at most half an ulp of the exact value. ``d = fl(b - a)``:
    ``|b - a| <= 2M``, so ``|d - (b - a)| <= ulp(2M) / 2 = ulp(M)``. ``fl(a + d)``: the exact
    sum is ``b`` plus that error, at most ``M + ulp(M) <= 2M`` in magnitude, so it rounds by at
    most ``ulp(M)`` too. The two add to ``2 ulp(M)``; ``* t`` is exact at ``t = 1``. ``ulp`` is the
    float32 spacing just above ``M`` (``2**-149`` at zero and through the subnormals, where
    float32 addition is exact). ``|a|, |b| <= 2**100``, so nothing overflows.
    """
    ends = _evaluate("lerp(x, y, t)", x=torch.tensor([a, a]), y=torch.tensor([b, b]), t=torch.tensor([0.0, 1.0]))
    fa, fb = torch.tensor(a), torch.tensor(b)
    assert ends[0].item() == a  # t = 0 is a, exactly
    _assert_same(ends[1:], (fa + (fb - fa)).reshape(1))  # t = 1 is a + (b - a)
    largest = torch.maximum(fa.abs(), fb.abs())
    ulp = (torch.nextafter(largest, torch.tensor(math.inf)) - largest).item()
    assert abs(ends[1].item() - b) <= 2 * ulp


@settings(max_examples=300, deadline=None)
@given(x=st.floats(allow_nan=False, allow_infinity=False, width=32))
def test_floor_is_at_most_x_and_ceil_at_least_x(x: float) -> None:
    column = torch.tensor([x])
    floor, ceil, rounded = (_evaluate(f"{name}(x)", x=column).item() for name in ROUNDING)
    assert floor <= x <= ceil
    assert ceil - floor in {0.0, 1.0}
    assert abs(rounded - x) <= 0.5
    assert all(value == math.floor(value) for value in (floor, ceil, rounded))


def test_floor_and_ceil_bound_every_probe_value() -> None:
    column = torch.cat([FLOATS, torch.linspace(-50, 50, 2001)])
    floor, ceil = _evaluate("floor(x)", x=column), _evaluate("ceil(x)", x=column)
    assert bool((floor <= column).all()) and bool((column <= ceil).all())


# --- Refusals -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", NEW)
def test_the_wrong_number_of_arguments_refuses(name) -> None:
    arity = ARITY[name]
    argument = "b" if name == "xor" else "x"
    for count in (arity - 1, arity + 1):
        call = f"{name}({', '.join([argument] * count)})"
        with pytest.raises(TypeCheckError, match=f"Function '{name}' expects at (least|most) {arity} args"):
            _type(call)


# The rounding functions take a vector (test_vector_values.py).
@pytest.mark.parametrize(
    ("name", "wrong"),
    [(name, wrong) for name in NEW if name != "xor" for wrong in ("b", "v", '"s"') if not (name in ROUNDING and wrong == "v")],
)
def test_a_numeric_function_refuses_a_bool_a_vector_or_a_string(name, wrong) -> None:
    arguments = ["x"] * ARITY[name]
    arguments[-1] = wrong
    with pytest.raises(TypeCheckError, match=f"Function '{name}' requires numeric args"):
        _type(f"{name}({', '.join(arguments)})")


@pytest.mark.parametrize("wrong", ["x", "i", "1", "1.0", "v"])
def test_xor_refuses_a_non_bool_argument_without_truthiness(wrong) -> None:
    for call in (f"xor({wrong}, b)", f"xor(b, {wrong})"):
        with pytest.raises(TypeCheckError, match=r"Function 'xor' requires bool args"):
            _type(call)


def test_each_function_is_one_spelling_and_pointwise_in_every_context() -> None:
    for name in NEW:
        spec = FUNCTION_SPECS[name]
        assert spec.requires == () and spec.shape == SHAPE_POINTWISE, name
    for alias in ("mix", "ln", "exp2", "log10", "sgn", "rint", "trunc"):
        assert alias not in FUNCTION_SPECS


# --- Domains ------------------------------------------------------------------------------

#: A value outside each partial function's domain, and one inside it.
OUTSIDE = {
    "exp": [100.0, INF, NAN],
    "log": [0.0, -0.0, -1.0, -INF, NAN],
    "sqrt": [-1e-30, -4.0, -INF, NAN],
}
INSIDE = {"exp": 1.0, "log": 2.0, "sqrt": 4.0}
WORLDS = 4


def _settle(expression: str, x: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    context = expression_context(Frame(x.shape[0], ()), bars={}, vfs={"x": x}, temporal={})
    return Evaluator(context.frame, context).settled_live(ExpressionParser().parse(expression), site="drive term 'probe'", live=live)


def _column(name: str, bad: float, at: tuple[int, ...]) -> torch.Tensor:
    column = torch.full((WORLDS,), INSIDE[name])
    column[list(at)] = bad
    return column


@pytest.mark.parametrize(("name", "bad"), [(name, bad) for name, values in OUTSIDE.items() for bad in values])
def test_a_partial_function_raises_on_a_live_row_naming_the_site_and_world(name, bad) -> None:
    with pytest.raises(ExpressionDomainError) as caught:
        _settle(f"{name}(x)", _column(name, bad, (1, 3)), live=torch.tensor([True, True, False, True]))
    assert caught.value.site == "drive term 'probe'"
    assert caught.value.worlds == (1, 3)
    assert "drive term 'probe'" in str(caught.value) and "(1, 3)" in str(caught.value)


@pytest.mark.parametrize(("name", "bad"), [(name, bad) for name, values in OUTSIDE.items() for bad in values])
def test_a_partial_function_is_silent_on_a_dead_row(name, bad) -> None:
    value = _settle(f"{name}(x)", _column(name, bad, (2,)), live=torch.tensor([True, True, False, True]))
    assert bool(value[[0, 1, 3]].isfinite().all())
    assert bool(value[2].isfinite())  # the marked row carries a finite stand-in, never inf or NaN


@pytest.mark.parametrize(("name", "bad"), [(name, bad) for name, values in OUTSIDE.items() for bad in values])
def test_an_unselected_branch_never_raises(name, bad) -> None:
    column = _column(name, bad, (0, 2))
    guard = {"exp": "x < 80.0", "log": "x > 0.0", "sqrt": "x >= 0.0"}[name]
    every = torch.ones(WORLDS, dtype=torch.bool)
    expected = getattr(torch, name)(torch.tensor(INSIDE[name]))
    for expression in (f"where({guard}, {name}(x), -1.0)", f"if {guard} then {name}(x) else -1.0"):
        value = _settle(expression, column, live=every)
        assert value.tolist() == pytest.approx([-1.0, expected.item(), -1.0, expected.item()])
    with pytest.raises(ExpressionDomainError):
        _settle(f"where(not ({guard}), {name}(x), -1.0)", column, live=every)


def test_domain_edges_are_inside() -> None:
    every = torch.ones(3, dtype=torch.bool)
    assert _settle("sqrt(x)", torch.tensor([0.0, -0.0, 1e-45]), live=every).view(torch.int32).tolist() == (
        torch.sqrt(torch.tensor([0.0, -0.0, 1e-45])).view(torch.int32).tolist()
    )
    assert _settle("log(x)", torch.tensor([1e-45, 1.0, 3.4e38]), live=every).isfinite().all()
    edges = torch.tensor([88.7, -INF, -1000.0])
    _assert_same(_settle("exp(x)", edges, live=every), torch.exp(edges))
    assert torch.exp(edges)[0].isfinite()


@pytest.mark.parametrize("name", TOTAL)
def test_a_total_function_marks_nothing_and_keeps_a_marked_argument_marked(name) -> None:
    every = torch.ones(WORLDS, dtype=torch.bool)
    x = torch.tensor([2.0, -1.0, 3.0, 0.5])
    call = {
        "lerp": "lerp({a}, 1.0, 0.5)",
        "step": "step(0.0, {a})",
        "xor": "xor({a} > 0.0, true)",
    }.get(name, f"{name}({{a}})")
    assert _settle(call.format(a="x"), x, live=every).shape == (WORLDS,)
    with pytest.raises(ExpressionDomainError) as caught:
        _settle(call.format(a="log(x)"), x, live=every)
    assert caught.value.worlds == (1,)
    assert _settle(f"where(x > 0.0, {call.format(a='log(x)')}, {call.format(a='x')})", x, live=every).shape == (WORLDS,)


def test_xor_marks_the_union_of_its_operands() -> None:
    every = torch.ones(WORLDS, dtype=torch.bool)
    with pytest.raises(ExpressionDomainError) as caught:
        _settle("xor(sqrt(x) > 0.0, log(x + 1.5) > 0.0)", torch.tensor([-1.0, 1.0, -2.0, 2.0]), live=every)
    assert caught.value.worlds == (0, 2)


def test_an_overflowing_exp_is_marked_before_a_total_function_reads_it() -> None:
    with pytest.raises(ExpressionDomainError) as caught:
        _settle("sin(exp(x))", torch.tensor([1.0, 200.0, 2.0, 3.0]), live=torch.ones(WORLDS, dtype=torch.bool))
    assert caught.value.worlds == (1,)


# --- Row purity ---------------------------------------------------------------------------

PROBES = 1024
SPECIAL = [0.0, -0.0, 0.5, -0.5, 1.5, -2.5, 1e-30, 1e-45, 87.0, 88.7, 89.0, -103.0, 1e4, -1e6, 1e20, 3.4e38, INF, -INF, NAN]


def _wide(low: float, high: float, seed: int, *, logarithmic: bool = False) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    values = torch.rand(PROBES, generator=generator, dtype=torch.float64) * (high - low) + low
    if logarithmic:
        sign = torch.where(torch.rand(PROBES, generator=generator) < 0.5, -1.0, 1.0).double()
        values = sign * torch.pow(10.0, values)
    values = values.float()
    values[: len(SPECIAL)] = torch.tensor(SPECIAL)
    return values[torch.randperm(PROBES, generator=generator)]


ROW_CASES = {
    "exp": ("where(x < 88.0, exp(x), -1.0)", lambda: {"x": _wide(-110.0, 95.0, 1)}),
    "log": ("where(x > 0.0, log(x), -1.0)", lambda: {"x": _wide(-40.0, 38.0, 2, logarithmic=True)}),
    "sqrt": ("where(x >= 0.0, sqrt(x), -1.0)", lambda: {"x": _wide(-40.0, 38.0, 3, logarithmic=True)}),
    "sin": ("sin(x)", lambda: {"x": _wide(-1e5, 1e5, 4)}),
    "cos": ("cos(x)", lambda: {"x": _wide(-1e5, 1e5, 5)}),
    "sin small": ("sin(x)", lambda: {"x": _wide(-7.0, 7.0, 6)}),
    "cos small": ("cos(x)", lambda: {"x": _wide(-7.0, 7.0, 7)}),
    "floor": ("floor(x)", lambda: {"x": _wide(-1e3, 1e3, 8)}),
    "ceil": ("ceil(x)", lambda: {"x": _wide(-1e3, 1e3, 9)}),
    "round": ("round(x)", lambda: {"x": torch.round(_wide(-1e3, 1e3, 10) * 2) / 2 + _wide(-1e-3, 1e-3, 11)}),
    "sign": ("sign(x)", lambda: {"x": _wide(-3.0, 3.0, 12)}),
    "lerp": ("lerp(x, y, t)", lambda: {"x": _wide(-1e4, 1e4, 13), "y": _wide(-1e4, 1e4, 14), "t": _wide(-2.0, 3.0, 15)}),
    "step": ("step(y, x)", lambda: {"x": _wide(-3.0, 3.0, 16), "y": _wide(-3.0, 3.0, 17)}),
    "xor": ("xor(x > 0.0, y > 0.0)", lambda: {"x": _wide(-3.0, 3.0, 18), "y": _wide(-3.0, 3.0, 19)}),
    "floor int": ("floor(i)", lambda: {"i": torch.randint(-(2**40), 2**40, (PROBES,), generator=torch.Generator().manual_seed(20))}),
    "sign int": ("sign(i)", lambda: {"i": torch.randint(-5, 5, (PROBES,), generator=torch.Generator().manual_seed(21))}),
}


def test_the_row_cases_cover_every_new_function() -> None:
    assert {case.split()[0] for case in ROW_CASES} == set(NEW)


def _values(expression: str, device: torch.device):
    """The batched value of ``expression``, whatever rows it marks: the special values are
    outside the domain (a non-finite result marks its row), but the kernel must still be
    row-pure on them."""
    ast = ExpressionParser().parse(expression)

    def run(columns: dict[str, torch.Tensor]) -> torch.Tensor:
        worlds = next(iter(columns.values())).shape[0]
        context = expression_context(Frame(worlds, ()), bars={}, vfs=columns, temporal={}, device=device)
        result = Evaluator(context.frame, context).evaluate(ast)
        assert isinstance(result.value, torch.Tensor)
        return context.frame.settle(result.value, result.rank)

    run.__name__ = expression
    return run


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", sorted(ROW_CASES))
def test_a_rows_result_does_not_depend_on_its_batch(case, device) -> None:
    expression, columns = ROW_CASES[case]
    failures = batch_variant_rows(_values(expression, device), columns(), device=device)
    assert not failures, f"{len(failures)} batch-variant rows, first: {failures[:3]}"


@pytest.mark.parametrize("device", DEVICES)
def test_the_exact_functions_agree_across_devices(device) -> None:
    """Rounding, ``sign``, ``lerp``, ``step`` and ``xor`` are exact, so a device gives CPU's bits.

    A NaN's payload is the device's own (CUDA's quiet NaN is ``0x7fffffff``), so two NaNs count
    as equal. Cross-device last-ulp equality is not claimed for ``exp``, ``log``, ``sin`` and ``cos``.
    """
    for case in ("floor", "ceil", "round", "sign", "lerp", "step", "xor", "floor int", "sign int"):
        expression, make = ROW_CASES[case]
        columns = make()
        on = {name: column.to(device) for name, column in columns.items()}
        result, expected = _values(expression, device)(on).cpu(), _values(expression, CPU)(columns)
        assert result.dtype == expected.dtype
        nan = result.isnan() & expected.isnan() if result.is_floating_point() else torch.zeros_like(result, dtype=torch.bool)
        assert bool(((_bits(result) == _bits(expected)) | nan).all()), case


# --- Overflow: a computed non-finite float is outside the domain ---------------------------

#: Expressions over finite reads whose float result is not finite on the row where ``x`` is 1e30.
OVERFLOWS = {
    "x * x": "product overflow",
    "x * x - x * x": "inf - inf",
    "1.0 / (x - 1e30)": "division by zero",
    "x % (x - 1e30)": "float remainder by zero",
    "(x * 10.0) ** 2.0": "power overflow",
    "-(x * x)": "negated overflow",
    "x * 1e30 + 1.0": "sum overflow",
    "sum(x * 2e8, x * 2e8)": "a function's own overflow",
    "lerp(0.0, x, 1e10)": "a new function's own overflow",
    "phase_sin(x * 1e9, 24.0)": "a function's overflowed intermediate",
}


def _overflow_column() -> torch.Tensor:
    return torch.tensor([1.0, 1e30, 2.0, 1e30])


@pytest.mark.parametrize("expression", sorted(OVERFLOWS))
def test_a_non_finite_result_raises_on_a_live_row_naming_the_site_and_world(expression) -> None:
    with pytest.raises(ExpressionDomainError) as caught:
        _settle(expression, _overflow_column(), live=torch.tensor([True, True, True, False]))
    assert caught.value.site == "drive term 'probe'"
    assert caught.value.worlds == (1,)


@pytest.mark.parametrize("expression", sorted(OVERFLOWS))
def test_a_non_finite_result_is_silent_on_a_dead_row_and_selected_away(expression) -> None:
    x = _overflow_column()
    _settle(expression, x, live=torch.tensor([True, False, True, False]))
    selected = _settle(f"where(x < 1e20, {expression}, 0.0)", x, live=torch.ones(WORLDS, dtype=torch.bool))
    assert selected[[1, 3]].tolist() == [0.0, 0.0]
    _settle(f"if x < 1e20 then {expression} else 0.0", x, live=torch.ones(WORLDS, dtype=torch.bool))


@pytest.mark.parametrize("literal", ["1e39", "-3.5e38", "1e400"])
def test_a_float_literal_outside_float32_refuses(literal) -> None:
    with pytest.raises(TypeCheckError, match="outside the float32 range"):
        _type(f"x + {literal}")
    assert _type("x + 3.4e38") == "float"


def test_finite_arithmetic_is_unmarked() -> None:
    every = torch.ones(3, dtype=torch.bool)
    x = torch.tensor([3.0e38, -3.0e38, 1e-45])
    _settle("x * 1.0 + 0.0 - x / 2.0", x, live=every)
    _settle("1e-30 * 1e-30 + x * 0.5", x, live=every)  # underflow to zero is finite


INT64_MAX, INT64_MIN = 2**63 - 1, -(2**63)


@pytest.mark.parametrize("literal", [INT64_MAX + 1, INT64_MIN - 1])
def test_integer_literals_outside_int64_refuse_even_in_an_empty_fallback(literal: int) -> None:
    with pytest.raises(TypeCheckError, match="outside the int64 range"):
        _type(f"sum_over(i, where: true, empty: {literal})")


@pytest.mark.parametrize("device", DEVICES)
def test_minimum_int64_literal_can_be_used_or_skipped_in_a_reduction(device: torch.device) -> None:
    text = f"sum_over(i, where: i > 0, empty: {INT64_MIN})"
    assert _type(text) == "int"
    assert evaluate_rows(text, {"i": torch.tensor([2, -1])}, device=device).tolist() == [2, INT64_MIN]


def test_integer_arithmetic_beyond_int64_marks_its_row_instead_of_wrapping() -> None:
    """Integers are exact in int64; a result past it is outside the domain, never wrapped."""
    value, marked = evaluate_marked_rows("i * 4", {"i": torch.tensor([2**62, 1])}, device=CPU)
    assert value.tolist()[1] == 4 and marked.tolist() == [True, False]


def _settle_history(expression: str, live: torch.Tensor, current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    history = TemporalHistory({"vfs.i": 4}, CPU)
    history.seed({"i": previous})
    context = expression_context(Frame(live.shape[0], ()), bars={}, vfs={"i": current}, temporal={}, history=history)
    return Evaluator(context.frame, context).settled_live(ExpressionParser().parse(expression), site="drive term 'probe'", live=live)


#: Each integer operation, and each int-valued function that does integer arithmetic, with
#: (i, j) columns whose world 1 and world 3 leave int64 and whose worlds 0 and 2 stay inside.
INT_OVERFLOWS = {
    "i + j": ([1, INT64_MAX, 5, INT64_MIN], [2, 1, -7, -1]),
    "i - j": ([1, INT64_MIN, 5, INT64_MAX], [2, 1, -7, -1]),
    "i * j": ([3, 2**62, -5, INT64_MIN], [4, 2, 7, -1]),
    "-i": ([3, INT64_MIN, -5, INT64_MIN], [0, 0, 0, 0]),
    "abs(i)": ([3, INT64_MIN, -5, INT64_MIN], [0, 0, 0, 0]),
    "masked_add(i, j, true)": ([1, INT64_MAX, 5, INT64_MIN], [2, 1, -7, -1]),
    "i + j * 2": ([1, 0, 5, 0], [2, 2**62, -7, -(2**62) - 1]),
}


@pytest.mark.parametrize("expression", sorted(INT_OVERFLOWS))
def test_an_int_result_beyond_int64_raises_on_a_live_row_naming_the_site_and_world(expression) -> None:
    i, j = (torch.tensor(column) for column in INT_OVERFLOWS[expression])
    with pytest.raises(ExpressionDomainError) as caught:
        _settle_ints(expression, torch.tensor([True, True, True, False]), i=i, j=j)
    assert caught.value.site == "drive term 'probe'"
    assert caught.value.worlds == (1,)


@pytest.mark.parametrize("expression", sorted(INT_OVERFLOWS))
def test_an_int_result_beyond_int64_is_silent_on_a_dead_row_and_selected_away(expression) -> None:
    i, j = (torch.tensor(column) for column in INT_OVERFLOWS[expression])
    _settle_ints(expression, torch.tensor([True, False, True, False]), i=i, j=j)
    _, marked = evaluate_marked_rows(expression, {"i": i, "j": j}, device=CPU)
    assert marked.tolist() == [False, True, False, True]
    every = torch.ones(4, dtype=torch.bool)
    picked = _settle_ints(f"if i == 1 or i == 3 or i == -5 or i == 5 then {expression} else 0", every, i=i, j=j)
    assert picked.dtype == torch.int64 and picked.tolist()[1::2] == [0, 0]


def test_int_delta_beyond_int64_marks_its_row() -> None:
    current, previous = torch.tensor([5, INT64_MIN, 0]), torch.tensor([2, 1, INT64_MIN])
    with pytest.raises(ExpressionDomainError) as caught:
        _settle_history("delta(i)", torch.ones(3, dtype=torch.bool), current, previous)
    assert caught.value.worlds == (1, 2)
    assert _settle_history("delta(i)", torch.tensor([True, False, False]), current, previous).tolist()[0] == 3


def test_masked_add_marks_an_int_overflow_only_where_its_mask_selects() -> None:
    i, j = torch.tensor([INT64_MAX, INT64_MAX]), torch.tensor([1, 1])
    value, marked = evaluate_marked_rows("masked_add(i, j, i > j * 2 and j < 0)", {"i": i, "j": j}, device=CPU)
    assert value.tolist() == [INT64_MAX, INT64_MAX] and marked.tolist() == [False, False]


@pytest.mark.parametrize("device", DEVICES)
def test_int_arithmetic_is_exact_on_the_int64_boundary_and_marks_just_past_it(device) -> None:
    """``max - 1 + 1`` is exact; ``max + 1``, ``min - 1``, ``-min`` and ``min * -1`` are marked."""
    cases = {
        "i + j": [(INT64_MAX - 1, 1, INT64_MAX), (INT64_MAX, 1, None), (INT64_MIN, -1, None), (INT64_MIN, 1, INT64_MIN + 1)],
        "i - j": [(INT64_MIN + 1, 1, INT64_MIN), (INT64_MIN, 1, None), (-1, INT64_MIN, INT64_MAX), (0, INT64_MIN, None)],
        "i * j": [(INT64_MIN, 1, INT64_MIN), (INT64_MIN, -1, None), (-1, INT64_MIN, None), (3037000499, 3037000499, 3037000499**2)],
        "-i": [(INT64_MAX, 0, -INT64_MAX), (INT64_MIN + 1, 0, INT64_MAX), (INT64_MIN, 0, None), (0, 0, 0)],
    }
    cases["i * j"] += [(3037000500, 3037000500, None), (-(2**32), 2**31, INT64_MIN), (2**32, 2**31, None)]
    for expression, rows in cases.items():
        i, j = torch.tensor([row[0] for row in rows]), torch.tensor([row[1] for row in rows])
        value, marked = evaluate_marked_rows(expression, {"i": i, "j": j}, device=device)
        assert value.dtype == torch.int64, expression
        assert marked.cpu().tolist() == [row[2] is None for row in rows], expression
        exact = [(v, row[2]) for v, row in zip(value.cpu().tolist(), rows, strict=True) if row[2] is not None]
        assert all(v == expected for v, expected in exact), (expression, exact)


def test_product_and_sum_of_ints_are_float_and_mark_a_float32_overflow() -> None:
    """``sum`` and ``product`` return float32 for every argument type, so an int product past
    float32 is a non-finite float and marks its row; one past int64 but inside float32 is not."""
    i = torch.tensor([10**13, 2, 2**40])
    value, marked = evaluate_marked_rows("product(i, i, i)", {"i": i}, device=CPU)
    assert value.dtype == torch.float32 and marked.tolist() == [True, False, False]
    with pytest.raises(ExpressionDomainError) as caught:
        _settle_ints("product(i, i, i)", torch.ones(3, dtype=torch.bool), i=i)
    assert caught.value.worlds == (0,)
    assert _settle_ints("product(i, i, i)", torch.tensor([False, True, True]), i=i).tolist()[1] == 8.0


def test_float_arithmetic_is_unchanged_by_the_int_domain() -> None:
    every = torch.ones(2, dtype=torch.bool)
    x = torch.tensor([9.0e18, -9.0e18])
    _assert_same(_settle("x + 9.0e18", x, live=every), x + torch.tensor(9.0e18))
    _assert_same(_settle("-x * 2.0", x, live=every), -x * 2.0)


# --- Integer power: exact, or outside the domain -------------------------------------------


def _settle_ints(expression: str, live: torch.Tensor, **columns: torch.Tensor) -> torch.Tensor:
    context = expression_context(Frame(live.shape[0], ()), bars={}, vfs=columns, temporal={})
    return Evaluator(context.frame, context).settled_live(ExpressionParser().parse(expression), site="drive term 'probe'", live=live)


#: (base, exponent) pairs whose exact power lies outside int64, or has no integer value.
INT_POWER_OUTSIDE = [(2, -1), (0, -1), (1, -5), (2, 63), (2, 70), (-2, 64), (3037000500, 2), (-3037000500, 2), (2097152, 3), (-2097153, 3)]
#: Pairs on and inside the int64 boundary, with the special bases at huge exponents.
INT_POWER_INSIDE = [(3, 4), (2, 62), (-2, 63), (3037000499, 2), (-3037000499, 2), (2097151, 3), (-2097152, 3), (0, 0), (5, 0), (7, 1)]
INT_POWER_INSIDE += [(-(2**63), 1), (2**63 - 1, 1), (-1, 10**18), (-1, 10**18 + 1), (0, 10**18), (1, 10**18), (-3, 39)]


@pytest.mark.parametrize("expression", ["2 ** -1", "2 ** (0 - 1)", "i ** j", "2 ** (i - 3)", "2 ** 70", "2 ** (count_where(i > 5) - 1)"])
def test_an_int_power_outside_int64_raises_on_a_live_row_naming_the_site_and_world(expression) -> None:
    """``int ** int`` has no integer value for a negative exponent and none in int64 past its
    range: the row is marked like ``int % 0`` and raises where it is live."""
    i, j = torch.tensor([2, 2, 2, 2]), torch.tensor([3, -1, 2, -1])
    live = torch.tensor([True, True, False, False])
    with pytest.raises(ExpressionDomainError) as caught:
        _settle_ints(expression, live, i=i, j=j)
    assert caught.value.site == "drive term 'probe'"
    expected = (1,) if expression == "i ** j" else (0, 1)
    assert caught.value.worlds == expected
    assert "drive term 'probe'" in str(caught.value)


def test_an_int_power_outside_its_domain_is_silent_on_a_dead_row_and_selected_away() -> None:
    i, j = torch.tensor([2, 2, 3, 2]), torch.tensor([3, -1, 4, 70])
    assert _settle_ints("i ** j", torch.tensor([True, False, True, False]), i=i, j=j)[[0, 2]].tolist() == [8, 81]
    every = torch.ones(4, dtype=torch.bool)
    selected = _settle_ints("where(j >= 0 and j < 63, i ** j, 0)", every, i=i, j=j)
    assert selected.tolist() == [8, 0, 81, 0] and selected.dtype == torch.int64
    assert _settle_ints("if j < 0 then 0 else i ** j", torch.tensor([True, True, True, False]), i=i, j=j).tolist()[:3] == [8, 0, 81]


@pytest.mark.parametrize("device", DEVICES)
def test_int_power_is_exact_in_int64_and_marks_exactly_the_rows_outside(device) -> None:
    """Checked against Python's exact ``int ** int`` on and around every int64 boundary."""
    pairs = INT_POWER_OUTSIDE + INT_POWER_INSIDE
    i, j = torch.tensor([b for b, _ in pairs]), torch.tensor([e for _, e in pairs])
    value, marked = evaluate_marked_rows("i ** j", {"i": i, "j": j}, device=device)
    assert value.dtype == torch.int64
    assert marked.cpu().tolist() == [True] * len(INT_POWER_OUTSIDE) + [False] * len(INT_POWER_INSIDE)
    inside = value.cpu().tolist()[len(INT_POWER_OUTSIDE) :]
    exact = [b**e if e < 64 else (b ** (2 + e % 2) if b else 0) for b, e in INT_POWER_INSIDE]
    assert inside == exact


def test_an_in_range_int_power_stays_an_exact_int() -> None:
    every = torch.ones(2, dtype=torch.bool)
    result = _settle_ints("3 ** 4", every, i=torch.tensor([0, 0]))
    assert result.dtype == torch.int64 and result.tolist() == [81, 81]
    assert _type("i ** 2") == "int"
    result = _settle_ints("i ** 2 ** 3", every, i=torch.tensor([3, -2]))
    assert result.dtype == torch.int64 and result.tolist() == [6561, 256]


def test_a_float_power_is_unchanged_by_the_int_domain() -> None:
    """A float operand makes ``**`` the float power: a negative exponent is its reciprocal."""
    every = torch.ones(3, dtype=torch.bool)
    x = torch.tensor([2.0, 4.0, -2.0])
    assert _type("2 ** -1.0") == "float"
    for expression, expected in (("2 ** -1.0", [0.5] * 3), ("x ** -1", [0.5, 0.25, -0.5]), ("x ** 2", [4.0, 16.0, 4.0])):
        result = _settle(expression, x, live=every)
        assert result.dtype == torch.float32 and result.tolist() == expected, expression


#: Every way a pack's expression can hand a new function a non-finite argument from finite
#: declared reads: an operator or another function that overflows. Each is marked where it
#: is made, so the function never sees an unmarked one ("total on finite input").
FEEDERS = ["x * x", "x * x - x * x", "1.0 / (x - 1e30)", "sum(x * 2e8, x * 2e8)", "exp(x)", "lerp(0.0, x, 1e10)"]


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("feeder", FEEDERS)
def test_a_new_function_never_reads_an_unmarked_non_finite_argument(name, feeder) -> None:
    template = {"lerp": "lerp({a}, 1.0, 0.5)", "step": "step(0.0, {a})", "xor": "xor({a} > 0.0, true)"}.get(name, f"{name}({{a}})")
    with pytest.raises(ExpressionDomainError) as caught:
        _settle(template.format(a=feeder), _overflow_column(), live=torch.ones(WORLDS, dtype=torch.bool))
    assert {1, 3} <= set(caught.value.worlds)  # a partial function may mark more rows of its own
