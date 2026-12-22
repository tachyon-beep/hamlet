import pytest
import torch

from tests.test_townlet.helpers.expression import expression_context
from townlet.world.expression.ast_nodes import Constant, FunctionCall
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import FUNCTION_SPECS
from townlet.world.expression.parser import ExpressionParser
from townlet.world.expression.type_checker import TypeChecker, TypeCheckError


def _eval(func: str, *consts: float | bool) -> torch.Tensor:
    args = [Constant(value=v) for v in consts]
    node = FunctionCall(function_name=func, arguments=tuple(args))
    context = expression_context(Frame(1, ()), bars={}, vfs={}, temporal={})
    return Evaluator(context.frame, context).settled(node)


def _eval_expr(expr: str, vfs: dict[str, torch.Tensor], *, day_length: int | None = None) -> torch.Tensor:
    ast = ExpressionParser().parse(expr)
    context = expression_context(
        Frame(next(iter(vfs.values())).shape[0], ()),
        bars={},
        vfs=vfs,
        day_length=day_length,
        temporal={},
        device=torch.device("cpu"),
    )
    return Evaluator(context.frame, context).settled(ast)


def test_numeric_functions_produce_float():
    assert torch.allclose(_eval("sigmoid", 0.0), torch.tensor(0.5))
    assert torch.allclose(_eval("tanh", 0.0), torch.tensor(0.0))
    assert torch.allclose(_eval("smoothstep", 0.0, 1.0, 0.5), torch.tensor(0.5), atol=1e-6)
    assert torch.allclose(_eval("clamp01", 2.0), torch.tensor(1.0))
    assert torch.allclose(_eval("mean", 1.0, 3.0), torch.tensor(2.0))
    assert torch.allclose(_eval("variance", 1.0, 3.0), torch.tensor(1.0))
    assert torch.allclose(_eval("sum", 1.0, 2.0, 3.0), torch.tensor(6.0))
    assert torch.allclose(_eval("product", 2.0, 3.0), torch.tensor(6.0))
    assert torch.allclose(_eval("min_all", 2.0, -1.0), torch.tensor(-1.0))
    assert torch.allclose(_eval("max_all", 2.0, -1.0), torch.tensor(2.0))


def test_normalize_and_arg_functions():
    norm = _eval_expr("normalize(v)", {"v": torch.tensor([[3.0, 4.0], [0.0, 0.0]])})
    assert torch.allclose(norm, torch.tensor([[0.6, 0.8], [0.0, 0.0]]))

    assert _eval("argmin", 3.0, 1.0, 2.0).item() == 1
    assert _eval("argmax", 3.0, 1.0, 2.0).item() == 0


def test_count_where_and_threshold():
    count = _eval("count_where", True, False, True)
    assert count.item() == 2

    thr_low = _eval("threshold", 0.1, 0.15, 0.25)
    thr_high = _eval("threshold", 0.3, 0.15, 0.25)
    assert thr_low.item() is False
    assert thr_high.item() is True


def test_typechecker_unknown_function_raises():
    tc = TypeChecker(schema={"x": "float"})
    bad_call = FunctionCall(function_name="not_a_function", arguments=(Constant(value=1.0),))
    try:
        tc.visit_function_call(bad_call)
        assert False, "expected TypeCheckError"
    except TypeCheckError:
        pass


def test_typechecker_validates_signatures():
    tc = TypeChecker(schema={"x": "float", "y": "bool"})
    ok_call = FunctionCall(function_name="sigmoid", arguments=(Constant(value=1.0),))
    assert tc.visit_function_call(ok_call) == "float"

    bad = FunctionCall(function_name="count_where", arguments=(Constant(value=1.0),))
    try:
        tc.visit_function_call(bad)
        assert False, "expected TypeCheckError for non-bool arg"
    except TypeCheckError:
        pass


def test_registry_has_do_now_functions():
    expected = {
        "sigmoid",
        "tanh",
        "smoothstep",
        "clamp01",
        "mean",
        "variance",
        "sum",
        "product",
        "normalize",
        "min_all",
        "max_all",
        "count_where",
        "argmin",
        "argmax",
        "normal_dist",
        "uniform",
        "threshold",
    }
    assert expected.issubset(set(FUNCTION_SPECS.keys()))


def test_registry_has_vtc_recommended_operator_catalogue():
    expected = {
        "all",
        "any",
        "where",
        "masked_add",
        "masked_set",
        "gather",
        "scatter",
        "one_hot",
        "distance",
        "manhattan_distance",
        "within_radius",
        "nearest",
        "time_in_window",
        "phase_sin",
        "phase_cos",
    }
    assert expected.issubset(set(FUNCTION_SPECS.keys()))


def test_mask_tensor_operator_catalogue_evaluates_with_parser():
    vfs = {
        "value": torch.tensor([1.0, 2.0, 3.0]),
        "mask": torch.tensor([True, False, True]),
        "idx": torch.tensor([2, 0, 1]),
        # Two worlds' vectors: gather/scatter index each world's element axis, never the batch.
        "rows": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]),
        "base": torch.zeros(3, 3),
        "updates": torch.tensor([9.0, 8.0, 7.0]),
    }

    assert torch.allclose(_eval_expr("where(mask, value + 1.0, value - 1.0)", vfs), torch.tensor([2.0, 1.0, 4.0]))
    assert torch.allclose(_eval_expr("masked_add(value, 0.5, mask)", vfs), torch.tensor([1.5, 2.0, 3.5]))
    assert torch.allclose(_eval_expr("masked_set(value, 0.0, mask)", vfs), torch.tensor([0.0, 2.0, 0.0]))
    assert torch.equal(_eval_expr("all(mask, value > 0.0)", vfs), torch.tensor([True, False, True]))
    assert torch.equal(_eval_expr("any(mask, value < 2.0)", vfs), torch.tensor([True, False, True]))
    assert torch.allclose(_eval_expr("gather(rows, idx)", vfs), torch.tensor([3.0, 4.0, 8.0]))
    assert torch.allclose(_eval_expr("scatter(base, idx, updates)", vfs), torch.tensor([[0.0, 0.0, 9.0], [8.0, 0.0, 0.0], [0.0, 7.0, 0.0]]))
    assert torch.equal(
        _eval_expr("one_hot(idx, 3)", vfs),
        torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    )


def test_spatial_operator_catalogue_evaluates_batched_positions():
    vfs = {
        "positions": torch.tensor([[0.0, 0.0], [3.0, 4.0]]),
        "targets": torch.tensor([[0.0, 4.0], [0.0, 0.0]]),
        # tensor2d candidates, per world: [batch, K, D]
        "candidates": torch.tensor([[0.0, 1.0], [2.0, 2.0], [10.0, 10.0]]).expand(2, 3, 2).clone(),
    }

    assert torch.allclose(_eval_expr("distance(positions, targets)", vfs), torch.tensor([4.0, 5.0]))
    assert torch.allclose(_eval_expr("manhattan_distance(positions, targets)", vfs), torch.tensor([4.0, 7.0]))
    assert torch.equal(_eval_expr("within_radius(positions, targets, 4.5)", vfs), torch.tensor([True, False]))
    assert torch.equal(_eval_expr("nearest(positions, candidates)", vfs), torch.tensor([0, 1]))


def test_temporal_operator_catalogue_evaluates_windows_and_phases():
    vfs = {
        "time": torch.tensor([22.0, 10.0]),
        "phase": torch.tensor([6.0, 12.0]),
        "started": torch.tensor([5, 10]),
        "now": torch.tensor([8, 12]),
    }

    assert torch.equal(_eval_expr("time_in_window(time, 21, 6)", vfs, day_length=24), torch.tensor([True, False]))
    assert torch.equal(_eval_expr("time_in_window(time, 9, 17)", vfs, day_length=24), torch.tensor([False, True]))
    assert torch.allclose(_eval_expr("phase_sin(phase, 24)", vfs), torch.tensor([1.0, 0.0]), atol=1e-6)
    assert torch.allclose(_eval_expr("phase_cos(phase, 24)", vfs), torch.tensor([0.0, -1.0]), atol=1e-6)


def test_time_in_window_reads_the_day_length_wrapping_past_its_end():
    """Normal, end-past-the-period and whole-period windows, on a 24 and a 10 period."""
    hours = torch.tensor([10.0, 19.0, 20.0, 26.0, 29.0, 0.0, 23.0])
    vfs = {"t": hours}
    assert _eval_expr("time_in_window(t, 9, 18)", vfs, day_length=24).tolist() == [True, False, False, False, False, False, False]
    assert _eval_expr("time_in_window(t, 18, 28)", vfs, day_length=24).tolist() == [False, True, True, True, False, True, True]
    assert _eval_expr("time_in_window(t, 0, 24)", vfs, day_length=24).tolist() == [True] * 7
    # The same hours on a 10-tick period: 10 -> 0, 19 -> 9, 20 -> 0, 26 -> 6, 29 -> 9, 0, 23 -> 3.
    assert _eval_expr("time_in_window(t, 8, 2)", vfs, day_length=10).tolist() == [True, True, True, False, True, True, False]


def test_typechecker_accepts_vtc_recommended_operator_signatures():
    parser = ExpressionParser()
    checker = TypeChecker(
        schema={
            "flag": "bool",
            "value": "float",
            "time": "float",
            "position": "vec2f",
            "target": "vec2f",
            "candidates": "tensor2d",
            "idx": "int",
        }
    )

    assert checker.check(parser.parse("where(flag, value, 0.0)")) == "float"
    assert checker.check(parser.parse("masked_add(value, 1.0, flag)")) == "float"
    assert checker.check(parser.parse("one_hot(idx, 3)")) == "vecNf"
    assert checker.check(parser.parse("nearest(position, candidates)")) == "int"
    assert checker.check(parser.parse("distance(position, target)")) == "float"
    assert checker.check(parser.parse("within_radius(position, target, 1.5)")) == "bool"
    assert checker.check(parser.parse("time_in_window(time, 9, 17)")) == "bool"


@pytest.mark.parametrize("day_length", [None, 0, -1])
def test_a_window_needs_a_live_clock_even_with_literal_bounds(day_length):
    with pytest.raises(RuntimeError, match="day_length"):
        _eval_expr("time_in_window(t, 1, 3)", {"t": torch.tensor([1])}, day_length=day_length)


def test_integer_clock_preserves_fractional_window_edges():
    times = {"t": torch.tensor([-1, 0, 1, 2, 3, 4, 5, 6])}
    assert _eval_expr("time_in_window(t, 3.5, 1.5)", times, day_length=5).tolist() == [True, True, True, False, False, True, True, True]


def test_long_integer_clock_wraps_before_comparing_fractional_boundaries():
    # Float32 loses individual tick increments above 2**24.
    times = {"t": torch.tensor([2**24, 2**24 + 1, 2**24 + 2])}
    assert _eval_expr("time_in_window(t, 6.5, 7.5)", times, day_length=10).tolist() == [False, True, False]


def test_time_in_window_refuses_an_explicit_period():
    with pytest.raises(TypeCheckError, match="time_in_window.*3"):
        TypeChecker({"t": "int"}).check(ExpressionParser().parse("time_in_window(t, 0, 1, 24)"))


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"))]
)
@pytest.mark.parametrize(
    "text, expected",
    [
        ("time_in_window(16777217, 16777216.0, 16777217)", False),
        ("time_in_window(16777217, 16777217, 16777218.0)", True),
        ("time_in_window(16777216, 16777217, 16777218.0)", False),
        ("time_in_window(16777216, 16777216.0, 16777217)", True),
        ("time_in_window(16777217, 16777218, 16777216.0)", False),
    ],
)
def test_mixed_clock_endpoints_keep_distinct_ticks_over_a_long_day(device, text, expected):
    context = expression_context(Frame(1, ()), bars={}, vfs={}, temporal={}, day_length=20000000, device=torch.device(device))
    assert Evaluator(context.frame, context).settled(ExpressionParser().parse(text)).tolist() == [expected]


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"))]
)
@pytest.mark.parametrize(
    "period, start, end, times, expected",
    [
        (24, 1.0, 33554448.0, [0, 1, 3, 23], [False, True, True, True]),
        (24, 33554448.0, 1.0, [0, 1, 3, 23], [True, False, False, False]),
        (86400, -0.002, -0.001, [0, 1, 86399], [False, False, False]),
        (2**24, -0.25, -0.125, [-0.25, -0.2, -0.125, 0.0], [True, True, False, False]),
        (24, -2e-20, -1e-20, [-2e-20, -1e-20, 0.0, 1.0], [True, False, False, False]),
        (24, -0.5, 0.5, [-0.5, 0.0, 0.5, 23.5], [True, True, False, True]),
        (24, 0.5, -0.5, [0, 1, 23, 24], [False, True, True, False]),
        (24, 0.125, 33554448.0, [0, 1, 23, 24], [False, True, True, False]),
        (1, 0.5 - 2**-25, -0.5, [0, 1, 2], [False, False, False]),
        (3, 0.5 - 2**-25, 7504131.5, [0, 1, 2], [False, False, False]),
    ],
)
def test_wrapping_float_clock_does_not_collapse_distinct_endpoints(device, period, start, end, times, expected):
    inputs = {
        key: torch.tensor(value, device=device) for key, value in {"t": times, "a": [start] * len(times), "b": [end] * len(times)}.items()
    }
    context = expression_context(Frame(len(times), ()), bars={}, vfs=inputs, temporal={}, device=torch.device(device), day_length=period)
    result = Evaluator(context.frame, context).settled(ExpressionParser().parse("time_in_window(t, a, b)"))
    assert result.tolist() == expected


def test_decimal_literals_a_whole_day_apart_cover_the_whole_day():
    times = {"t": torch.tensor([0, 1, 9, 23, 24])}
    assert _eval_expr("time_in_window(t, 0.1, 24.1)", times, day_length=24).tolist() == [True] * 5
    assert _eval_expr("time_in_window(t, -0.1, 23.9)", times, day_length=24).tolist() == [True] * 5
    assert _eval_expr("time_in_window(t, 24.1, -23.9)", times, day_length=24).tolist() == [True] * 5
    assert _eval_expr("time_in_window(t, 0.4999999701976776, -0.5)", times, day_length=1).tolist() == [False] * 5
    assert _eval_expr("time_in_window(t, 1.0, 16777217.0)", times, day_length=2**24).tolist() == [True] * 5
    assert _eval_expr("time_in_window(t, 1, 16777217.0)", times, day_length=2**24).tolist() == [True] * 5
    assert _eval_expr("time_in_window(t, 16777217.0, 1)", times, day_length=2**24).tolist() == [True] * 5
    assert _eval_expr("time_in_window(t, 0.1234567890123456, 24.1234567890123456)", times, day_length=24).tolist() == [True] * 5
    assert _eval_expr("time_in_window(t, (-1.25e-1), (23.875))", times, day_length=24).tolist() == [True] * 5
    assert _eval_expr("time_in_window(t, 0.1234567890123456, 24.1234567890123457)", times, day_length=24).tolist() == [False] * 5


def test_very_long_integer_clock_keeps_distinct_ticks_at_a_floating_lower_bound():
    times = {"t": torch.tensor([2**53, 2**53 + 1])}
    text = "time_in_window(t, 9007199254740992.0, 9007199254740993)"
    assert _eval_expr(text, times, day_length=10**16).tolist() == [True, False]


@pytest.mark.parametrize("day_length", [2**24 + 1, 20000000, 10**16, 2**63 - 1])
def test_negative_float_boundaries_wrap_against_the_exact_integer_day_length(day_length):
    ticks = {"t": torch.tensor([0, 1, day_length - 3, day_length - 2, day_length - 1])}
    assert _eval_expr("time_in_window(t, 0.0, -1.0)", ticks, day_length=day_length).tolist() == [True, True, True, True, False]
    assert _eval_expr("time_in_window(t, -1.0, 1.0)", ticks, day_length=day_length).tolist() == [True, False, False, False, True]
    assert _eval_expr("time_in_window(t, -1.5, 0)", ticks, day_length=day_length).tolist() == [False, False, False, False, True]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("time_in_window(16777216.0, 0, 1)", False),
        ("time_in_window(-1.0, 16777216, 0)", True),
    ],
)
def test_float_clock_reads_do_not_truncate_the_day_length(text, expected):
    assert _eval_expr(text, {"t": torch.tensor([0])}, day_length=2**24 + 1).tolist() == [expected]


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"))]
)
@pytest.mark.parametrize("period", [2**53 + 1, 2**60 - 63, 2**60 + 67, 2**63 - 1])
def test_float32_times_beyond_int64_wrap_exactly_even_when_the_day_is_not_representable_in_double(device, period):
    magnitudes = [2**63, 2**64, 2**100, (2**24 - 1) * 2**104]
    times = torch.tensor(magnitudes + [-x for x in magnitudes], dtype=torch.float32)
    starts = torch.tensor([int(x) % period for x in times.tolist()])
    inputs = {key: value.to(device) for key, value in {"t": times, "start": starts, "end": starts + 1}.items()}
    context = expression_context(Frame(times.numel(), ()), bars={}, vfs=inputs, temporal={}, device=torch.device(device), day_length=period)
    result = Evaluator(context.frame, context).settled(ExpressionParser().parse("time_in_window(t, start, end)"))
    assert result.tolist() == [True] * times.numel()


@pytest.mark.parametrize("op", ["==", "!=", "<", ">", "<=", ">="])
def test_integer_clock_comparison_preserves_adjacent_ticks_on_either_side(op):
    import operator

    compare = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge}[op]
    ticks = [-(2**63), -(2**53) + 1, -1, 0, 1, 2**24 + 1, 2**53 + 1, 2**63 - 1]
    thresholds = [-(2**64), -(2**53), -0.25, 0.0, 0.75, 2**24, 2**53, 2**63]
    readings = {"t": torch.tensor(ticks), "edge": torch.tensor(thresholds, dtype=torch.float32)}
    assert _eval_expr(f"t {op} edge", readings).tolist() == [compare(t, v) for t, v in zip(ticks, thresholds, strict=True)]
    assert _eval_expr(f"edge {op} t", readings).tolist() == [compare(v, t) for t, v in zip(ticks, thresholds, strict=True)]


def test_integer_clock_reduces_before_converting_a_fractional_phase():
    ticks = [2**24 + 1, 2**53 + 1, 2**63 - 1]
    readings = {"t": torch.tensor(ticks)}
    assert _eval_expr("t % 2.0", readings).tolist() == [1.0, 1.0, 1.0]
    assert _eval_expr("phase_cos(t, 2.0)", readings).tolist() == pytest.approx([-1.0] * 3)
    assert _eval_expr("phase_cos(t, 2)", readings).tolist() == pytest.approx([-1.0] * 3)
