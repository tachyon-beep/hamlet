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


def _eval_expr(expr: str, vfs: dict[str, torch.Tensor]) -> torch.Tensor:
    ast = ExpressionParser().parse(expr)
    context = expression_context(
        Frame(next(iter(vfs.values())).shape[0], ()),
        bars={},
        vfs=vfs,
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

    assert torch.equal(_eval_expr("time_in_window(time, 21, 6, 24)", vfs), torch.tensor([True, False]))
    assert torch.equal(_eval_expr("time_in_window(time, 9, 17, 24)", vfs), torch.tensor([False, True]))
    assert torch.allclose(_eval_expr("phase_sin(phase, 24)", vfs), torch.tensor([1.0, 0.0]), atol=1e-6)
    assert torch.allclose(_eval_expr("phase_cos(phase, 24)", vfs), torch.tensor([0.0, -1.0]), atol=1e-6)


def test_time_in_window_reads_its_period_wrapping_past_its_end():
    """Normal, end-past-the-period and whole-period windows, on a 24 and a 10 period."""
    hours = torch.tensor([10.0, 19.0, 20.0, 26.0, 29.0, 0.0, 23.0])
    vfs = {"t": hours}
    assert _eval_expr("time_in_window(t, 9, 18, 24)", vfs).tolist() == [True, False, False, False, False, False, False]
    assert _eval_expr("time_in_window(t, 18, 28, 24)", vfs).tolist() == [False, True, True, True, False, True, True]
    assert _eval_expr("time_in_window(t, 0, 24, 24)", vfs).tolist() == [True] * 7
    # The same hours on a 10-tick period: 10 -> 0, 19 -> 9, 20 -> 0, 26 -> 6, 29 -> 9, 0, 23 -> 3.
    assert _eval_expr("time_in_window(t, 8, 2, 10)", vfs).tolist() == [True, True, True, False, True, True, False]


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
    assert checker.check(parser.parse("time_in_window(time, 9, 17, 24)")) == "bool"
