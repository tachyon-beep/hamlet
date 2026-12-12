"""Literals bound once per device serve their value only while it is still what was bound.

A transition rule, a terminal predicate and a drive term evaluate the same literals every
step; binding them once keeps each step from copying every literal to the device. A bound
tensor that no longer matches (written in place, another device, another default dtype) is
refused, never served.
"""

import pytest
import torch

from tests.test_townlet.helpers.expression import expression_context
from townlet.vfs.transition_graph import TransitionPhaseGraph
from townlet.vfs.transition_schedule import VTCTransitionRunner
from townlet.vfs.vtc import compile_vtc_bounds_clamps_with_phase_graph
from townlet.world.expression import BinaryOp, Constant, OperatorType
from townlet.world.expression.evaluator import BoundLiterals, Evaluator, FoldedEvaluator
from townlet.world.expression.frame import Frame


def _sum() -> BinaryOp:
    return BinaryOp(
        left=BinaryOp(left=Constant(value=0.1), op=OperatorType.ADD, right=Constant(value=0.2)),
        op=OperatorType.MUL,
        right=Constant(value=3),
    )


def test_a_folded_evaluator_matches_the_evaluator_bitwise() -> None:
    ast = _sum()
    ctx = expression_context(Frame(2, ()), bars={}, vfs={}, temporal={})
    literals = BoundLiterals([ast], device=torch.device("cpu"))
    assert len(literals) == 3
    folded = FoldedEvaluator(ctx.frame, ctx, literals).settled(ast)
    plain = Evaluator(ctx.frame, ctx).settled(ast)
    assert folded.dtype == plain.dtype and torch.equal(folded, plain)


def test_an_unbound_literal_is_made_as_the_evaluator_makes_it() -> None:
    ctx = expression_context(Frame(1, ()), bars={}, vfs={}, temporal={})
    literals = BoundLiterals([], device=torch.device("cpu"))
    assert FoldedEvaluator(ctx.frame, ctx, literals).settled(Constant(value=2.5)).tolist() == [2.5]


def test_a_literal_written_in_place_is_refused() -> None:
    node = Constant(value=0.5)
    literals = BoundLiterals([node], device=torch.device("cpu"))
    served = literals.tensor_for(node, torch.device("cpu"))
    assert served is not None
    served.add_(1.0)
    with pytest.raises(RuntimeError, match="written in place"):
        literals.tensor_for(node, torch.device("cpu"))


def test_a_literal_bound_on_one_device_is_refused_on_another() -> None:
    node = Constant(value=0.5)
    literals = BoundLiterals([node], device=torch.device("cpu"))
    with pytest.raises(RuntimeError, match="bound on cpu evaluated on meta"):
        literals.tensor_for(node, torch.device("meta"))


def test_a_literal_bound_under_another_default_dtype_is_refused() -> None:
    node = Constant(value=0.5)
    literals = BoundLiterals([node], device=torch.device("cpu"))
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with pytest.raises(RuntimeError, match="default dtype"):
            literals.tensor_for(node, torch.device("cpu"))
    finally:
        torch.set_default_dtype(previous)


def _runner() -> VTCTransitionRunner:
    from tests.test_townlet.unit.vfs.test_vtc_bounds_clamps import _empty_schedule_with_bounds

    program = compile_vtc_bounds_clamps_with_phase_graph([("energy", (0.0, 1.0))], TransitionPhaseGraph.default())
    return VTCTransitionRunner(_empty_schedule_with_bounds(program), device=torch.device("cpu"))


def test_the_runner_clamps_with_bounds_made_once() -> None:
    runner = _runner()
    value = torch.tensor([1.5, -0.5], dtype=torch.float32)
    low, high = runner._bound_tensors_for("energy", value)
    assert (low.item(), high.item()) == (0.0, 1.0)
    assert runner._bound_tensors_for("energy", value)[0] is low


def test_runner_bounds_written_in_place_are_refused() -> None:
    runner = _runner()
    value = torch.zeros(2, dtype=torch.float32)
    low, _ = runner._bound_tensors_for("energy", value)
    low.fill_(0.5)
    with pytest.raises(RuntimeError, match="written in place"):
        runner._bound_tensors_for("energy", value)


def test_runner_bounds_refuse_another_device_or_dtype() -> None:
    runner = _runner()
    with pytest.raises(RuntimeError, match="is on meta"):
        runner._bound_tensors_for("energy", torch.zeros(2, dtype=torch.float32, device="meta"))
    with pytest.raises(TypeError, match="float64"):
        runner._bound_tensors_for("energy", torch.zeros(2, dtype=torch.float64))
