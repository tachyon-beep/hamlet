"""The feasibility proof must use the runtime's stored floating states and exact integer thresholds."""

from townlet.training.opportunity import forced_by_bounds
from townlet.world.expression.ast_nodes import BinaryOp, Constant, OperatorType, Variable


def test_float_bound_does_not_round_an_integer_threshold_into_a_guaranteed_stop():
    bounds = {"amount": (16777216.0, 16777218.0)}
    assert not forced_by_bounds(BinaryOp(Variable("amount"), OperatorType.GTE, Constant(16777217)), bounds)
    assert forced_by_bounds(BinaryOp(Variable("amount"), OperatorType.GTE, Constant(16777217.0)), bounds)
