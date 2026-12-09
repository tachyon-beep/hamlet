"""Evaluate each expression node with explicit world axes and static element rank."""

import operator

import torch

from townlet.world.expression.ast_nodes import (
    ASTNode,
    ASTVisitor,
    BinaryOp,
    Constant,
    FunctionCall,
    IfThenElse,
    OperatorType,
    PathAccess,
    UnaryOp,
    Variable,
)
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.domain import ExpressionDomainError, KernelResult, Typed, nonfinite_rows, select_poison, union_poison
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import (
    FUNCTION_SPECS,
    checked_int_arithmetic,
    checked_int_negation,
    checked_int_power,
    require_context,
    rowwise_power,
)
from townlet.world.expression.types import binary_type, branch_rank, element_rank, if_type, unary_type

_BINARY = {
    OperatorType.ADD: operator.add,
    OperatorType.SUB: operator.sub,
    OperatorType.MUL: operator.mul,
    OperatorType.DIV: operator.truediv,
    OperatorType.MOD: operator.mod,
    OperatorType.EQ: operator.eq,
    OperatorType.NEQ: operator.ne,
    OperatorType.LT: operator.lt,
    OperatorType.LTE: operator.le,
    OperatorType.GT: operator.gt,
    OperatorType.GTE: operator.ge,
    OperatorType.AND: operator.and_,
    OperatorType.OR: operator.or_,
}

_CHECKED_INT = frozenset({OperatorType.ADD, OperatorType.SUB, OperatorType.MUL})


def _logical_poison(lhs: Typed, rhs: Typed, *, decided_by: bool) -> torch.Tensor | None:
    """The mark of `lhs and rhs` (``decided_by=False``) or `lhs or rhs` (``decided_by=True``)."""
    poison = union_poison((lhs.poison, rhs.poison))
    if poison is None:
        return None
    deciding = []
    for operand in (lhs, rhs):
        assert isinstance(operand.value, torch.Tensor)
        unmarked = operand.value == decided_by
        if operand.poison is not None:
            unmarked = unmarked & ~operand.poison
        deciding.append(unmarked)
    return poison & ~(deciding[0] | deciding[1])


class Evaluator(ASTVisitor):
    def __init__(self, frame: Frame, context: ExecutionContext):
        if frame != context.frame:
            raise ValueError("Evaluator and execution context frames disagree")
        self.frame = frame
        self.context = context

    def evaluate(self, node: ASTNode) -> Typed:
        result: Typed = node.accept(self)
        if isinstance(result.value, torch.Tensor):
            self.frame.validate(result.value, result.rank)
        if result.poison is not None:
            self.frame.validate(result.poison, 0)
        return result

    def settled(self, node: ASTNode) -> torch.Tensor:
        return self.settled_live(node, site="standalone expression", live=None)

    def settled_live(self, node: ASTNode, *, site: str, live: torch.Tensor | None) -> torch.Tensor:
        result = self.evaluate(node)
        self.check_live(result, site=site, live=live, world_offset=0)
        if not isinstance(result.value, torch.Tensor):
            raise TypeError("Expression result is not a tensor")
        return self.frame.settle(result.value, result.rank)

    def check_live(self, result: Typed, *, site: str, live: torch.Tensor | None, world_offset: int) -> None:
        if result.poison is None:
            return
        poison = self.frame.settle(result.poison, 0)
        if live is not None:
            poison = poison & live
        bad = poison.reshape(self.frame.worlds, -1).any(dim=1).nonzero().flatten().tolist()
        if bad:
            raise ExpressionDomainError(site, tuple(i + world_offset for i in bad))

    def visit_constant(self, node: Constant) -> Typed:
        kind = type(node.value).__name__
        if isinstance(node.value, str):
            return Typed(node.value, kind, 0, None)
        return Typed(torch.tensor(node.value, device=self.context.device).reshape((1,) * self.frame.lead), kind, 0, None)

    def _read(self, path: str) -> Typed:
        symbol, value = self.context.reads[path]
        return Typed(value, symbol.type, symbol.element_rank, None)

    def visit_variable(self, node: Variable) -> Typed:
        return self._read(node.name)

    def visit_path_access(self, node: PathAccess) -> Typed:
        return self._read(".".join(node.segments))

    def visit_binary_op(self, node: BinaryOp) -> Typed:
        lhs, rhs = self.evaluate(node.left), self.evaluate(node.right)
        kind = binary_type(node.op, lhs.kind, rhs.kind)
        poison = union_poison((lhs.poison, rhs.poison))
        if isinstance(lhs.value, str) or isinstance(rhs.value, str):
            value = torch.tensor(_BINARY[node.op](lhs.value, rhs.value), device=self.context.device).reshape((1,) * self.frame.lead)
        else:
            right = rhs.value
            if node.op == OperatorType.MOD and kind == "int":
                invalid = right == 0
                poison = union_poison((poison, invalid))
                right = torch.where(invalid, 1, right)
            if node.op == OperatorType.POW and kind == "float":
                # torch.pow's value depends on the batch on CPU; rowwise_power is row-pure (S1).
                value = rowwise_power(lhs.value, right)
            elif node.op == OperatorType.POW:
                # int ** int is exact: a negative exponent or a power beyond int64 marks its row.
                value, invalid = checked_int_power(lhs.value, right)
                poison = union_poison((poison, invalid))
            elif kind == "int" and node.op in _CHECKED_INT:
                # Integer +, - and * are exact: a result beyond int64 marks its row.
                value, invalid = checked_int_arithmetic(node.op, lhs.value, right)
                poison = union_poison((poison, invalid))
            else:
                value = _BINARY[node.op](lhs.value, right)
            # A float result that is not finite (overflow, division by zero, inf - inf) is
            # outside the domain on its row.
            poison = union_poison((poison, nonfinite_rows(value, 0)))
            if node.op in (OperatorType.AND, OperatorType.OR):
                # An unmarked false operand decides `and` (an unmarked true decides `or`) on its
                # row, whichever side it is on: the result there is unmarked. Elsewhere either
                # operand's mark propagates.
                poison = _logical_poison(lhs, rhs, decided_by=node.op == OperatorType.OR)
        return Typed(value, kind, 0, poison)

    def visit_unary_op(self, node: UnaryOp) -> Typed:
        operand = self.evaluate(node.operand)
        kind = unary_type(node.op, operand.kind)
        assert isinstance(operand.value, torch.Tensor)
        if node.op != OperatorType.SUB:
            return Typed(~operand.value, kind, 0, operand.poison)
        if kind != "int":
            return Typed(-operand.value, kind, 0, operand.poison)
        # Only int64's minimum has no negation in range: it marks its row.
        value, invalid = checked_int_negation(operand.value)
        return Typed(value, kind, 0, union_poison((operand.poison, invalid)))

    def visit_function_call(self, node: FunctionCall) -> Typed:
        operands = [self.evaluate(arg) for arg in node.arguments]
        spec = FUNCTION_SPECS[node.function_name]
        kind = spec.return_type([arg.kind for arg in operands])
        if kind == "tensorNd":
            rank = branch_rank([arg.rank for arg in operands if arg.kind == kind])
        else:
            rank = element_rank(kind, ())
        require_context(spec, self.context)
        value = spec.eval_fn(operands, self.context, node.arguments)
        if isinstance(value, KernelResult):
            result, poison = value.value, value.poison
        else:
            result, poison = value, union_poison(arg.poison for arg in operands)
        # As for an operator: a function's float result that is not finite marks its row.
        return Typed(result, kind, rank, union_poison((poison, nonfinite_rows(result, rank))))

    def visit_if_then_else(self, node: IfThenElse) -> Typed:
        condition, yes, no = (self.evaluate(child) for child in (node.condition, node.true_branch, node.false_branch))
        kind = if_type(condition.kind, yes.kind, no.kind)
        rank = branch_rank([yes.rank, no.rank])
        assert isinstance(condition.value, torch.Tensor) and isinstance(yes.value, torch.Tensor) and isinstance(no.value, torch.Tensor)
        mask = condition.value.reshape(*condition.value.shape, *(1,) * rank)
        return Typed(torch.where(mask, yes.value, no.value), kind, rank, select_poison(condition, yes.poison, no.poison))
