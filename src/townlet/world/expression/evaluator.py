"""Evaluate each expression node with explicit world axes and static element rank."""

import operator
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import fields, is_dataclass
from typing import cast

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
    walk_nodes,
)
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.domain import (
    ExpressionDomainError,
    IndexTrace,
    KernelResult,
    Typed,
    index_details,
    nonfinite_rows,
    operand_traces,
    select_poison,
    selected_traces,
    union_poison,
)
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import (
    FUNCTION_SPECS,
    checked_int_arithmetic,
    checked_int_negation,
    checked_int_power,
    element_rows,
    integer_remainder_float,
    number_literal,
    require_context,
    rowwise_power,
)
from townlet.world.expression.types import binary_type, branch_rank, element_rank, element_type, if_type, unary_type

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


def _compare_mixed(op: OperatorType, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Compare an exact integer to a stored float without rounding away adjacent ticks."""
    reverse = left.is_floating_point()
    if reverse:
        integer, real = right, left
    else:
        integer, real = left, right
    too_high = real >= float(1 << 63)
    too_low = real < float(-(1 << 63))
    fits = ~(too_high | too_low)
    whole = torch.where(fits, real, 0.0).long()
    integral = real == real.trunc()
    equal = fits & (integer == whole) & integral
    if op == OperatorType.EQ:
        return equal
    if op == OperatorType.NEQ:
        return ~equal
    less = too_high | (fits & ((integer < whole) | ((integer == whole) & ~integral & (real > 0))))
    if reverse:
        less = ~less & ~equal
    if op == OperatorType.LT:
        return less
    if op == OperatorType.LTE:
        return less | equal
    if op == OperatorType.GT:
        return ~less & ~equal
    assert op == OperatorType.GTE
    return ~less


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


def element_operands(lhs: Typed, rhs: Typed) -> tuple[torch.Tensor, torch.Tensor]:
    """Give a number an element axis beside a vector. Without one its world axis would align with the elements."""
    left, right = lhs.value, rhs.value
    assert isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
    if lhs.rank < rhs.rank:
        left = left.unsqueeze(-1)
    elif rhs.rank < lhs.rank:
        right = right.unsqueeze(-1)
    elif lhs.rank and left.shape[-1] != right.shape[-1]:
        raise ValueError(f"Vector arithmetic requires vectors of one width, got widths {left.shape[-1]} and {right.shape[-1]}")
    return left, right


def same_device(a: torch.device, b: torch.device) -> bool:
    """Whether two devices name one device (``cuda`` is ``cuda:0``)."""
    if a.type != b.type:
        return False
    if a.type == "cuda":
        return (a.index if a.index is not None else 0) == (b.index if b.index is not None else 0)
    return True


def _program_roots(program: object) -> Iterator[ASTNode]:
    """Find expression roots in the nested records of a lowered program at launch."""
    if isinstance(program, ASTNode):
        # Leave the DAG to walk_nodes, including shared nodes across operands.
        yield program
    elif isinstance(program, Mapping):
        for value in program.values():
            yield from _program_roots(value)
    elif isinstance(program, (tuple, list)):
        for value in program:
            yield from _program_roots(value)
    elif is_dataclass(program) and not isinstance(program, type):
        for field in fields(program):
            yield from _program_roots(getattr(program, field.name))


def fixed_members(node: FunctionCall) -> torch.Tensor:
    """The sorted members of a call's fixed set, on the host."""
    return torch.tensor(sorted(cast(int, number_literal(arg)) for arg in node.arguments[1:]), dtype=torch.long)


class BoundLiterals:
    """The numeric literals and fixed integer sets of some expressions, made once as tensors on one device.

    ``Evaluator.visit_constant`` otherwise fills a new tensor for each literal every time it is
    evaluated. A bound literal is served only while it is still what was bound: the same node,
    the same device, the same default float dtype, and never written in place. Anything else
    raises rather than serve a stale value.
    """

    def __init__(self, asts: Iterable[ASTNode], *, device: torch.device) -> None:
        self.device = torch.device(device)
        self.default_dtype = torch.get_default_dtype()
        self._bound: dict[int, tuple[Constant | FunctionCall, torch.Tensor, int]] = {}
        self._bind(asts)

    def bind_programs(self, *programs: object) -> None:
        """Prepare nested command and predicate operands once for this device."""
        self._bind(_program_roots(programs))

    def _bind(self, asts: Iterable[ASTNode]) -> None:
        nodes = tuple(walk_nodes(asts))
        sets = [node for node in nodes if isinstance(node, FunctionCall) and FUNCTION_SPECS[node.function_name].fixed_set]
        members = {id(node) for call in sets for node in walk_nodes(call.arguments[1:])}
        for node in nodes:
            if id(node) in members:
                continue
            if isinstance(node, Constant) and not isinstance(node.value, str):
                tensor = torch.tensor(node.value, device=self.device)
            elif isinstance(node, FunctionCall) and FUNCTION_SPECS[node.function_name].fixed_set:
                tensor = fixed_members(node).to(self.device)
            else:
                continue
            self._bound[id(node)] = (node, tensor, tensor._version)

    def __len__(self) -> int:
        return len(self._bound)

    def tensor_for(self, node: Constant | FunctionCall, device: torch.device) -> torch.Tensor | None:
        """``node``'s bound tensor, or None when ``node`` is not one of the bound literals."""
        entry = self._bound.get(id(node))
        if entry is None:
            return None
        bound, tensor, version = entry
        if bound is not node:
            raise RuntimeError(f"Bound literal {_shown(node)}: its node was replaced after binding")
        if not same_device(torch.device(device), self.device):
            raise RuntimeError(f"Literals bound on {self.device} evaluated on {device}; bind them on that device")
        if torch.get_default_dtype() != self.default_dtype:
            raise RuntimeError(
                f"Literals bound under default dtype {self.default_dtype} evaluated under {torch.get_default_dtype()}; bind them again"
            )
        if tensor._version != version:
            raise RuntimeError(f"Bound literal {_shown(node)} was written in place after binding")
        return tensor


def _shown(node: Constant | FunctionCall) -> str:
    return repr(node.value) if isinstance(node, Constant) else f"set of {node.function_name}()"


class Evaluator(ASTVisitor):
    def __init__(self, frame: Frame, context: ExecutionContext):
        if frame != context.frame:
            raise ValueError("Evaluator and execution context frames disagree")
        self.frame = frame
        self.context = context
        self._shared: dict[int, tuple[int, Typed]] = {}

    def evaluate(self, node: ASTNode) -> Typed:
        """Evaluate one consumer. Its caller can change the bindings before the next call."""
        try:
            return self._evaluate(node)
        finally:
            self._shared.clear()

    def _evaluate(self, node: ASTNode) -> Typed:
        if node.reuse_count:
            key = id(node)
            previous = self._shared.get(key)
            if previous is not None:
                remaining, cached = previous
                if remaining == 1:
                    del self._shared[key]
                else:
                    self._shared[key] = remaining - 1, cached
                return cached
        result: Typed = node.accept(self)
        if isinstance(result.value, torch.Tensor):
            self.frame.validate(result.value, result.rank)
        if result.poison is not None:
            self.frame.validate(result.poison, 0)
        if node.reuse_count:
            # Reuse the entire typed batch. Each enclosing branch still selects
            # its own invalid rows and the final consumer checks its own live mask.
            self._shared[id(node)] = node.reuse_count, result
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
        # One host sync per checked result, and it is needed: a domain error raises on the step
        # it happens, naming the live worlds it happened in, so the host must read the rows.
        bad = poison.reshape(self.frame.worlds, -1).any(dim=1).nonzero().flatten().tolist()
        if bad:
            details: list[str] = []
            if result.trace is not None:
                for row in poison.nonzero().tolist():
                    world = row[0] + world_offset
                    details.extend(index_details(result.trace, site=site, row=tuple(row), shape=self.frame.shape, world=world))
            raise ExpressionDomainError(site, tuple(i + world_offset for i in bad), *details)

    def visit_constant(self, node: Constant) -> Typed:
        kind = type(node.value).__name__
        if isinstance(node.value, str):
            return Typed(node.value, kind, 0, None)
        # The literal is made on the host, where it costs no sync, and filled on the device: a
        # fill carries its value as a kernel argument, where torch.tensor(..., device=) copies
        # from host memory and syncs. Same value and dtype, overflow to inf included.
        host = torch.tensor(node.value)
        return Typed(torch.full((1,) * self.frame.lead, host.item(), dtype=host.dtype, device=self.context.device), kind, 0, None)

    def _members(self, node: FunctionCall) -> torch.Tensor:
        return fixed_members(node).to(self.context.device)

    def _read(self, path: str) -> Typed:
        symbol, value = self.context.reads[path]
        return Typed(value, symbol.type, symbol.element_rank, None)

    def visit_variable(self, node: Variable) -> Typed:
        return self._read(node.name)

    def visit_path_access(self, node: PathAccess) -> Typed:
        return self._read(".".join(node.segments))

    def visit_binary_op(self, node: BinaryOp) -> Typed:
        lhs, rhs = self._evaluate(node.left), self._evaluate(node.right)
        kind = binary_type(node.op, lhs.kind, rhs.kind)
        rank = element_rank(kind, ())
        poison = union_poison((lhs.poison, rhs.poison))
        if isinstance(lhs.value, str) or isinstance(rhs.value, str):
            value = torch.tensor(_BINARY[node.op](lhs.value, rhs.value), device=self.context.device).reshape((1,) * self.frame.lead)
        else:
            left, right = element_operands(lhs, rhs)
            if node.op == OperatorType.MOD and kind == "int":
                invalid = right == 0
                poison = union_poison((poison, invalid))
                right = torch.where(invalid, 1, right)
            if kind == "bool" and (lhs.kind, rhs.kind) in (("int", "float"), ("float", "int")):
                value = _compare_mixed(node.op, left, right)
            elif node.op == OperatorType.MOD and (lhs.kind, rhs.kind) == ("int", "float"):
                value = integer_remainder_float(left, right).float()
            elif node.op == OperatorType.POW and kind == "float":
                # torch.pow's value depends on the batch on CPU; rowwise_power is row-pure (S1).
                value = rowwise_power(left, right)
            elif node.op == OperatorType.POW:
                # int ** int is exact: a negative exponent or a power beyond int64 marks its row.
                value, invalid = checked_int_power(left, right)
                poison = union_poison((poison, invalid))
            elif node.op in _CHECKED_INT and element_type(kind) == "int":
                # Integer +, - and * are exact: a result beyond int64 marks its row.
                value, invalid = checked_int_arithmetic(node.op, left, right)
                poison = union_poison((poison, element_rows(invalid, rank)))
            else:
                value = _BINARY[node.op](left, right)
            # A float result that is not finite (overflow, division by zero, inf - inf) is
            # outside the domain on its row.
            poison = union_poison((poison, nonfinite_rows(value, rank)))
            if node.op in (OperatorType.AND, OperatorType.OR):
                # An unmarked false operand decides `and` (an unmarked true decides `or`) on its
                # row, whichever side it is on: the result there is unmarked. Elsewhere either
                # operand's mark propagates.
                poison = _logical_poison(lhs, rhs, decided_by=node.op == OperatorType.OR)
        trace = None
        if poison is not None:
            # A deciding Boolean operand can remove the other operand's mark.
            trace = IndexTrace(node, operand_traces((lhs, rhs)), poison, operands=(lhs, rhs))
        return Typed(value, kind, rank, poison, trace)

    def visit_unary_op(self, node: UnaryOp) -> Typed:
        operand = self._evaluate(node.operand)
        kind = unary_type(node.op, operand.kind)
        assert isinstance(operand.value, torch.Tensor)
        if node.op == OperatorType.STORAGE_FLOAT32:
            return Typed(operand.value.to(dtype=torch.float32), kind, 0, operand.poison, operand.trace)
        if node.op == OperatorType.NOT:
            return Typed(~operand.value, kind, 0, operand.poison, operand.trace)
        if element_type(kind) != "int":
            return Typed(-operand.value, kind, operand.rank, operand.poison, operand.trace)
        # Only int64's minimum has no negation in range: it marks its row.
        value, invalid = checked_int_negation(operand.value)
        poison = union_poison((operand.poison, element_rows(invalid, operand.rank)))
        return Typed(value, kind, operand.rank, poison, IndexTrace(node, operand_traces((operand,)), poison, operands=(operand,)))

    def visit_function_call(self, node: FunctionCall) -> Typed:
        spec = FUNCTION_SPECS[node.function_name]
        if spec.fixed_set:
            operands = [self._evaluate(node.arguments[0])]
            inputs = [*operands, Typed(self._members(node), "int", 1, None)]
        else:
            operands = inputs = [self._evaluate(arg) for arg in node.arguments]
        kind = spec.return_type([arg.kind for arg in operands])
        if kind == "tensorNd":
            rank = branch_rank([arg.rank for arg in operands if arg.kind == kind])
        else:
            rank = element_rank(kind, ())
        require_context(spec, self.context)
        value = spec.eval_fn(inputs, self.context, node.arguments)
        if isinstance(value, KernelResult):
            result, poison = value.value, value.poison
            traces, index = value.traces, value.indexed_read
        else:
            result, poison = value, union_poison(arg.poison for arg in operands)
            traces, index = operand_traces(operands), None
        # Keep only live references until this consumer checks validity. No copies or device reads.
        poison = union_poison((poison, nonfinite_rows(result, rank)))
        trace = None
        if poison is not None:
            trace = IndexTrace(node, traces, poison, indexed_read=index, operands=tuple(operands))
        return Typed(result, kind, rank, poison, trace)

    def visit_if_then_else(self, node: IfThenElse) -> Typed:
        condition, yes, no = (self._evaluate(child) for child in (node.condition, node.true_branch, node.false_branch))
        kind = if_type(condition.kind, yes.kind, no.kind)
        rank = branch_rank([yes.rank, no.rank])
        assert isinstance(condition.value, torch.Tensor) and isinstance(yes.value, torch.Tensor) and isinstance(no.value, torch.Tensor)
        mask = condition.value.reshape(*condition.value.shape, *(1,) * rank)
        traces = selected_traces(condition, yes, no)
        trace = None
        if traces:
            trace = IndexTrace("if", traces)
        return Typed(torch.where(mask, yes.value, no.value), kind, rank, select_poison(condition, yes.poison, no.poison), trace)


class FoldedEvaluator(Evaluator):
    """An evaluator serving its bound literals from tensors made once, at bind."""

    def __init__(self, frame: Frame, context: ExecutionContext, literals: BoundLiterals) -> None:
        super().__init__(frame, context)
        self.literals = literals

    def visit_constant(self, node: Constant) -> Typed:
        tensor = self.literals.tensor_for(node, self.context.device)
        if tensor is None:
            return super().visit_constant(node)
        return Typed(tensor.reshape((1,) * self.frame.lead), type(node.value).__name__, 0, None)

    def _members(self, node: FunctionCall) -> torch.Tensor:
        tensor = self.literals.tensor_for(node, self.context.device)
        return super()._members(node) if tensor is None else tensor
