"""Static proofs shared by expression checking and transition writes."""

from collections.abc import Iterator, Mapping
from graphlib import CycleError, TopologicalSorter

import torch

from townlet.world.expression.ast_nodes import (
    ASTNode,
    BinaryOp,
    Constant,
    FunctionCall,
    IfThenElse,
    OperatorType,
    PathAccess,
    Variable,
    children,
    read_paths,
    rewrite,
    walk_nodes,
)
from townlet.world.expression.context import ExecutionContext
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame
from townlet.world.expression.functions import (
    FUNCTION_SPECS,
    REQUIRES_DAY_LENGTH,
    SHAPE_AGENT_REDUCTION,
    FunctionFacts,
    FunctionSpec,
    check_index,
)
from townlet.world.expression.types import TypeCheckError


def _calls(ast: ASTNode) -> Iterator[FunctionSpec]:
    """Yield each registered call in syntax order, including repeated calls to the same function."""
    for node in walk_nodes((ast,)):
        if isinstance(node, FunctionCall):
            spec = FUNCTION_SPECS.get(node.function_name)
            if spec is not None:
                yield spec


def calls_requiring(ast: ASTNode, requirement: str) -> int:
    """How many calls in ``ast`` are to a function that declares ``requirement``."""
    return sum(requirement in spec.requires for spec in _calls(ast))


def runtime_state_calls(ast: ASTNode) -> tuple[str, ...]:
    """Calls needing runtime state, excluding facts fixed for the whole level."""
    names = (spec.name for spec in _calls(ast) if any(req != REQUIRES_DAY_LENGTH for req in spec.requires))
    return tuple(dict.fromkeys(names))


def is_constant(ast: ASTNode) -> bool:
    """A constant reads no state and calls nothing that needs runtime state: the same value in
    every world, every tick.

    "Reads nothing" alone is not constancy: ``uniform()`` draws, and ``acted()``,
    ``interacted()`` and ``completed()`` read this step's actions and interactions, without
    naming a variable. The level clock's period is shared by every row and tick.
    A window that reads the current tick still has that variable in its read paths.
    """
    return not read_paths(ast) and not runtime_state_calls(ast)


def constant_value(ast: ASTNode, day_length: int | None) -> int | None:
    """A constant integer, or no proof where ``constant_number`` has none."""
    value = constant_number(ast, day_length)
    return None if value is None else int(value)


def constant_number(ast: ASTNode, day_length: int | None) -> int | float | None:
    """A constant as stored, or no proof if a standalone caller has no clock or the value is undefined."""
    assert is_constant(ast), "only a constant folds at compile time"
    if day_length is None and calls_requiring(ast, REQUIRES_DAY_LENGTH):
        return None
    frame = Frame(1, ())
    context = ExecutionContext(
        frame,
        {},
        torch.device("cpu"),
        None,
        None,
        None,
        None,
        None,
        substrate=None,
        variable_bounds=None,
        interactions=None,
        collection_read=None,
        day_length=day_length,
    )
    evaluator = Evaluator(frame, context)
    try:
        value = evaluator.settled_live(ast, site="constant fold", live=None)
    except ExpressionDomainError:
        return None  # An undefined value proves nothing.
    except ValueError as error:
        # The checker collects literal-rule diagnostics alongside the type proof.
        # An invalid literal inside this branch must retain the expression's source location.
        raise TypeCheckError(str(error)) from error
    number: int | float = value[0].item()
    return number


def _selection(node: ASTNode) -> tuple[ASTNode, ASTNode, ASTNode] | None:
    if isinstance(node, IfThenElse):
        return node.condition, node.true_branch, node.false_branch
    if isinstance(node, FunctionCall):
        args = node.arguments
        if node.function_name == "where":
            return args[0], args[1], args[2]
        if node.function_name == "masked_set":
            return args[2], args[1], args[0]
    return None


class ConstantIndices:
    """Check the indices a typed expression must use without changing its execution plan."""

    def __init__(self, definitions: Mapping[str, tuple[str, ASTNode]]) -> None:
        self.constants: dict[str, Constant] = {}
        #: Settled nodes by id, each held so that its id stays its own.
        self._settled: dict[int, tuple[ASTNode, int | None]] = {}
        # Only int and bool formulas can supply exact indices or gates. A
        # stored initial value, even one with no writes, is not a formula.
        graph = {name: read_paths(ast) & definitions.keys() for name, (_, ast) in definitions.items()}
        try:
            for name in TopologicalSorter(graph).static_order():
                kind, ast = definitions[name]
                if not runtime_state_calls(ast) and (value := self.value(ast)) is not None:
                    self.constants[name] = Constant(bool(value) if kind == "bool" else value)
        except CycleError:
            # Profile compilation owns cycle diagnostics, including source locations.
            pass

    def _substitute(self, root: ASTNode) -> ASTNode:
        found: dict[int, ASTNode] = {}

        def visit(node: ASTNode) -> ASTNode:
            if id(node) not in found:
                if isinstance(node, Variable) and node.name in self.constants:
                    found[id(node)] = self.constants[node.name]
                else:
                    found[id(node)] = rewrite(node, visit)
            return found[id(node)]

        return visit(root)

    def value(self, ast: ASTNode) -> int | None:
        """Prove a checked int or bool using the same typed arithmetic as a live row."""
        if id(ast) not in self._settled:
            self._settled[id(ast)] = ast, self._settle(ast)
        return self._settled[id(ast)][1]

    def _settle(self, ast: ASTNode) -> int | None:
        if isinstance(ast, Constant):
            return int(ast.value)
        if choice := _selection(ast):
            gate, yes, no = choice
            selected = self.value(gate)
            if selected is not None:
                return self.value(yes if selected else no)
        candidate = self._substitute(ast)
        # Never allocate an authored vector merely to check a scalar index.
        if not is_constant(candidate) or any(spec.name == "one_hot" for spec in _calls(candidate)):
            return None
        return constant_value(candidate, None)

    def _required(self, node: ASTNode) -> Iterator[ASTNode]:
        """Only descend into operands whose domain errors must reach this result."""
        if choice := _selection(node):
            gate, yes, no = choice
            yield gate
            selected = self.value(gate)
            if selected is not None:
                yield yes if selected else no
        elif isinstance(node, BinaryOp) and node.op in (OperatorType.AND, OperatorType.OR):
            # Either side can decide a logical expression, suppressing the other side's error.
            for operand, other in ((node.left, node.right), (node.right, node.left)):
                if self.value(other) == (node.op == OperatorType.AND):
                    yield operand
        elif isinstance(node, FunctionCall) and node.function_name == "masked_add":
            base, delta, mask = node.arguments
            yield base
            yield mask
            if self.value(mask):
                yield delta
        elif isinstance(node, FunctionCall) and FUNCTION_SPECS[node.function_name].shape == SHAPE_AGENT_REDUCTION:
            yield node.arguments[1]  # The predicate determines which of value and fallback is used.
        elif isinstance(node, FunctionCall) and node.function_name in {"direction_to_affordance", "distance_to_affordance"}:
            return  # The fallback is used only when the target is missing.
        else:
            yield from children(node)

    def check(self, ast: ASTNode) -> None:
        if not any(isinstance(node, FunctionCall) and node.index_width is not None for node in walk_nodes((ast,))):
            return
        pending = [ast]
        seen: set[int] = set()
        while pending:
            node = pending.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            pending.extend(self._required(node))
            if isinstance(node, FunctionCall) and node.index_width is not None:
                index = node.arguments[0 if node.function_name == "one_hot" else 1]
                if (value := self.value(index)) is not None:
                    check_index(node.function_name, Constant(value), node.index_width)


def world_local_reference(ast: ASTNode, target_type: str, schema: Mapping[str, str], day_length: int | None) -> bool:
    """Whether ``ast`` provably names an entity of its own world or null for a ``target_type`` reference.

    A syntactic rule, since the type system cannot prove row membership: null (a
    read-free expression equal to -1), a read of a ``target_type`` reference (the
    registry refuses any stored reference outside its row's world, and ``agent_id`` is
    the acting agent), or ``where`` / if-then-else whose two value branches are
    themselves such. Any other integer can name another world's row and is refused.
    """
    return _world_local(ast, target_type, schema, day_length, {})


def _world_local(ast: ASTNode, target_type: str, schema: Mapping[str, str], day_length: int | None, proved: dict[int, bool]) -> bool:
    if id(ast) not in proved:
        proved[id(ast)] = _prove_world_local(ast, target_type, schema, day_length, proved)
    return proved[id(ast)]


def _prove_world_local(ast: ASTNode, target_type: str, schema: Mapping[str, str], day_length: int | None, proved: dict[int, bool]) -> bool:
    if is_constant(ast):
        return constant_value(ast, day_length) == -1
    if not read_paths(ast):
        return False  # a draw reads nothing and is no world's entity
    if isinstance(ast, Variable | PathAccess):
        if isinstance(ast, Variable):
            path = ast.name
        else:
            path = ".".join(ast.segments)
        return schema.get(path) == target_type
    if isinstance(ast, IfThenElse):
        branches = [ast.true_branch, ast.false_branch]
    elif isinstance(ast, FunctionCall) and ast.function_name == "where" and len(ast.arguments) == 3:
        branches = list(ast.arguments[1:])
    else:
        return False
    return all(_world_local(branch, target_type, schema, day_length, proved) for branch in branches)


def world_local_at_every_level(ast: ASTNode, target_type: str, schema: Mapping[str, str], facts: FunctionFacts | None) -> bool:
    """``world_local_reference`` under the clock of each level that reads ``ast``."""
    periods: set[int | None] = {None}
    if facts is not None and facts.day_lengths:
        periods = set(facts.day_lengths.values())
    return all(world_local_reference(ast, target_type, schema, period) for period in periods)
