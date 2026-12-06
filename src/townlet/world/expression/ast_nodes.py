"""Abstract Syntax Tree node types for HAMLET Expression Language."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass  # Forward references handled by quotes


class OperatorType(enum.Enum):
    """Supported binary and unary operators.

    Notes:
        - POW uses ** (Python syntax) not ^ (mathematical notation)
        - Logical operators use Python keywords (and/or/not)
    """

    # Arithmetic
    ADD = "+"
    SUB = "-"
    MUL = "*"
    DIV = "/"
    MOD = "%"
    POW = "**"  # Python syntax for power

    # Logical
    AND = "and"
    OR = "or"
    NOT = "not"

    # Comparison
    EQ = "=="
    NEQ = "!="
    GT = ">"
    LT = "<"
    GTE = ">="
    LTE = "<="


@dataclass(frozen=True, kw_only=True)
class ASTNode:
    """Base class for all AST nodes with optional source metadata.

    Uses Visitor pattern for separating traversal logic (type checking,
    evaluation, pretty printing) from node structure.

    Subclasses MUST implement accept(visitor).
    """

    line: int | None = field(default=None, metadata={"identity": False})
    column: int | None = field(default=None, metadata={"identity": False})
    type_annotation: str | None = None

    def accept(self, visitor: Any) -> Any:
        """Accept a visitor for traversal.

        Args:
            visitor: ASTVisitor implementation (TypeChecker, Evaluator, etc.)

        Returns:
            Result of visitor's visit_* method

        Raises:
            NotImplementedError: If subclass doesn't implement accept()
        """
        raise NotImplementedError(f"{self.__class__.__name__} must implement accept(visitor)")


class ASTVisitor:
    """Interface for AST traversal (Evaluator, TypeChecker, Printer).

    Implementations must provide visit_* methods for each node type.
    """

    def visit_constant(self, node: Any) -> Any:  # noqa: ARG002
        """Visit a Constant node."""
        raise NotImplementedError()

    def visit_variable(self, node: Any) -> Any:  # noqa: ARG002
        """Visit a Variable node."""
        raise NotImplementedError()

    def visit_path_access(self, node: Any) -> Any:  # noqa: ARG002
        """Visit a PathAccess node."""
        raise NotImplementedError()

    def visit_binary_op(self, node: Any) -> Any:  # noqa: ARG002
        """Visit a BinaryOp node."""
        raise NotImplementedError()

    def visit_unary_op(self, node: Any) -> Any:  # noqa: ARG002
        """Visit a UnaryOp node."""
        raise NotImplementedError()

    def visit_function_call(self, node: Any) -> Any:  # noqa: ARG002
        """Visit a FunctionCall node."""
        raise NotImplementedError()

    def visit_if_then_else(self, node: Any) -> Any:  # noqa: ARG002
        """Visit an IfThenElse node."""
        raise NotImplementedError()

    def visit_index_access(self, node: Any) -> Any:  # noqa: ARG002
        """Visit an IndexAccess node."""
        raise NotImplementedError()

    def visit_switch(self, node: Any) -> Any:  # noqa: ARG002
        """Visit a Switch node."""
        raise NotImplementedError()

    def visit_reduce(self, node: Any) -> Any:  # noqa: ARG002
        """Visit a Reduce node."""
        raise NotImplementedError()


@dataclass(frozen=True)
class Constant(ASTNode):
    """Literal values (numbers, booleans, strings).

    Examples:
        - 0.05 (float)
        - 42 (int)
        - true (bool)
        - "energy" (string)
    """

    value: float | int | bool | str

    def accept(self, visitor: Any) -> Any:
        return visitor.visit_constant(self)


@dataclass(frozen=True)
class Variable(ASTNode):
    """A direct variable reference (simple identifier).

    Examples:
        - intensity
        - duration
        - slot_index

    Note: For dotted paths use PathAccess instead.
    """

    name: str

    def accept(self, visitor: Any) -> Any:
        return visitor.visit_variable(self)


@dataclass(frozen=True)
class PathAccess(ASTNode):
    """Dot-notation access to nested state.

    Examples:
        - target.bar.energy → ["target", "bar", "energy"]
        - global.vfs.is_night → ["global", "vfs", "is_night"]
        - self.position → ["self", "position"]

    The segments tuple represents the path from root to leaf.
    Type checker validates path exists in the schema.
    """

    segments: tuple[str, ...]

    def accept(self, visitor: Any) -> Any:
        return visitor.visit_path_access(self)


@dataclass(frozen=True)
class BinaryOp(ASTNode):
    """Binary operations (infix notation).

    Examples:
        - a + b (arithmetic)
        - x > y (comparison)
        - p and q (logical)

    Both left and right operands are AST nodes (can be nested).
    """

    left: ASTNode
    op: OperatorType
    right: ASTNode

    def accept(self, visitor: Any) -> Any:
        return visitor.visit_binary_op(self)


@dataclass(frozen=True)
class UnaryOp(ASTNode):
    """Unary operations (prefix notation).

    Examples:
        - -x (arithmetic negation)
        - not p (logical negation)

    The operand is an AST node (can be nested).
    """

    op: OperatorType
    operand: ASTNode

    def accept(self, visitor: Any) -> Any:
        return visitor.visit_unary_op(self)


@dataclass(frozen=True)
class FunctionCall(ASTNode):
    """Function invocation (standard library or domain-specific).

    Examples:
        - max(a, b) - Standard math
        - distance_to_affordance("Fridge") - HAMLET domain
        - clamp(val, 0, 1) - Range limiting
        - perlin_noise(x, y, seed) - Procedural generation

    All functions resolved from single namespace (no prefixes needed).
    Function registry handles both standard and domain-specific functions.
    """

    function_name: str
    arguments: tuple[ASTNode, ...]

    def accept(self, visitor: Any) -> Any:
        return visitor.visit_function_call(self)


@dataclass(frozen=True)
class IfThenElse(ASTNode):
    """Conditional expression (ternary operator).

    Examples:
        - if energy < 0.2 then 1 else 0 (crisis bonus)
        - if is_night then 0.5 else 1.0 (time multiplier)
        - if has_job then income else 0 (conditional reward)

    Evaluates condition, returns true_branch if true, false_branch if false.
    All branches are AST nodes (can be arbitrarily complex).
    """

    condition: ASTNode
    true_branch: ASTNode
    false_branch: ASTNode

    def accept(self, visitor: Any) -> Any:
        return visitor.visit_if_then_else(self)


@dataclass(frozen=True)
class IndexAccess(ASTNode):
    """Array/list element access by index.

    Examples:
        - items[0] (constant index)
        - values[i] (variable index)
        - prices[slot_idx + 1] (computed index)
        - matrix[row][col] (nested access - chained IndexAccess nodes)

    Both base and index are AST nodes (can be nested expressions).
    Base must evaluate to array/list, index to integer.
    """

    base: ASTNode
    index: ASTNode

    def accept(self, visitor: Any) -> Any:
        return visitor.visit_index_access(self)


@dataclass(frozen=True)
class Switch(ASTNode):
    """Switch/case control construct (equality-based matching).

    - switch_expr: expression to evaluate once
    - cases: list of (when_expr, body) pairs
    - default: optional body executed when no case matches
    """

    switch_expr: ASTNode
    cases: list[tuple[ASTNode, list[Any]]]
    default: list[Any] | None = None

    def accept(self, visitor: Any) -> Any:
        return visitor.visit_switch(self)


@dataclass(frozen=True)
class Reduce(ASTNode):
    """Reduction over a fixed-size collection into an accumulator.

    - collection: expression yielding fixed-size iterable
    - iterator: iterator variable name
    - init: expression for initial accumulator
    - body: expression producing next accumulator from current acc + iterator
    - target: optional target path/name for storing the result (command layer)
    """

    collection: ASTNode
    iterator: str
    init: ASTNode
    body: ASTNode
    target: str | None = None

    def accept(self, visitor: Any) -> Any:
        return visitor.visit_reduce(self)


def read_paths(node: ASTNode) -> frozenset[str]:
    """The dotted name of every state read in `node`: each ``Variable`` and ``PathAccess``.

    An expression whose result is empty reads no state, so it has the same value in every
    world (a literal, or arithmetic and pure functions over literals).
    """
    found: set[str] = set()
    visited: set[int] = set()
    pending: list[Any] = [node]
    while pending:
        value = pending.pop()
        if isinstance(value, ASTNode):
            identity = id(value)
            if identity in visited:
                continue
            visited.add(identity)
        if isinstance(value, Variable):
            found.add(value.name)
        elif isinstance(value, PathAccess):
            found.add(".".join(value.segments))
        elif isinstance(value, ASTNode):
            pending.extend(getattr(value, field.name) for field in fields(value))
        elif isinstance(value, list | tuple):
            pending.extend(value)
    return frozenset(found)
