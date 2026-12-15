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

    # Internal lowering only. The parser has no spelling for this operator.
    STORAGE_FLOAT32 = "storage_float32"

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
class WindowBound(Constant):
    """A decimal window bound whose literal partner is an integral number of ticks away.

    Keep the exact span with the authored pair before inlining or float32 storage.
    A pair of float literals can span more ticks than MessagePack's integer range.
    """

    span_ticks: str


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
        - item.durability → ["item", "durability"]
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
