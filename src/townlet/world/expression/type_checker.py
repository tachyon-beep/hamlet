"""Type checker for HAMLET Expression Language.

Performs bottom-up type inference and validation on expression ASTs.
Ensures type safety before evaluation (e.g., no string + int).

Type System:
    - Primitive types: int, float, bool, str
    - Container types: list[T], dict[str, T]
    - Special: any (for dynamic contexts)

Type Inference Rules:
    - Constants: Inferred from Python type
    - Variables: Looked up in schema
    - BinaryOp: Type-specific rules (e.g., int + int → int, int + float → float, int / int → float)
    - Vector arithmetic: each element follows the number rule, and the widths must be known and equal
    - Functions: Signature lookup (e.g., max(int, int) → int)
    - Conditionals: Branches must unify to common type

Design:
    - Uses Visitor pattern for traversal
    - Bottom-up inference (visit children, infer parent)
    - Raises TypeCheckError on violations
"""

import math
from collections.abc import Callable, Mapping, Set

from townlet.world.expression.ast_nodes import (
    ASTNode,
    ASTVisitor,
    BinaryOp,
    Constant,
    FunctionCall,
    IfThenElse,
    PathAccess,
    UnaryOp,
    Variable,
)
from townlet.world.expression.functions import FUNCTION_SPECS, FunctionFacts
from townlet.world.expression.proofs import world_local_at_every_level
from townlet.world.expression.references import BATCH_ROW_REFERENCE_TYPES
from townlet.world.expression.types import TypeCheckError as TypeCheckError
from townlet.world.expression.types import (
    VectorTypes,
    VectorWidthError,
    binary_type,
    branch_rank,
    common_width,
    element_rank,
    if_type,
    is_int64_literal,
    static_vector_width,
    unary_type,
)

_FLOAT32_MAX = 3.4028234663852886e38
"""The largest finite float32: a float literal evaluates as a float32, so a larger one would be infinite."""


class TypeChecker(ASTVisitor):
    """Type checker for expression ASTs.

    Performs bottom-up type inference:
        1. Visit leaf nodes (constants, variables) - infer types
        2. Visit intermediate nodes (operators, functions) - check operand types
        3. Visit root node - return final type

    Attributes:
        schema: Type schema for variables/paths (e.g., {"energy": "float", "is_night": "bool"})
    """

    def __init__(self, schema: dict[str, str]):
        """Initialize type checker with schema.

        Args:
            schema: Type information for variables and paths
                   Example: {"energy": "float", "health": "float"}
        """
        self.schema = schema
        self._inferred: dict[int, str | None] = {}
        self._widths: dict[int, int | None] = {}
        self.index_widths: dict[int, int | None] = {}
        self._read_widths: Mapping[str, int] = {}
        self._facts: FunctionFacts | None = None
        #: Appended to each issue: where its node was authored, when not in the text being checked.
        self.place: Callable[[ASTNode], str] = lambda node: ""

    def check(self, node: ASTNode) -> str:
        """Type check an AST and return inferred type.

        Args:
            node: Root of expression AST

        Returns:
            Inferred type as string ("int", "float", "bool", "str", etc.)

        Raises:
            TypeCheckError: If type checking fails
        """
        try:
            return str(node.accept(self))
        finally:
            self._widths.clear()

    def check_all(
        self,
        node: ASTNode,
        refused_reads: Set[str],
        read_ranks: Mapping[str, int],
        read_widths: Mapping[str, int],
        facts: FunctionFacts | None,
    ) -> tuple[str | None, int | None, tuple[tuple[str | None, str], ...]]:
        """Prove the result type and width, checking independent subtrees without cascading errors."""
        from dataclasses import fields

        inferred: dict[int, str | None] = {}
        issues: list[tuple[str | None, str]] = []
        ranks: dict[int, int] = {}

        def infer(current: ASTNode) -> str | None:
            if id(current) in inferred:
                return inferred[id(current)]
            refused = isinstance(current, Variable) and current.name in refused_reads
            if isinstance(current, PathAccess):
                refused = ".".join(current.segments) in refused_reads
            if refused:
                inferred[id(current)] = None
                return None
            children: list[ASTNode] = []
            for field in fields(current):
                value = getattr(current, field.name)
                if isinstance(value, ASTNode):
                    children.append(value)
                elif isinstance(value, tuple):
                    children.extend(child for child in value if isinstance(child, ASTNode))
            child_types = [infer(child) for child in children]
            result = None
            if all(kind is not None for kind in child_types):
                try:
                    result = str(current.accept(self))
                    if isinstance(current, Variable):
                        rank = read_ranks[current.name]
                    elif isinstance(current, PathAccess):
                        rank = read_ranks[".".join(current.segments)]
                    elif isinstance(current, IfThenElse):
                        rank = branch_rank([ranks[id(current.true_branch)], ranks[id(current.false_branch)]])
                    elif isinstance(current, FunctionCall) and result == "tensorNd":
                        rank = branch_rank([ranks[id(child)] for child in children if inferred[id(child)] == result])
                    else:
                        rank = element_rank(result, ())
                    ranks[id(current)] = rank
                except TypeCheckError as error:
                    result = None
                    issues.append((error.code, f"{error}{self.place(current)}"))
            inferred[id(current)] = result
            return result

        self._inferred = inferred
        self.index_widths.clear()
        self._read_widths = read_widths
        self._facts = facts
        try:
            result = infer(node)
            return result, self._width(node) if result is not None else None, tuple(dict.fromkeys(issues))
        finally:
            self._inferred = {}
            self._read_widths = {}
            self._facts = None
            self._widths.clear()

    def _width(self, node: ASTNode) -> int | None:
        """The last element axis of a declared read or a previously checked subtree."""
        if isinstance(node, Variable):
            path = node.name
        elif isinstance(node, PathAccess):
            path = ".".join(node.segments)
        else:
            return self._widths.get(id(node))
        width = static_vector_width(self.schema[path])
        return self._read_widths.get(path) if width is None else width

    def _child_type(self, node: ASTNode) -> str:
        if id(node) in self._inferred:
            kind = self._inferred[id(node)]
            assert kind is not None
            return kind
        return str(node.accept(self))

    def visit_constant(self, node: Constant) -> str:
        """Infer type from constant value.

        Args:
            node: Constant AST node

        Returns:
            Type name: "int", "float", "bool", or "str"
        """
        value = node.value
        if isinstance(value, bool):
            # Check bool BEFORE int (bool is subclass of int in Python)
            return "bool"
        elif isinstance(value, int):
            if not is_int64_literal(value):
                raise TypeCheckError(f"Integer literal {value!r} is outside the int64 range")
            return "int"
        elif isinstance(value, float):
            if not math.isfinite(value) or abs(value) > _FLOAT32_MAX:
                raise TypeCheckError(f"Float literal {value!r} is outside the float32 range (magnitude at most {_FLOAT32_MAX:.7g})")
            return "float"
        elif isinstance(value, str):
            return "str"
        else:
            raise TypeCheckError(f"Unknown constant type: {type(value).__name__}")

    def visit_variable(self, node: Variable) -> str:
        """Look up variable type in schema.

        Args:
            node: Variable AST node

        Returns:
            Type from schema

        Raises:
            TypeCheckError: If variable not in schema
        """
        if node.name not in self.schema:
            raise TypeCheckError(f"Variable '{node.name}' not found in schema. Available variables: {list(self.schema.keys())}")

        return self.schema[node.name]

    def visit_path_access(self, node: PathAccess) -> str:
        """Look up path type in schema.

        Args:
            node: PathAccess AST node

        Returns:
            Type from schema

        Raises:
            TypeCheckError: If path not in schema
        """
        path_str = ".".join(node.segments)

        # Direct lookup first
        if path_str in self.schema:
            return self.schema[path_str]

        raise TypeCheckError(f"Path '{path_str}' not found in schema. Available paths: {list(self.schema.keys())}")

    def visit_binary_op(self, node: BinaryOp) -> str:
        left, right = self._child_type(node.left), self._child_type(node.right)
        result = binary_type(node.op, left, right)
        if left in VectorTypes and right in VectorTypes:
            self._widths[id(node)] = self._equal_width(node)
        elif result in VectorTypes:
            self._widths[id(node)] = self._width(node.left if left in VectorTypes else node.right)
        return result

    def _equal_width(self, node: BinaryOp) -> int:
        """Two vectors combine element by element, so an unproven width is refused and never broadcast."""
        left, right = self._width(node.left), self._width(node.right)
        if left is None or right is None:
            raise VectorWidthError(
                f"Operator {node.op.value} needs two vectors of one known width, got widths {left or 'unknown'} and {right or 'unknown'}"
            )
        if left != right:
            raise VectorWidthError(f"Operator {node.op.value} needs two vectors of one width, got widths {left} and {right}")
        return left

    def visit_unary_op(self, node: UnaryOp) -> str:
        result = unary_type(node.op, self._child_type(node.operand))
        if result in VectorTypes:
            self._widths[id(node)] = self._width(node.operand)
        return result

    def _check_selection(self, name: str, result: str, left: tuple[ASTNode, str], right: tuple[ASTNode, str]) -> int | None:
        """Prove both alternatives before the selection reaches any consumer."""
        if result in BATCH_ROW_REFERENCE_TYPES:
            for value, kind in (left, right):
                if kind != "int":
                    continue
                if not world_local_at_every_level(value, result, self.schema, self._facts):
                    own = ""
                    if result == "agent_ref":
                        own = " or agent_id for the acting agent"
                    raise TypeCheckError(
                        f"The int branch of '{name}' is not provably an entity of this world or null for {result}. "
                        f"Use -1 (null){own}, or read a reference of type {result}."
                    )
        a, b = self._width(left[0]), self._width(right[0])
        if result.startswith("tensor") and a is not None and b is not None and 1 in (a, b):
            # Tensor selection broadcasts singleton element axes within each row.
            return max(a, b)
        if left[1] != right[1] and result in VectorTypes and (a is None or b is None):
            raise VectorWidthError(f"'{name}' needs two vectors of one known width, got {left[1]} and {right[1]}")
        return common_width(name, a, b)

    def visit_function_call(self, node: FunctionCall) -> str:
        """Type check function call using shared function registry."""
        func = node.function_name
        arg_types = [self._child_type(arg) for arg in node.arguments]
        spec = FUNCTION_SPECS.get(func)
        if spec is None:
            raise TypeCheckError(f"Unknown function '{func}'")

        try:
            spec.validate_args(arg_types)
        except ValueError as exc:
            raise TypeCheckError(str(exc)) from exc

        result = spec.return_type(arg_types)
        if spec.selection is not None:
            left, right = spec.selection
            self._widths[id(node)] = self._check_selection(
                func, result, (node.arguments[left], arg_types[left]), (node.arguments[right], arg_types[right])
            )
        elif spec.width_rule is not None:
            widths = [self._width(arg) for arg in node.arguments]
            self._widths[id(node)] = spec.width_rule(func, node.arguments, widths, self._facts)
            if func in {"gather", "scatter"}:
                self.index_widths[id(node)] = widths[0]
            elif func == "one_hot":
                self.index_widths[id(node)] = self._widths[id(node)]
        return result

    def visit_if_then_else(self, node: IfThenElse) -> str:
        """Type check conditional expression.

        Args:
            node: IfThenElse AST node

        Returns:
            Unified type of true and false branches

        Raises:
            TypeCheckError: If condition not bool or branches have incompatible types

        Rules:
            - Condition must be bool
            - True and false branches must have same type
            - Result type is branch type
        """
        condition = self._child_type(node.condition)
        left, right = self._child_type(node.true_branch), self._child_type(node.false_branch)
        result = if_type(condition, left, right)
        self._widths[id(node)] = self._check_selection("if", result, (node.true_branch, left), (node.false_branch, right))
        return result
