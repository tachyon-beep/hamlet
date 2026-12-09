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
    - Functions: Signature lookup (e.g., max(int, int) → int)
    - Conditionals: Branches must unify to common type

Design:
    - Uses Visitor pattern for traversal
    - Bottom-up inference (visit children, infer parent)
    - Raises TypeCheckError on violations
"""

import math
from collections.abc import Mapping, Set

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
from townlet.world.expression.types import TypeCheckError as TypeCheckError
from townlet.world.expression.types import binary_type, branch_rank, element_rank, if_type, unary_type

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
                   Example: {"energy": "float", "target.bar.health": "float"}
        """
        self.schema = schema
        self._inferred: dict[int, str | None] = {}

    def check(self, node: ASTNode) -> str:
        """Type check an AST and return inferred type.

        Args:
            node: Root of expression AST

        Returns:
            Inferred type as string ("int", "float", "bool", "str", etc.)

        Raises:
            TypeCheckError: If type checking fails
        """
        result = node.accept(self)
        return str(result)

    def check_all(self, node: ASTNode, refused_reads: Set[str], read_ranks: Mapping[str, int]) -> tuple[str | None, tuple[str, ...]]:
        """Check independent subtrees before their parent, without cascading type errors."""
        from dataclasses import fields

        inferred: dict[int, str | None] = {}
        issues: list[str] = []
        ranks: dict[int, int] = {}

        def infer(current: ASTNode) -> str | None:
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
                    issues.append(str(error))
            inferred[id(current)] = result
            return result

        self._inferred = inferred
        try:
            return infer(node), tuple(dict.fromkeys(issues))
        finally:
            self._inferred = {}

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

        # Handle reference traversal for vfs.*, self.vfs.*, and target.vfs.* roots.
        resolved = self._resolve_reference_path(list(node.segments))
        if resolved is not None:
            return resolved

        raise TypeCheckError(f"Path '{path_str}' not found in schema. Available paths: {list(self.schema.keys())}")

    def _resolve_reference_path(self, segments: list[str]) -> str | None:
        """Resolve reference traversals recursively from vfs./target.vfs./self.vfs. roots."""
        if len(segments) < 2:
            return None

        # Drop explicit ref markers to mirror runtime resolver
        segments = [s for s in segments if s != "ref"]

        # Normalize starting prefix and strip root tokens
        prefix: str | None = None
        remaining = segments
        if remaining[0] in {"target", "self"}:
            if len(remaining) < 3 or remaining[1] != "vfs":
                return None
            prefix = remaining[0]
            remaining = remaining[1:]
        elif remaining[0] != "vfs":
            return None

        def resolve(current_prefix: str | None, segs: list[str]) -> str:
            if len(segs) < 2 or segs[0] != "vfs":
                raise TypeCheckError(f"Invalid reference traversal starting at '{'.'.join(segs)}'")

            ref_name = segs[1]
            key_prefix = f"{current_prefix}." if current_prefix else ""
            key = f"{key_prefix}vfs.{ref_name}"
            ref_type = self.schema.get(key)
            if ref_type is None:
                raise TypeCheckError(f"Reference traversal requires schema entry for '{key}'")

            tail = segs[2:]

            # Reference hop
            if ref_type in {"agent_ref", "item_ref"}:
                if not tail:
                    raise TypeCheckError(f"Reference '{ref_name}' must be followed by '.vfs.<name>' or '.bar.<name>'")
                hop_kind, *rest = tail
                next_prefix = "target" if ref_type == "agent_ref" else "self"

                if hop_kind == "bar":
                    if not rest:
                        raise TypeCheckError("Reference traversal missing bar name")
                    bar_key = f"{next_prefix}.bar.{'.'.join(rest)}"
                    inferred = self.schema.get(bar_key)
                    if inferred is None:
                        raise TypeCheckError(
                            f"Path '{'.'.join(segments)}' not found in schema after reference resolution. Checked '{bar_key}'."
                        )
                    return inferred

                if hop_kind != "vfs":
                    raise TypeCheckError(f"Invalid reference traversal segment '{hop_kind}'. Expected 'vfs' or 'bar' after reference.")

                # Recurse into next reference chain
                return resolve(next_prefix, ["vfs", *rest])

            # Non-reference leaf
            if tail:
                raise TypeCheckError(f"Cannot traverse beyond non-reference variable '{ref_name}' (path '{'.'.join(segments)}').")
            return ref_type

        return resolve(prefix, remaining)

    def visit_binary_op(self, node: BinaryOp) -> str:
        return binary_type(node.op, self._child_type(node.left), self._child_type(node.right))

    def visit_unary_op(self, node: UnaryOp) -> str:
        return unary_type(node.op, self._child_type(node.operand))

    def visit_function_call(self, node: FunctionCall) -> str:
        """Type check function call using shared function registry."""
        from townlet.world.expression.functions import FUNCTION_SPECS

        func = node.function_name
        arg_types = [self._child_type(arg) for arg in node.arguments]
        spec = FUNCTION_SPECS.get(func)
        if spec is None:
            raise TypeCheckError(f"Unknown function '{func}'")

        try:
            spec.validate_args(arg_types)
        except ValueError as exc:
            raise TypeCheckError(str(exc)) from exc

        return spec.return_type(arg_types)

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
        return if_type(self._child_type(node.condition), self._child_type(node.true_branch), self._child_type(node.false_branch))
