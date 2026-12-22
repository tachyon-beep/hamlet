"""Type and rank rules shared by expression checking and evaluation."""

from townlet.world.expression.ast_nodes import OperatorType
from townlet.world.expression.references import BATCH_ROW_REFERENCE_TYPES

Numeric = frozenset({"int", "float"})


def is_int64_literal(value: object) -> bool:
    """The one signed integer domain for expression literals and stored integer defaults."""
    return type(value) is int and -(1 << 63) <= value < (1 << 63)


class TypeCheckError(Exception):
    """Raised when type checking fails.

    Examples:
        - Type mismatch: "hello" + 5
        - Unknown variable: undefined_var
        - Invalid operation: true / false
        - Function signature mismatch: max("a", "b") when max expects numbers
    """

    code: str | None = None


class VectorWidthError(TypeCheckError):
    code = "EXPRESSION-VECTOR-WIDTH"


class IndexRangeError(TypeCheckError):
    code = "EXPRESSION-INDEX-RANGE"


def static_vector_width(kind: str) -> int | None:
    """The width carried by a fixed vector type. Other widths need declaration or call facts."""
    if kind in {"vec2i", "vec2f"}:
        return 2
    if kind in {"vec3i", "vec3f"}:
        return 3
    return None


def common_width(name: str, left: int | None, right: int | None) -> int | None:
    """Vector branches and pairwise geometry require equal known widths."""
    if left is None or right is None:
        return None
    if left != right:
        raise VectorWidthError(f"Function '{name}' requires vectors of one width, got widths {left} and {right}")
    return left


def branch_type(left: str, right: str) -> str | None:
    """Unify matching types, numeric pairs, or a batch-row reference with a legal integer branch.

    The type checker proves the integer's world locality from the branch expression.
    """
    if left == right:
        return left
    if left in Numeric and right in Numeric:
        return "float"
    if left in BATCH_ROW_REFERENCE_TYPES and right == "int":
        return left
    if right in BATCH_ROW_REFERENCE_TYPES and left == "int":
        return right
    return None


def numeric_pair_hint(left: str, right: str) -> str:
    """How to make an int and a float agree where a refusal needs one type. Empty for any other pair."""
    if {left, right} == Numeric:
        return ". Multiply the int by 1.0 to make it a float"
    return ""


def binary_type(op: OperatorType, left_type: str, right_type: str) -> str:
    # Helper to check if type is numeric (int or float)
    def is_numeric(t: str) -> bool:
        return t in ("int", "float")

    # Arithmetic operators
    if op in {
        OperatorType.ADD,
        OperatorType.SUB,
        OperatorType.MUL,
        OperatorType.DIV,
        OperatorType.MOD,
        OperatorType.POW,
    }:
        if not is_numeric(left_type) or not is_numeric(right_type):
            raise TypeCheckError(
                f"Arithmetic operator {op.value} requires numeric operands, got incompatible types {left_type} and {right_type}"
            )
        # Division is real division: the evaluator's ``/`` on two int tensors yields
        # float, so the type is float for every operand pair. The other arithmetic
        # operators keep int for int operands and promote when either is float.
        if op == OperatorType.DIV or left_type == "float" or right_type == "float":
            return "float"
        return "int"

    # Comparison operators
    elif op in {
        OperatorType.EQ,
        OperatorType.NEQ,
        OperatorType.LT,
        OperatorType.GT,
        OperatorType.LTE,
        OperatorType.GTE,
    }:
        if op in {OperatorType.EQ, OperatorType.NEQ}:
            # A vector or tensor compared elementwise is a vector of truth values, not the one
            # bool the operator is typed as; refuse it rather than define an implicit all().
            for operand_type in (left_type, right_type):
                if operand_type.startswith(("vec", "tensor")):
                    raise TypeCheckError(
                        f"Comparison operator {op.value} compares one value per row, but '{operand_type}' has elements. "
                        "Compare an element (gather(v, i) == x) or a distance (distance(a, b) == 0.0)."
                    )
            # Equality/inequality: allow matching types or numeric pair with promotion
            if left_type == right_type:
                return "bool"
            if is_numeric(left_type) and is_numeric(right_type):
                return "bool"
            raise TypeCheckError(f"Comparison operator {op.value} requires compatible operands, got {left_type} and {right_type}")
        else:
            # Ordering comparisons are numeric-only
            if not is_numeric(left_type) or not is_numeric(right_type):
                raise TypeCheckError(
                    f"Comparison operator {op.value} requires numeric operands, got incompatible types " f"{left_type} and {right_type}"
                )
            return "bool"

    # Logical operators
    elif op in {OperatorType.AND, OperatorType.OR}:
        if left_type != "bool" or right_type != "bool":
            raise TypeCheckError(f"Logical operator {op.value} requires bool operands, got incompatible types {left_type} and {right_type}")
        return "bool"

    else:
        raise TypeCheckError(f"Unknown binary operator: {op}")


def unary_type(op: OperatorType, operand_type: str) -> str:
    # Helper to check if type is numeric (int or float)
    def is_numeric(t: str) -> bool:
        return t in ("int", "float")

    if op == OperatorType.SUB:  # Negation
        if not is_numeric(operand_type):
            raise TypeCheckError(f"Unary negation requires scalar operand, got {operand_type}")
        # Type cast for mypy - operand_type is str from visitor
        return str(operand_type)

    elif op == OperatorType.STORAGE_FLOAT32:
        if operand_type != "int":
            raise TypeCheckError(f"An inlined scalar storage conversion requires an int, got {operand_type}")
        return "float"

    elif op == OperatorType.NOT:
        if operand_type != "bool":
            raise TypeCheckError(f"Logical not requires bool operand, got {operand_type}")
        return "bool"

    else:
        raise TypeCheckError(f"Unknown unary operator: {op}")


def if_type(condition: str, left: str, right: str) -> str:
    if condition != "bool":
        raise TypeCheckError(f"If condition must be bool, got {condition}")
    unified = branch_type(left, right)
    if left == "str" or right == "str" or unified is None or (left != right and {left, right} <= {"int", "float"}):
        raise TypeCheckError(f"If branches must have same type. Got {left} (true) and {right} (false){numeric_pair_hint(left, right)}")
    return unified


def element_rank(kind: str, declared_shape: tuple[int, ...]) -> int:
    if kind == "tensorNd":
        if not declared_shape:
            raise TypeCheckError("tensorNd requires a declared shape")
        return len(declared_shape)
    if kind.startswith("vec") or kind == "tensor1d":
        return 1
    if kind == "tensor2d":
        return 2
    if kind == "tensor3d":
        return 3
    return 0


def branch_rank(ranks: list[int]) -> int:
    if len(set(ranks)) != 1:
        raise TypeCheckError(f"Branch element ranks do not match: {ranks}")
    return ranks[0]
