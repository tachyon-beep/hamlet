"""Shared registry for expression functions: signature, documentation and evaluation.

Every function the expression language can call is one ``FunctionSpec`` registered in
``FUNCTION_SPECS``. The type checker reads ``validate_args`` / ``return_type``; the
evaluator reads ``eval_fn``; ``scripts/gen_expression_functions_doc.py`` renders the
``signature`` / ``summary`` / ``returns`` / ``family`` / ``requires`` columns into
``docs/config-schemas/expressions.md``. Because the three consumers share one record,
the declared return type, the evaluated dtype and the documented table cannot drift
apart independently; ``tests/test_townlet/unit/world/expression/
test_function_registry_agreement.py`` holds the first two to each other.

Shape contract: inputs have the Frame's leading world and row axes, even for
literal arguments. Scalar values have no element axis. Vectors and tensors append
their declared element axes. A function may index or reduce elements only within
one frame lane; it never indexes or reduces the world axis.

Vector widths: the type checker joins facts from fixed vector types, declarations and
the substrate with each call's ``width_rule``. A rule checks the known input widths and
returns the result's width when known. The evaluator still checks dynamic values.

Row shape: every spec declares ``shape``, the rule the VFS shape proof
(``townlet.vfs.profiles.VFSProfileCompiler``) derives a call's leading registry axes by,
and ``requires``, the context a call needs (history, positions, a random stream). A
consumer admits a call by ``requires`` alone (``unserved_requirement``), and proves its
axes by ``shape`` alone; there is no hand-kept list of admitted functions anywhere.
"""

from __future__ import annotations

import math
import operator
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache, partial, reduce
from typing import TYPE_CHECKING, Any, Literal, cast

import torch

from townlet.world.expression.ast_nodes import (
    ASTNode,
    Constant,
    FunctionCall,
    OperatorType,
    PathAccess,
    UnaryOp,
    Variable,
    WindowBound,
    walk_nodes,
)
from townlet.world.expression.domain import KernelResult, Typed, operand_traces, select_poison, selected_traces, union_poison
from townlet.world.expression.references import COLLECTION_OPERANDS, REFERENCE_TYPES
from townlet.world.expression.types import (
    IndexRangeError,
    Numeric,
    VectorTypes,
    branch_type,
    common_width,
    element_type,
    static_vector_width,
    vector_type,
)

if TYPE_CHECKING:  # pragma: no cover
    from townlet.substrate.base import SpatialSubstrate
    from townlet.vfs.namespace import Symbol
    from townlet.world.expression.context import ExecutionContext, InteractionSlots
    from townlet.world.expression.history import TemporalHistory

FAMILY_MATH = "Math"
FAMILY_STATISTICS = "Statistics"
FAMILY_LOGIC = "Logic and masks"
FAMILY_SAMPLING = "Sampling"
FAMILY_TEMPORAL = "Temporal"
FAMILY_SPATIAL = "Spatial"
FAMILY_AFFORDANCE = "Affordance"
FAMILY_AGENTS = "Agent reductions"
FAMILY_COLLECTIONS = "Collections"
FAMILY_ORDER: tuple[str, ...] = (
    FAMILY_MATH,
    FAMILY_STATISTICS,
    FAMILY_AGENTS,
    FAMILY_COLLECTIONS,
    FAMILY_LOGIC,
    FAMILY_SAMPLING,
    FAMILY_TEMPORAL,
    FAMILY_SPATIAL,
    FAMILY_AFFORDANCE,
)

REQUIRES_DAY_LENGTH = "the level's resolved day_length"
REQUIRES_HISTORY = "temporal history on the context"
REQUIRES_POSITIONS = "agent and affordance positions on the context"
REQUIRES_RANDOM = "a random stream on the context"
REQUIRES_INTERACTIONS = "this step's interactions on the context"
REQUIRES_VARIABLE_BOUNDS = "the declared variable bounds on the context"
REQUIRES_ACTIONS = "this step's actions on the context"
REQUIRES_AGENT_ROSTER = "this world's agent roster on the context"
"""What an agent reduction needs. Every runtime context serves it (the roster is the frame's
agent rows), so it is never checked at run time: it decides where an author may write a
reduction (a read context that carries it), and it makes a global expression that reduces
stored, never inlined into a consumer (``townlet.vfs.namespace.expression_sources``)."""
REQUIRES_COLLECTIONS = "live collections in this world"
EVERY_REQUIREMENT = frozenset(
    {
        REQUIRES_DAY_LENGTH,
        REQUIRES_HISTORY,
        REQUIRES_POSITIONS,
        REQUIRES_RANDOM,
        REQUIRES_INTERACTIONS,
        REQUIRES_VARIABLE_BOUNDS,
        REQUIRES_ACTIONS,
        REQUIRES_AGENT_ROSTER,
        REQUIRES_COLLECTIONS,
    }
)
"""Every context requirement a function can declare."""

SHAPE_POINTWISE = "pointwise"
"""The result has the join of its arguments' leading axes: a literal joins with anything,
a per-agent argument makes the result per agent, and two distinct axes refuse. Every
function that computes from its arguments alone, history operators included (their
other arguments are literals)."""
SHAPE_AGENT_ROWS = "agent rows"
"""One row per agent whatever the arguments: the functions that read the agent positions
the context carries. A global expression may use such a call inside a reduction."""
SHAPE_DRAW = "draw"
"""One independent draw per row: the join of the arguments' axes with the row axis of the
context the call runs in (per world in a global expression or on a global target, per
agent in an agent expression, an action write or on an agent target), so a literal-only
call still draws once per row, never once for the whole batch."""
SHAPE_AGENT_REDUCTION = "agent reduction"
"""One value per world from one value per agent: the argument's rows must be ``agent`` and the
result's rows are ``scalar``. The predicate is scalar or agent-shaped and the fallback is scalar."""
SHAPES = frozenset({SHAPE_POINTWISE, SHAPE_AGENT_ROWS, SHAPE_DRAW, SHAPE_AGENT_REDUCTION})


@dataclass(frozen=True)
class FunctionFacts:
    """World facts that let a function prove more than argument types alone."""

    #: The substrate's position width. An aspatial substrate has no axes.
    position_rank: int
    affordances: frozenset[str]
    deployed: Mapping[str, frozenset[str]]
    #: Each bounded variable's declared ``(low, high)``, by id: what ``fraction()`` scales by.
    bounds: Mapping[str, tuple[float, float]]
    #: Each item profile's bounded state, ``{profile: {name: (low, high)}}``, with every declared
    #: profile a key: an item read is bounded where every profile its binding can have bounds it.
    item_bounds: Mapping[str, Mapping[str, tuple[float, float]]]
    #: All levels an expression can run on. None means the level has no active clock.
    day_lengths: Mapping[str, int | None]

    @property
    def aspatial(self) -> bool:
        return self.position_rank == 0


LiteralRule = Callable[[str, tuple[ASTNode, ...], FunctionFacts | None, Mapping[str, "Symbol"]], list[tuple[str | None, str]]]
WidthRule = Callable[[str, tuple[ASTNode, ...], list[int | None], FunctionFacts | None], int | None]


@dataclass(frozen=True)
class FunctionSpec:
    """One expression function: its documented contract and its two implementations."""

    name: str
    signature: str
    summary: str
    returns: str
    family: str
    requires: tuple[str, ...]
    shape: str
    min_args: int
    max_args: int | None
    return_type: Callable[[list[str]], str]
    validate_args: Callable[[list[str]], None]
    eval_fn: Callable[[list[Typed], ExecutionContext, tuple[ASTNode, ...]], torch.Tensor | KernelResult]
    literal_rules: tuple[LiteralRule, ...]
    #: After argument validation, prove the call's element width independently of its row shape.
    width_rule: WidthRule | None = None
    #: The two value operands of a conditional selection, used by reference and width proofs.
    selection: tuple[int, int] | None = None
    #: The arguments after the first are one fixed set of integers. The evaluator receives them as a single
    #: sorted tensor made at launch, so a call costs no work for each member.
    fixed_set: bool = False


def number_literal(node: ASTNode) -> int | float | None:
    """Read a signed numeric literal without evaluating any expression or state."""
    if isinstance(node, Constant) and type(node.value) in {int, float}:
        return cast(int | float, node.value)
    if isinstance(node, UnaryOp) and node.op == OperatorType.SUB:
        operand = number_literal(node.operand)
        return None if operand is None else -operand
    return None


def _literal_int_at(index: int, label: str) -> LiteralRule:
    """Declare a site-independent proof for an argument consumed as a Python integer."""

    def check(
        name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
    ) -> list[tuple[str | None, str]]:
        if index < len(args) and type(number_literal(args[index])) is not int:
            return [(None, f"Function '{name}' takes its {label} as an integer literal.")]
        return []

    return check


def _fixed_members(
    name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
) -> list[tuple[str | None, str]]:
    members = [number_literal(arg) for arg in args[1:]]
    if any(type(member) is not int for member in members):
        return [(None, f"Function '{name}' takes the members of its set as integer literals. Compare a value that can change with ==.")]
    counts = Counter(cast(list[int], members))
    return [(None, f"Function '{name}' lists {member} more than once.") for member, times in counts.items() if times > 1]


def in_member_order(name: str, args: tuple[ASTNode, ...]) -> tuple[ASTNode, ...]:
    """Put a fixed set's literal members in one order, so that the order they were written in means nothing."""
    spec = FUNCTION_SPECS.get(name)
    if spec is None or not spec.fixed_set or any(type(number_literal(arg)) is not int for arg in args[1:]):
        return args
    return (args[0], *sorted(args[1:], key=lambda arg: cast(int, number_literal(arg))))


def _active_clock(
    name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
) -> list[tuple[str | None, str]]:
    if len(args) != 3 or facts is None:
        return []
    return [
        (
            None,
            f"calls {name}() on level {level!r}, which has no active clock. "
            "Set stratum.temporal_support to 'enabled', set level.active_temporal to true and declare a positive level.day_length.",
        )
        for level, period in facts.day_lengths.items()
        if period is None or period <= 0
    ]


def _class_count(node: ASTNode) -> int | None:
    width = number_literal(node)
    return width if type(width) is int and width >= 2 else None


def _one_hot_classes(
    name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
) -> list[tuple[str | None, str]]:
    if len(args) == 2 and _class_count(args[1]) is None:
        return [(None, f"Function '{name}' classes must be an integer literal >= 2.")]
    return []


def check_index(name: str, node: ASTNode, width: int | None) -> None:
    index = number_literal(node)
    if width is not None and type(index) is int and not 0 <= index < width:
        raise IndexRangeError(f"Function '{name}' uses index {index} into width {width}. An index is 0 to {width - 1}.")


def _one_hot_width(name: str, args: tuple[ASTNode, ...], widths: list[int | None], facts: FunctionFacts | None) -> int | None:
    width = _class_count(args[1])
    check_index(name, args[0], width)
    return width


def _scatter_width(name: str, args: tuple[ASTNode, ...], widths: list[int | None], facts: FunctionFacts | None) -> int | None:
    check_index(name, args[1], widths[0])
    return widths[0]


def _same_width(name: str, args: tuple[ASTNode, ...], widths: list[int | None], facts: FunctionFacts | None) -> None:
    common_width(name, widths[0], widths[1])


def _direction_width(name: str, args: tuple[ASTNode, ...], widths: list[int | None], facts: FunctionFacts | None) -> int | None:
    if facts is None or facts.aspatial:
        return None
    if len(args) == 2:
        common_width(name, facts.position_rank, widths[1])
    return facts.position_rank


def _uniform_bounds(
    name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
) -> list[tuple[str | None, str]]:
    if len(args) == 2:
        low, high = map(number_literal, args)
        if low is not None and high is not None and low > high:
            return [
                (
                    "EXPRESSION-DRAW-RANGE",
                    f"calls {name}({low:g}, {high:g}), but a uniform draw is over [low, high) and {low:g} > {high:g}: "
                    "the range is empty. Write the lower bound first.",
                )
            ]
    return []


def _std(name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]) -> list[tuple[str | None, str]]:
    if len(args) == 2:
        std = number_literal(args[1])
        if std is not None and std < 0:
            return [
                (
                    "EXPRESSION-DRAW-RANGE",
                    f"calls {name}(..., {std:g}), but a standard deviation is not negative. Write a non-negative std.",
                )
            ]
    return []


def _affordance_reference(*, positional: bool, measurement: bool) -> LiteralRule:
    """Every call names a declared affordance. Predicates read false without a deployment.
    A measurement needs a position in every applicable level unless it has a fallback.
    An aspatial substrate already refuses every positional call.
    """

    def check(
        name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
    ) -> list[tuple[str | None, str]]:
        if not args or (positional and facts is not None and facts.aspatial):
            return []
        target = args[0]
        if not isinstance(target, Constant) or not isinstance(target.value, str):
            hint = ""
            if isinstance(target, Variable):
                hint = f' Quote it: {name}("{target.name}").'
            return [("EXPRESSION-AFFORDANCE-UNQUOTED", f"Function '{name}' takes an affordance name as a string literal.{hint}")]
        if facts is None:
            return []
        if target.value not in facts.affordances:
            return [
                (
                    "EXPRESSION-AFFORDANCE-UNKNOWN",
                    f"calls {name}({target.value!r}), but no affordance is named '{target.value}'. "
                    f"Declared affordances: {sorted(facts.affordances)}.",
                )
            ]
        metric = len(args) > 1 and isinstance(args[1], Constant) and isinstance(args[1].value, str)
        if not measurement or len(args) == (3 if metric else 2):
            return []
        remedy = "Deploy it in every level"
        if len(facts.deployed) == 1:
            remedy = "Deploy it in this level"
        return [
            (
                "EXPRESSION-AFFORDANCE-UNDEPLOYED",
                f"calls {name}({target.value!r}), but level '{level}' does not deploy '{target.value}' "
                f"(level.enabled_affordances), so it has no position there and the call has no value. "
                f"{remedy} or supply a fallback as the {'third' if metric else 'second'} argument.",
            )
            for level, deployed in sorted(facts.deployed.items())
            if target.value not in deployed
        ]

    return check


_measured_affordance = _affordance_reference(positional=True, measurement=True)
_in_range_affordance = _affordance_reference(positional=True, measurement=False)
_interacted_affordance = _affordance_reference(positional=False, measurement=False)


def _affordance_metric(
    name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
) -> list[tuple[str | None, str]]:
    if len(args) > 1 and isinstance(args[1], Constant) and isinstance(args[1].value, str):
        if args[1].value not in {"manhattan", "euclidean", "chebyshev"}:
            return [(None, f"Function '{name}' metric must be 'manhattan', 'euclidean' or 'chebyshev'.")]
    return []


def _read_spelling(node: ASTNode) -> str | None:
    """The state read ``node`` names: a variable id or ``item.<name>``; None for anything else."""
    if isinstance(node, Variable):
        return node.name
    if isinstance(node, PathAccess):
        return ".".join(node.segments)
    return None


def _bounded_argument(
    name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
) -> list[tuple[str | None, str]]:
    from townlet.vfs.namespace import SymbolKind

    if not args:
        return []
    not_a_variable: list[tuple[str | None, str]] = [
        (
            "EXPRESSION-FRACTION-UNBOUNDED",
            f"calls {name}() on something other than a variable: '{name}' scales one bounded variable by its declared "
            f"bounds, so its argument is a variable id such as {name}(energy).",
        )
    ]
    spelling = _read_spelling(args[0])
    if spelling is None:
        return not_a_variable
    symbol = symbols.get(spelling)
    if symbol is None:
        return []  # a refused read is reported as one
    if symbol.kind not in (SymbolKind.VARIABLE, SymbolKind.ITEM_STATE):
        return not_a_variable
    if facts is None or spelling in facts.bounds:
        return []  # without world facts the context's served bounds decide, at run time
    if symbol.kind == SymbolKind.VARIABLE:
        return [
            (
                "EXPRESSION-FRACTION-UNBOUNDED",
                f"calls {name}('{spelling}'), but '{spelling}' declares bounds: null: '{name}' scales a variable "
                "by its declared bounds. Declare bounds: [low, high] on it, or write the scaling out.",
            )
        ]
    return [
        (
            "EXPRESSION-FRACTION-UNBOUNDED",
            f"calls {name}({spelling}), but '{symbol.name}' declares bounds: null in a possible item group. "
            f"'{name}' scales by the bound item's declared bounds. Declare bounds: [low, high] on "
            f"'{symbol.name}' in each item group this pipeline can reach, or write the scaling out.",
        )
    ]


def _metric_at(index: int) -> LiteralRule:
    def check(
        name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
    ) -> list[tuple[str | None, str]]:
        if index < len(args):
            metric = args[index]
            if (
                not isinstance(metric, Constant)
                or not isinstance(metric.value, str)
                or metric.value.lower() not in {"manhattan", "euclidean"}
            ):
                return [(None, f"Function '{name}' metric must be a string literal 'manhattan' or 'euclidean'.")]
        return []

    return check


def _history_read(
    name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
) -> list[tuple[str | None, str]]:
    from townlet.world.expression.history import history_key

    if args and history_key(args[0]) is None:
        return [
            (
                None,
                f"Function '{name}' reads the history of a named value, but its first argument is a computed expression. "
                "If a global or agent variable can compute it, use that variable's name here.",
            )
        ]
    return []


def _history_window(label: str) -> LiteralRule:
    def check(
        name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
    ) -> list[tuple[str | None, str]]:
        if len(args) >= 2:
            argument = args[1]
            if not isinstance(argument, Constant) or type(argument.value) is not int:
                return [(None, f"Function '{name}' takes its {label} as an integer literal; got a computed value")]
            value = argument.value
            if value < 1:
                return [(None, f"Function '{name}' {label} must be positive; got {value}")]
        return []

    return check


def _history_alpha(
    name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
) -> list[tuple[str | None, str]]:
    if len(args) >= 2:
        alpha = number_literal(args[1])
        if alpha is None:
            return [(None, f"Function '{name}' takes its smoothing alpha as a numeric literal; got a computed value")]
        if not 0.0 < alpha <= 1.0:
            return [(None, f"Function '{name}' alpha must be in (0, 1]; got {alpha}")]
    return []


# --- Argument validation -----------------------------------------------------------


def arity_problem(name: str, arity: int, min_args: int, max_args: int | None) -> str | None:
    """The one wording of a wrong argument count, naming the form to write."""
    written_as = f"write {FUNCTION_SPECS[name].signature}"
    if arity < min_args:
        return f"Function '{name}' expects at least {min_args} args, got {arity}: {written_as}"
    if max_args is not None and arity > max_args:
        return f"Function '{name}' expects at most {max_args} args, got {arity}: {written_as}"
    return None


def _ensure_arg_count(name: str, args: list[str], min_args: int, max_args: int | None) -> None:
    problem = arity_problem(name, len(args), min_args, max_args)
    if problem is not None:
        raise ValueError(problem)


def _ensure_all_numeric(name: str, args: list[str]) -> None:
    if not all(arg in Numeric for arg in args):
        raise ValueError(f"Function '{name}' requires numeric args, got {args}")


def _ensure_number_or_vector(name: str, arg: str) -> None:
    if arg not in Numeric and arg not in VectorTypes:
        raise ValueError(f"Function '{name}' requires numeric args or a vector, got {arg}")


def _ensure_all_bool(name: str, args: list[str]) -> None:
    if not all(arg == "bool" for arg in args):
        raise ValueError(f"Function '{name}' requires bool args, got {args}")


def _ensure_string_arg(name: str, arg: str, position: int) -> None:
    if arg != "str":
        raise ValueError(f"Function '{name}' argument {position} must be a string literal, got {arg}")


def _reject_metric(name: str, args: list[str], index: int) -> None:
    if len(args) > index and args[index] == "str":
        raise ValueError(
            f"Function '{name}' measures with the substrate's declared distance metric and boundary "
            "(arena.yaml / stratum.yaml). Delete the metric argument."
        )


def _ensure_measurement_args(name: str, args: list[str], *, vector: bool) -> None:
    if vector:
        _reject_metric(name, args, 1)
    _ensure_arg_count(name, args, 1, 2 if vector else 3)
    _ensure_string_arg(name, args[0], 1)
    if len(args) == 1:
        return
    if vector:
        if args[1] not in VectorTypes:
            raise ValueError(f"Function '{name}' fallback must be a vector of the substrate's position width, got {args[1]}")
    else:
        if len(args) == 3:
            _ensure_string_arg(name, args[1], 2)
        if args[-1] not in Numeric and not (len(args) == 2 and args[1] == "str"):
            raise ValueError(f"Function '{name}' fallback must be a numeric scalar, got {args[-1]}")


def _ensure_int(name: str, arg: str) -> None:
    if arg != "int":
        raise ValueError(
            f"Function '{name}' requires integer argument, got {arg}. Use a literal, argmax/argmin/count_where/nearest, "
            "an int variable, agent_id, or an element of an int vector."
        )


def _ensure_bool_arg(name: str, arg: str, position: int) -> None:
    if arg != "bool":
        raise ValueError(f"Function '{name}' argument {position} must be bool, got {arg}")


def _ensure_vector_arg(name: str, arg: str, position: int) -> None:
    if arg in VectorTypes:
        return
    if arg in Numeric:
        raise ValueError(
            f"Function '{name}' argument {position} must be a vector variable (vec2i, vec3i, vec2f, vec3f, vecNi, vecNf), "
            f"got scalar {arg}. The distance between two scalars is abs(a - b)."
        )
    raise ValueError(f"Function '{name}' argument {position} must be a vector variable, got {arg}")


ElementVectorTypes = VectorTypes | {"tensor1d"}
"""Value types with exactly one element axis inside each world's row: what `gather` and
`scatter` index. A scalar type's only axis is the batch, and the batch is independent
worlds (S1), so indexing it would read or write another world's row."""


def _ensure_element_vector_arg(name: str, arg: str, position: int) -> None:
    if arg in ElementVectorTypes:
        return
    raise ValueError(
        f"Function '{name}' argument {position} must be a vector (vec2i, vec3i, vec2f, vec3f, vecNi, vecNf) or tensor1d, "
        f"got {arg}: it indexes the element axis inside one world's value. A {arg} value has no element axis, and its "
        "only row axis is the batch of independent worlds, so an index there would reach another world."
    )


def _ensure_element_update(name: str, base: str, update: str) -> None:
    """A scatter update is one element of `base`: an int into an integer vector, any number into a float one."""
    if update not in Numeric or (element_type(base) == "int" and update != "int"):
        raise ValueError(f"Function '{name}' writes one {element_type(base)} element of {base}, got {update}")


def _ensure_candidates_arg(name: str, arg: str, position: int) -> None:
    """Candidates are a tensor2d of rows, held per world.

    A vector variable's only row axis is the batch, and the batch is independent worlds
    (S1): its rows as candidates would let one world pick another world's row. So a
    vector variable is refused; a tensor2d's candidate rows sit inside each world's row.
    """
    if arg == "tensor2d":
        return
    raise ValueError(
        f"Function '{name}' argument {position} must be a tensor2d of candidate rows, got {arg}: a vector variable's rows "
        "are the batch's independent worlds, never one world's candidates"
    )


def _ensure_reference(name: str, arg: str) -> None:
    if arg not in REFERENCE_TYPES:
        raise ValueError(f"Function '{name}' requires a reference, got {arg}")


def _ensure_branches(name: str, left: str, right: str) -> None:
    if left == "str" or right == "str" or branch_type(left, right) is None:
        raise ValueError(
            f"Function '{name}' requires matching branch types, numeric promotion, or a reference and its int null; got {left} and {right}"
        )


def _ensure_matching_or_numeric(name: str, left: str, right: str) -> None:
    if left == right and left != "str":
        return
    if left in Numeric and right in Numeric:
        return
    raise ValueError(f"Function '{name}' requires matching value types or numeric promotion, got {left} and {right}")


def _ensure_optional_string_arg(name: str, args: list[str], index: int) -> None:
    if len(args) > index and args[index] != "str":
        raise ValueError(f"Function '{name}' argument {index + 1} must be a string metric literal, got {args[index]}")


def _run_validators(*validators: Callable[[], None]) -> None:
    """Execute multiple validator functions in sequence and return None."""
    for validator in validators:
        validator()


# --- Return types --------------------------------------------------------------------


def _return_numeric(args: list[str]) -> str:
    return "float" if "float" in args else "int"


def _return_bool(_: list[str]) -> str:
    return "bool"


def _return_float(_: list[str]) -> str:
    return "float"


def _return_int(_: list[str]) -> str:
    return "int"


def _return_first(args: list[str]) -> str:
    return args[0]


def _return_element(args: list[str]) -> str:
    return element_type(args[0])


def _return_vecnf(_: list[str]) -> str:
    return "vecNf"


def _return_where(args: list[str]) -> str:
    unified = branch_type(args[1], args[2])
    if unified is None:
        return args[1]
    return unified


def _return_masked_numeric(args: list[str]) -> str:
    left, right = args[0], args[1]
    if left in Numeric and right in Numeric:
        return "float" if "float" in {left, right} else "int"
    return left


def _return_float_vector(args: list[str]) -> str:
    """The float vector type of the same width as the (vector) first argument."""
    return vector_type(static_vector_width(args[0]), "float")


def _return_vector(args: list[str]) -> str:
    return vector_type(len(args), "float")


# --- Shared evaluation helpers -------------------------------------------------------


def _stack_args(args: list[torch.Tensor]) -> torch.Tensor:
    """Stack explicitly broadcast frame axes, then reduce on the argument axis."""
    return torch.stack(torch.broadcast_tensors(*args), dim=-1)


def _fold_float(args: list[torch.Tensor], op: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> torch.Tensor:
    first, *rest = (arg.to(torch.float32) for arg in args)
    return reduce(op, rest, first)


def _promote_pair(left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cast both tensors to their common promoted dtype on ``left``'s device."""
    dtype = torch.promote_types(left.dtype, right.dtype)
    return left.to(dtype=dtype), right.to(device=left.device, dtype=dtype)


def _check_vector_widths(name: str, left: torch.Tensor, right: torch.Tensor) -> None:
    if left.shape[-1] != right.shape[-1]:
        raise ValueError(f"Function '{name}' requires vectors of one width, got widths {left.shape[-1]} and {right.shape[-1]}")


def _broadcast_bool_mask(mask: torch.Tensor, rank: int) -> torch.Tensor:
    return mask.reshape(*mask.shape, *(1,) * rank)


def _scalar_int(arg: torch.Tensor, name: str) -> int:
    if arg.numel() != 1:
        raise ValueError(f"Function '{name}' expects a scalar integer argument")
    return int(arg.item())


def _scalar_float(arg: torch.Tensor, name: str) -> float:
    if arg.numel() != 1:
        raise ValueError(f"Function '{name}' expects a scalar float argument")
    return float(arg.item())


def _history_key(name: str, arg_nodes: tuple[ASTNode, ...]) -> str:
    from townlet.world.expression.history import history_key

    if not arg_nodes:
        raise ValueError(f"Function '{name}' needs the named value whose history it reads")
    key = history_key(arg_nodes[0])
    if key is None:
        raise ValueError(f"Function '{name}' reads the history of a named value: its first argument must be a variable or path")
    return key


def _get_history(context: ExecutionContext) -> TemporalHistory:
    if context.history is None:
        raise RuntimeError("Temporal operators require a TemporalHistory on the execution context")
    return context.history


def require_context(spec: FunctionSpec, context: ExecutionContext) -> None:
    """Raise unless ``context`` carries what ``spec.requires`` names.

    The compiler admits a call only where its site's read context declares the call's
    requirements, and every such site builds its context with them, so a miss here is an
    engine defect, never an authoring error.
    """
    if REQUIRES_COLLECTIONS in spec.requires and context.collection_read is None:
        raise RuntimeError(f"Engine defect: '{spec.name}' needs live collections on its execution context")
    if REQUIRES_DAY_LENGTH in spec.requires and (type(context.day_length) is not int or context.day_length <= 0):
        raise RuntimeError(f"Engine defect: '{spec.name}' needs a positive resolved level.day_length on its execution context")
    if REQUIRES_POSITIONS in spec.requires:
        missing = [
            label
            for label, value in (
                ("agent positions", context.agent_positions),
                ("affordance layout", context.affordance_layout),
                ("substrate", context.substrate),
            )
            if value is None
        ]
        if missing:
            raise RuntimeError(f"Engine defect: '{spec.name}' was evaluated without the {' and '.join(missing)} on its execution context")


@dataclass(frozen=True)
class _Spatial:
    """A position-reading call's inputs, present by ``require_context``."""

    displacement: torch.Tensor
    substrate: SpatialSubstrate


def _spatial(operands: list[Typed], context: ExecutionContext) -> _Spatial | None:
    positions, layout, substrate = context.agent_positions, context.affordance_layout, context.substrate
    assert positions is not None and layout is not None and substrate is not None, "require_context runs first"
    name = _string_arg(operands[0].value)
    if name not in context.displacements:
        target = layout.get(name)
        if target is None:
            return None
        context.displacements[name] = substrate.displacement(positions, target)
    return _Spatial(context.displacements[name], substrate)


def _missing_position(function: str, operands: list[Typed]) -> KernelResult:
    """Deployment is level-wide. Only an undeployed target selects the already evaluated fallback."""
    if len(operands) >= 2 and isinstance(operands[-1].value, torch.Tensor):
        fallback = operands[-1]
        return KernelResult(cast(torch.Tensor, fallback.value).to(dtype=torch.float32), fallback.poison, operand_traces((fallback,)))
    raise RuntimeError(
        f"Engine defect: '{function}' names affordance '{operands[0].value}', which is not in the level's affordance layout "
        "(the compiler refuses this read without a fallback)"
    )


def _string_arg(value: Any) -> str:
    return value if isinstance(value, str) else str(value)


def _metric_from_args(name: str, args: list[Any], fallback: str) -> str:
    if len(args) < 1:
        return fallback
    metric = args[0]
    if not isinstance(metric, str):
        raise ValueError(f"Function '{name}' metric must be a string literal")
    metric_l = metric.lower()
    if metric_l not in {"manhattan", "euclidean"}:
        raise ValueError(f"Function '{name}' metric must be 'manhattan' or 'euclidean', got '{metric}'")
    return metric_l


def _reduce_vector(diff: torch.Tensor, metric: str) -> torch.Tensor:
    """Collapse the trailing vector axis of a float difference under ``metric``."""
    if metric == "manhattan":
        return diff.abs().sum(dim=-1)
    return diff.pow(2).sum(dim=-1).sqrt()


def _as_float_vector(value: torch.Tensor, device: torch.device) -> torch.Tensor:
    return value.to(device=device, dtype=torch.float32)


def _distance_between(name: str, left: torch.Tensor, right: torch.Tensor, metric: str) -> torch.Tensor:
    """Distance between two vectors, reduced over the vector axis only: ``[batch, D] -> [batch]``.

    Both operands are measured in float32 so an int vector against a float vector is the
    true distance, the same in either argument order.
    """
    _check_vector_widths(name, left, right)
    diff = _as_float_vector(left, left.device) - _as_float_vector(right, left.device)
    return _reduce_vector(diff, metric)


# --- Perlin noise ---------------------------------------------------------------------


def _fade(t: torch.Tensor) -> torch.Tensor:
    return t * t * t * (t * (t * 6 - 15) + 10)


def _lerp(a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return a + t * (b - a)


def _gradient(hash_tensor: torch.Tensor, xf: torch.Tensor, yf: torch.Tensor) -> torch.Tensor:
    gradients = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=hash_tensor.device)
    g = gradients[hash_tensor % 4]
    return g[..., 0] * xf + g[..., 1] * yf


def _perlin_2d(x: torch.Tensor, y: torch.Tensor, seed: int) -> torch.Tensor:
    x = x.to(dtype=torch.float32)
    y = y.to(dtype=torch.float32)
    x, y = torch.broadcast_tensors(x, y)

    xi = torch.floor(x).to(dtype=torch.int64)
    yi = torch.floor(y).to(dtype=torch.int64)
    xf = x - xi.to(dtype=torch.float32)
    yf = y - yi.to(dtype=torch.float32)

    # The hash retains only the low 32 bits. Reduce in Python before adding to
    # the tensor so multiplying a valid int64 seed cannot overflow a Torch scalar.
    seed_hash = (seed * 1446648777) & 0xFFFFFFFF

    def _hash(ix: torch.Tensor, iy: torch.Tensor) -> torch.Tensor:
        return (ix * 374761393 + iy * 668265263 + seed_hash) & 0xFFFFFFFF

    aa = _hash(xi, yi)
    ab = _hash(xi, yi + 1)
    ba = _hash(xi + 1, yi)
    bb = _hash(xi + 1, yi + 1)

    x1 = _gradient(aa, xf, yf)
    x2 = _gradient(ba, xf - 1, yf)
    y1 = _lerp(x1, x2, _fade(xf))

    x3 = _gradient(ab, xf, yf - 1)
    x4 = _gradient(bb, xf - 1, yf - 1)
    y2 = _lerp(x3, x4, _fade(xf))

    return _lerp(y1, y2, _fade(yf))


# --- Evaluation functions -------------------------------------------------------------


def _eval_max(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return torch.max(cast(torch.Tensor, args[0]), cast(torch.Tensor, args[1]))


def _eval_min(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return torch.min(cast(torch.Tensor, args[0]), cast(torch.Tensor, args[1]))


def _eval_abs(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor | KernelResult:
    x = cast(torch.Tensor, operands[0].value)
    if x.is_floating_point():
        return torch.abs(x)
    negated, invalid = checked_int_negation(x)
    return _domain(torch.where(x < 0, negated, x), operands, element_rows(invalid, operands[0].rank))


def _eval_clamp(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return torch.clamp(args[0], min=args[1], max=args[2])


def _eval_clamp01(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return torch.clamp(cast(torch.Tensor, args[0]).to(dtype=torch.float32), min=0.0, max=1.0)


# Row purity (S1): a world's value is a function of its own row, never of how many worlds
# share its batch or where it sits. On CPU some torch kernels (``torch.sigmoid``,
# ``torch.pow``) round differently in their vectorised body and their scalar tail, so the
# same input gave a different bit pattern at a different batch size or row position.
# ``torch.exp`` and ``torch.log`` apply one routine to every element, and ``+ - * /`` are
# exactly rounded, so the kernels below are composed from those
# (tests/test_townlet/unit/world/expression/test_batch_invariance.py).


def _eval_sigmoid(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    x = cast(torch.Tensor, args[0]).to(dtype=torch.float32)
    return 1.0 / (1.0 + torch.exp(-x))


# Whole exponents up to this magnitude are computed by repeated multiplication (6 bits of
# exponent, 7 squarings); larger ones through exp and log.
_MULTIPLIED_EXPONENT = 64


def rowwise_power(base: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """``base ** exponent`` as a float32, a pure function of each row (the evaluator's float ``**``).

    Every step is an exactly rounded float64 operation or ``exp``/``log``, which apply one
    routine to every element, then one rounding to float32:

    - A whole exponent with ``|y| <= 64`` multiplies by repeated squaring (the reciprocal
      for ``y < 0``). The sign follows from the base. ``x ** 2`` is exact in float64 for any
      float32 ``x``, so it rounds correctly, ties to even included; so is any product that
      fits 53 bits (small integers to small powers).
    - Any other ordinary case is ``exp(y * log|x|)``, signed by the parity of a whole
      exponent: within 1e-13 relative of the exact power, so it rounds correctly except
      within that distance of a float32 rounding midpoint, the same way on every row.
    - A zero, infinite or NaN operand, ``y == 0``, ``|x| == 1`` and a negative base with a
      fractional exponent take ``torch.pow``'s value, exact there on either kernel path.
      Every NaN result is the one quiet NaN.
    """
    x, y = torch.broadcast_tensors(base.to(dtype=torch.float64), exponent.to(dtype=torch.float64))
    whole = y == torch.floor(y)
    ordinary = x.isfinite() & y.isfinite() & (x != 0) & (y != 0) & (x.abs() != 1) & ((x > 0) | whole)
    magnitude = torch.exp(y * torch.log(x.abs()))
    signed = torch.where((x < 0) & whole & (torch.remainder(y, 2.0) == 1.0), -magnitude, magnitude)
    multiplied = ordinary & whole & (y.abs() <= _MULTIPLIED_EXPONENT)
    remaining = torch.where(multiplied, y.abs(), 0.0).to(dtype=torch.int64)
    product, square = torch.ones_like(x), x
    for _bit in range(_MULTIPLIED_EXPONENT.bit_length()):
        product = torch.where((remaining & 1) == 1, product * square, product)
        square, remaining = square * square, remaining >> 1
    product = torch.where(y < 0, 1.0 / product, product)
    value = torch.where(multiplied, product, signed)
    result = torch.where(ordinary, value, torch.pow(x, y)).to(dtype=torch.float32)
    return torch.where(result.isnan(), torch.tensor(math.nan, dtype=torch.float32, device=result.device), result)


_INT64_MIN, _INT64_MAX = -(1 << 63), (1 << 63) - 1


def _int_root(value: int, degree: int) -> int:
    """The largest non-negative ``r`` with ``r ** degree <= value``, exactly, in Python ints."""
    root = int(round(value ** (1.0 / degree)))
    while root**degree > value:
        root -= 1
    while (root + 1) ** degree <= value:
        root += 1
    return root


def _int_power_bounds() -> tuple[torch.Tensor, torch.Tensor]:
    """The lowest and highest int64 base whose power stays in int64, per exponent 0..64.

    Exponents 0 and 1 admit every base. From 64 on only ``-1``, ``0`` and ``1`` (row 64 stands
    for every larger exponent). An odd exponent admits one more negative base where the power
    reaches exactly ``-2 ** 63`` (``(-2) ** 63``)."""
    low, high = [_INT64_MIN, _INT64_MIN], [_INT64_MAX, _INT64_MAX]
    for exponent in range(2, 64):
        top = _int_root(_INT64_MAX, exponent)
        low.append(-_int_root(-_INT64_MIN, exponent) if exponent % 2 else -top)
        high.append(top)
    low.append(-1)
    high.append(1)
    return torch.tensor(low, dtype=torch.int64), torch.tensor(high, dtype=torch.int64)


_INT_POWER_LOW, _INT_POWER_HIGH = _int_power_bounds()
_INT_POWER_ROW_MAX = 64  # the bounds row standing for every exponent from 64 on


def checked_int_power(base: torch.Tensor, exponent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The evaluator's ``int ** int``: the exact int64 power and the rows outside its domain.

    A negative exponent has no integer result, and a power beyond int64 is not representable;
    both mark their row, which holds ``0``. Elsewhere the power is exact: int64 arithmetic is
    exact modulo ``2 ** 64``, so an in-range power computed with wrapping intermediates is the
    true one. Every step is integer and elementwise, so each row is a pure function of its
    operands (S1)."""
    x, y = torch.broadcast_tensors(base.to(dtype=torch.int64), exponent.to(dtype=torch.int64))
    row = y.clamp(0, _INT_POWER_ROW_MAX)
    low, high = _INT_POWER_LOW.to(device=x.device)[row], _INT_POWER_HIGH.to(device=x.device)[row]
    invalid = (y < 0) | (x < low) | (x > high)
    value = torch.pow(torch.where(invalid, 0, x), torch.where(invalid, 1, y))
    return value, invalid


def checked_int_arithmetic(op: OperatorType, left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Integer ``+``, ``-`` or ``*``: the exact result and the elements whose result leaves the int range.

    torch's integer arithmetic wraps modulo ``2 ** bits``. The wrapped result ``r`` decides
    overflow exactly: a sum overflows when both operands share a sign that ``r`` does not
    (``(a ^ r) & (b ^ r) < 0``), a difference when the operands' signs differ and ``r``'s
    differs from ``a``'s (``(a ^ b) & (a ^ r) < 0``), and a product when ``r / a`` (truncated)
    is not ``b``, or ``-1 * min``. A marked element holds ``0``. Every step is integer and
    elementwise, so each row is a pure function of its operands (S1)."""
    a, b = torch.broadcast_tensors(*_promote_pair(left, right))
    if op == OperatorType.ADD:
        result = a + b
        invalid = torch.bitwise_and(a ^ result, b ^ result) < 0
    elif op == OperatorType.SUB:
        result = a - b
        invalid = torch.bitwise_and(a ^ b, a ^ result) < 0
    elif op == OperatorType.MUL:
        result = a * b
        lowest = torch.iinfo(a.dtype).min
        unit = (a == 0) | (a == -1)
        quotient = torch.div(result, torch.where(unit, 1, a), rounding_mode="trunc")
        invalid = (~unit & (quotient != b)) | ((a == -1) & (b == lowest))
    else:
        raise ValueError(f"No checked integer kernel for operator {op.value}")
    return torch.where(invalid, 0, result), invalid


def checked_int_negation(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Integer ``-x`` (and ``abs``'s negative half): only the type's minimum has no negation in range."""
    invalid = value == torch.iinfo(value.dtype).min
    return torch.where(invalid, 0, -value), invalid


def element_rows(invalid: torch.Tensor, rank: int) -> torch.Tensor:
    """Per-element marks reduced to one mark per row over ``rank`` trailing element axes."""
    return invalid.flatten(start_dim=invalid.ndim - rank).any(dim=-1) if rank else invalid


def _eval_tanh(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return torch.tanh(cast(torch.Tensor, args[0]).to(dtype=torch.float32))


def _eval_smoothstep(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    edge0, edge1, x = (cast(torch.Tensor, arg).to(dtype=torch.float32) for arg in args)
    t = torch.clamp((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# Core maths. Each kernel is one elementwise torch operation (or exactly rounded
# arithmetic) on float32, so a row's value depends only on that row on CPU and on CUDA
# (test_maths_functions.py, test_function_batch_invariance.py). A partial function computes on a safe substitute and
# poisons the rows outside its domain, as ``phase_sin`` does: the poison travels with the
# value, ``where`` and ``if`` select it away, and only a live row raises.


def _float32(operand: Typed) -> torch.Tensor:
    return cast(torch.Tensor, operand.value).to(dtype=torch.float32)


def _eval_exp(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    value = torch.exp(_float32(operands[0]))
    invalid = ~value.isfinite()
    return _domain(torch.where(invalid, 1.0, value), operands, invalid)


def _eval_log(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    x = _float32(operands[0])
    invalid = ~(x > 0)  # a NaN argument is outside the domain too
    return _domain(torch.log(torch.where(invalid, 1.0, x)), operands, invalid)


def _eval_sqrt(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    x = _float32(operands[0])
    invalid = ~(x >= 0)  # a NaN argument is outside the domain too
    return _domain(torch.sqrt(torch.where(invalid, 1.0, x)), operands, invalid)


def _eval_sin(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    return torch.sin(_float32(operands[0]))


def _eval_cos(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    return torch.cos(_float32(operands[0]))


def _eval_vector(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    return _stack_args([_float32(operand) for operand in operands])


def _rounding(
    kernel: Callable[[torch.Tensor], torch.Tensor],
) -> Callable[[list[Typed], ExecutionContext, tuple[ASTNode, ...]], torch.Tensor]:
    """A rounding function, per element: integers are already whole and return unchanged."""

    def evaluate(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
        x = cast(torch.Tensor, operands[0].value)
        return kernel(x.to(dtype=torch.float32)) if x.is_floating_point() else x

    return evaluate


def _eval_sign(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    x = cast(torch.Tensor, operands[0].value)
    # torch.sign gives +0.0 for both zeros.
    return torch.sign(x.to(dtype=torch.float32) if x.is_floating_point() else x)


def _eval_lerp(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    a, b, t = (_float32(operand) for operand in operands)
    # Not torch.lerp, whose formula switches at t = 0.5.
    return a + (b - a) * t


def _eval_step(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    edge, x = (_float32(operand) for operand in operands)
    return torch.where(x >= edge, 1.0, 0.0)


def _eval_xor(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    return torch.logical_xor(cast(torch.Tensor, operands[0].value), cast(torch.Tensor, operands[1].value))


def _eval_one_of(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    query, members = (cast(torch.Tensor, operand.value) for operand in operands)
    if not len(members):
        return torch.zeros_like(query, dtype=torch.bool)
    # Halving a sorted set compares int64 values exactly. A query above every member lands past the end.
    at = torch.searchsorted(members, query.contiguous()).clamp(max=len(members) - 1)
    return members[at] == query


def _eval_mean(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return _fold_float(args, operator.add) / len(args)


def _eval_variance(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    mean = _fold_float(args, operator.add) / len(args)
    return _fold_float([(arg.to(torch.float32) - mean).square() for arg in args], operator.add) / len(args)


def _eval_sum(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return _fold_float(args, operator.add)


def _eval_product(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return _fold_float(args, operator.mul)


def _eval_min_all(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return torch.min(_stack_args(args), dim=-1).values


def _eval_max_all(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return torch.max(_stack_args(args), dim=-1).values


def _eval_count_where(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return torch.sum(_stack_args(args).to(dtype=torch.int64), dim=-1)


def _eval_argmin(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return torch.argmin(_stack_args(args), dim=-1)


def _eval_argmax(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return torch.argmax(_stack_args(args), dim=-1)


def _eval_threshold(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    value, low, high = args
    return torch.where(value >= high, torch.ones_like(value, dtype=torch.bool), value > low)


def _eval_all(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return torch.all(_stack_args(args).bool(), dim=-1)


def _eval_any(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return torch.any(_stack_args(args).bool(), dim=-1)


def _eval_is_null(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    return cast(torch.Tensor, operands[0].value) == -1


def _eval_where(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    condition, if_true, if_false = operands
    return _select(condition, if_true, if_false)


def _select(condition: Typed, if_true: Typed, if_false: Typed) -> KernelResult:
    """Select each row's value and propagate only the selected branch's domain errors."""
    mask = _broadcast_bool_mask(cast(torch.Tensor, condition.value), if_true.rank)
    return KernelResult(
        torch.where(mask, cast(torch.Tensor, if_true.value), cast(torch.Tensor, if_false.value)),
        select_poison(condition, if_true.poison, if_false.poison),
        selected_traces(condition, if_true, if_false),
    )


def _eval_masked_add(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    args: list[Any] = [operand.value for operand in operands]
    value, delta, mask = _promote_pair(args[0], args[1]) + (args[2],)
    selected = _broadcast_bool_mask(mask, operands[0].rank)
    poison = union_poison((operands[0].poison, select_poison(operands[2], operands[1].poison, None)))
    traces = operand_traces(operands[:1]) + selected_traces(operands[2], operands[1], None)
    if value.is_floating_point():
        return KernelResult(torch.where(selected, value + delta, value), poison, traces)
    # An int sum that leaves the int range marks its row only where the mask selects it.
    added, invalid = checked_int_arithmetic(OperatorType.ADD, value, delta)
    overflow = element_rows(invalid & selected, operands[0].rank)
    return KernelResult(torch.where(selected, added, value), union_poison((poison, overflow)), traces)


def _eval_masked_set(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    args: list[Any] = [operand.value for operand in operands]
    value, replacement, mask = _promote_pair(args[0], args[1]) + (args[2],)
    return KernelResult(
        torch.where(_broadcast_bool_mask(mask, operands[0].rank), replacement, value),
        select_poison(operands[2], operands[1].poison, operands[0].poison),
        selected_traces(operands[2], operands[1], operands[0]),
    )


def _domain(value: torch.Tensor, operands: list[Typed], invalid: torch.Tensor) -> KernelResult:
    return KernelResult(value, union_poison((union_poison(arg.poison for arg in operands), invalid)), operand_traces(operands))


def _element_broadcast(values: torch.Tensor, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`values` ``[..., D]`` and integer `indices` ``[...]`` broadcast to one leading shape.

    The index addresses the element axis (the last) inside each row; it never addresses
    the batch axis, so every row reads and writes its own world's value (S1).
    """
    width = int(values.shape[-1])
    indices = indices.to(device=values.device, dtype=torch.long)
    invalid = (indices < 0) | (indices >= width)
    indices = indices.clamp(0, width - 1)
    leading = torch.broadcast_shapes(values.shape[:-1], indices.shape)
    return values.expand(*leading, width), indices.expand(leading), invalid


def _eval_gather(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    args: list[Any] = [operand.value for operand in operands]
    values, indices, invalid = _element_broadcast(cast(torch.Tensor, args[0]), cast(torch.Tensor, args[1]))
    gathered = torch.gather(values, -1, indices.unsqueeze(-1)).squeeze(-1)
    return _domain(gathered, operands, invalid)._replace(indexed_read=(args[1], values.shape[-1], operands[1].poison))


def _eval_scatter(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    args: list[Any] = [operand.value for operand in operands]
    base = cast(torch.Tensor, args[0])
    update = cast(torch.Tensor, args[2]).to(device=base.device, dtype=base.dtype)
    leading = torch.broadcast_shapes(base.shape[:-1], cast(torch.Tensor, args[1]).shape, update.shape)
    values, indices, invalid = _element_broadcast(base.expand(*leading, base.shape[-1]), cast(torch.Tensor, args[1]))
    mask = torch.nn.functional.one_hot(indices, num_classes=int(values.shape[-1])).bool()
    updated = torch.where(mask, update.expand(leading).unsqueeze(-1), values)
    return _domain(updated, operands, invalid)._replace(indexed_read=(args[1], values.shape[-1], operands[1].poison))


def _eval_one_hot(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    args: list[Any] = [operand.value for operand in operands]
    indices, class_count = args
    classes = _scalar_int(class_count, "one_hot")
    if classes < 2:
        raise ValueError("Function 'one_hot' requires at least 2 classes")
    invalid = (indices < 0) | (indices >= classes)
    safe = indices.to(dtype=torch.long).clamp(0, classes - 1)
    encoded = torch.nn.functional.one_hot(safe, num_classes=classes).to(torch.float32)
    return _domain(encoded, operands, invalid)._replace(indexed_read=(indices, classes, operands[0].poison))


def _eval_normalize(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    vector = cast(torch.Tensor, args[0]).to(dtype=torch.float32)
    norm = torch.clamp(vector.pow(2).sum(dim=-1, keepdim=True).sqrt(), min=1e-8)
    return vector / norm


def _draw(name: str, kind: str, like: torch.Tensor, context: ExecutionContext) -> torch.Tensor:
    """One independent draw per element of the context's joined shape (``SHAPE_DRAW``).

    A VFS context (a profile variable, an action write, a transition-rule write) carries
    its owner's counter-based draw sites, ``context.draws``: every element is a pure
    function of the run seed, the episode, the tick, the draw site, its world and its
    position, so world ``w``'s draws depend neither on the batch size nor on any other
    world (S1), and a literal-only call still draws once per element of the context
    (per world, per agent row, per ``[world, affordance]`` row). A command pipeline is
    bound to one world and carries that world's generator as ``context.rng``. A context
    carrying neither is refused: there is no ambient stream to fall back on (S1).
    """
    if context.draws is not None:
        if kind == "uniform":
            return context.draws.uniform(name, like)
        return context.draws.normal(name, like)
    if context.rng is None:
        raise RuntimeError(f"Engine defect: function '{name}' draws in a context with neither identity draws nor a world stream")
    if kind == "uniform":
        return torch.rand(like.shape, device=like.device, generator=context.rng)
    return torch.randn(like.shape, device=like.device, generator=context.rng)


def _eval_normal_dist(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    like = torch.zeros(context.frame.shape, device=context.device)
    if not args:
        return _draw("normal_dist", "normal", like, context)
    mean = cast(torch.Tensor, args[0]).to(dtype=torch.float32)
    if len(args) == 1:
        return _draw("normal_dist", "normal", like, context) + mean
    std = cast(torch.Tensor, args[1]).to(device=mean.device, dtype=torch.float32)
    return _draw("normal_dist", "normal", like, context) * std + mean


def _eval_uniform(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    like = torch.zeros(context.frame.shape, device=context.device)
    if not args:
        return _draw("uniform", "uniform", like, context)
    low = cast(torch.Tensor, args[0]).to(dtype=torch.float32)
    if len(args) == 1:
        return _draw("uniform", "uniform", like, context)
    high = cast(torch.Tensor, args[1]).to(device=low.device, dtype=torch.float32)
    draw = _draw("uniform", "uniform", like, context)
    # Float32 endpoints can span more than float32 can represent as a difference.
    sample = torch.lerp(low.double(), high.double(), draw.double()).float()
    # Narrowing can round an interior sample onto the exclusive endpoint.
    return torch.where(sample == high, torch.nextafter(high, low), sample)


def _eval_perlin_noise(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    x = cast(torch.Tensor, operands[0].value)
    y = cast(torch.Tensor, operands[1].value) if len(operands) > 1 else torch.zeros_like(x)
    seed = _scalar_int(cast(torch.Tensor, operands[2].value), "perlin_noise") if len(operands) > 2 else 0
    return _perlin_2d(x, y, seed)


def _wrap_float_ticks(whole: torch.Tensor, period: int) -> torch.Tensor:
    """Take a finite float32 integer modulo a long day without narrowing either operand."""
    # A float can be larger than int64. fmod keeps the signed residue small enough
    # to convert even for a negative time just before the end of a very long day.
    ticks = whole.double()
    divisor = float(period)
    residue = torch.fmod(ticks, divisor)
    wrapped = torch.remainder(residue.long(), period)
    difference = int(divisor) - period
    if difference == 0:
        return wrapped

    # A period above 2**53 may round to a different integer in double. In that case
    # ticks = quotient * divisor + residue, so add quotient * difference modulo period.
    # For finite float32 ticks the quotient has at most 75 bits. Recover it in two
    # exact blocks (at most 43 and 32 bits) and reduce the high correction once more.
    block = 2**32
    low = torch.fmod(ticks, divisor * block)
    high_turns = torch.round((ticks - low) / (divisor * block))
    low_turns = torch.round((low - residue) / divisor)
    correction = high_turns * difference * block
    extra = torch.fmod(correction, divisor)
    extra_turns = torch.round((correction - extra) / divisor)
    for delta in (extra.long(), (low_turns + extra_turns).long() * difference):
        # Start in [-period, 0) for a positive adjustment so int64 addition stays in range.
        wrapped = torch.remainder(torch.where(delta > 0, wrapped - period, wrapped) + delta, period)
    return wrapped


def _clock_point(value: torch.Tensor, period: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Order points around the day by their nearest tick and a signed offset."""
    if not value.is_floating_point():
        return torch.remainder(value, period), None
    # Adding a day to a small negative time can erase its fraction. Split first,
    # using offsets in [-0.5, 0.5) so equivalent half ticks always sort together.
    whole = torch.round(value)
    offset = value - whole
    carry = (offset == 0.5).to(value.dtype)
    whole = whole + carry
    offset = offset - carry
    if period <= 2**24:
        return torch.remainder(whole, period).long(), offset
    return _wrap_float_ticks(whole, period), offset


def _clock_before(left: tuple[torch.Tensor, torch.Tensor | None], right: tuple[torch.Tensor, torch.Tensor | None]) -> torch.Tensor:
    first, first_offset = left
    second, second_offset = right
    before = first < second
    if first_offset is None:
        if second_offset is None:
            return before
        return before | ((first == second) & (second_offset > 0))
    if second_offset is None:
        return before | ((first == second) & (first_offset < 0))
    return before | ((first == second) & (first_offset < second_offset))


@lru_cache
def _literal_window(start: str | int, end: str | int, period: int) -> tuple[int, int, bool]:
    """Compile decimal endpoints to the first included tick and the number of open ticks."""
    lower = Fraction(start) % period
    length = (Fraction(end) - lower) % period
    first = math.ceil(lower)
    if not length:
        return first, period, True
    return first, math.ceil(lower + length) - first, False


@lru_cache
def _literal_point(exact: str, period: int) -> tuple[int, float]:
    """Reduce before rounding, including the offset of a literal near an integer."""
    value = Fraction(exact)
    whole = math.floor(value + Fraction(1, 2))
    return whole % period, float(value - whole)


def _window_point(value: torch.Tensor, node: ASTNode, period: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(node, WindowBound):
        whole, offset = _literal_point(node.exact, period)
        return torch.full_like(value, whole, dtype=torch.long), torch.full_like(value, offset, dtype=torch.float64)
    return _clock_point(value, period)


def _exact_endpoint(node: ASTNode) -> str | int | None:
    if isinstance(node, WindowBound):
        return node.exact
    value = number_literal(node)
    return value if type(value) is int else None


def _eval_time_in_window(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    period = context.day_length
    assert period is not None  # require_context checks the resolved period before evaluation.
    time, start_raw, end_raw = (cast(torch.Tensor, operand.value) for operand in operands)
    left, right = _exact_endpoint(arg_nodes[1]), _exact_endpoint(arg_nodes[2])
    if left is not None and right is not None:
        first, count, full = _literal_window(left, right, period)
        if full:
            return torch.ones_like(time, dtype=torch.bool)
        if not time.is_floating_point():
            # Reduce before shifting so neither a negative input nor a long day
            # overflows int64. Both endpoints remain exact decimal rationals.
            return torch.remainder(torch.remainder(time, period) - first, period) < count
    hour = _clock_point(time, period)
    start = _window_point(start_raw, arg_nodes[1], period)
    end = _window_point(end_raw, arg_nodes[2], period)
    after_start = ~_clock_before(hour, start)
    before_end = _clock_before(hour, end)
    # Equal endpoints use the wrapping case, which covers the whole day.
    return torch.where(_clock_before(start, end), after_start & before_end, after_start | before_end)


def integer_remainder_float(value: torch.Tensor, divisor: torch.Tensor) -> torch.Tensor:
    """Reduce both exact parts of a signed integer before producing a fractional result."""
    # The low bits would be lost by converting a value beyond 2**53 to
    # binary64 before reduction. Both parts are exactly representable.
    low = value % (1 << 32)
    high = (value - low).double()
    modulus = divisor.double()
    return torch.remainder(torch.fmod(high, modulus) + torch.fmod(low.double(), modulus), modulus)


def _phase_radians(value: torch.Tensor, period: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    invalid = period <= 0
    divisor = torch.where(invalid, 1, period)
    if not value.is_floating_point() and not divisor.is_floating_point():
        reduced = torch.remainder(value, divisor).double()
    elif not value.is_floating_point():
        reduced = integer_remainder_float(value, divisor)
    else:
        divisor = divisor.double()
        reduced = torch.remainder(value.double(), divisor)
    return reduced * math.tau / divisor, invalid


def _eval_phase_sin(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    args: list[Any] = [operand.value for operand in operands]
    radians, invalid = _phase_radians(args[0], args[1])
    return _domain(torch.sin(radians).float(), operands, invalid)


def _eval_phase_cos(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    args: list[Any] = [operand.value for operand in operands]
    radians, invalid = _phase_radians(args[0], args[1])
    return _domain(torch.cos(radians).float(), operands, invalid)


def _eval_lag(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return _get_history(context).lag(_history_key("lag", arg_nodes), _scalar_int(args[1], "lag"))


def _eval_delta(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor | KernelResult:
    args: list[Any] = [operand.value for operand in operands]
    current = cast(torch.Tensor, args[0])
    previous = _get_history(context).lag(_history_key("delta", arg_nodes), 1).to(current.dtype)
    if current.is_floating_point():
        return current - previous
    difference, invalid = checked_int_arithmetic(OperatorType.SUB, current, previous)
    return _domain(difference, operands, element_rows(invalid, operands[0].rank))


def _eval_moving_average(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    current = cast(torch.Tensor, args[0])
    key = _history_key("moving_average", arg_nodes)
    return _get_history(context).moving_average(key, current, _scalar_int(args[1], "moving_average"))


def _eval_ema(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return _get_history(context).ema(_history_key("ema", arg_nodes), _scalar_float(args[1], "ema"), cast(torch.Tensor, args[0]))


def _eval_rate_of_change(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    window = _scalar_int(args[1], "rate_of_change")
    lagged = _get_history(context).lag(_history_key("rate_of_change", arg_nodes), window)
    current = cast(torch.Tensor, args[0])
    difference = current.double() - lagged.double()
    if not current.is_floating_point():
        # Subtract before conversion when a large common part cancels. Opposite
        # signs can overflow int64 and lose no leading bits to cancellation.
        same_sign = (current < 0) == (lagged < 0)
        difference = torch.where(same_sign, (current - lagged).double(), difference)
    return (difference / window).float()


def _eval_rising_edge(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    previous = _get_history(context).lag(_history_key("rising_edge", arg_nodes), 1).to(torch.bool)
    return torch.logical_and(cast(torch.Tensor, args[0]), torch.logical_not(previous))


def _eval_falling_edge(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    previous = _get_history(context).lag(_history_key("falling_edge", arg_nodes), 1).to(torch.bool)
    return torch.logical_and(torch.logical_not(cast(torch.Tensor, args[0])), previous)


def _eval_distance(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return _distance_between("distance", args[0], args[1], _metric_from_args("distance", args[2:], "euclidean"))


def _eval_manhattan_distance(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    return _distance_between("manhattan_distance", args[0], args[1], "manhattan")


def _eval_within_radius(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    distance = _distance_between("within_radius", args[0], args[1], _metric_from_args("within_radius", args[3:], "euclidean"))
    radius = cast(torch.Tensor, args[2]).to(device=distance.device, dtype=distance.dtype)
    return distance <= radius


def _eval_nearest(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    args: list[Any] = [operand.value for operand in operands]
    points = cast(torch.Tensor, args[0])
    candidates = _as_float_vector(cast(torch.Tensor, args[1]), points.device)
    # Candidates are [..., K, D] with the point's leading (per-world) axes: each point
    # chooses among its own world's rows only.
    _check_vector_widths("nearest", points, candidates)
    diff = _as_float_vector(points, points.device).unsqueeze(-2) - candidates
    distances = _reduce_vector(diff, _metric_from_args("nearest", args[2:], "euclidean"))
    return torch.argmin(distances, dim=-1)


def _eval_distance_to_affordance(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    spatial = _spatial(operands, context)
    if spatial is None:
        return _missing_position("distance_to_affordance", operands)
    # Grid Manhattan and Chebyshev distances can be integral. Both branches return float32.
    distance = spatial.substrate.measure_displacement(
        spatial.displacement, operands[1].value if len(operands) > 1 and isinstance(operands[1].value, str) else None
    )
    return KernelResult(distance.to(dtype=torch.float32), None)


def _eval_in_range(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    radius = cast(torch.Tensor, operands[1].value)
    invalid = radius < 0
    spatial = _spatial(operands, context)
    if spatial is None:
        # The compiler admits only declared names, so this level does not deploy it: nothing is in range.
        undeployed = torch.zeros(context.frame.shape, dtype=torch.bool, device=context.device)
        return _domain(undeployed, operands, invalid)
    distance = spatial.substrate.measure_displacement(spatial.displacement, None)
    return _domain(distance <= torch.where(invalid, 0.0, radius), operands, invalid)


def _eval_direction_to_affordance(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    if len(operands) == 2:
        assert context.agent_positions is not None, "require_context runs first"
        _check_vector_widths("direction_to_affordance", context.agent_positions, cast(torch.Tensor, operands[1].value))
    spatial = _spatial(operands, context)
    if spatial is None:
        return _missing_position("direction_to_affordance", operands)
    vector = spatial.displacement
    norm = spatial.substrate.measure_displacement(vector, None).unsqueeze(-1)
    return KernelResult(torch.where(norm > 0, vector / norm, torch.zeros_like(vector)).float(), None)


def _interactions(context: ExecutionContext) -> InteractionSlots:
    if context.interactions is None:
        raise RuntimeError("Interaction functions require this step's interactions on the execution context")
    return context.interactions


def _slot_hits(context: ExecutionContext, slots: torch.Tensor, name: str) -> torch.Tensor:
    slot = _interactions(context).slots.get(name)
    if slot is None:
        return torch.zeros(context.frame.shape, dtype=torch.bool, device=slots.device)
    return slots == slot


def _eval_completed(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    return _slot_hits(context, _interactions(context).completed, _string_arg(operands[0].value))


def _eval_interacted(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    return _slot_hits(context, _interactions(context).interacted, _string_arg(operands[0].value))


def _eval_interrupted(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    return _slot_hits(context, _interactions(context).interrupted, _string_arg(operands[0].value))


def _eval_interaction_progress(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    interactions = _interactions(context)
    name = _string_arg(operands[0].value)
    duration = interactions.durations.get(name)
    if duration is None:
        # Instant and undeployed affordances cannot have an unfinished interaction.
        return torch.zeros_like(interactions.ticks, dtype=torch.float32)
    ongoing = _slot_hits(context, interactions.interacted, name)
    return torch.where(ongoing, interactions.ticks, 0).to(torch.float32) / duration


def _eval_acted(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    actions = _interactions(context).actions
    if actions is None:
        raise RuntimeError("acted() requires this step's actions on the execution context")
    return actions.acted == actions.ids[_string_arg(operands[0].value)]


def _eval_acted_movement(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    actions = _interactions(context).actions
    if actions is None:
        raise RuntimeError("acted_movement() requires this step's actions on the execution context")
    return actions.moved


def _eval_fraction(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
    spelling = _read_spelling(arg_nodes[0])
    if spelling is None:
        raise ValueError("Function 'fraction' takes a variable id")
    bounds = context.variable_bounds
    if bounds is None or spelling not in bounds:
        # The compiler admits fraction() only where its read context carries the bounds, and only
        # over a bounded variable; an evaluation without them is an engine defect.
        raise RuntimeError(
            f"fraction({spelling}) was evaluated without the declared bounds of '{spelling}' on its execution context: "
            "the read context that admitted it must carry the variable bounds"
        )
    low, high = bounds[spelling]
    # The reward calculator's normalisation, operation for operation: subtract the
    # declared floor, then divide by the float32 span.
    return (cast(torch.Tensor, operands[0].value) - low) / (high - low)


# --- Agent reductions -----------------------------------------------------------------------


def _per_world_free_argument(
    name: str, args: tuple[ASTNode, ...], facts: FunctionFacts | None, symbols: Mapping[str, Symbol]
) -> list[tuple[str | None, str]]:
    """Refuse a draw or ``agent_id`` anywhere in a reduction's argument. Each is one value per world
    that coincides with one per agent while a world has one agent, and would diverge when it has more."""
    from townlet.world.expression.references import ENGINE_AGENT_ID

    for node in walk_nodes(args):
        if isinstance(node, FunctionCall):
            spec = FUNCTION_SPECS.get(node.function_name)
            if spec is not None and spec.shape == SHAPE_DRAW:
                return [
                    (
                        None,
                        f"calls {name}() over a draw ({node.function_name}): a reduction's argument may not draw, because "
                        "a draw per world and a draw per agent are not the same value once a world has several agents. "
                        "Draw in a global expression variable and read it outside the reduction.",
                    )
                ]
        if isinstance(node, Variable) and node.name == ENGINE_AGENT_ID:
            return [
                (
                    None,
                    f"calls {name}() over '{ENGINE_AGENT_ID}': a reduction's argument may not read it, because today it is "
                    "the world's index in the batch, not an agent's id within the world, and the two differ once a world "
                    "has several agents.",
                )
            ]
    return []


def _eval_over(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    """One candidate in each world (S1). A filter selects its value or the world's fallback.

    All six operations reduce a singleton to its value. Selection masks domain errors
    in the unused branch. Neither worlds nor a target's affordance rows are candidate axes.
    """
    value, predicate, empty = operands
    return _select(predicate, value, empty)


def _eval_mean_over(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> KernelResult:
    """A mean always returns float32, whichever branch the filter selects."""
    selected = _eval_over(operands, context, arg_nodes)
    return KernelResult(selected.value.to(dtype=torch.float32), selected.poison, selected.traces)


# --- Registry -----------------------------------------------------------------------------

FUNCTION_SPECS: dict[str, FunctionSpec] = {}


def _register(spec: FunctionSpec) -> None:
    if spec.name in FUNCTION_SPECS:
        raise ValueError(f"Expression function '{spec.name}' registered twice")
    if spec.family not in FAMILY_ORDER:
        raise ValueError(f"Expression function '{spec.name}' names unknown family {spec.family!r}")
    if spec.shape not in SHAPES:
        raise ValueError(f"Expression function '{spec.name}' names unknown shape rule {spec.shape!r}")
    FUNCTION_SPECS[spec.name] = spec


def _numeric_spec(
    name: str,
    *,
    signature: str,
    summary: str,
    returns: str,
    family: str,
    arity: int,
    return_type: Callable[[list[str]], str],
    eval_fn: Callable[[list[Typed], ExecutionContext, tuple[ASTNode, ...]], torch.Tensor | KernelResult],
    literal_rules: tuple[LiteralRule, ...],
    requires: tuple[str, ...],
) -> FunctionSpec:
    """A fixed-arity function over numeric scalars."""
    return FunctionSpec(
        name=name,
        signature=signature,
        summary=summary,
        returns=returns,
        family=family,
        requires=requires,
        shape=SHAPE_POINTWISE,
        min_args=arity,
        max_args=arity,
        return_type=return_type,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count(name, args, arity, arity), lambda: _ensure_all_numeric(name, args)
        ),
        eval_fn=eval_fn,
        literal_rules=literal_rules,
    )


def _variadic_spec(
    name: str,
    *,
    signature: str,
    summary: str,
    returns: str,
    family: str,
    return_type: Callable[[list[str]], str],
    element_check: Callable[[str, list[str]], None],
    eval_fn: Callable[[list[Typed], ExecutionContext, tuple[ASTNode, ...]], torch.Tensor | KernelResult],
    literal_rules: tuple[LiteralRule, ...],
) -> FunctionSpec:
    """A function over one or more arguments of one type family, reduced across the arguments."""
    return FunctionSpec(
        name=name,
        signature=signature,
        summary=summary,
        returns=returns,
        family=family,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=1,
        max_args=None,
        return_type=return_type,
        validate_args=lambda args: _run_validators(lambda: _ensure_arg_count(name, args, 1, None), lambda: element_check(name, args)),
        eval_fn=eval_fn,
        literal_rules=literal_rules,
    )


NUMERIC_RETURNS = "int when every argument is int, else float"

# --- Math ---
_register(
    _numeric_spec(
        "max",
        signature="max(a, b)",
        summary="Element-wise maximum of two numbers.",
        returns=NUMERIC_RETURNS,
        family=FAMILY_MATH,
        arity=2,
        return_type=_return_numeric,
        eval_fn=_eval_max,
        requires=(),
        literal_rules=(),
    )
)
_register(
    _numeric_spec(
        "min",
        signature="min(a, b)",
        summary="Element-wise minimum of two numbers.",
        returns=NUMERIC_RETURNS,
        family=FAMILY_MATH,
        arity=2,
        return_type=_return_numeric,
        eval_fn=_eval_min,
        requires=(),
        literal_rules=(),
    )
)
_register(
    _numeric_spec(
        "abs",
        signature="abs(x)",
        summary="Absolute value.",
        returns=NUMERIC_RETURNS,
        family=FAMILY_MATH,
        arity=1,
        return_type=_return_numeric,
        eval_fn=_eval_abs,
        requires=(),
        literal_rules=(),
    )
)
_register(
    _numeric_spec(
        "clamp",
        signature="clamp(x, low, high)",
        summary="Clamp `x` into `[low, high]`.",
        returns=NUMERIC_RETURNS,
        family=FAMILY_MATH,
        arity=3,
        return_type=_return_numeric,
        eval_fn=_eval_clamp,
        requires=(),
        literal_rules=(),
    )
)
_register(
    _numeric_spec(
        "clamp01",
        signature="clamp01(x)",
        summary="Clamp `x` into `[0.0, 1.0]`.",
        returns="float",
        family=FAMILY_MATH,
        arity=1,
        return_type=_return_float,
        eval_fn=_eval_clamp01,
        requires=(),
        literal_rules=(),
    )
)
_register(
    _numeric_spec(
        "sigmoid",
        signature="sigmoid(x)",
        summary="Logistic sigmoid, computed as `1 / (1 + exp(-x))` in float32; a row's result depends only on that row.",
        returns="float",
        family=FAMILY_MATH,
        arity=1,
        return_type=_return_float,
        eval_fn=_eval_sigmoid,
        requires=(),
        literal_rules=(),
    )
)
_register(
    _numeric_spec(
        "tanh",
        signature="tanh(x)",
        summary="Hyperbolic tangent.",
        returns="float",
        family=FAMILY_MATH,
        arity=1,
        return_type=_return_float,
        eval_fn=_eval_tanh,
        requires=(),
        literal_rules=(),
    )
)
_register(
    _numeric_spec(
        "smoothstep",
        signature="smoothstep(edge0, edge1, x)",
        summary="Hermite interpolation of `x` from 0 at `edge0` to 1 at `edge1`.",
        returns="float",
        family=FAMILY_MATH,
        arity=3,
        return_type=_return_float,
        eval_fn=_eval_smoothstep,
        requires=(),
        literal_rules=(),
    )
)
_register(
    _numeric_spec(
        "threshold",
        signature="threshold(x, low, high)",
        summary="`x > low`, forced true once `x >= high` (a two-level trigger).",
        returns="bool",
        family=FAMILY_MATH,
        arity=3,
        return_type=_return_bool,
        eval_fn=_eval_threshold,
        requires=(),
        literal_rules=(),
    )
)
ROUNDING_RETURNS = "the type of `x` (an int or an integer vector returns unchanged)"


def _unary_math(
    name: str,
    summary: str,
    returns: str,
    return_type: Callable[[list[str]], str],
    eval_fn: Callable[[list[Typed], ExecutionContext, tuple[ASTNode, ...]], torch.Tensor | KernelResult],
) -> FunctionSpec:
    return _numeric_spec(
        name,
        signature=f"{name}(x)",
        summary=summary,
        returns=returns,
        family=FAMILY_MATH,
        arity=1,
        return_type=return_type,
        eval_fn=eval_fn,
        requires=(),
        literal_rules=(),
    )


def _rounding_spec(name: str, summary: str, kernel: Callable[[torch.Tensor], torch.Tensor]) -> FunctionSpec:
    """A rounding function over a number or each element of a vector."""
    return FunctionSpec(
        name=name,
        signature=f"{name}(x)",
        summary=summary,
        returns=ROUNDING_RETURNS,
        family=FAMILY_MATH,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=1,
        max_args=1,
        return_type=_return_first,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count(name, args, 1, 1),
            lambda: _ensure_number_or_vector(name, args[0]),
        ),
        eval_fn=_rounding(kernel),
        literal_rules=(),
        width_rule=lambda name, args, widths, facts: widths[0],
    )


_register(
    _unary_math(
        "exp",
        "`e ** x` in float32. Outside its domain where the result is not finite (overflow or a NaN argument).",
        "float",
        _return_float,
        _eval_exp,
    )
)
_register(
    _unary_math("log", "Natural logarithm in float32. Outside its domain where `x <= 0` (or NaN).", "float", _return_float, _eval_log)
)
_register(_unary_math("sqrt", "Square root in float32. Outside its domain where `x < 0` (or NaN).", "float", _return_float, _eval_sqrt))
_register(_unary_math("sin", "Sine of `x` radians, in float32.", "float", _return_float, _eval_sin))
_register(_unary_math("cos", "Cosine of `x` radians, in float32.", "float", _return_float, _eval_cos))
for _name, _summary, _kernel in (
    ("floor", "The largest whole number `<= x`, for each element of a vector.", torch.floor),
    ("ceil", "The smallest whole number `>= x`, for each element of a vector.", torch.ceil),
    (
        "round",
        "The nearest whole number, for each element of a vector. "
        "A half rounds to the even neighbour (`round(0.5)` is 0, `round(1.5)` is 2).",
        torch.round,
    ),
):
    _register(_rounding_spec(_name, _summary, _kernel))
_register(
    _unary_math(
        "sign", "-1, 0 or 1 by the sign of `x`; both zeros give 0.", "int for an int argument, else float", _return_numeric, _eval_sign
    )
)
_register(
    _numeric_spec(
        "lerp",
        signature="lerp(a, b, t)",
        summary=(
            "`a + (b - a) * t` in float32; `t` is not clamped, so `t` outside `[0, 1]` extrapolates. "
            "`t = 0` yields `a` exactly; `t = 1` yields `a + (b - a)`, which may differ from `b` by rounding "
            "(by at most two float32 ulps of the larger of `|a|` and `|b|`)."
        ),
        returns="float",
        family=FAMILY_MATH,
        arity=3,
        return_type=_return_float,
        eval_fn=_eval_lerp,
        requires=(),
        literal_rules=(),
    )
)
_register(
    _numeric_spec(
        "step",
        signature="step(edge, x)",
        summary="1.0 where `x >= edge`, else 0.0: `where(x >= edge, 1.0, 0.0)`.",
        returns="float",
        family=FAMILY_MATH,
        arity=2,
        return_type=_return_float,
        eval_fn=_eval_step,
        requires=(),
        literal_rules=(),
    )
)
_register(
    FunctionSpec(
        name="fraction",
        signature="fraction(VARIABLE)",
        summary=(
            "The variable's position within its declared bounds, `(VARIABLE - low) / (high - low)` in float32. "
            "The argument must be the id of a variable that declares bounds."
        ),
        returns="float",
        family=FAMILY_MATH,
        requires=(REQUIRES_VARIABLE_BOUNDS,),
        shape=SHAPE_POINTWISE,
        min_args=1,
        max_args=1,
        return_type=_return_float,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("fraction", args, 1, 1), lambda: _ensure_all_numeric("fraction", args)
        ),
        eval_fn=_eval_fraction,
        literal_rules=(_bounded_argument,),
    )
)

# --- Statistics (reduced across the arguments, never across agents) ---
_register(
    _variadic_spec(
        "mean",
        signature="mean(a, b, ...)",
        summary="Arithmetic mean of the arguments.",
        returns="float",
        family=FAMILY_STATISTICS,
        return_type=_return_float,
        element_check=_ensure_all_numeric,
        eval_fn=_eval_mean,
        literal_rules=(),
    )
)
_register(
    _variadic_spec(
        "variance",
        signature="variance(a, b, ...)",
        summary="Population variance of the arguments.",
        returns="float",
        family=FAMILY_STATISTICS,
        return_type=_return_float,
        element_check=_ensure_all_numeric,
        eval_fn=_eval_variance,
        literal_rules=(),
    )
)
_register(
    _variadic_spec(
        "sum",
        signature="sum(a, b, ...)",
        summary="Sum of the arguments.",
        returns="float",
        family=FAMILY_STATISTICS,
        return_type=_return_float,
        element_check=_ensure_all_numeric,
        eval_fn=_eval_sum,
        literal_rules=(),
    )
)
_register(
    _variadic_spec(
        "product",
        signature="product(a, b, ...)",
        summary="Product of the arguments.",
        returns="float",
        family=FAMILY_STATISTICS,
        return_type=_return_float,
        element_check=_ensure_all_numeric,
        eval_fn=_eval_product,
        literal_rules=(),
    )
)
_register(
    _variadic_spec(
        "min_all",
        signature="min_all(a, b, ...)",
        summary="Smallest of the arguments.",
        returns=NUMERIC_RETURNS,
        family=FAMILY_STATISTICS,
        return_type=_return_numeric,
        element_check=_ensure_all_numeric,
        eval_fn=_eval_min_all,
        literal_rules=(),
    )
)
_register(
    _variadic_spec(
        "max_all",
        signature="max_all(a, b, ...)",
        summary="Largest of the arguments.",
        returns=NUMERIC_RETURNS,
        family=FAMILY_STATISTICS,
        return_type=_return_numeric,
        element_check=_ensure_all_numeric,
        eval_fn=_eval_max_all,
        literal_rules=(),
    )
)
_register(
    _variadic_spec(
        "argmin",
        signature="argmin(a, b, ...)",
        summary="Zero-based position of the smallest argument.",
        returns="int",
        family=FAMILY_STATISTICS,
        return_type=_return_int,
        element_check=_ensure_all_numeric,
        eval_fn=_eval_argmin,
        literal_rules=(),
    )
)
_register(
    _variadic_spec(
        "argmax",
        signature="argmax(a, b, ...)",
        summary="Zero-based position of the largest argument.",
        returns="int",
        family=FAMILY_STATISTICS,
        return_type=_return_int,
        element_check=_ensure_all_numeric,
        eval_fn=_eval_argmax,
        literal_rules=(),
    )
)
_register(
    _variadic_spec(
        "count_where",
        signature="count_where(c1, c2, ...)",
        summary="How many of the bool arguments are true.",
        returns="int",
        family=FAMILY_STATISTICS,
        return_type=_return_int,
        element_check=_ensure_all_bool,
        eval_fn=_eval_count_where,
        literal_rules=(),
    )
)


# --- Agent reductions (across this world's agents; the batch axis is never reduced) ---
def _agent_reduction_spec(
    name: str,
    *,
    summary: str,
    result: Literal["same", "float", "bool"],
) -> FunctionSpec:
    returns, return_type = {
        "same": ("the value's type", _return_first),
        "float": ("float", _return_float),
        "bool": ("bool", _return_bool),
    }[result]

    def validate(args: list[str]) -> None:
        _ensure_arg_count(name, args, 3, 3)
        value, predicate, empty = args
        if result == "bool":
            if value != "bool":
                raise ValueError(f"Function '{name}' needs a bool per agent, got {value}. Write a comparison such as x > 0.5.")
        elif value not in Numeric:
            advice = ""
            if value == "bool":
                advice = " Count true values with sum_over(where(p, 1, 0), where: true, empty: 0)."
            raise ValueError(f"Function '{name}' needs an int or float per agent, got {value}.{advice}")
        if predicate != "bool":
            raise ValueError(f"Function '{name}' needs where: to be bool, got {predicate}.")
        expected = return_type(args)
        if empty != expected:
            raise ValueError(f"Function '{name}' needs an empty: fallback of type {expected}, got {empty}.")

    return FunctionSpec(
        name=name,
        signature=f"{name}(value, where: predicate, empty: fallback)",
        summary=summary,
        returns=returns,
        family=FAMILY_AGENTS,
        requires=(REQUIRES_AGENT_ROSTER,),
        shape=SHAPE_AGENT_REDUCTION,
        min_args=3,
        max_args=3,
        return_type=return_type,
        validate_args=validate,
        eval_fn=_eval_mean_over if result == "float" else _eval_over,
        literal_rules=(_per_world_free_argument,),
    )


for _name, _summary in (
    ("sum_over", "Sum of the selected agents’ numbers."),
    ("min_over", "Smallest of the selected agents’ numbers."),
    ("max_over", "Largest of the selected agents’ numbers."),
):
    _register(_agent_reduction_spec(_name, summary=_summary, result="same"))
_register(_agent_reduction_spec("mean_over", summary="Mean of the selected agents’ numbers.", result="float"))
_register(_agent_reduction_spec("any_over", summary="True when at least one selected agent satisfies the condition.", result="bool"))
_register(_agent_reduction_spec("all_over", summary="True when every selected agent satisfies the condition.", result="bool"))

# --- Logic and masks ---
_register(
    FunctionSpec(
        name="is_null",
        signature="is_null(ref)",
        summary="True when an `agent_ref`, `item_ref`, `affordance_ref` or `effect_ref` holds null (`-1`). Row zero is assigned.",
        returns="bool",
        family=FAMILY_LOGIC,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=1,
        max_args=1,
        return_type=_return_bool,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("is_null", args, 1, 1),
            lambda: _ensure_reference("is_null", args[0]),
        ),
        eval_fn=_eval_is_null,
        literal_rules=(),
    )
)
_register(
    _variadic_spec(
        "all",
        signature="all(c1, c2, ...)",
        summary="True when every bool argument is true.",
        returns="bool",
        family=FAMILY_LOGIC,
        return_type=_return_bool,
        element_check=_ensure_all_bool,
        eval_fn=_eval_all,
        literal_rules=(),
    )
)
_register(
    _variadic_spec(
        "any",
        signature="any(c1, c2, ...)",
        summary="True when at least one bool argument is true.",
        returns="bool",
        family=FAMILY_LOGIC,
        return_type=_return_bool,
        element_check=_ensure_all_bool,
        eval_fn=_eval_any,
        literal_rules=(),
    )
)
_register(
    FunctionSpec(
        name="xor",
        signature="xor(c1, c2)",
        summary="True when exactly one of the two bool arguments is true. Numbers are refused, as by `and` and `or`.",
        returns="bool",
        family=FAMILY_MATH,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=2,
        max_args=2,
        return_type=_return_bool,
        validate_args=lambda args: _run_validators(lambda: _ensure_arg_count("xor", args, 2, 2), lambda: _ensure_all_bool("xor", args)),
        eval_fn=_eval_xor,
        literal_rules=(),
    )
)
_register(
    FunctionSpec(
        name="one_of",
        signature="one_of(code, 2, 5, ...)",
        summary="True when the integer `code` equals one of the integer literals after it. The order means nothing. "
        "With no literals the set is empty and the result is false.",
        returns="bool",
        family=FAMILY_LOGIC,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=1,
        max_args=None,
        return_type=_return_bool,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("one_of", args, 1, None), *(partial(_ensure_int, "one_of", arg) for arg in args)
        ),
        eval_fn=_eval_one_of,
        literal_rules=(_fixed_members,),
        fixed_set=True,
    )
)
_register(
    FunctionSpec(
        name="where",
        signature="where(condition, if_true, if_false)",
        summary="Select `if_true` where `condition` holds and `if_false` elsewhere.",
        returns="the common branch type, promoted numeric type or world-local reference",
        family=FAMILY_LOGIC,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=3,
        max_args=3,
        return_type=_return_where,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("where", args, 3, 3),
            lambda: _ensure_bool_arg("where", args[0], 1),
            lambda: _ensure_branches("where", args[1], args[2]),
        ),
        eval_fn=_eval_where,
        literal_rules=(),
        selection=(1, 2),
    )
)
_register(
    FunctionSpec(
        name="masked_add",
        signature="masked_add(value, delta, mask)",
        summary="`value + delta` where `mask` holds, `value` elsewhere.",
        returns="the numeric type of `value` and `delta` (promoted)",
        family=FAMILY_LOGIC,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=3,
        max_args=3,
        return_type=_return_masked_numeric,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("masked_add", args, 3, 3),
            lambda: _ensure_all_numeric("masked_add", args[:2]),
            lambda: _ensure_bool_arg("masked_add", args[2], 3),
        ),
        eval_fn=_eval_masked_add,
        literal_rules=(),
    )
)
_register(
    FunctionSpec(
        name="masked_set",
        signature="masked_set(value, replacement, mask)",
        summary="`replacement` where `mask` holds, `value` elsewhere.",
        returns="the type of `value` (numeric pairs promote)",
        family=FAMILY_LOGIC,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=3,
        max_args=3,
        return_type=_return_masked_numeric,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("masked_set", args, 3, 3),
            lambda: _ensure_matching_or_numeric("masked_set", args[0], args[1]),
            lambda: _ensure_bool_arg("masked_set", args[2], 3),
        ),
        eval_fn=_eval_masked_set,
        literal_rules=(),
        selection=(0, 1),
    )
)
_register(
    FunctionSpec(
        name="gather",
        signature="gather(values, index)",
        summary="Select one element of a vector (or tensor1d) inside the reading world's value.",
        returns="the element type of `values` (int for vec2i/vec3i/vecNi, else float)",
        family=FAMILY_LOGIC,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=2,
        max_args=2,
        return_type=_return_element,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("gather", args, 2, 2),
            lambda: _ensure_element_vector_arg("gather", args[0], 1),
            lambda: _ensure_int("gather", args[1]),
        ),
        eval_fn=_eval_gather,
        literal_rules=(),
        width_rule=lambda name, args, widths, facts: check_index(name, args[1], widths[0]),
    )
)
_register(
    FunctionSpec(
        name="scatter",
        signature="scatter(base, index, update)",
        summary="A copy of the vector (or tensor1d) `base` with element `index` set to `update`, inside each world's value.",
        returns="the type of `base`",
        family=FAMILY_LOGIC,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=3,
        max_args=3,
        return_type=_return_first,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("scatter", args, 3, 3),
            lambda: _ensure_element_vector_arg("scatter", args[0], 1),
            lambda: _ensure_int("scatter", args[1]),
            lambda: _ensure_element_update("scatter", args[0], args[2]),
        ),
        eval_fn=_eval_scatter,
        literal_rules=(),
        width_rule=_scatter_width,
    )
)
_register(
    FunctionSpec(
        name="one_hot",
        signature="one_hot(index, classes)",
        summary="One-hot vector of width `classes` (an integer literal >= 2) with a 1.0 at `index`.",
        returns="vecNf of width `classes`",
        family=FAMILY_LOGIC,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=2,
        max_args=2,
        return_type=_return_vecnf,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("one_hot", args, 2, 2),
            lambda: _ensure_int("one_hot", args[0]),
            lambda: _ensure_int("one_hot", args[1]),
        ),
        eval_fn=_eval_one_hot,
        literal_rules=(_one_hot_classes,),
        width_rule=_one_hot_width,
    )
)

# --- Sampling ---
_register(
    FunctionSpec(
        name="normal_dist",
        signature="normal_dist([mean[, std]])",
        summary="Gaussian draw, one per element of the context, each its own world's.",
        returns="float",
        family=FAMILY_SAMPLING,
        requires=(REQUIRES_RANDOM,),
        shape=SHAPE_DRAW,
        min_args=0,
        max_args=2,
        return_type=_return_float,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("normal_dist", args, 0, 2), lambda: _ensure_all_numeric("normal_dist", args)
        ),
        eval_fn=_eval_normal_dist,
        literal_rules=(_std,),
    )
)
_register(
    FunctionSpec(
        name="uniform",
        signature="uniform([low[, high]])",
        summary=(
            "Uniform draw in `[low, high)` (`[0, 1)` with one or no arguments), one per element of the context, each its own world's."
        ),
        returns="float",
        family=FAMILY_SAMPLING,
        requires=(REQUIRES_RANDOM,),
        shape=SHAPE_DRAW,
        min_args=0,
        max_args=2,
        return_type=_return_float,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("uniform", args, 0, 2), lambda: _ensure_all_numeric("uniform", args)
        ),
        eval_fn=_eval_uniform,
        literal_rules=(_uniform_bounds,),
    )
)
_register(
    FunctionSpec(
        name="perlin_noise",
        signature="perlin_noise(x[, y[, seed]])",
        summary="Deterministic 2-D Perlin gradient noise at `(x, y)`. An explicit seed must be an integer literal.",
        returns="float",
        family=FAMILY_SAMPLING,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=1,
        max_args=3,
        return_type=_return_float,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("perlin_noise", args, 1, 3), lambda: _ensure_all_numeric("perlin_noise", args)
        ),
        eval_fn=_eval_perlin_noise,
        literal_rules=(_literal_int_at(2, "seed"),),
    )
)

# --- Temporal ---
_register(
    _numeric_spec(
        "time_in_window",
        signature="time_in_window(time, start, end)",
        summary=(
            "True when the time is in `[start, end)` on the level's clock. "
            "The window can wrap across midnight. Equal endpoints modulo the day length cover the whole day. "
            "Decimal literals a whole number of days apart also cover the day. Computed bounds use their stored values."
        ),
        returns="bool",
        family=FAMILY_TEMPORAL,
        arity=3,
        return_type=_return_bool,
        eval_fn=_eval_time_in_window,
        literal_rules=(_active_clock,),
        requires=(REQUIRES_DAY_LENGTH,),
    )
)
_register(
    _numeric_spec(
        "phase_sin",
        signature="phase_sin(time, period)",
        summary="`sin(2π · time / period)`.",
        returns="float",
        family=FAMILY_TEMPORAL,
        arity=2,
        return_type=_return_float,
        eval_fn=_eval_phase_sin,
        requires=(),
        literal_rules=(),
    )
)
_register(
    _numeric_spec(
        "phase_cos",
        signature="phase_cos(time, period)",
        summary="`cos(2π · time / period)`.",
        returns="float",
        family=FAMILY_TEMPORAL,
        arity=2,
        return_type=_return_float,
        eval_fn=_eval_phase_cos,
        requires=(),
        literal_rules=(),
    )
)
_register(
    FunctionSpec(
        name="lag",
        signature="lag(x, n)",
        summary=(
            "The value `x` held `n` ticks ago (`n` a positive integer literal); before `n` ticks of the episode exist, "
            "the value `x` held when the episode began."
        ),
        returns=NUMERIC_RETURNS,
        family=FAMILY_TEMPORAL,
        requires=(REQUIRES_HISTORY,),
        shape=SHAPE_POINTWISE,
        min_args=2,
        max_args=2,
        return_type=_return_numeric,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("lag", args, 2, 2), lambda: _ensure_all_numeric("lag", [args[0]]), lambda: _ensure_int("lag", args[1])
        ),
        eval_fn=_eval_lag,
        literal_rules=(_history_read, _history_window("depth n")),
    )
)
_register(
    FunctionSpec(
        name="delta",
        signature="delta(x)",
        summary="`x - lag(x, 1)`.",
        returns=NUMERIC_RETURNS,
        family=FAMILY_TEMPORAL,
        requires=(REQUIRES_HISTORY,),
        shape=SHAPE_POINTWISE,
        min_args=1,
        max_args=1,
        return_type=_return_numeric,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("delta", args, 1, 1), lambda: _ensure_all_numeric("delta", args)
        ),
        eval_fn=_eval_delta,
        literal_rules=(_history_read,),
    )
)
_register(
    FunctionSpec(
        name="moving_average",
        signature="moving_average(x, window)",
        summary="Mean of `x, lag(x, 1), …, lag(x, window - 1)` (`window` a positive integer literal).",
        returns="float",
        family=FAMILY_TEMPORAL,
        requires=(REQUIRES_HISTORY,),
        shape=SHAPE_POINTWISE,
        min_args=2,
        max_args=2,
        return_type=_return_float,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("moving_average", args, 2, 2),
            lambda: _ensure_all_numeric("moving_average", [args[0]]),
            lambda: _ensure_int("moving_average", args[1]),
        ),
        eval_fn=_eval_moving_average,
        literal_rules=(_history_read, _history_window("window")),
    )
)
_register(
    FunctionSpec(
        name="ema",
        signature="ema(x, alpha)",
        summary="`alpha · x + (1 − alpha) · ema` of the previous tick, `alpha` a literal in `(0, 1]`; the episode-start value seeds it.",
        returns="float",
        family=FAMILY_TEMPORAL,
        requires=(REQUIRES_HISTORY,),
        shape=SHAPE_POINTWISE,
        min_args=2,
        max_args=2,
        return_type=_return_float,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("ema", args, 2, 2),
            lambda: _ensure_all_numeric("ema", [args[0]]),
            lambda: _ensure_all_numeric("ema", [args[1]]),
        ),
        eval_fn=_eval_ema,
        literal_rules=(_history_read, _history_alpha),
    )
)
_register(
    FunctionSpec(
        name="rate_of_change",
        signature="rate_of_change(x, window)",
        summary="`(x - lag(x, window)) / window` (`window` a positive integer literal).",
        returns="float",
        family=FAMILY_TEMPORAL,
        requires=(REQUIRES_HISTORY,),
        shape=SHAPE_POINTWISE,
        min_args=2,
        max_args=2,
        return_type=_return_float,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("rate_of_change", args, 2, 2),
            lambda: _ensure_all_numeric("rate_of_change", [args[0]]),
            lambda: _ensure_int("rate_of_change", args[1]),
        ),
        eval_fn=_eval_rate_of_change,
        literal_rules=(_history_read, _history_window("window")),
    )
)
_register(
    FunctionSpec(
        name="rising_edge",
        signature="rising_edge(flag)",
        summary="`flag and not lag(flag, 1)`: true on the tick `flag` turns from false to true.",
        returns="bool",
        family=FAMILY_TEMPORAL,
        requires=(REQUIRES_HISTORY,),
        shape=SHAPE_POINTWISE,
        min_args=1,
        max_args=1,
        return_type=_return_bool,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("rising_edge", args, 1, 1), lambda: _ensure_all_bool("rising_edge", args)
        ),
        eval_fn=_eval_rising_edge,
        literal_rules=(_history_read,),
    )
)
_register(
    FunctionSpec(
        name="falling_edge",
        signature="falling_edge(flag)",
        summary="`not flag and lag(flag, 1)`: true on the tick `flag` turns from true to false.",
        returns="bool",
        family=FAMILY_TEMPORAL,
        requires=(REQUIRES_HISTORY,),
        shape=SHAPE_POINTWISE,
        min_args=1,
        max_args=1,
        return_type=_return_bool,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("falling_edge", args, 1, 1), lambda: _ensure_all_bool("falling_edge", args)
        ),
        eval_fn=_eval_falling_edge,
        literal_rules=(_history_read,),
    )
)

# --- Spatial (vector variables; reduced over the vector axis, never over agents) ---
_register(
    FunctionSpec(
        name="distance",
        signature='distance(a, b[, "manhattan" | "euclidean"])',
        summary="Distance between two vectors of one width. The optional metric is a string literal (default euclidean).",
        returns="float",
        family=FAMILY_SPATIAL,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=2,
        max_args=3,
        return_type=_return_float,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("distance", args, 2, 3),
            lambda: _ensure_vector_arg("distance", args[0], 1),
            lambda: _ensure_vector_arg("distance", args[1], 2),
            lambda: _ensure_optional_string_arg("distance", args, 2),
        ),
        eval_fn=_eval_distance,
        literal_rules=(_metric_at(2),),
        width_rule=_same_width,
    )
)
_register(
    FunctionSpec(
        name="manhattan_distance",
        signature="manhattan_distance(a, b)",
        summary="L1 distance between two vectors of one width, measured in float.",
        returns="float",
        family=FAMILY_SPATIAL,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=2,
        max_args=2,
        return_type=_return_float,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("manhattan_distance", args, 2, 2),
            lambda: _ensure_vector_arg("manhattan_distance", args[0], 1),
            lambda: _ensure_vector_arg("manhattan_distance", args[1], 2),
        ),
        eval_fn=_eval_manhattan_distance,
        literal_rules=(),
        width_rule=_same_width,
    )
)
_register(
    FunctionSpec(
        name="within_radius",
        signature='within_radius(a, b, radius[, "manhattan" | "euclidean"])',
        summary="True when `distance(a, b)` is at most `radius`. The optional metric is a string literal.",
        returns="bool",
        family=FAMILY_SPATIAL,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=3,
        max_args=4,
        return_type=_return_bool,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("within_radius", args, 3, 4),
            lambda: _ensure_vector_arg("within_radius", args[0], 1),
            lambda: _ensure_vector_arg("within_radius", args[1], 2),
            lambda: _ensure_all_numeric("within_radius", [args[2]]),
            lambda: _ensure_optional_string_arg("within_radius", args, 3),
        ),
        eval_fn=_eval_within_radius,
        literal_rules=(_metric_at(3),),
        width_rule=_same_width,
    )
)
_register(
    FunctionSpec(
        name="nearest",
        signature='nearest(point, candidates[, "manhattan" | "euclidean"])',
        summary="Row index of the candidate nearest to `point` in its world's tensor2d. The optional metric is a string literal.",
        returns="int",
        family=FAMILY_SPATIAL,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=2,
        max_args=3,
        return_type=_return_int,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("nearest", args, 2, 3),
            lambda: _ensure_vector_arg("nearest", args[0], 1),
            lambda: _ensure_candidates_arg("nearest", args[1], 2),
            lambda: _ensure_optional_string_arg("nearest", args, 2),
        ),
        eval_fn=_eval_nearest,
        literal_rules=(_metric_at(2),),
        width_rule=_same_width,
    )
)
_register(
    FunctionSpec(
        name="normalize",
        signature="normalize(v)",
        summary="`v` scaled to unit euclidean length (the zero vector stays zero).",
        returns="the float vector type of `v`'s width (vec2f, vec3f or vecNf)",
        family=FAMILY_SPATIAL,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=1,
        max_args=1,
        return_type=_return_float_vector,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("normalize", args, 1, 1),
            lambda: _ensure_vector_arg("normalize", args[0], 1),
        ),
        eval_fn=_eval_normalize,
        literal_rules=(),
        width_rule=lambda name, args, widths, facts: widths[0],
    )
)
_register(
    FunctionSpec(
        name="vector",
        signature="vector(a, b, ...)",
        summary="A vector with one element per number, in order. Each is stored as a float32.",
        returns="vec2f for two numbers, vec3f for three, else vecNf of that width",
        family=FAMILY_SPATIAL,
        requires=(),
        shape=SHAPE_POINTWISE,
        min_args=1,
        max_args=None,
        return_type=_return_vector,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("vector", args, 1, None),
            lambda: _ensure_all_numeric("vector", args),
        ),
        eval_fn=_eval_vector,
        literal_rules=(),
        width_rule=lambda name, args, widths, facts: len(args),
    )
)


# --- Collections -------------------------------------------------------------------------
def _collection_spec(name: str, signature: str, summary: str, returns: Literal["int", "bool"]) -> FunctionSpec:
    second = COLLECTION_OPERANDS[name]
    if second is None:
        min_args = max_args = 1
    elif second == "group":
        min_args, max_args = 1, 2
    else:
        min_args = max_args = 2

    def validate(args: list[str]) -> None:
        _ensure_arg_count(name, args, min_args, max_args)
        _ensure_string_arg(name, args[0], 1)
        if len(args) == 2:
            if second == "slot":
                _ensure_int(name, args[1])
            else:
                _ensure_string_arg(name, args[1], 2)

    def evaluate(operands: list[Typed], context: ExecutionContext, arg_nodes: tuple[ASTNode, ...]) -> torch.Tensor:
        assert context.collection_read is not None, "require_context runs first"
        argument: str | int | None = None
        if len(operands) == 2:
            if second == "slot":
                slot = number_literal(arg_nodes[1])
                if type(slot) is not int:
                    raise ValueError(f"Function '{name}' needs an integer literal slot")
                argument = slot
            else:
                argument = _string_arg(operands[1].value)
        value = context.collection_read(name, _string_arg(operands[0].value), argument)
        return context.frame.place(value, "world", 0)

    return FunctionSpec(
        name=name,
        signature=signature,
        summary=summary,
        returns=returns,
        family=FAMILY_COLLECTIONS,
        requires=(REQUIRES_COLLECTIONS,),
        shape=SHAPE_AGENT_ROWS,
        min_args=min_args,
        max_args=max_args,
        return_type=_return_int if returns == "int" else _return_bool,
        validate_args=validate,
        eval_fn=evaluate,
        literal_rules=(),
    )


_register(_collection_spec("count", "count(path[, group])", "Number of members, optionally limited to one item group.", "int"))
_register(_collection_spec("capacity", "capacity(path)", "Number of slots in the collection.", "int"))
_register(_collection_spec("contains", "contains(path, item)", "Whether the collection contains this bound item.", "bool"))
_register(_collection_spec("occupied", "occupied(path, slot)", "Whether the given zero-based slot holds an item.", "bool"))
_register(_collection_spec("located", "located(item)", "Whether the bound item has a spatial origin.", "bool"))
_register(_collection_spec("placed", "placed(item)", "Whether the bound item stands on the ground.", "bool"))

# --- Affordance (read the agent and affordance positions, the substrate, and this step's interactions) ---
_register(
    FunctionSpec(
        name="distance_to_affordance",
        signature='distance_to_affordance("NAME"[, "metric"][, fallback])',
        summary=(
            "Distance in world units along the shortest displacement around each `wrap` axis. "
            "The metric is the stratum's unless the reading specifies `manhattan`, `euclidean` or `chebyshev`. "
            "Selecting a metric leaves reach and visibility unchanged. "
            "An undeployed affordance requires a numeric scalar fallback."
        ),
        returns="float",
        family=FAMILY_AFFORDANCE,
        requires=(REQUIRES_POSITIONS,),
        shape=SHAPE_AGENT_ROWS,
        min_args=1,
        max_args=3,
        return_type=_return_float,
        validate_args=lambda args: _ensure_measurement_args("distance_to_affordance", args, vector=False),
        eval_fn=_eval_distance_to_affordance,
        literal_rules=(_measured_affordance, _affordance_metric),
    )
)
_register(
    FunctionSpec(
        name="in_range",
        signature='in_range("NAME", radius)',
        summary=(
            "True for each agent whose `distance_to_affordance(NAME)` is at most `radius`; "
            "false in a level that does not deploy the affordance."
        ),
        returns="bool",
        family=FAMILY_AFFORDANCE,
        requires=(REQUIRES_POSITIONS,),
        shape=SHAPE_AGENT_ROWS,
        min_args=2,
        max_args=2,
        return_type=_return_bool,
        validate_args=lambda args: _run_validators(
            lambda: _reject_metric("in_range", args, 2),
            lambda: _ensure_arg_count("in_range", args, 2, 2),
            lambda: _ensure_string_arg("in_range", args[0], 1),
            lambda: _ensure_all_numeric("in_range", [args[1]]),
        ),
        eval_fn=_eval_in_range,
        literal_rules=(_in_range_affordance,),
    )
)
_register(
    FunctionSpec(
        name="direction_to_affordance",
        signature='direction_to_affordance("NAME"[, fallback])',
        summary=(
            "Each agent's shortest displacement to the named affordance (around a `wrap` axis), divided by "
            "`distance_to_affordance(NAME)`: unit length in the declared metric, zero at the affordance. "
            "An undeployed affordance requires a fallback vector of the substrate's position width."
        ),
        returns="vecNf of the substrate's position width",
        family=FAMILY_AFFORDANCE,
        requires=(REQUIRES_POSITIONS,),
        shape=SHAPE_AGENT_ROWS,
        min_args=1,
        max_args=2,
        return_type=_return_vecnf,
        validate_args=lambda args: _ensure_measurement_args("direction_to_affordance", args, vector=True),
        eval_fn=_eval_direction_to_affordance,
        literal_rules=(_measured_affordance,),
        width_rule=_direction_width,
    )
)
_register(
    FunctionSpec(
        name="completed",
        signature='completed("NAME")',
        summary=(
            "True in a world whose interaction with the named affordance completed this step: an instant "
            "success, or the final tick of a multi-tick interaction. False at reset, and in a level that does not "
            "deploy the affordance."
        ),
        returns="bool",
        family=FAMILY_AFFORDANCE,
        requires=(REQUIRES_INTERACTIONS,),
        shape=SHAPE_AGENT_ROWS,
        min_args=1,
        max_args=1,
        return_type=_return_bool,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("completed", args, 1, 1),
            lambda: _ensure_string_arg("completed", args[0], 1),
        ),
        eval_fn=_eval_completed,
        literal_rules=(_interacted_affordance,),
    )
)
_register(
    FunctionSpec(
        name="interacted",
        signature='interacted("NAME")',
        summary=(
            "True in a world that interacted successfully with the named affordance this step: an instant "
            "success or any tick of a multi-tick interaction. False at reset, and in a level that does not deploy "
            "the affordance."
        ),
        returns="bool",
        family=FAMILY_AFFORDANCE,
        requires=(REQUIRES_INTERACTIONS,),
        shape=SHAPE_AGENT_ROWS,
        min_args=1,
        max_args=1,
        return_type=_return_bool,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("interacted", args, 1, 1),
            lambda: _ensure_string_arg("interacted", args[0], 1),
        ),
        eval_fn=_eval_interacted,
        literal_rules=(_interacted_affordance,),
    )
)
_register(
    FunctionSpec(
        name="interrupted",
        signature='interrupted("NAME")',
        summary=(
            "True when unfinished work at this affordance ended without completion on this step. "
            "The same step can start another offer. False at reset or without an unfinished commitment."
        ),
        returns="bool",
        family=FAMILY_AFFORDANCE,
        requires=(REQUIRES_INTERACTIONS,),
        shape=SHAPE_AGENT_ROWS,
        min_args=1,
        max_args=1,
        return_type=_return_bool,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("interrupted", args, 1, 1),
            lambda: _ensure_string_arg("interrupted", args[0], 1),
        ),
        eval_fn=_eval_interrupted,
        literal_rules=(_interacted_affordance,),
    )
)
_register(
    FunctionSpec(
        name="interaction_progress",
        signature='interaction_progress("NAME")',
        summary=(
            "Fraction of an unfinished interaction with this affordance after the current step. "
            "A three-tick interaction reads 1/3, 2/3, then zero on completion. "
            "Also zero at reset, after interruption, on instant actions and when undeployed. "
            "Use completed() for the final tick."
        ),
        returns="float",
        family=FAMILY_AFFORDANCE,
        requires=(REQUIRES_INTERACTIONS,),
        shape=SHAPE_AGENT_ROWS,
        min_args=1,
        max_args=1,
        return_type=_return_float,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("interaction_progress", args, 1, 1),
            lambda: _ensure_string_arg("interaction_progress", args[0], 1),
        ),
        eval_fn=_eval_interaction_progress,
        literal_rules=(_interacted_affordance,),
    )
)
_register(
    FunctionSpec(
        name="acted",
        signature='acted("NAME")',
        summary=(
            "True in a world that acted with the named action this step: the action was chosen, the world was live "
            "on entry, and the action was legal at entry. False at reset."
        ),
        returns="bool",
        family=FAMILY_AFFORDANCE,
        requires=(REQUIRES_ACTIONS,),
        shape=SHAPE_AGENT_ROWS,
        min_args=1,
        max_args=1,
        return_type=_return_bool,
        validate_args=lambda args: _run_validators(
            lambda: _ensure_arg_count("acted", args, 1, 1),
            lambda: _ensure_string_arg("acted", args[0], 1),
        ),
        eval_fn=_eval_acted,
        literal_rules=(),
    )
)
_register(
    FunctionSpec(
        name="acted_movement",
        signature="acted_movement()",
        summary=(
            "True in a world that acted with one of the substrate's movement actions this step (as `acted`: chosen, "
            "live on entry and legal at entry), even where the move changed nothing. False at reset, and on a "
            "substrate with no movement."
        ),
        returns="bool",
        family=FAMILY_AFFORDANCE,
        requires=(REQUIRES_ACTIONS,),
        shape=SHAPE_AGENT_ROWS,
        min_args=0,
        max_args=0,
        return_type=_return_bool,
        validate_args=lambda args: _ensure_arg_count("acted_movement", args, 0, 0),
        eval_fn=_eval_acted_movement,
        literal_rules=(),
    )
)


TEMPORAL_FUNCTIONS: frozenset[str] = frozenset(name for name, spec in FUNCTION_SPECS.items() if REQUIRES_HISTORY in spec.requires)
"""The operators that read a history ring: every function that requires temporal history.

Derived from ``FUNCTION_SPECS``, never listed by hand, so a new history operator joins
it by declaring ``REQUIRES_HISTORY``. ``lag`` alone never reads its argument's current
value, so it alone may close a self-reference."""


def unserved_requirement(node: ASTNode, carried: frozenset[str]) -> str | None:
    """The first function ``node`` calls whose context requirement ``carried`` lacks, described; None if all are served.

    The one predicate every consumer refuses context-bound functions by: a profile
    expression carries history, positions and a random stream; a transition write or
    rule carries a random stream; an effect or interaction pipeline carries positions and
    a random stream; a spawn predicate carries none (``townlet.vfs.namespace``).
    """
    for value in walk_nodes((node,)):
        if isinstance(value, FunctionCall):
            spec = FUNCTION_SPECS.get(value.function_name)
            missing = [requirement for requirement in (spec.requires if spec is not None else ()) if requirement not in carried]
            if missing:
                return f"'{value.function_name}', which needs {' and '.join(missing)}"
    return None
