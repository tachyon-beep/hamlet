"""The authored expression boundary. Runtime lowering consumes its checked result."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING

from pyparsing import ParseBaseException

from townlet.world.expression.ast_nodes import (
    ASTNode,
    BinaryOp,
    Constant,
    FunctionCall,
    IfThenElse,
    PathAccess,
    UnaryOp,
    Variable,
    read_paths,
    rewrite,
)
from townlet.world.expression.functions import (
    FUNCTION_SPECS,
    REQUIRES_ACTIONS,
    REQUIRES_AGENT_ROSTER,
    REQUIRES_COLLECTIONS,
    REQUIRES_HISTORY,
    REQUIRES_POSITIONS,
    SHAPE_AGENT_REDUCTION,
    SHAPE_AGENT_ROWS,
    SHAPE_DRAW,
    FunctionFacts,
    arity_problem,
)
from townlet.world.expression.parser import BracketIndexError, ExpressionParser
from townlet.world.expression.proofs import calls_requiring
from townlet.world.expression.references import ITEM_PREDICATES
from townlet.world.expression.type_checker import TypeChecker, TypeCheckError
from townlet.world.expression.types import VectorWidthError

if TYPE_CHECKING:
    from townlet.vfs.namespace import Namespace, ReadContext, Symbol


@dataclass(frozen=True)
class Origin:
    path: Path
    line: int | None
    column: int | None
    pointer: str

    @property
    def location(self) -> str:
        return str(self.path) if self.line is None else f"{self.path}:{self.line}"

    @classmethod
    def synthetic(cls, path: str, pointer: str) -> Origin:
        return cls(Path(path), None, None, pointer)


@dataclass(frozen=True)
class Expr:
    """An authored AST and proof of its validity in one read context."""

    ast: ASTNode
    type: str
    rows: str
    reads: frozenset[Symbol]
    context: ReadContext
    origin: Origin = field(metadata={"identity": False})

    def matches_context(self, context: ReadContext) -> bool:
        """Test a command's lowering context against the services its checked tree needed."""
        uses_collections = calls_requiring(self.ast, REQUIRES_COLLECTIONS) > 0
        if uses_collections and REQUIRES_COLLECTIONS not in context.carries:
            return False
        return self.context == _proof_context(context, uses_collections=uses_collections)


def _proof_context(context: ReadContext, *, uses_collections: bool) -> ReadContext:
    """An optional service only contributes to the expression's proof and identity when used."""
    if REQUIRES_COLLECTIONS in context.carries and not uses_collections:
        return replace(context, carries=context.carries - {REQUIRES_COLLECTIONS})
    return context


class ExpressionCheckError(TypeCheckError):
    """All independently established refusals at one expression's origin."""

    def __init__(self, origin: Origin, text: str, problems: list[tuple[str | None, str]], *, refused: frozenset[str]) -> None:
        self.origin = origin
        self.refused = refused
        """The read paths ``text`` names that its context does not bind."""
        self.problems = tuple((code, f"{origin.pointer}: expression {text!r} {message}") for code, message in problems)
        super().__init__("; ".join(message for _, message in self.problems))


# All subsequent tree consumers can safely use bounded recursion.
MAX_EXPRESSION_DEPTH = 128


def _checked_calls(ast: ASTNode, origin: Origin, text: str) -> list[FunctionCall]:
    pending: list[tuple[object, int]] = [(ast, 1)]
    calls = []
    while pending:
        node, depth = pending.pop()
        if isinstance(node, list | tuple):
            pending.extend((child, depth) for child in reversed(node))
            continue
        if not isinstance(node, ASTNode):
            continue
        if depth > MAX_EXPRESSION_DEPTH:
            raise ExpressionCheckError(
                origin, text, [("EXPRESSION-DEPTH", f"exceeds the AST depth limit of {MAX_EXPRESSION_DEPTH}")], refused=frozenset()
            )
        if isinstance(node, FunctionCall):
            calls.append(node)
        pending.extend((getattr(node, field.name), depth + 1) for field in reversed(fields(node)))
    return calls


def reduction_calls(ast: ASTNode) -> list[FunctionCall]:
    """Every agent-reduction call in ``ast`` (``SHAPE_AGENT_REDUCTION``), outermost first."""
    found: list[FunctionCall] = []
    pending: list[object] = [ast]
    while pending:
        node = pending.pop()
        if isinstance(node, list | tuple):
            pending.extend(reversed(node))
            continue
        if not isinstance(node, ASTNode):
            continue
        if isinstance(node, FunctionCall):
            spec = FUNCTION_SPECS.get(node.function_name)
            if spec is not None and spec.shape == SHAPE_AGENT_REDUCTION:
                found.append(node)
        pending.extend(getattr(node, ast_field.name) for ast_field in reversed(fields(node)))
    return found


def split_read_paths(ast: ASTNode) -> tuple[frozenset[str], frozenset[str]]:
    """Classify reads by whether they have a reduction's candidate agent in scope.

    Each reduction's value and filter introduce agent reads. Its fallback runs in
    the enclosing scope. A path read on both sides belongs to both sets.
    """
    inside: set[str] = set()
    outside: set[str] = set()
    pending: list[object] = [ast]
    while pending:
        node = pending.pop()
        if isinstance(node, list | tuple):
            pending.extend(node)
            continue
        if not isinstance(node, ASTNode):
            continue
        if isinstance(node, Variable):
            outside.add(node.name)
        elif isinstance(node, PathAccess):
            outside.add(".".join(node.segments))
        elif (
            isinstance(node, FunctionCall)
            and node.function_name in FUNCTION_SPECS
            and (FUNCTION_SPECS[node.function_name].shape == SHAPE_AGENT_REDUCTION)
        ):
            # The value and filter run for each candidate. The fallback belongs to
            # the enclosing world and has no implicit agent binding.
            value, predicate, empty = node.arguments
            inside.update(read_paths(value))
            inside.update(read_paths(predicate))
            pending.append(empty)
        else:
            pending.extend(getattr(node, ast_field.name) for ast_field in fields(node))
    return frozenset(outside), frozenset(inside)


def stale_reduction_reads(ast: ASTNode, agent_expressions: frozenset[str]) -> list[str]:
    """Why each read of an agent expression variable inside a reduction's argument is refused.

    The global profile is evaluated before the agent profile, so the stored value of an agent
    expression variable is the previous instant's: a reduction over it (a history read included)
    would lag the agents it reduces. One rule, with no exception, for global expressions and rules.
    """
    found: list[str] = []
    for call in reduction_calls(ast):
        for path in sorted(frozenset().union(*(read_paths(argument) for argument in call.arguments))):
            if path in agent_expressions:
                message = (
                    f"'{path}' is an agent expression variable. Global expressions are evaluated before agent expressions, "
                    f"so {call.function_name}() over '{path}' would reduce last instant's value. Write the expression of "
                    f"'{path}' inside the reduction."
                )
                if message not in found:
                    found.append(message)
    return found


def _rows(node: ASTNode, symbols: dict[str, Symbol], draw_rows: str) -> str:
    """Prove leading registry rows independently of the element type."""
    extra = "scalar"
    children: tuple[ASTNode, ...]
    if isinstance(node, FunctionCall) and FUNCTION_SPECS[node.function_name].shape == SHAPE_AGENT_REDUCTION:
        argument, predicate, empty = node.arguments
        argument_rows = _rows(argument, symbols, draw_rows)
        if argument_rows != "agent":
            raise TypeCheckError(
                f"calls {node.function_name}() on a value that is {argument_rows}-shaped, not agent-shaped: it reduces nothing "
                "that varies per agent. "
                f"A reduction's argument reads per-agent state (an agent variable, a position function); "
                "a value with one row per world already is that world's value."
            )
        predicate_rows = _rows(predicate, symbols, draw_rows)
        if predicate_rows not in {"agent", "scalar"}:
            raise TypeCheckError(f"{node.function_name}() needs a where: filter per agent or world, got {predicate_rows}-shaped.")
        empty_rows = _rows(empty, symbols, draw_rows)
        if empty_rows != "scalar":
            raise TypeCheckError(f"{node.function_name}() needs one empty: fallback per world, got {empty_rows}-shaped.")
        return "scalar"
    if isinstance(node, Constant):
        return "scalar"
    if isinstance(node, Variable):
        return symbols[node.name].shape
    if isinstance(node, PathAccess):
        return symbols[".".join(node.segments)].shape
    if isinstance(node, UnaryOp):
        return _rows(node.operand, symbols, draw_rows)
    if isinstance(node, BinaryOp):
        children = (node.left, node.right)
    elif isinstance(node, IfThenElse):
        children = (node.condition, node.true_branch, node.false_branch)
    elif isinstance(node, FunctionCall):
        children = tuple(node.arguments)
        shape = FUNCTION_SPECS[node.function_name].shape
        if shape == SHAPE_AGENT_ROWS:
            extra = "agent"
        elif shape == SHAPE_DRAW:
            extra = draw_rows
    else:
        raise AssertionError(f"No row rule for {type(node).__name__}")
    axes = {_rows(child, symbols, draw_rows) for child in children} | {extra}
    axes.discard("scalar")
    if len(axes) > 1:
        raise TypeCheckError(f"it combines values of different shapes {sorted(axes)}; their axes do not align")
    return next(iter(axes)) if axes else "scalar"


def _history_advice(call: FunctionCall, symbols: dict[str, Symbol], *, valid_arguments: bool) -> str:
    """Suggest a profile only when the call can run there and its result survives until the read."""
    requirement = "Only global and agent variables and the clock 'tick' can supply history."
    if not valid_arguments or not call.arguments or not isinstance(call.arguments[0], Variable):
        return requirement
    source = symbols.get(call.arguments[0].name)
    if source is None or not source.stored or source.scope not in {"global", "agent"}:
        return requirement
    # History operators take a single named read and, where needed, literal parameters.
    try:
        TypeChecker({source.name: source.type}).check(call)
    except TypeCheckError:
        return requirement
    if source.scope == "agent":
        return "Declare the result as an agent expression variable with lifetime: episode and read it by name."
    return "Declare the result as a global expression variable with lifetime: episode and read it by name."


def advice(missing: list[str] | tuple[str, ...], *, agent_rows: bool) -> str:
    """Where to compute a value whose function the reading context does not carry."""
    if REQUIRES_ACTIONS in missing:
        return "Read this step's actions in a transition rule."
    if REQUIRES_AGENT_ROSTER in missing:
        return "Declare the quantity as a global expression variable and read it by name."
    if agent_rows:
        return "Declare the quantity as an agent expression variable and read it by name where agent variables are in scope."
    return "Declare the quantity as a global or agent expression variable and read it by name."


_PARSER = ExpressionParser()


def _with_item_bounds(facts: FunctionFacts, profiles: frozenset[str] | None) -> FunctionFacts:
    """Expose ``item.<name>`` as bounded when every candidate item group bounds that member.

    A collection loop checks the groups its member holds. An unrestricted
    binding checks every declared item group.
    """
    candidates = sorted(facts.item_bounds if profiles is None else profiles)
    if not candidates or any(profile not in facts.item_bounds for profile in candidates):
        return facts
    first, *rest = (facts.item_bounds[profile] for profile in candidates)
    shared = {f"item.{name}": bound for name, bound in first.items() if all(name in other for other in rest)}
    return replace(facts, bounds={**facts.bounds, **shared})


def _check_collection(call: FunctionCall, context: ReadContext, namespace: Namespace) -> None:
    """The parser proved literal syntax and the caller proved arity and service availability."""
    first = call.arguments[0]
    assert isinstance(first, Constant) and isinstance(first.value, str)
    if call.function_name in ITEM_PREDICATES:
        if context.item is None:
            raise ValueError(f"{call.function_name} requires a bound item")
        return
    member = namespace.collection(first.value, context)
    if len(call.arguments) == 1:
        return
    second = call.arguments[1]
    assert isinstance(second, Constant)
    argument = second.value
    if call.function_name == "count":
        if argument not in namespace.item_groups:
            raise ValueError(f"count names unknown item group {argument!r}")
        if argument not in member.holds:
            raise ValueError(f"count names item group {argument!r} absent from {first.value}.holds")
    elif call.function_name == "occupied":
        assert type(argument) is int
        if not 0 <= argument < member.capacity:
            raise ValueError(f"collection {first.value!r} slot {argument} is outside [0, {member.capacity})")
    elif call.function_name == "contains" and context.item is None:
        raise ValueError("contains requires a bound item")


def check_expr(text: str, origin: Origin, context: ReadContext, namespace: Namespace) -> Expr:
    """Parse and prove the authored tree. Never inline or rewrite it here."""
    try:
        ast = _PARSER.parse(text)
    except BracketIndexError as exc:
        raise ExpressionCheckError(origin, text, [("EXPRESSION-INDEX", str(exc))], refused=frozenset()) from exc
    except (ParseBaseException, ValueError, RecursionError) as exc:
        raise ExpressionCheckError(origin, text, [("EXPRESSION-SYNTAX", f"does not parse: {exc}")], refused=frozenset()) from exc

    calls = _checked_calls(ast, origin, text)
    uses_collections = False
    # A reduction's argument reads this world's agents: it is checked against the context's
    # reduction entries (its entries plus agent scope); every other read against its entries.
    outside_entries = namespace.entries(context)
    inside_context = namespace.reduction_context(context)
    symbols = namespace.entries(inside_context)
    paths = read_paths(ast)
    outside, inside = split_read_paths(ast)
    problems: list[tuple[str | None, str]] = []
    refused_outside = outside - outside_entries.keys()
    refused_inside = inside - symbols.keys()
    refused = refused_outside | refused_inside
    for path in sorted(refused_outside):
        problems.append((None, f"is refused: {namespace.refusal(path, context)}"))
    for path in sorted(refused_inside - refused_outside):
        problems.append((None, f"is refused: {namespace.refusal(path, inside_context)}"))
    facts = namespace.function_facts
    if facts is not None and context.item is not None:
        profiles = context.item.profiles
        if profiles is None and namespace.item_groups:
            profiles = frozenset(namespace.item_groups)
        facts = _with_item_bounds(facts, profiles)
    for call in calls:
        spec = FUNCTION_SPECS.get(call.function_name)
        if spec is None:
            problems.append((None, f"does not type-check: Unknown function '{call.function_name}'"))
            continue
        arity_refusal = arity_problem(spec.name, len(call.arguments), spec.min_args, spec.max_args)
        if arity_refusal is not None:
            problems.append((None, f"does not type-check: {arity_refusal}"))
        literal_problems = [problem for rule in spec.literal_rules for problem in rule(spec.name, tuple(call.arguments), facts, symbols)]
        if REQUIRES_COLLECTIONS in spec.requires:
            uses_collections = True
            if arity_refusal is None and REQUIRES_COLLECTIONS in context.carries:
                try:
                    _check_collection(call, context, namespace)
                except ValueError as exc:
                    problems.append((None, str(exc)))
        missing = [requirement for requirement in spec.requires if requirement not in context.carries]
        if facts is not None and facts.aspatial and REQUIRES_POSITIONS in spec.requires:
            problems.append(
                (
                    "EXPRESSION-POSITION-ASPATIAL",
                    f"calls '{spec.name}', which needs agent and affordance positions, but the substrate is aspatial: it has no positions.",
                )
            )
        elif missing:
            needs = " and ".join(missing)
            if REQUIRES_HISTORY in missing:
                remedy = _history_advice(call, symbols, valid_arguments=arity_refusal is None and not literal_problems)
            else:
                agent_rows = spec.shape == SHAPE_AGENT_ROWS
                if any(path in symbols and symbols[path].shape == "agent" for path in read_paths(call)):
                    agent_rows = True
                remedy = advice(missing, agent_rows=agent_rows)
            problems.append((None, f"calls '{spec.name}', which needs {needs}, which {context.label} does not carry. {remedy}"))
        problems.extend(literal_problems)

    checker = TypeChecker({spelling: symbol.type for spelling, symbol in symbols.items()})
    result, width, type_problems = checker.check_all(
        ast, refused, {name: symbol.element_rank for name, symbol in symbols.items()}, namespace.widths, facts
    )
    problems.extend((code, f"does not type-check: {reason}") for code, reason in type_problems)
    target = namespace.write_target
    if target is not None and result == target.type and width is not None:
        expected = namespace.widths.get(target.spelling)
        if expected is not None and width != expected:
            problems.append((VectorWidthError.code, f"has width {width}, but the target '{target.spelling}' has width {expected}."))
    if problems:
        raise ExpressionCheckError(origin, text, list(dict.fromkeys(problems)), refused=frozenset(refused))
    assert result is not None
    try:
        rows = _rows(ast, symbols, context.draw_rows)
    except TypeCheckError as exc:
        raise ExpressionCheckError(origin, text, [(None, f"has no provable shape: {exc}")], refused=frozenset()) from exc
    context = _proof_context(context, uses_collections=uses_collections)

    def locate(node: ASTNode) -> ASTNode:
        if isinstance(node, FunctionCall):
            return rewrite(node, locate, origin=origin, source_text=text, index_width=checker.index_widths.get(id(node)))
        if node is ast or isinstance(node, (UnaryOp, BinaryOp)):
            return rewrite(node, locate, origin=origin, source_text=text)
        return rewrite(node, locate)

    ast = locate(ast)
    return Expr(ast, result, rows, frozenset(symbols[path] for path in paths), context, origin)
