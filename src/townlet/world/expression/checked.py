"""The authored expression boundary. Runtime lowering consumes its checked result."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING

from pyparsing import ParseBaseException

from townlet.world.expression.ast_nodes import ASTNode, FunctionCall, read_paths
from townlet.world.expression.functions import FUNCTION_SPECS, REQUIRES_POSITIONS
from townlet.world.expression.parser import ExpressionParser
from townlet.world.expression.type_checker import TypeChecker, TypeCheckError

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
    reads: frozenset[Symbol]
    context: ReadContext
    origin: Origin = field(metadata={"identity": False})


class ExpressionCheckError(TypeCheckError):
    """All independently established refusals at one expression's origin."""

    def __init__(self, origin: Origin, text: str, problems: list[tuple[str | None, str]]) -> None:
        self.origin = origin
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
            raise ExpressionCheckError(origin, text, [("EXPRESSION-DEPTH", f"exceeds the AST depth limit of {MAX_EXPRESSION_DEPTH}")])
        if isinstance(node, FunctionCall):
            calls.append(node)
        pending.extend((getattr(node, field.name), depth + 1) for field in reversed(fields(node)))
    return calls


_PARSER = ExpressionParser()


def check_expr(text: str, origin: Origin, context: ReadContext, namespace: Namespace) -> Expr:
    """Parse and prove the authored tree. Never inline or rewrite it here."""
    try:
        ast = _PARSER.parse(text)
    except (ParseBaseException, ValueError, RecursionError) as exc:
        raise ExpressionCheckError(origin, text, [("EXPRESSION-SYNTAX", f"does not parse: {exc}")]) from exc

    calls = _checked_calls(ast, origin, text)
    symbols = namespace.entries(context)
    paths = read_paths(ast)
    problems: list[tuple[str | None, str]] = []
    refused = paths - symbols.keys()
    for path in sorted(refused):
        problems.append((None, f"is refused: {namespace.refusal(path, context)}"))
    facts = namespace.function_facts
    for call in calls:
        spec = FUNCTION_SPECS.get(call.function_name)
        if spec is None:
            problems.append((None, f"does not type-check: Unknown function '{call.function_name}'"))
            continue
        arity = len(call.arguments)
        if arity < spec.min_args:
            problems.append((None, f"does not type-check: Function '{spec.name}' expects at least {spec.min_args} args, got {arity}"))
        elif spec.max_args is not None and arity > spec.max_args:
            problems.append((None, f"does not type-check: Function '{spec.name}' expects at most {spec.max_args} args, got {arity}"))
        if facts is not None and facts.aspatial and REQUIRES_POSITIONS in spec.requires:
            problems.append(
                (
                    "EXPRESSION-POSITION-ASPATIAL",
                    f"calls '{spec.name}', which needs agent and affordance positions, but the substrate is aspatial: it has no positions.",
                )
            )
        missing = [requirement for requirement in spec.requires if requirement not in context.carries]
        if missing:
            needs = " and ".join(missing)
            problems.append(
                (
                    None,
                    f"calls '{spec.name}', which needs {needs}, which {context.label} does not carry. "
                    "Declare the quantity as a global or agent expression variable and read it by name.",
                )
            )
        for rule in spec.literal_rules:
            problems.extend(rule(spec.name, tuple(call.arguments), facts, symbols))

    checker = TypeChecker({spelling: symbol.type for spelling, symbol in symbols.items()})
    result, type_problems = checker.check_all(ast, refused)
    problems.extend((None, f"does not type-check: {reason}") for reason in type_problems)
    if problems:
        raise ExpressionCheckError(origin, text, list(dict.fromkeys(problems)))
    assert result is not None
    return Expr(ast, result, frozenset(symbols[path] for path in paths), context, origin)
