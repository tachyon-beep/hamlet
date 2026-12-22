"""Say why a literal field refuses a name or a formula, and how a practice setting reached it.

Vision, exposure, clocks, geometry and capacities are fixed when the pack compiles. Their
schemas admit literals only, so a stage of practice can never change one. The schema's own
message says what type it wanted. This adds what the author was trying to do.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

from pyparsing import ParseBaseException

from townlet.world.expression.ast_nodes import ASTNode, Constant, FunctionCall, Variable, read_paths, walk_nodes
from townlet.world.expression.parser import ExpressionParser

if TYPE_CHECKING:
    from townlet.universe.declarations import Decl, DeclarationStore
    from townlet.world.expression.checked import Origin

_WORD = re.compile(r"[\w./-]+")
"""A misspelt keyword can hold a hyphen or a slash. It is no formula unless it reads a declared name."""


def _parse(text: Any) -> ASTNode | None:
    if not isinstance(text, str):
        return None
    try:
        return ExpressionParser().parse(text)
    except ParseBaseException, ValueError, RecursionError:
        return None


def _members(declaration: Decl[Mapping[str, Any]] | None, field: str) -> Iterator[tuple[str, Mapping[str, Any]]]:
    if declaration is not None and isinstance(rows := declaration.value.get(field), list):
        for index, row in enumerate(rows):
            if isinstance(row, Mapping):
                yield f"{field}[{index}]", row


def _variables(store: DeclarationStore) -> dict[str, tuple[Any, Origin]]:
    """Every world and agent variable by name, with its authored formula. Nothing has been validated yet."""
    found: dict[str, tuple[Any, Origin]] = {}
    world, groups = store.raw_decl("variables", None), store.raw_decl("groups", None)
    for pointer, row in _members(world, "declarations"):
        if world is not None and isinstance(name := row.get("id"), str):
            found[name] = row.get("expression"), world.at(f"{pointer}.expression")
    for owner, group in _members(groups, "groups"):
        members = group.get("members")
        if groups is None or group.get("kind") != "agent" or not isinstance(members, list):
            continue
        for index, row in enumerate(members):
            if isinstance(row, Mapping) and isinstance(name := row.get("id"), str):
                found[name] = row.get("expression"), groups.at(f"{owner}.members[{index}].expression")
    return found


def _functions(store: DeclarationStore) -> dict[str, tuple[ASTNode, ...]]:
    """The expressions in each declared function's body. What they read is read by every formula that calls it."""
    found: dict[str, tuple[ASTNode, ...]] = {}
    for _, row in _members(store.raw_decl("functions", None), "functions"):
        body = row.get("body")
        if isinstance(name := row.get("name"), str) and isinstance(body, list):
            texts = (text for statement in body if isinstance(statement, Mapping) for text in statement.values())
            found[name] = tuple(ast for text in texts if (ast := _parse(text)) is not None)
    return found


def _reads(ast: ASTNode, functions: Mapping[str, tuple[ASTNode, ...]]) -> frozenset[str]:
    """What ``ast`` reads, directly or in the functions it calls. A parameter's own name matches no variable."""
    reads: set[str] = set()
    pending, seen = [ast], set[str]()
    while pending:
        tree = pending.pop()
        reads |= read_paths(tree)
        for node in walk_nodes((tree,)):
            if isinstance(node, FunctionCall) and node.function_name in functions and node.function_name not in seen:
                seen.add(node.function_name)
                pending.extend(functions[node.function_name])
    return frozenset(reads)


def _settings(store: DeclarationStore, scope: str | None) -> dict[str, Origin]:
    """The practice settings that can reach a declaration at ``scope``. A pack declaration serves every level."""
    found: dict[str, Origin] = {}
    scopes: tuple[str | None, ...] = (scope, None)
    if scope is None:
        scopes = (*store.level_names, None)
    for declared in scopes:
        plan = store.raw_decl("practice", declared)
        if plan is None or (declared is None and scope is not None and store.raw_decl("practice", scope) is not None):
            continue
        for pointer, stage in _members(plan, "stages"):
            if isinstance(names := stage.get("set"), Mapping):
                for name in names:
                    if isinstance(name, str) and name not in found:
                        found[name] = plan.at(f"{pointer}.set.{name}")
    return found


def practice_path(store: DeclarationStore, scope: str | None, names: frozenset[str]) -> str | None:
    """The shortest way from a practice setting, through each formula, to one of ``names``."""
    variables, settings, functions = _variables(store), _settings(store, scope), _functions(store)
    pending: list[tuple[str, ...]] = [(name,) for name in sorted(names)]
    seen = set(names)
    while pending:
        path = pending.pop(0)
        name = path[0]
        if name in settings:
            steps = [f"practice setting '{name}' ({settings[name].location})"]
            for formula in path[1:]:
                text, origin = variables[formula]
                steps.append(f"'{formula}' = '{text}' ({origin.location})")
            return " → ".join(steps)
        if name in variables and (ast := _parse(variables[name][0])) is not None:
            for inner in sorted(_reads(ast, functions) - seen):
                seen.add(inner)
                pending.append((inner, *path))
    return None


def literal_advice(store: DeclarationStore, declaration: Decl[Mapping[str, Any]], pointer: str, value: Any) -> str:
    """What to add to a schema refusal of ``value`` at ``pointer``. Empty when the author wrote no name or formula."""
    ast = _parse(value)
    if ast is None or isinstance(ast, Constant):
        return ""
    names = _reads(ast, _functions(store))
    declared = names & _variables(store).keys()
    if not declared and (isinstance(ast, Variable) or _WORD.fullmatch(value.strip())):
        return ""
    kind = "formula"
    if isinstance(ast, Variable):
        kind = "name"
    advice = f". This field is fixed when the pack compiles, so it takes a literal value and never the {kind} '{value}'"
    path = practice_path(store, declaration.scope, declared)
    if path is None:
        return advice
    field = ".".join(part for part in (declaration.family.key, pointer) if part)
    return f"{advice}. A stage of practice cannot change it: {path} → {field} ({declaration.at(pointer).location})"
