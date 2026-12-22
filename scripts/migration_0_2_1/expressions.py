"""Upgrade expression calls without silently changing the period used by a level."""

import re
from collections.abc import Callable, Iterator
from functools import cached_property
from pathlib import Path

import yaml
from pyparsing import ParseBaseException

from scripts.validate_compiler_cli import iter_config_dirs
from townlet.universe.declarations import DeclarationStore, config_documents, is_hidden
from townlet.universe.errors import CompilationError
from townlet.vfs.namespace import TRANSITION_RULE, Namespace
from townlet.vfs.schema import VariableScope
from townlet.world.expression import Constant, ExpressionParser, TypeChecker, TypeCheckError

from .current import authored, declarations
from .explicit_fields import rows
from .yaml_edit import render_flow_value

# Match calls in authored expression fields only, never in descriptions or quoted
# arguments (including an escaped quote or comma in an action name).
_FAMILIES = {
    "actions",
    "affordances",
    "drive",
    "effects",
    "groups",
    "items",
    "items_appearance",
    "learner",
    "rules",
    "terminals",
    "variables",
}
_FIELDS = {
    "expression",
    "condition",
    "when",
    "available_when",
    "requires",
    "value",
    "weight",
    "if",
    "switch",
    "delay",
    "duration",
    "for_each",
    "target",
}
_STRING = r"""(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")"""
_NAMES = r"(?:sum|min|max|mean|any|all)_agents|time_in_window|simplex_noise"
_CALL = re.compile(rf"{_STRING}|\b(?P<name>{_NAMES})\s*\(")
_SEPARATOR = re.compile(rf"{_STRING}|[(),]")


class _Pack:
    """Resolve old calls against the same settings, inheritance and types as the compiler."""

    def __init__(self, root: Path):
        self.root = root
        self.windows: list[tuple[Path, int, str, int | float]] = []

    @cached_property
    def checker(self) -> TypeChecker:
        # Loading the full pack would check temporal expressions against the new
        # grammar before we have rewritten them. Only variable types are needed.
        from townlet.config.groups_config import GroupsConfig, WorldVariablesConfig

        store = DeclarationStore.discover(self.root)
        raw = store.raw_decl("variables", None)
        groups = store.raw_decl("groups", None)
        if raw is None or groups is None:
            raise ValueError("Cannot infer the reduction type without variables and groups declarations")
        variables = GroupsConfig.model_validate(groups.value).lower_variables(WorldVariablesConfig.model_validate(raw.value))
        namespace = Namespace(
            variables=[
                (var.id, var.scope, var.type, tuple(var.shape or ())) for var in variables.declarations if var.scope != VariableScope.ITEM
            ],
            item_profiles={},
        )
        return TypeChecker(namespace.schema(TRANSITION_RULE))

    def empty(self, name: str, value: str) -> str:
        # With one agent per world and a true filter, this branch is unreachable.
        # Give it an explicit identity of the correct type, including integer sums.
        if name in {"any_agents", "all_agents"}:
            return "true" if name == "all_agents" else "false"
        if name == "mean_agents":
            return "0.0"
        kind = self.checker.check(ExpressionParser().parse(value.strip()))
        if kind not in ("int", "float"):
            raise ValueError(f"{name} requires a numeric argument")
        return "0" if kind == "int" else "0.0"

    def record_period(self, path: Path, line: int, family: str, period: str) -> None:
        try:
            literal = ExpressionParser().parse(period)
        except ParseBaseException as exc:
            raise ValueError(f"Expected an explicit period matching day_length, got {period!r}") from exc
        if not isinstance(literal, Constant) or (type(literal.value) is not int and type(literal.value) is not float):
            raise ValueError(f"Compare the dynamic period {period!r} with each day_length before removing it")
        self.windows.append((path, line, family, literal.value))

    def verify_periods(self) -> None:
        if not self.windows:
            return
        # The pack still lacks what this version requires. Read only the clocks, and which level replaces what.
        store = authored(self.root)
        stratum = store.raw_decl("stratum", None)
        periods = {
            row.get("id"): (row.get("normalization") or {}).get("period")
            for _, family, fields in declarations(self.root)
            if family == "variables" and isinstance(fields, dict)
            for row in rows(fields, "declarations")
        }
        for path, line, family, period in self.windows:
            relative = path.relative_to(self.root)
            scope = relative.parts[1] if relative.parts[0] == "levels" else None
            for level in store.level_names if scope is None else (scope,):
                if scope is None and store.raw_decl(family, level) is not None:
                    continue  # This level replaces the pack declaration.
                settings = store.raw_decl("level", level)
                if stratum is None or settings is None:
                    raise ValueError(f"{path}:{line}: Cannot check a time window without stratum and level {level!r} settings")
                if stratum.value.get("temporal_support") != "enabled" or not settings.value.get("active_temporal"):
                    raise ValueError(f"{path}:{line}: A time window needs an active clock and day_length in level {level!r}")
                clock = settings.value.get("day_length")
                if isinstance(clock, dict):
                    clock = periods.get(clock.get("period_of"))
                if period != clock:
                    raise ValueError(f"{path}:{line}: Window period {period} disagrees with day_length {clock} in level {level!r}")


def _argument_ends(text: str, start: int) -> list[int]:
    """Indices of the top-level commas and closing parenthesis of a call."""
    ends: list[int] = []
    depth = 0
    for token in _SEPARATOR.finditer(text, start):
        if token[0] == "(":
            depth += 1
        elif token[0] == ")":
            if not depth:
                return [*ends, token.start()]
            depth -= 1
        elif token[0] == "," and not depth:
            ends.append(token.start())
    raise ValueError("Unclosed function call")


def _rewrite(text: str, pack: _Pack, path: Path, line: int, family: str) -> str:
    # Right to left keeps the next opening parenthesis at its original index.
    # Resolve nested calls before asking the type checker for the argument type.
    for call in reversed(list(_CALL.finditer(text))):
        name = call["name"]
        if name is None:
            continue  # A string literal.
        if name == "simplex_noise":
            text = text[: call.start()] + "perlin_noise" + text[call.end("name") :]
            continue
        ends = _argument_ends(text, call.end())
        if name == "time_in_window":
            if len(ends) == 3:
                continue
            if len(ends) != 4:
                raise ValueError("Expected a three- or four-argument time_in_window call")
            pack.record_period(path, line, family, text[ends[-2] + 1 : ends[-1]].strip())
            text = text[: ends[-2]] + text[ends[-1] :]
        else:
            if len(ends) != 1:
                raise ValueError(f"Expected one argument to {name}")
            value = text[call.end() : ends[0]]
            empty = pack.empty(name, value)
            replacement = f"{name.removesuffix('_agents')}_over({value}, where: true, empty: {empty}"
            text = text[: call.start()] + replacement + text[ends[0] :]
    return text


def _scalars(node: yaml.Node, *, operand: bool = False, only_for_each: bool = False) -> Iterator[tuple[yaml.ScalarNode, bool]]:
    """Walk every reference. A YAML alias can put one scalar in two different roles."""
    if isinstance(node, yaml.ScalarNode):
        yield node, operand
    elif isinstance(node, yaml.SequenceNode):
        for child in node.value:
            yield from _scalars(child, operand=operand, only_for_each=only_for_each)
    elif isinstance(node, yaml.MappingNode):
        for key, child in node.value:
            yield key, False
            # A trait called "value" or "params" holds a list of literal entity names.
            # Only a command's params mapping contains nested expression operands.
            fields = {"for_each"} if only_for_each else _FIELDS
            expression = key.value in fields and isinstance(child, yaml.ScalarNode)
            params = key.value == "params" and isinstance(child, yaml.MappingNode)
            if only_for_each and params:
                continue
            yield from _scalars(child, operand=operand or expression or params, only_for_each=only_for_each)


def _render(token: yaml.ScalarToken, text: str, old: str) -> str:
    if token.style is None and ": " not in text and token.value == old:
        return text
    if token.style == "'":
        return "'" + text.replace("'", "''") + "'"
    # A new keyword argument introduces ": ", which is not safe in plain YAML.
    # Block scalars may have consumed a line break before the next entry.
    suffix = old[len(old.rstrip("\r\n")) :]
    return render_flow_value(text) + suffix


def migrate(root: Path) -> None:
    """Rewrite a private copy after the level, brain and grid migrations."""
    for directory in iter_config_dirs(root):
        if is_hidden(root, directory):
            continue
        pack = _Pack(directory)
        for path in config_documents(directory):
            source = path.read_text(encoding="utf-8", newline="")
            if not any(term in source for term in ("time_in_window", "_agents", "simplex_noise", "\\")):
                continue
            updated = rewrite_expressions(path, source, lambda value, file, line, family: _rewrite(value, pack, file, line, family))
            if updated != source:
                path.write_text(updated, encoding="utf-8", newline="")
        pack.verify_periods()


def rewrite_expressions(path: Path, source: str, rewrite: Callable[[str, Path, int, str], str], *, only_for_each: bool = False) -> str:
    """Edit authored operands, leaving literal names, quoted arguments and descriptions untouched."""
    tokens = {token.end_mark.index: token for token in yaml.scan(source, Loader=yaml.SafeLoader) if isinstance(token, yaml.ScalarToken)}
    edits: dict[int, tuple[int, str]] = {}
    for doc in yaml.compose_all(source, Loader=yaml.SafeLoader):
        if not isinstance(doc, yaml.MappingNode):
            continue
        literal_uses: set[int] = set()
        for key, declaration in doc.value:
            literal_uses.add(key.end_mark.index)
            for field, operand in _scalars(declaration, only_for_each=only_for_each):
                end = field.end_mark.index
                if not operand or key.value not in _FAMILIES:
                    literal_uses.add(end)
                    continue
                try:
                    new = rewrite(field.value, path, field.start_mark.line + 1, key.value)
                except (ValueError, TypeCheckError, CompilationError, ParseBaseException) as exc:
                    raise ValueError(f"{path}:{field.start_mark.line + 1}: {exc}") from exc
                if new == field.value:
                    continue
                token = tokens[end]
                start = token.start_mark.index
                edits[start] = end, _render(token, new, source[start:end])
        if any(end in literal_uses for end, _ in edits.values()):
            raise ValueError(f"{path}: expand the YAML alias shared by an expression and a literal field")
    if edits:
        for start, (end, replacement) in sorted(edits.items(), reverse=True):
            source = source[:start] + replacement + source[end:]
    return source
