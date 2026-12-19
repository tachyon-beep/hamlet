"""Comparisons with the names ``item`` and ``effect`` in the token derivations, counted.

Token identity v3 bans a branch on those names in ``presence_varies`` and the table builders, so
that a new dynamic type or a new group kind falls in without an edit. The group table and the
derivations that read it are held to the same rule.

What this file checks, and no more:

- In each of ``CHECKED_FILES``, every comparison with the string ``"item"`` or ``"effect"`` is
  counted by literal and the function or method it stands in. The counts must equal ``RECORDED`` exactly, so
  a comparison added anywhere in those files fails, and so does one removed without its record.
- Each place in ``CLEAR`` exists under its name and holds no such comparison. The census already
  implies the second half; the list is here so that a rename cannot drop a place unnoticed.

A comparison is ``==``, ``!=``, ``in``, ``not in``, ``is`` or ``is not`` with the string literal
as an operand or inside a literal tuple, list or set operand, or a ``match`` case on the literal.

What it does not see: ``startswith`` and other string methods; a named constant or a named set
that holds the name; a lookup in a mapping keyed by kind or token type; a comparison with an enum
member; any file outside ``CHECKED_FILES``. ``presence_varies`` is in ``CLEAR`` and branches on
``binding.scope is VariableScope.ITEM``, which is such an enum comparison. The derivations also
call ``groups.rows("item")``, a lookup by kind. Neither is a finding of this check.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SOURCE_ROOT = Path("src/townlet")
BANNED_NAMES = frozenset({"item", "effect"})

#: The files whose every comparison is counted.
CHECKED_FILES: tuple[str, ...] = (
    "universe/dto/group_table.py",
    "universe/dto/token_spec.py",
    "universe/compilers/observation.py",
    "agent/token_input.py",
)

#: Every comparison in the checked files today: (file, function or Class.method) to its count.
#: All six compare with ``"effect"``; none compares with ``"item"``.
RECORDED: dict[tuple[str, str], int] = {
    # Token type branches that no planned step names. The effect token alone has a duration lane:
    ("universe/dto/token_spec.py", "TokenSpec.compact_layout"): 1,
    # and published identities are worked out per trait-carrying type, of which effect is one.
    ("universe/compilers/observation.py", "published_identities"): 1,
    # Comparisons of a declaration's kind (variable, affordance, effect, effects, brain or
    # stratum), not of a token type or a group kind. They word a message, find a source line or
    # read a field only an effect declares, and they stay.
    ("universe/dto/token_spec.py", "TokenSubject.display"): 1,
    ("universe/dto/token_spec.py", "TokenIdentity.has_duration_expression"): 1,
    ("universe/compilers/observation.py", "_twin_refusal"): 1,
    ("universe/compilers/observation.py", "_subject_location_keys"): 1,
}

#: Places that must exist and hold no comparison: (file, function), or (file, None) for a module.
CLEAR: tuple[tuple[str, str | None], ...] = (
    ("universe/dto/token_spec.py", "_catalog_identity_key"),
    ("universe/dto/token_spec.py", "TokenTypeSchema.__post_init__"),
    ("agent/token_input.py", "TokenInputAssembler.__init__"),
    ("universe/compilers/observation.py", "_identity_key"),
    # The group table and its builder.
    ("universe/dto/group_table.py", None),
    ("universe/dto/group_table.py", "derive_group_table"),
    # The derivations that read the table.
    ("universe/dto/token_spec.py", "self_capacity"),
    ("universe/dto/token_spec.py", "agent_capacity"),
    ("universe/dto/token_spec.py", "_effect_scope_owners"),
    ("universe/dto/token_spec.py", "effect_capacity"),
    ("universe/dto/token_spec.py", "effect_slot_refs"),
    ("universe/dto/token_spec.py", "affordance_slot_bindings"),
    ("universe/dto/token_spec.py", "group_affordances"),
    ("universe/dto/token_spec.py", "exposed_variable_declarations"),
    ("universe/dto/token_spec.py", "_variable_element_artifacts"),
    ("universe/dto/token_spec.py", "variable_element_bindings"),
    ("universe/dto/token_spec.py", "canonical_token_bindings"),
    ("universe/dto/token_spec.py", "lower_token_contexts"),
    # Presence, the identity keys of statically bound slots, and the identity table builders.
    ("universe/compilers/observation.py", "presence_varies"),
    ("universe/dto/token_spec.py", "identity_keys"),
    ("universe/dto/token_spec.py", "_slot_identity_key"),
    ("universe/dto/token_spec.py", "identity_table_types"),
    ("universe/dto/token_spec.py", "identity_table_keys"),
    ("universe/dto/token_spec.py", "slot_key_rows"),
)

_Definition = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


def _scope(tree: ast.Module, qualified: str | None) -> ast.AST:
    """The module, or the function or method of this qualified name."""
    if qualified is None:
        return tree
    body: list[ast.stmt] = tree.body
    found: ast.AST | None = None
    for part in qualified.split("."):
        found = next((node for node in body if isinstance(node, _Definition) and node.name == part), None)
        if found is None:
            raise AssertionError(f"{qualified} is not defined where this check expects it; update the check with the code")
        body = found.body
    assert found is not None
    return found


def _names(node: ast.AST) -> set[str]:
    """Look through literal containers and patterns, stopping at calls and lookups."""
    if isinstance(node, ast.Constant) and node.value in BANNED_NAMES:
        return {node.value}
    if isinstance(node, ast.Tuple | ast.List | ast.Set | ast.pattern):
        return {name for child in ast.iter_child_nodes(node) for name in _names(child)}
    return set()


def _comparisons(scope: ast.AST) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for node in ast.walk(scope):
        if isinstance(node, ast.Compare):
            compared = {name for operand in (node.left, *node.comparators) for name in _names(operand)}
        elif isinstance(node, ast.match_case):
            compared = _names(node.pattern)
        else:
            continue
        for name in sorted(compared):
            found.append((name, f"{node.lineno if isinstance(node, ast.Compare) else node.pattern.lineno}: {ast.unparse(node)[:80]}"))
    return found


def name_comparisons(source: str, qualified: str | None) -> list[str]:
    """Every comparison with a banned name in the scope, each as ``line: text``."""
    return [text for _, text in _comparisons(_scope(ast.parse(source), qualified))]


def census(source: str) -> dict[tuple[str, str], int]:
    """How many comparisons each top-level function, each method and each other place holds.

    A method is named ``Class.method``. Code in a class body outside its methods is counted to
    the class, and code outside any definition to ``<module>``.
    """
    counts: dict[tuple[str, str], int] = {}

    def count(node: ast.AST, owner: str) -> None:
        for name, _ in _comparisons(node):
            counts[owner, name] = counts.get((owner, name), 0) + 1

    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef):
            for inner in node.body:
                count(inner, f"{node.name}.{inner.name}" if isinstance(inner, ast.FunctionDef | ast.AsyncFunctionDef) else node.name)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            count(node, node.name)
        else:
            count(node, "<module>")
    return counts


def _source(relative: str) -> str:
    return (SOURCE_ROOT / relative).read_text(encoding="utf-8")


def test_every_comparison_in_the_checked_files_is_a_recorded_one() -> None:
    counted = {(relative, owner, name): count for relative in CHECKED_FILES for (owner, name), count in census(_source(relative)).items()}
    expected = {(relative, owner, "effect"): count for (relative, owner), count in RECORDED.items()}
    added = {site: count for site, count in counted.items() if count > expected.get(site, 0)}
    removed = {site: count for site, count in expected.items() if count > (counted[site] if site in counted else 0)}
    assert not added, (
        f"a comparison with the name 'item' or 'effect' was added: {added}. Read the group table, or a mapping keyed by kind "
        "or token type, so that every kind takes the same path."
    )
    assert not removed, f"a recorded comparison is gone: {removed}. Lower its count in RECORDED, or delete its line."


@pytest.mark.parametrize(("relative", "qualified"), CLEAR, ids=lambda value: str(value))
def test_the_named_places_exist_and_hold_no_comparison(relative: str, qualified: str | None) -> None:
    found = name_comparisons(_source(relative), qualified)
    assert not found, f"{relative}::{qualified or 'the module'} compares with the name 'item' or 'effect': {found}"


_SAMPLE = (
    "LIMIT = 'effect' if True else 'x'\n"
    "\n"
    "def branchy(kind, names):\n"
    "    if kind == 'item':\n"
    "        return 1\n"
    "    if 'effect' != kind:\n"
    "        return 2\n"
    "    if kind in ('agent', 'item'):\n"
    "        return 3\n"
    "    if kind is 'effect':\n"
    "        return 4\n"
    "    match kind:\n"
    "        case 'effect':\n"
    "            return 5\n"
    "    return {'item': 6}[kind]\n"
    "\n"
    "class Holder:\n"
    "    flag = 'item' == 'item'\n"
    "\n"
    "    def method(self, kind):\n"
    "        def inner():\n"
    "            return kind == 'effect'\n"
    "        return inner() or kind != 'item'\n"
    "\n"
    "def unseen(kind, rows, scope, Scope, ITEM_KINDS):\n"
    "    owners = {'item': 1, 'effect': 2}\n"
    "    if kind.startswith('item') or kind in ITEM_KINDS or scope is Scope.ITEM:\n"
    "        return owners[kind]\n"
    "    return rows.rows('item') if kind == 'agent' else owners\n"
)


def test_the_check_sees_each_form_of_comparison() -> None:
    assert [found.split(":")[0] for found in name_comparisons(_SAMPLE, "branchy")] == ["4", "6", "8", "10", "13"]
    assert census(_SAMPLE) == {
        ("branchy", "item"): 2,
        ("branchy", "effect"): 3,
        ("Holder", "item"): 1,
        ("Holder.method", "effect"): 1,
        ("Holder.method", "item"): 1,
    }


def test_what_the_check_does_not_see() -> None:
    # A string method, a named set, an enum member, a mapping keyed by the name, a call that
    # passes the name, and a conditional expression that only yields it.
    assert name_comparisons(_SAMPLE, "unseen") == []
    assert "<module>" not in census(_SAMPLE)


def test_comparison_checks_literal_operands_and_preserves_the_name() -> None:
    assert name_comparisons("enough = groups.rows('item') > 0", None) == []
    assert name_comparisons("ok = names['effect'] is not None", None) == []
    assert census("a = kind == 'effect'") != census("a = kind == 'item'")
