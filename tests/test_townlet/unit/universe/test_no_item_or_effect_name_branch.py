"""No branch on the names ``item`` or ``effect`` where a rule must hold for every instanced kind.

Token identity v3 bans such a branch in ``presence_varies`` and the table builders, so that a new
dynamic type or a new group kind falls in without an edit. The group table and the derivations
that read it are held to the same rule: they ask the table, or a mapping keyed by kind, and
never compare a name.

``CLEAR`` lists the code checked today. ``STILL_BRANCHING`` lists the sites that still compare
with ``"effect"`` and how often. They go when the catalog is made general for items as well as
effects, and that change empties the list and moves its sites to ``CLEAR``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SOURCE_ROOT = Path("src/townlet")
BANNED_NAMES = frozenset({"item", "effect"})

#: (file, function or Class.method), or (file, None) for a whole module.
CLEAR: tuple[tuple[str, str | None], ...] = (
    # The group table and its builder.
    ("universe/dto/group_table.py", None),
    # The derivations that read the table.
    ("universe/dto/token_spec.py", "self_capacity"),
    ("universe/dto/token_spec.py", "affordance_capacity"),
    ("universe/dto/token_spec.py", "agent_capacity"),
    ("universe/dto/token_spec.py", "item_capacity"),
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

#: Sites that still compare with a banned name, and how many times.
STILL_BRANCHING: dict[tuple[str, str], int] = {
    # The catalog key exists for `effect` only.
    ("universe/dto/token_spec.py", "_catalog_identity_key"): 1,
    # A type's contexts are a catalog for `effect` and per slot for every other type.
    ("universe/dto/token_spec.py", "TokenTypeSchema.__post_init__"): 1,
    # The input assembler picks the context table by the same name.
    ("agent/token_input.py", "TokenInputAssembler.__init__"): 1,
}


def _scope(tree: ast.Module, qualified: str | None) -> ast.AST:
    """The module, or the function or method of this qualified name."""
    if qualified is None:
        return tree
    body: list[ast.stmt] = tree.body
    found: ast.AST | None = None
    for part in qualified.split("."):
        found = next(
            (node for node in body if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and node.name == part),
            None,
        )
        if found is None:
            raise AssertionError(f"{qualified} is not defined where this check expects it; update the check with the code")
        body = found.body
    assert found is not None
    return found


def _names(node: ast.AST) -> set[str]:
    return {inner.value for inner in ast.walk(node) if isinstance(inner, ast.Constant) and inner.value in BANNED_NAMES}


def name_comparisons(source: str, qualified: str | None) -> list[str]:
    """Every comparison with a banned name in the scope: ``==``, ``!=``, ``in``, ``is`` and
    ``match`` cases, each as ``line: text``."""
    tree = ast.parse(source)
    found: list[str] = []
    for node in ast.walk(_scope(tree, qualified)):
        if isinstance(node, ast.Compare):
            compared = _names(node)
        elif isinstance(node, ast.match_case):
            compared = _names(node.pattern)
        else:
            continue
        if compared:
            found.append(f"{node.lineno if isinstance(node, ast.Compare) else node.pattern.lineno}: {ast.unparse(node)[:80]}")
    return found


def _source(relative: str) -> str:
    return (SOURCE_ROOT / relative).read_text(encoding="utf-8")


@pytest.mark.parametrize(("relative", "qualified"), CLEAR, ids=lambda value: str(value))
def test_no_comparison_with_the_names_item_or_effect(relative: str, qualified: str | None) -> None:
    found = name_comparisons(_source(relative), qualified)
    assert not found, (
        f"{relative}::{qualified or 'the module'} compares with the name 'item' or 'effect': {found}. Read the group "
        "table, or a mapping keyed by kind or token type, so that every kind takes the same path."
    )


def test_the_sites_that_still_branch_on_effect_are_exactly_the_recorded_ones() -> None:
    counted = {site: len(name_comparisons(_source(site[0]), site[1])) for site in STILL_BRANCHING}
    assert counted == STILL_BRANCHING, "a recorded name branch was removed or added: move a cleared site to CLEAR"


def test_the_check_sees_each_form_of_comparison() -> None:
    source = (
        "def branchy(kind, names):\n"
        "    if kind == 'item':\n"
        "        return 1\n"
        "    if 'effect' != kind:\n"
        "        return 2\n"
        "    if kind in ('agent', 'item'):\n"
        "        return 3\n"
        "    match kind:\n"
        "        case 'effect':\n"
        "            return 4\n"
        "    return {'item': 5}[kind]\n"
        "\n"
        "def clean(kind, rows):\n"
        "    owners = {'item': 1, 'effect': 2}\n"
        "    return rows[kind] if kind == 'agent' else owners\n"
    )
    assert [found.split(":")[0] for found in name_comparisons(source, "branchy")] == ["2", "4", "6", "9"]
    assert name_comparisons(source, "clean") == []
    assert len(name_comparisons(source, None)) == 4
