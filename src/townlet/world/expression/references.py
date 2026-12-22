"""The one grammar of a state reference in an expression.

Every consumer of the expression language (a variable expression, an action write, a
transition rule, an effect or interaction pipeline, an item spawn predicate) spells a
reference to state one way:

- ``x``: a registry variable, read in this world by its declared scope (S1: a global is
  this world's value, an agent variable is this world's agent's row, an affordance
  variable is this world's per-affordance row). An engine-provided name (``tick``,
  ``agent_id``) or a pipeline-local name (``intensity``) is also bare.
- ``item.x``: the state of the item the context is bound to (an item interaction, an
  item-scoped effect, a collection loop). A collection operand is a separate
  syntactic position. Its path names a collection member, never a state read.

The grammar is shared by compile time (``townlet.vfs.namespace.Namespace``, which
resolves a spelling against the symbol table and refuses every other spelling with the
canonical one named) and run time (every ``ExecutionContext.get``), so a spelling the
type checker admits is a spelling the runtime serves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "BATCH_ROW_REFERENCE_TYPES",
    "COLLECTION_OPERANDS",
    "ITEM_PREDICATES",
    "EFFECT_LOCALS",
    "ENGINE_AGENT_ID",
    "ENGINE_STRIDE",
    "ENGINE_TICK",
    "ENTITY_NAMES",
    "ENTITY_SELF",
    "ENTITY_TARGET",
    "EXPRESSION_KEYWORDS",
    "IDENTIFIER_BODY_CHARS",
    "IDENTIFIER_GRAMMAR",
    "IDENTIFIER_START_CHARS",
    "ITEM_ROOT",
    "LEGACY_ROOTS",
    "REFERENCE_TYPES",
    "RESERVED_NAMES",
    "Reference",
    "ReferenceKind",
    "is_identifier",
    "parse_reference",
    "split_collection_path",
]

BATCH_ROW_REFERENCE_TYPES = frozenset({"agent_ref", "item_ref"})
"""References into the batch. A stored row belongs to the writing world or is null."""

REFERENCE_TYPES = BATCH_ROW_REFERENCE_TYPES | {"affordance_ref", "effect_ref"}
"""All nullable reference types. Each stores -1 for null and an integer row when assigned."""

IDENTIFIER_START_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_"
IDENTIFIER_BODY_CHARS = IDENTIFIER_START_CHARS + "0123456789"
"""The expression lexer's identifier alphabet (``ExpressionParser`` builds its ``Word`` from these)."""

IDENTIFIER_GRAMMAR = "[A-Za-z_][A-Za-z0-9_]*"
"""The identifier rule, spelled for a diagnostic."""
_IDENTIFIER = re.compile(rf"{IDENTIFIER_GRAMMAR}\Z")

EXPRESSION_KEYWORDS: frozenset[str] = frozenset({"true", "false", "and", "or", "not", "if", "then", "else"})
"""The words the expression parser reads as literals or operators; never a variable."""


def is_identifier(text: str) -> bool:
    """Whether ``text`` is a bare name an expression can reference.

    One grammar for a registry variable id and for the parser's identifier token: a name
    that fails this could never be read (``'a b'``, ``1x``, ``x-y``, ``énergie``), or would
    be read as something else (``true`` is the literal, ``and`` the operator).
    """
    return _IDENTIFIER.match(text) is not None and text not in EXPRESSION_KEYWORDS


ITEM_ROOT = "item"

LEGACY_ROOTS: frozenset[str] = frozenset({"bar", "env", "temporal", "vfs"})
"""Storage roots older spellings qualified a name with (``bar.energy``, ``env.tick``, ``vfs.x``,
``temporal.tick``). None is a spelling: a refusal strips the root and names the bare one to write."""

ENGINE_TICK = "tick"
"""The engine step counter, readable by bare name in every context and written by the engine only."""

ENGINE_AGENT_ID = "agent_id"
"""The acting agent's row, served to transition writes and rules."""

ENGINE_STRIDE = "stride"
"""The length of one standard move in world units, served to move functions."""

EFFECT_LOCALS: dict[str, str] = {"intensity": "float", "elapsed_ticks": "int", "duration_remaining": "int"}
"""The names an active effect binds while its pipeline runs, with their expression types. The checker
proves a hook against these and the executor stores each reading in the same type's dtype."""

ENTITY_SELF = "self"
ENTITY_TARGET = "target"
ENTITY_NAMES: frozenset[str] = frozenset({ENTITY_SELF, ENTITY_TARGET})
"""The entities named by a ``spawn_effect`` target or a ``spawn_item`` position."""

ITEM_PREDICATES = frozenset({"located", "placed"})
"""Predicates on the bound item, independent of its memberships."""

COLLECTION_OPERANDS: dict[str, str | None] = {
    "count": "group",
    "capacity": None,
    "contains": ITEM_ROOT,
    "occupied": "slot",
    **dict.fromkeys(sorted(ITEM_PREDICATES)),
}
"""The second operand, if any. The first names a collection path or the bound item."""


def split_collection_path(path: str) -> tuple[str | None, str]:
    """Return the dynamic owner role, if any, and the declared storage path.

    A loop changes ``item`` to the current element and keeps ``self`` as the original
    item. Either role can refer to the same member declaration on a different instance.
    """
    root, separator, member = path.partition(".")
    if separator and root in (ITEM_ROOT, ENTITY_SELF):
        return root, f"{ITEM_ROOT}.{member}"
    return None, path


RESERVED_NAMES: frozenset[str] = frozenset(
    {ENGINE_TICK, ENGINE_AGENT_ID, ENGINE_STRIDE, *EFFECT_LOCALS, *ENTITY_NAMES, *COLLECTION_OPERANDS}
)
"""Bare names for the engine, pipeline locals, entities and collection reads. A registry variable may
not take one: its bare spelling would name two things (``VariableDeclaration`` refuses it at the
declaration line)."""


class ReferenceKind(StrEnum):
    """What a canonical spelling names, read off its shape."""

    NAME = "name"
    ITEM = "item"


@dataclass(frozen=True)
class Reference:
    """One canonical reference: its kind and the bare name it qualifies."""

    kind: ReferenceKind
    name: str

    @property
    def spelling(self) -> str:
        if self.kind == ReferenceKind.ITEM:
            return f"{ITEM_ROOT}.{self.name}"
        return self.name


def parse_reference(path: str) -> Reference | None:
    """The reference ``path`` spells, or None when it is not a canonical spelling."""
    segments = path.split(".")
    if any(not segment for segment in segments):
        return None
    if len(segments) == 1:
        return Reference(ReferenceKind.NAME, segments[0])
    if len(segments) == 2 and segments[0] == ITEM_ROOT:
        return Reference(ReferenceKind.ITEM, segments[1])
    return None
