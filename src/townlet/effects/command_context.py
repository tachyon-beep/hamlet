"""Lexical binding shared by checking, lowering and command identity."""

from dataclasses import replace

from townlet.effects.schema import CommandNode
from townlet.vfs.namespace import ANY_ITEM, ReadContext
from townlet.world.expression.references import EFFECT_LOCALS

# for_each collections whose iteration target is an item row, not an agent row
# (executor `_for_each_contexts`: only inventory_items sets target_is_item).
_ITEM_TARGET_COLLECTIONS = frozenset({"inventory_items"})

LET_TYPES = frozenset({"bool", "int", "float"})
"""What a ``let`` binds: a number or a truth value."""


def loop_body_context(node: CommandNode, context: ReadContext) -> ReadContext:
    """The same binding for a loop during checking, lowering and identity extraction."""
    if node.collection in _ITEM_TARGET_COLLECTIONS:
        return context.with_item(ANY_ITEM)
    return context


def with_let(context: ReadContext, name: str, value_type: str) -> ReadContext:
    """``context`` for the commands after ``let: name`` in its list (and the lists nested in them)."""
    return replace(context, locals={**context.locals, name: value_type})


def delay_body_context(context: ReadContext) -> ReadContext:
    """A delayed block runs on a later tick, after its list has ended: it sees no ``let``.

    A ``let`` may not take an engine-bound name (they are reserved), so every local that is not
    an effect's own is a ``let``.
    """
    return replace(context, locals={name: kind for name, kind in context.locals.items() if name in EFFECT_LOCALS})


def let_names(context: ReadContext) -> frozenset[str]:
    """The ``let`` names ``context`` reads."""
    return frozenset(name for name in context.locals if name not in EFFECT_LOCALS)
