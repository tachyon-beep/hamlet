"""Lexical binding shared by checking, lowering and command identity."""

from dataclasses import replace

from townlet.effects.collections import COLLECTION_RESOLVERS, REFUSED_COLLECTIONS
from townlet.effects.schema import CommandNode, CommandType
from townlet.vfs.namespace import ItemBinding, Namespace, ReadContext
from townlet.world.expression.references import EFFECT_LOCALS, split_collection_path

LET_TYPES = frozenset({"bool", "int", "float"})
"""What a ``let`` binds: a number or a truth value."""


def bind_loop_source(node: CommandNode, namespace: Namespace) -> CommandNode:
    """Separate a declared object source from an expression before operand checking."""
    if node.type == CommandType.FOR_EACH and node.collection_expr is not None:
        source = node.collection_expr
        _, path = split_collection_path(source)
        if any(spec.path == path for spec in namespace.collections):
            return replace(node, collection=source, collection_expr=None)
    return node


def loop_body_context(node: CommandNode, context: ReadContext, namespace: Namespace) -> ReadContext:
    """Rebind the current item while preserving the pipeline's original owner."""
    if node.collection is None or node.collection in COLLECTION_RESOLVERS or node.collection in REFUSED_COLLECTIONS:
        return context
    spec = namespace.collection(node.collection, context)
    return replace(context, item=ItemBinding(frozenset(spec.holds)))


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
