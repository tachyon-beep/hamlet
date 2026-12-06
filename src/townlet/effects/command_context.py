"""Lexical binding shared by checking, lowering and command identity."""

from townlet.effects.schema import CommandNode
from townlet.vfs.namespace import ANY_ITEM, ReadContext

# for_each collections whose iteration target is an item row, not an agent row
# (executor `_for_each_contexts`: only inventory_items sets target_is_item).
_ITEM_TARGET_COLLECTIONS = frozenset({"inventory_items"})


def loop_body_context(node: CommandNode, context: ReadContext) -> ReadContext:
    """The same binding for a loop during checking, lowering and identity extraction."""
    if node.collection in _ITEM_TARGET_COLLECTIONS:
        return context.with_item(ANY_ITEM)
    return context
