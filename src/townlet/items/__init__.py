"""Items system for HAMLET.

Provides world objects with VFS state, collection members, and Effects-based interactions.
"""

from townlet.items.action_handlers import ItemActionHandler
from townlet.items.instance import ItemInstance
from townlet.items.manager import ItemManager

__all__ = [
    "ItemActionHandler",
    "ItemInstance",
    "ItemManager",
]
