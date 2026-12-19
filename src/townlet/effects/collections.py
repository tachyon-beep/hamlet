"""Collection resolution for for_each commands."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from townlet.vfs.collections import MAX_COLLECTION_SIZE as MAX_COLLECTION_SIZE

CollectionResolver = Callable[..., list[int]]


def _resolve_all_agents(context: Any, **_: Any) -> list[int]:
    """The one agent in the pipeline's world."""
    return [context.world_row()]


REFUSED_COLLECTIONS: dict[str, str] = {
    "active_effects": (
        "for_each 'active_effects' is refused: it would run its body on the agent's own row once per active effect "
        "on that agent, never on an effect, because no command binds an effect. To act once per active instance, put "
        "the commands in that effect's own on_tick (or on_spawn/on_despawn) pipeline."
    ),
}
"""Collection names an author may reach for that have no meaning, each with why it is refused."""

COLLECTION_RESOLVERS: dict[str, CollectionResolver] = {
    "all_agents": _resolve_all_agents,
}


def register_collection_resolver(name: str, resolver: CollectionResolver) -> None:
    """Register a new collection resolver (overwrites existing name)."""

    COLLECTION_RESOLVERS[name] = resolver


def resolve_collection(
    collection_type: str,
    context: Any,
    max_count: int = MAX_COLLECTION_SIZE,
    **kwargs: Any,
) -> list[int]:
    """Resolve collection to list of indices."""

    if max_count <= 0:
        raise ValueError("max_count must be positive")

    resolver = COLLECTION_RESOLVERS.get(collection_type)
    if resolver is None:
        raise ValueError(f"Unknown collection type: {collection_type}")

    indices = resolver(context=context, **kwargs)
    if len(indices) > max_count:
        raise RuntimeError(f"for_each collection size {len(indices)} exceeds cap {max_count}")
    return indices
