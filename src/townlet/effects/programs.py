"""Device-independent lifecycle programs consumed by the runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from townlet.config.items_config import CollectionSource, GroundSource
    from townlet.vfs.collections import CollectionSpec
    from townlet.world.expression.checked import Expr

from townlet.effects.schema import CommandNode
from townlet.identity import identity


@dataclass
class CompiledAffordance:
    """Pre-compiled Effects commands for affordance lifecycle stages."""

    on_start: list[CommandNode]
    per_tick: list[CommandNode]
    on_completion: list[CommandNode]


@dataclass
class CompiledItemType:
    """Item type with pre-compiled Effects commands.

    This is the runtime representation after CommandCompiler processes
    the raw ItemTypeConfig from YAML.
    """

    id: str
    item_profile: str
    capacity: int
    duration: int | None
    cooldown: int | None
    name: str | None
    icon: str | None
    programs: dict[str, list[CommandNode]]


def item_behavior(item_type: CompiledItemType) -> dict[str, str]:
    """Compare the typed programs each group exposes, including their names."""
    return {
        "duration": identity(item_type.duration),
        "cooldown": identity(item_type.cooldown),
        "programs": identity(item_type.programs),
    }


@dataclass(frozen=True)
class CompiledObjectAction:
    """A checked selection over the providers of one named program."""

    name: str
    source: GroundSource | CollectionSource
    where: Expr
    run: str


@dataclass(frozen=True)
class ItemCatalogProgram:
    """Spatial limits and observations are independent of storage and action selection."""

    item_types: tuple[CompiledItemType, ...]
    max_items_in_world: int
    arena_capacity: int
    collections: tuple[CollectionSpec, ...]
    projection: str | None
    actions: tuple[CompiledObjectAction, ...]


@dataclass(frozen=True)
class LevelInteractions:
    """The runtime's interaction programs for one level."""

    affordances: dict[str, CompiledAffordance]
    items: ItemCatalogProgram | None
    # Each custom action's command list, by action name (`[]` where it authors none).
    custom_actions: dict[str, list[CommandNode]]
