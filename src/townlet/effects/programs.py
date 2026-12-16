"""Device-independent lifecycle programs consumed by the runtime."""

from dataclasses import dataclass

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
    duration: int | None
    cooldown: int | None
    name: str | None
    icon: str | None
    exclusive: bool

    # Pre-compiled Effects commands (ready for CommandExecutor)
    compiled_on_pickup: list[CommandNode]
    compiled_on_use: list[CommandNode]
    compiled_on_drop: list[CommandNode]
    compiled_local_commands: dict[str, list[CommandNode]]
    compiled_inventory_commands: dict[str, list[CommandNode]]


def item_behavior(item_type: CompiledItemType) -> dict[str, str]:
    """The structural identity of each part of what acting on an item type does, by authored field.

    Two types whose mappings are equal run the same commands on pickup, use, drop and each custom
    verb, live and respawn on the same timers, and are held the same way. A type's id, name, icon
    and profile are not behavior. The lowered commands carry checked expression trees, so a
    respelled expression does not differ."""
    return {
        "exclusive": identity(item_type.exclusive),
        "duration": identity(item_type.duration),
        "cooldown": identity(item_type.cooldown),
        "on_pickup": identity(item_type.compiled_on_pickup),
        "on_use": identity(item_type.compiled_on_use),
        "on_drop": identity(item_type.compiled_on_drop),
        "local_commands": identity(item_type.compiled_local_commands),
        "inventory_commands": identity(item_type.compiled_inventory_commands),
    }


@dataclass(frozen=True)
class ItemCatalogProgram:
    """Compiled item definitions and per-world inventory and ground capacities."""

    item_types: tuple[CompiledItemType, ...]
    max_items_in_world: int
    max_items_per_agent: int


@dataclass(frozen=True)
class LevelInteractions:
    """The runtime's interaction programs for one level."""

    affordances: dict[str, CompiledAffordance]
    items: ItemCatalogProgram | None
    # Each custom action's command list, by action name (`[]` where it authors none).
    custom_actions: dict[str, list[CommandNode]]
