"""Device-independent lifecycle programs consumed by the runtime."""

from dataclasses import dataclass

from townlet.effects.schema import CommandNode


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
    tags: tuple[str, ...]
    exclusive: bool

    # Pre-compiled Effects commands (ready for CommandExecutor)
    compiled_on_pickup: list[CommandNode]
    compiled_on_use: list[CommandNode]
    compiled_on_drop: list[CommandNode]
    compiled_local_commands: dict[str, list[CommandNode]]
    compiled_inventory_commands: dict[str, list[CommandNode]]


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
