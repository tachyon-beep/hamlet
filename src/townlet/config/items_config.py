"""Configuration schemas for Items system."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from townlet.config.effects_config import CommandConfig
from townlet.config.errors import DuplicateIdentifierError

__all__ = [
    "ItemTypeConfig",
    "ItemInteractionsConfig",
    "ItemsCatalogConfig",
    "ItemAppearanceRuleConfig",
    "ItemsAppearanceConfig",
    "ItemCustomCommand",
    "SpawnPlacementConfig",
    "SpawnScheduleConfig",
    "PeriodicSchedule",
    "TimeWindowSchedule",
    "PoissonSchedule",
    "NormalSchedule",
    "RandomItemPlacement",
    "FixedItemPlacement",
    "GridItemPlacement",
    "ScriptedItemPlacement",
    "ScriptedSpawnEvent",
    "build_item_command_action_name",
]


class ItemCustomCommand(BaseModel):
    """Custom item verb definition."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Action name for the custom verb (must be unique in action space)")
    description: str | None = Field(
        default=None, description="Human readable description of the custom verb", json_schema_extra={"identity": False}
    )
    effects: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Effects command list executed when this verb is invoked",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        """Ensure command names are non-empty and use uppercase/snake for action space stability."""
        if not v or not v.strip():
            raise ValueError("Custom command name must be non-empty")
        if not v.replace("_", "").isalnum():
            raise ValueError(f"Custom command name must be alphanumeric/underscores only: {v}")
        return v

    @field_validator("effects")
    @classmethod
    def validate_effects(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Validate through the effects command DTO; the same grammar the executor runs."""
        if not v:
            raise ValueError("Custom commands must provide at least one effect command")
        for cmd in v:
            if not isinstance(cmd, dict):
                raise ValueError(f"Command must be dict, got {type(cmd)}")
            # The same grammar the effects compiler executes: a malformed shape refuses here,
            # not at ItemManager construction.
            CommandConfig.model_validate(cmd)
        return v


def build_item_command_action_name(item_id: str, command_name: str, scope: Literal["local", "inventory"]) -> str:
    """Stable action name for item custom verbs."""
    return f"ITEM_{scope.upper()}_{item_id.upper()}_{command_name.upper()}"


class ItemInteractionsConfig(BaseModel):
    """Item interaction commands (using Effects syntax).

    All interactions are Effects commands (modify, spawn_effect, etc.).
    Phase 1-3 does NOT support custom item commands.
    """

    model_config = ConfigDict(extra="forbid")  # Reject unknown fields (like local_commands, inventory_commands)

    on_pickup: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Commands executed when item picked up into inventory",
    )

    on_use: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Commands executed when USE_SLOT_N action used",
    )

    on_drop: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Commands executed when item dropped from inventory",
    )

    # Custom verbs
    local_commands: list[ItemCustomCommand] = Field(
        default_factory=list,
        description="Custom commands usable when agent is co-located with the item",
    )
    inventory_commands: list[ItemCustomCommand] = Field(
        default_factory=list,
        description="Custom commands usable only when the item is held in inventory",
    )

    @field_validator("on_pickup", "on_use", "on_drop")
    @classmethod
    def validate_commands(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Validate through the effects command DTO; the same grammar the executor runs."""
        for cmd in v:
            if not isinstance(cmd, dict):
                raise ValueError(f"Command must be dict, got {type(cmd)}")
            # The same grammar the effects compiler executes: a malformed shape refuses here,
            # not at ItemManager construction.
            CommandConfig.model_validate(cmd)
        return v


class ItemTypeConfig(BaseModel):
    """Item type definition (experiment-level catalog)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        ...,
        description="Display name for UI/metadata",
    )

    icon: str = Field(
        ...,
        description="Icon/emoji for UI",
        max_length=16,
    )

    tags: list[str] = Field(
        ...,
        min_length=1,
        description="Categorization tags for expressions/UI",
    )
    exclusive: bool = Field(
        ...,
        description="True for single-holder items (a pickup lifts the item off the ground), False for shared items",
    )

    id: str = Field(..., description="Unique item type identifier")

    item_profile: str = Field(
        ...,
        description="Named item schema from the canonical variables declaration (item scope)",
    )

    interactions: ItemInteractionsConfig = Field(
        ...,
        description="Item interaction commands (pickup/use/drop)",
    )

    duration: int | None = Field(
        default=None,
        description="Item lifetime in ticks (None = permanent)",
        ge=1,
    )

    cooldown: int | None = Field(
        default=None,
        description="Ticks before item can spawn again after despawn",
        ge=0,
    )

    description: str | None = Field(
        json_schema_extra={"identity": False},
        default=None,
        description="Human-readable description (metadata only)",
    )

    @field_validator("id")
    @classmethod
    def validate_id(cls, v: str) -> str:
        """Validate item ID format."""
        if not v.islower():
            raise ValueError(f"Item ID must be lowercase: {v}")
        if not v.replace("_", "").isalnum():
            raise ValueError(f"Item ID must be alphanumeric with underscores: {v}")
        return v

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, v: list[str]) -> list[str]:
        """Ensure tags are strings without whitespace."""
        for tag in v:
            if not tag or not tag.strip():
                raise ValueError("Tags must be non-empty strings")
        return v

    @field_validator("name", "icon")
    @classmethod
    def validate_metadata_str(cls, v: str, field: Any) -> str:
        """Ensure metadata strings are non-empty."""
        if not v or not str(v).strip():
            raise ValueError(f"{field.field_name} must be non-empty")
        return v


class ItemsCatalogConfig(BaseModel):
    """Experiment-level item catalog (items.yaml)."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = Field(..., description="Config schema version")

    item_types: list[ItemTypeConfig] = Field(
        ...,
        description="Item type definitions",
    )

    max_items_per_agent: int = Field(..., description="Maximum items agent can carry", ge=0, le=10)

    max_items_in_world: int = Field(..., description="Maximum items that can exist in world simultaneously", ge=0, le=1000)

    @property
    def has_arena(self) -> bool:
        return self.max_items_in_world > 0 or self.max_items_per_agent > 0

    def reserved_action_names(self) -> tuple[str, ...]:
        """All item verbs in action ID order, even when the level cannot use them."""
        names = ["GET"]
        for slot in range(self.max_items_per_agent):
            names.extend((f"USE_SLOT_{slot}", f"DROP_SLOT_{slot}"))
        for item in self.item_types:
            names.extend(build_item_command_action_name(item.id, cmd.name, "local") for cmd in item.interactions.local_commands)
            names.extend(build_item_command_action_name(item.id, cmd.name, "inventory") for cmd in item.interactions.inventory_commands)
        return tuple(names)

    def action_names(self) -> tuple[str, ...]:
        """The item actions present in the composed vocabulary."""
        return self.reserved_action_names() if self.max_items_per_agent and self.max_items_in_world else ()

    @field_validator("item_types")
    @classmethod
    def validate_unique_ids(cls, v: list[ItemTypeConfig]) -> list[ItemTypeConfig]:
        """Ensure item type IDs are unique."""
        ids = [item.id for item in v]
        if len(ids) != len(set(ids)):
            duplicates = [id for id in ids if ids.count(id) > 1]
            raise DuplicateIdentifierError(f"Duplicate item type IDs: {duplicates}")
        return v

    @model_validator(mode="after")
    def validate_item_arena(self) -> ItemsCatalogConfig:
        """Declared item types need an arena.

        The item arena is `max_items_in_world + max_items_per_agent × agents_per_world`
        (`token_spec.item_capacity`). Both terms are >= 0 and agents_per_world is >= 1, so the
        arena is empty exactly when both capacities are 0. Either capacity alone may be 0: items
        on the ground with no inventory, or inventories with nothing on the ground, are both
        legitimate shapes. Item types declared into an empty arena are refused here, never
        silently discarded. An empty `item_types` list with an empty arena declares no items at
        all and lowers to "no catalog" (`RawConfigsV21.from_declarations`).
        """
        if self.item_types and not self.has_arena:
            raise ValueError(
                f"items declares {len(self.item_types)} item type(s) but "
                "max_items_in_world + max_items_per_agent × agents_per_world is 0: there is no item arena "
                "for them. Give at least one capacity a positive value, or delete the item types."
            )
        return self


class PeriodicSchedule(BaseModel):
    """Respawn `period` ticks after an item of the rule's type despawns."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["periodic"]
    period: int = Field(..., ge=1, description="Ticks from a despawn to the respawn attempt")


class TimeWindowSchedule(BaseModel):
    """Spawn only inside the inclusive tick window `[start_tick, end_tick]`; a null `end_tick` is open-ended."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["time_window"]
    start_tick: int = Field(..., ge=0, description="Inclusive first tick of the window")
    end_tick: int | None = Field(..., ge=0, description="Inclusive last tick of the window; null = the window never closes")

    def contains(self, tick: int) -> bool:
        """Whether `tick` lies inside the window."""
        return self.start_tick <= tick and not self.closed_by(tick)

    def closed_by(self, tick: int) -> bool:
        """Whether the window has closed before `tick` (never, when open-ended)."""
        return self.end_tick is not None and tick > self.end_tick

    @model_validator(mode="after")
    def validate_window(self) -> TimeWindowSchedule:
        if self.end_tick is not None and self.end_tick < self.start_tick:
            raise ValueError(
                f"time_window end_tick ({self.end_tick}) is before start_tick ({self.start_tick}): the window holds no tick, "
                "so the rule would never spawn"
            )
        return self


class PoissonSchedule(BaseModel):
    """After a despawn, attempt a respawn each tick with probability `1 - exp(-rate)`."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["poisson"]
    rate: float = Field(..., gt=0.0, allow_inf_nan=False, description="Poisson rate (lambda) per tick")


class NormalSchedule(BaseModel):
    """Respawn a normally distributed number of ticks (`mean`, `std_dev`) after a despawn."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["normal"]
    mean: float = Field(..., gt=0.0, allow_inf_nan=False, description="Mean respawn delay in ticks")
    std_dev: float = Field(..., gt=0.0, allow_inf_nan=False, description="Standard deviation of the respawn delay in ticks")


SpawnScheduleConfig = Annotated[
    PeriodicSchedule | TimeWindowSchedule | PoissonSchedule | NormalSchedule,
    Field(discriminator="type"),
]
"""A spawn schedule: each `type` carries exactly its own required fields."""


class RandomItemPlacement(BaseModel):
    """The substrate's own position initialization (every substrate, any rank)."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["random"]


class FixedItemPlacement(BaseModel):
    """Explicit grid cells, used in authored order."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["fixed"]
    fixed_positions: list[tuple[int, ...]] = Field(
        ...,
        min_length=1,
        description="Explicit grid cells; each has the substrate's rank (checked at compile)",
    )


class GridItemPlacement(BaseModel):
    """Every free cell whose coordinates are all multiples of `grid_spacing`, in enumeration order."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["grid"]
    grid_spacing: int = Field(..., ge=1, description="Lattice spacing in cells (1 = every cell)")

    def matches_grid_spacing(self, cell: tuple[int, ...]) -> bool:
        """Whether a free cell falls on this placement's sampling lattice."""
        return all(coordinate % self.grid_spacing == 0 for coordinate in cell)


class ScriptedSpawnEvent(BaseModel):
    """One scripted spawn: an item at `position` on tick `tick`."""

    model_config = ConfigDict(extra="forbid")

    tick: StrictInt = Field(..., ge=0, description="Tick the event fires on")
    position: tuple[StrictInt, ...] = Field(..., description="Grid cell of the substrate's rank (checked at compile)")


class ScriptedItemPlacement(BaseModel):
    """Scripted spawn events: each places one item at its cell on its tick."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["scripted"]
    script: list[ScriptedSpawnEvent] = Field(..., min_length=1, description="Scripted spawn events")


SpawnPlacementConfig = Annotated[
    RandomItemPlacement | FixedItemPlacement | GridItemPlacement | ScriptedItemPlacement,
    Field(discriminator="mode"),
]
"""A spawn placement: each `mode` carries exactly its own required fields."""


class ItemAppearanceRuleConfig(BaseModel):
    """Spawn rule for an item type in a specific level."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    item_type: str = Field(..., description="Item type ID from catalog")

    spawn_count: int = Field(..., description="Number of items to spawn at level start", ge=0)

    placement: SpawnPlacementConfig = Field(
        ...,
        description="Where spawned items go: random | fixed | grid | scripted",
    )

    schedule: SpawnScheduleConfig | None = Field(
        ...,
        description="When items respawn: periodic | time_window | poisson | normal, or null (the level-start batch only)",
    )

    max_total: int | None = Field(
        default=None,
        description="Maximum total spawns for this rule (cumulative)",
        ge=1,
    )

    # Optional spawn predicate (compiled to when_ast at compile time)
    when: str | None = Field(
        default=None,
        description="Condition expression (bool) gating the spawn rule",
    )

    # Stored compiled expression AST (set by UniverseCompiler)
    when_ast: SkipJsonSchema[Any | None] = Field(default=None, exclude=True, repr=False, json_schema_extra={"identity": False})

    @model_validator(mode="after")
    def validate_scripted_rule(self) -> ItemAppearanceRuleConfig:
        """A scripted rule's script is its only spawn list and its only timing."""
        if self.placement.mode != "scripted":
            return self
        if self.schedule is not None:
            raise ValueError(
                f"Item '{self.item_type}' has scripted placement and a '{self.schedule.type}' schedule. A scripted rule's "
                "script is its only timing; declare schedule: null"
            )
        if self.spawn_count != 0:
            raise ValueError(
                f"Item '{self.item_type}' has scripted placement and spawn_count {self.spawn_count}. A scripted rule's script "
                "places its items (one per event); declare spawn_count: 0"
            )
        return self


class ItemsAppearanceConfig(BaseModel):
    """Level-specific item spawn rules (levels/*/items.yaml)."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = Field(..., description="Config schema version")

    items: list[ItemAppearanceRuleConfig] = Field(
        default_factory=list,
        description="Item spawn rules for this level",
    )
