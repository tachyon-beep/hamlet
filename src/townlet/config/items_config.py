"""Configuration schemas for Items system."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from townlet.config.effects_config import CommandConfig
from townlet.config.errors import DuplicateIdentifierError
from townlet.vfs.collections import CollectionSpec
from townlet.world.expression.references import is_identifier

__all__ = [
    "ItemTypeConfig",
    "ObjectAction",
    "ItemsCatalogConfig",
    "ItemAppearanceRuleConfig",
    "ItemsAppearanceConfig",
    "GroundSource",
    "CollectionSource",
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
    "SPAWN_SEMANTICS_VERSION",
]

# How the same appearance rules turn into attempts and draws. v1 waits a whole period after a
# refused periodic replacement, asks for one candidate per random replacement whatever the
# initial count, ends a rule that has spent max_total, and spends a double-precision draw at
# every Poisson gate. It is part of `items_appearance_hash`, so a change here gates resume.
SPAWN_SEMANTICS_VERSION = "spawn-attempts-v1"


class GroundSource(BaseModel):
    """Read spatially placed objects in insertion order."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["ground"]
    at: Literal["here", "anywhere"]


class CollectionSource(BaseModel):
    """Read a static owner's member, in slot order or at one address."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["collection"]
    path: str = Field(min_length=1)
    slot: StrictInt | None = Field(ge=0)


class ObjectAction(BaseModel):
    """Bind the first source object with a matching program and true predicate."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(min_length=1)
    description: str | None = Field(json_schema_extra={"identity": False})
    source: Annotated[GroundSource | CollectionSource, Field(discriminator="type")]
    where: str = Field(min_length=1)
    run: str

    @field_validator("run")
    @classmethod
    def valid_program(cls, value: str) -> str:
        if not is_identifier(value):
            raise ValueError("run must be a program identifier")
        return value


class ItemBehaviorConfig(BaseModel):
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

    id: str = Field(..., description="Unique item type identifier matching the name of a group with kind: item")
    programs: dict[str, list[CommandConfig]]

    @field_validator("programs")
    @classmethod
    def valid_programs(cls, programs: dict[str, list[CommandConfig]]) -> dict[str, list[CommandConfig]]:
        for key in programs:
            if not is_identifier(key):
                raise ValueError(f"Program name {key!r} must be an identifier")
        return programs

    duration: StrictInt | None = Field(
        description="Item lifetime in ticks, or null for a permanent item",
        ge=1,
    )

    cooldown: StrictInt | None = Field(
        description="Ticks before the item can spawn again after despawn, or null for no cooldown",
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

    @field_validator("name", "icon")
    @classmethod
    def validate_metadata_str(cls, v: str, field: Any) -> str:
        """Ensure metadata strings are non-empty."""
        if not v or not str(v).strip():
            raise ValueError(f"{field.field_name} must be non-empty")
        return v


class _ObjectCatalog(BaseModel):
    """The spawn limit, live storage, observed member and action vocabulary are independent."""

    model_config = ConfigDict(extra="forbid")
    version: Literal["1.0"]
    max_items_in_world: StrictInt = Field(ge=0, le=1000)
    # Keep the largest previously supported per-world arena independent of member sizes.
    arena_capacity: StrictInt = Field(ge=0, le=1010)
    projection: str | None
    actions: list[ObjectAction]

    @model_validator(mode="after")
    def validate_storage_and_actions(self) -> _ObjectCatalog:
        if self.max_items_in_world > self.arena_capacity:
            raise ValueError("max_items_in_world exceeds arena_capacity")
        if len({action.name for action in self.actions}) != len(self.actions):
            raise DuplicateIdentifierError("Duplicate object action names")
        return self


class AuthoredItemsConfig(_ObjectCatalog):
    """Object programs, before resolving sources against group declarations."""

    item_types: list[ItemBehaviorConfig]

    @model_validator(mode="after")
    def unique_ids(self) -> AuthoredItemsConfig:
        if len({item.id for item in self.item_types}) != len(self.item_types):
            raise DuplicateIdentifierError("Duplicate item type IDs")
        return self


class ItemTypeConfig(ItemBehaviorConfig):
    """Runtime behaviour with its bound roster and per-world limit."""

    item_profile: str
    capacity: StrictInt = Field(ge=1)


class ItemsCatalogConfig(_ObjectCatalog):
    """Resolved collection layouts and object programs in the compiled level."""

    item_types: list[ItemTypeConfig]
    collections: tuple[CollectionSpec, ...]

    @property
    def has_arena(self) -> bool:
        return self.arena_capacity > 0

    def action_names(self) -> tuple[str, ...]:
        return tuple(action.name for action in self.actions)

    def candidates(self, action: ObjectAction) -> tuple[str, ...]:
        """The only groups the predicate and its commands can run against."""
        groups = [item.id for item in self.item_types if action.run in item.programs]
        source = action.source
        if isinstance(source, CollectionSource):
            spec = next(spec for spec in self.collections if spec.kind != "item" and spec.path == source.path)
            return tuple(group for group in groups if group in spec.holds)
        return tuple(groups)


class PeriodicSchedule(BaseModel):
    """Respawn `period` ticks after an item of the rule's type despawns."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["periodic"]
    period: StrictInt = Field(..., ge=1, description="Ticks from a despawn to the respawn attempt")


class TimeWindowSchedule(BaseModel):
    """Spawn only inside the inclusive tick window `[start_tick, end_tick]`; a null `end_tick` is open-ended."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["time_window"]
    start_tick: StrictInt = Field(..., ge=0, description="Inclusive first tick of the window")
    end_tick: StrictInt | None = Field(..., ge=0, description="Inclusive last tick of the window; null = the window never closes")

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
    rate: StrictFloat = Field(..., gt=0.0, allow_inf_nan=False, description="Poisson rate (lambda) per tick")


class NormalSchedule(BaseModel):
    """Respawn a normally distributed number of ticks (`mean`, `std_dev`) after a despawn."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["normal"]
    mean: StrictFloat = Field(..., gt=0.0, allow_inf_nan=False, description="Mean respawn delay in ticks")
    std_dev: StrictFloat = Field(..., gt=0.0, allow_inf_nan=False, description="Standard deviation of the respawn delay in ticks")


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
    fixed_positions: list[tuple[StrictInt, ...]] = Field(
        ...,
        min_length=1,
        description="Explicit grid cells; each has the substrate's rank (checked at compile)",
    )


class GridItemPlacement(BaseModel):
    """Every free cell whose coordinates are all multiples of `grid_spacing`, in enumeration order."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["grid"]
    grid_spacing: StrictInt = Field(..., ge=1, description="Lattice spacing in cells (1 = every cell)")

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

    spawn_count: StrictInt = Field(..., description="Number of items to spawn at level start", ge=0)

    placement: SpawnPlacementConfig = Field(
        ...,
        description="Where spawned items go: random | fixed | grid | scripted",
    )

    schedule: SpawnScheduleConfig | None = Field(
        ...,
        description="When items respawn: periodic | time_window | poisson | normal, or null (the level-start batch only)",
    )

    max_total: StrictInt | None = Field(
        description="Maximum total spawns for this rule, or null for no cumulative limit",
        ge=1,
    )

    # Optional spawn predicate (compiled to when_ast at compile time)
    when: str | None = Field(
        description="Boolean expression gating the spawn rule, or null for no condition",
    )

    # Stored compiled expression AST (set by UniverseCompiler)
    when_ast: SkipJsonSchema[Any | None] = Field(default=None, exclude=True, repr=False, json_schema_extra={"identity": False})

    @field_validator("when_ast", mode="before")
    @classmethod
    def refuse_authored_predicate_ast(cls, value: Any) -> Any:
        raise ValueError("when_ast is compiler-owned. Declare the spawn predicate in when")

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
    """Level-specific item spawn rules for an authored appearance declaration."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = Field(..., description="Config schema version")

    items: list[ItemAppearanceRuleConfig] = Field(
        description="Item spawn rules for this level",
    )
