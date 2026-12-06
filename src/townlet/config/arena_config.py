"""Level declarations for spatial extent, structure, affordance placement and spawn."""

from collections.abc import Mapping
from itertools import product
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator, model_validator

Boundary = Literal["clamp", "wrap", "bounce", "sticky"]
GridCell = tuple[int, ...]
GridBox = tuple[GridCell, GridCell]
StrictCell = tuple[StrictInt, ...]


class GridAxis(BaseModel):
    size: int = Field(gt=0)
    boundary: Boundary

    model_config = ConfigDict(extra="forbid")


class RandomPlacement(BaseModel):
    type: Literal["random"]
    zone: str | None

    model_config = ConfigDict(extra="forbid")


class FixedPlacement(BaseModel):
    type: Literal["fixed"]
    at: list[StrictInt | Annotated[float, Field(strict=True, allow_inf_nan=False)]]

    model_config = ConfigDict(extra="forbid")


AffordancePlacement = Annotated[RandomPlacement | FixedPlacement, Field(discriminator="type")]


class ArenaPlacement(BaseModel):
    resample: Literal["every_episode", "never"]
    affordances: dict[str, AffordancePlacement]

    model_config = ConfigDict(extra="forbid")


class RandomSpawn(RandomPlacement):
    avoid_affordances: StrictBool

    model_config = ConfigDict(extra="forbid")


ArenaSpawn = Annotated[RandomSpawn | FixedPlacement, Field(discriminator="type")]


class BoxZone(BaseModel):
    box: tuple[StrictCell, StrictCell]

    model_config = ConfigDict(extra="forbid")


class CellZone(BaseModel):
    cells: tuple[StrictCell, ...]

    model_config = ConfigDict(extra="forbid")

    @field_validator("cells")
    @classmethod
    def canonical_cells(cls, cells: tuple[GridCell, ...]) -> tuple[GridCell, ...]:
        return tuple(sorted(set(cells)))


class MapZone(BaseModel):
    zone: Annotated[str, Field(min_length=1)]

    model_config = ConfigDict(extra="forbid")


class GridMap(BaseModel):
    rows: Annotated[list[str], Field(min_length=1)]
    legend: dict[Annotated[str, Field(min_length=1, max_length=1)], Literal["blocked", "free"] | MapZone]

    model_config = ConfigDict(extra="forbid")

    def lower(self, boundary: tuple[Boundary, Boundary]) -> dict[str, Any]:
        width = len(self.rows[0])
        if width == 0 or any(len(row) != width for row in self.rows):
            raise ValueError("Map rows must all have the same width and must not be empty.")
        zones: dict[str, list[GridCell]] = {}
        blocked = []
        for y, row in enumerate(self.rows):
            for x, char in enumerate(row):
                if char not in self.legend:
                    raise ValueError(f"Found unknown map character {char!r} at [{x}, {y}].")
                entry = self.legend[char]
                if entry == "blocked":
                    blocked.append((x, y))
                elif isinstance(entry, MapZone):
                    if entry.zone not in zones:
                        zones[entry.zone] = []
                    zones[entry.zone].append((x, y))
        return {
            "axes": [GridAxis(size=size, boundary=mode) for size, mode in zip((width, len(self.rows)), boundary, strict=True)],
            "blocked": blocked,
            "zones": {name: CellZone(cells=tuple(cells)) for name, cells in zones.items()},
        }


class _ArenaLayout(BaseModel):
    placement: ArenaPlacement
    spawn: ArenaSpawn

    model_config = ConfigDict(extra="forbid")


class GridArena(_ArenaLayout):
    axes: list[GridAxis]
    blocked: tuple[StrictCell, ...]
    zones: dict[str, BoxZone | CellZone]

    @field_validator("blocked")
    @classmethod
    def canonical_blocked(cls, cells: tuple[GridCell, ...]) -> tuple[GridCell, ...]:
        return tuple(sorted(set(cells)))

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(axis.size for axis in self.axes)

    def zone_cells(self, name: str | None) -> frozenset[GridCell]:
        """Free cells in a validated zone, or in the whole grid."""
        if name is None:
            cells = product(*(range(size) for size in self.sizes))
        else:
            zone = self.zones[name]
            if isinstance(zone, CellZone):
                return frozenset(zone.cells).difference(self.blocked)
            low, high = zone.box
            cells = product(*(range(lo, hi + 1) for lo, hi in zip(low, high, strict=True)))
        return frozenset(cells).difference(self.blocked)

    def lower_zones(self) -> "GridArena":
        """Erase the authored spelling once limits and geometry are checked."""
        zones = {name: CellZone(cells=tuple(self.zone_cells(name))) for name in self.zones}
        return self.model_copy(update={"zones": zones})


class ContinuousArena(_ArenaLayout):
    bounds: list[tuple[float, float]]
    boundary: Boundary
    zones: dict[str, BoxZone]


class _GridMapArena(_ArenaLayout):
    boundary: tuple[Boundary, Boundary]
    map: GridMap


class ArenaConfig(BaseModel):
    arena: GridArena | ContinuousArena

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def lower_map(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or "arena" not in value:
            return value
        arena = value["arena"]
        if not isinstance(arena, Mapping) or "map" not in arena:
            return value
        for field in ("axes", "blocked", "zones", "bounds"):
            if field in arena:
                raise ValueError(f"A grid map cannot also declare {field}.")
        layout = _GridMapArena.model_validate(arena)
        lowered = GridArena(
            **layout.map.lower(layout.boundary),
            placement=layout.placement,
            spawn=layout.spawn,
        )
        return {**value, "arena": lowered}


def grid_axis_sizes(config: ArenaConfig | None) -> tuple[int, ...] | None:
    if config is not None and isinstance(config.arena, GridArena):
        return config.arena.sizes
    return None
