"""Level declarations for spatial extent, structure, affordance placement and spawn."""

from collections.abc import Mapping
from itertools import product
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    field_validator,
)

Boundary = Literal["clamp", "wrap", "bounce", "sticky"]
GridCell = tuple[int, ...]
GridRegion = tuple[GridCell, ...]
GridBox = tuple[GridCell, GridCell]
StrictCell = tuple[StrictInt, ...]


def blocked_regions(cells: tuple[GridCell, ...], sizes: tuple[int, ...], boundaries: tuple[Boundary, ...]) -> tuple[GridRegion, ...]:
    """Orthogonally connected components, ordered by their first cell, with sorted members.

    Only wrap joins opposite faces. Movement diagonals and enabled actions do not
    change the wall geometry. Walk the sparse set, never the whole grid.
    """
    remaining = set(cells)
    regions: list[GridRegion] = []
    for start in sorted(remaining):
        if start not in remaining:
            continue
        remaining.remove(start)
        frontier = [start]
        members: list[GridCell] = []
        while frontier:
            cell = frontier.pop()
            members.append(cell)
            for axis, (size, boundary) in enumerate(zip(sizes, boundaries, strict=True)):
                for step in (-1, 1):
                    coordinate = cell[axis] + step
                    if boundary == "wrap":
                        coordinate %= size
                    neighbor = cell[:axis] + (coordinate,) + cell[axis + 1 :]
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        frontier.append(neighbor)
        regions.append(tuple(sorted(members)))
    return tuple(regions)


class GridAxis(BaseModel):
    size: int = Field(gt=0)
    boundary: Boundary

    model_config = ConfigDict(extra="forbid")


class RandomPlacement(BaseModel):
    type: Literal["random"]
    zone: str | None

    model_config = ConfigDict(extra="forbid")


def _coordinate(value: Any, validate: ValidatorFunctionWrapHandler) -> Any:
    """One coordinate has one error even when both numeric representations reject it."""
    try:
        return validate(value)
    except ValidationError as exc:
        raise ValueError("A coordinate must be an integer or a finite number.") from exc


class FixedPlacement(BaseModel):
    type: Literal["fixed"]
    at: list[Annotated[StrictInt | Annotated[float, Field(strict=True, allow_inf_nan=False)], WrapValidator(_coordinate)]]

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


def _grid_zone(value: Any) -> BoxZone | CellZone:
    if isinstance(value, (BoxZone, CellZone)):
        return value
    if isinstance(value, Mapping):
        if "box" in value:
            return BoxZone.model_validate(value)
        if "cells" in value:
            return CellZone.model_validate(value)
    raise ValueError("A grid zone requires box or cells.")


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


class _GridLayout(_ArenaLayout):
    max_structure_regions: StrictInt = Field(ge=0)


class GridArena(_GridLayout):
    axes: list[GridAxis]
    blocked: tuple[StrictCell, ...]
    zones: dict[str, Annotated[BoxZone | CellZone, BeforeValidator(_grid_zone)]]

    @field_validator("blocked")
    @classmethod
    def canonical_blocked(cls, cells: tuple[GridCell, ...]) -> tuple[GridCell, ...]:
        return tuple(sorted(set(cells)))

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(axis.size for axis in self.axes)

    def blocked_regions(self) -> tuple[GridRegion, ...]:
        return blocked_regions(self.blocked, self.sizes, tuple(axis.boundary for axis in self.axes))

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

    def lower_zones(self) -> GridArena:
        """Erase the authored spelling once limits and geometry are checked."""
        zones = {name: CellZone(cells=tuple(self.zone_cells(name))) for name in self.zones}
        return self.model_copy(update={"zones": zones})


class ContinuousArena(_ArenaLayout):
    bounds: list[tuple[float, float]]
    boundary: Boundary
    zones: dict[str, BoxZone]


class _GridMapArena(_GridLayout):
    boundary: tuple[Boundary, Boundary]
    map: GridMap


class ArenaConfig(BaseModel):
    arena: GridArena | ContinuousArena

    model_config = ConfigDict(extra="forbid")

    @field_validator("arena", mode="before", json_schema_input_type=GridArena | ContinuousArena | _GridMapArena)
    @classmethod
    def parse_layout(cls, arena: Any) -> GridArena | ContinuousArena:
        """Select by the declared extent, so an invalid field never tries a second layout."""
        if isinstance(arena, (GridArena, ContinuousArena)):
            return arena
        if not isinstance(arena, Mapping):
            raise ValueError("An arena must be a mapping.")
        if "map" not in arena:
            if "bounds" in arena and "axes" not in arena:
                return ContinuousArena.model_validate(arena)
            if "axes" in arena or "blocked" in arena or "max_structure_regions" in arena:
                return GridArena.model_validate(arena)
            if "boundary" in arena:
                return ContinuousArena.model_validate(arena)
            raise ValueError("An arena requires grid axes, a grid map or continuous bounds.")
        for field in ("axes", "blocked", "zones", "bounds"):
            if field in arena:
                raise ValueError(f"A grid map cannot also declare {field}.")
        layout = _GridMapArena.model_validate(arena)
        return GridArena(
            **layout.map.lower(layout.boundary),
            max_structure_regions=layout.max_structure_regions,
            placement=layout.placement,
            spawn=layout.spawn,
        )


def grid_axis_sizes(config: ArenaConfig | None) -> tuple[int, ...] | None:
    if config is not None and isinstance(config.arena, GridArena):
        return config.arena.sizes
    return None
