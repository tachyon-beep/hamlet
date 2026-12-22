"""Level declarations for spatial extent, structure, affordance placement and spawn."""

from collections.abc import Iterator, Mapping
from itertools import product
from math import prod
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    field_validator,
)

Boundary = Literal["clamp", "wrap", "bounce", "sticky"]
GridCell = tuple[int, ...]
GridRegion = tuple[GridCell, ...]
# A planning crossover, never a limit on admissible geometry.
DENSE_GRID_CELLS = 256
SPARSE_GRID_DOMAIN = "townlet.env.sparse-grid-placement.v2"
GridBox = tuple[GridCell, GridCell]
StrictCell = tuple[StrictInt, ...]


def wall_neighbors(cell: GridCell, sizes: tuple[int, ...], boundaries: tuple[Boundary, ...]) -> Iterator[GridCell]:
    """Orthogonal neighbours, joining opposite faces only on wrapped axes."""
    for axis, (size, boundary) in enumerate(zip(sizes, boundaries, strict=True)):
        for step in (-1, 1):
            coordinate = cell[axis] + step
            if boundary == "wrap":
                coordinate %= size
            if 0 <= coordinate < size and coordinate != cell[axis]:
                yield cell[:axis] + (coordinate,) + cell[axis + 1 :]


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
            for neighbor in wall_neighbors(cell, sizes, boundaries):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    frontier.append(neighbor)
        regions.append(tuple(sorted(members)))
    return tuple(regions)


class GridAxis(BaseModel):
    size: StrictInt = Field(gt=0)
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
    at: list[Annotated[StrictInt | Annotated[StrictFloat, Field(allow_inf_nan=False)], WrapValidator(_coordinate)]]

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


def in_box(cell: GridCell, box: GridBox) -> bool:
    return all(lo <= value <= hi for lo, value, hi in zip(box[0], cell, box[1], strict=True))


def box_size(box: GridBox) -> int:
    return prod(hi - lo + 1 for lo, hi in zip(*box, strict=True))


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
    structure_disclosure: Literal["local", "whole_region"]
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

    @property
    def sparse_placement(self) -> bool:
        if prod(self.sizes) <= DENSE_GRID_CELLS:
            return False
        if any(isinstance(entry, RandomPlacement) for entry in self.placement.affordances.values()):
            return True
        return isinstance(self.spawn, RandomSpawn) and (
            self.spawn.zone is not None or bool(self.blocked) or self.spawn.avoid_affordances or max(self.sizes) > 2**24
        )

    def zone(self, name: str | None) -> BoxZone | CellZone:
        """The whole arena is an implicit inclusive box."""
        if name is None:
            return BoxZone(box=((0,) * len(self.axes), tuple(size - 1 for size in self.sizes)))
        return self.zones[name]

    def zone_capacity(self, name: str | None, fixed: set[GridCell]) -> int:
        """Count free cells before deciding whether they ever need enumerating."""
        zone = self.zone(name)
        excluded = fixed.union(self.blocked)
        if isinstance(zone, CellZone):
            return len(zone.cells) - sum(cell in excluded for cell in zone.cells)
        return box_size(zone.box) - sum(in_box(cell, zone.box) for cell in excluded)

    def zone_cells(self, name: str | None) -> frozenset[GridCell]:
        """Enumerate an explicit set or a box already known to be small."""
        zone = self.zone(name)
        if isinstance(zone, CellZone):
            return frozenset(zone.cells).difference(self.blocked)
        cells = product(*(range(lo, hi + 1) for lo, hi in zip(*zone.box, strict=True)))
        return frozenset(cells).difference(self.blocked)

    def lower_zones(self) -> GridArena:
        """Keep compact rectangles symbolic. Canonicalise equivalent maps and boxes."""
        zones: dict[str, BoxZone | CellZone] = {}
        for name, zone in self.zones.items():
            # Small explicit sets preserve the dense sampler's canonical cell order.
            if self.zone_capacity(name, set()) <= DENSE_GRID_CELLS:
                zones[name] = CellZone(cells=tuple(self.zone_cells(name)))
            elif isinstance(zone, BoxZone):
                zones[name] = zone
            else:
                cells = self.zone_cells(name)
                axes = tuple(zip(*cells, strict=True))
                box = tuple(map(min, axes)), tuple(map(max, axes))
                if len(cells) + sum(in_box(cell, box) for cell in self.blocked) == box_size(box):
                    zones[name] = BoxZone(box=box)
                else:
                    zones[name] = CellZone(cells=tuple(cells))
        return self.model_copy(update={"zones": zones})


def _continuous_endpoint(value: Any) -> Any:
    # Check integer literals before validation can round one onto the other endpoint.
    if isinstance(value, int):
        try:
            if float(value) == value:
                return value
        except OverflowError:
            pass
        raise ValueError(f"Continuous endpoint {value} cannot be stored exactly in float64 for movement and reach.")
    return value


ContinuousEndpoint = Annotated[StrictFloat, BeforeValidator(_continuous_endpoint)]


class ContinuousArena(_ArenaLayout):
    bounds: list[tuple[ContinuousEndpoint, ContinuousEndpoint]]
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
            structure_disclosure=layout.structure_disclosure,
            max_structure_regions=layout.max_structure_regions,
            placement=layout.placement,
            spawn=layout.spawn,
        )


def grid_axis_sizes(config: ArenaConfig | None) -> tuple[int, ...] | None:
    if config is not None and isinstance(config.arena, GridArena):
        return config.arena.sizes
    return None
