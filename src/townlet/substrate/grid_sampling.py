"""One random order over overlapping grid zones without enumerating their volume."""

from __future__ import annotations

import math
from bisect import bisect_right, insort
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from random import Random

from townlet.config.arena_config import BoxZone, GridArena, GridBox, GridCell, box_size, in_box

type Zone = str | None
type Membership = frozenset[Zone]

MAX_REGION_COORDINATES = 1_000_000
"""Overlaps can multiply with every box and axis, so a few lines could ask for an endless division."""


def _cut(box: GridBox, other: GridBox) -> Iterator[tuple[GridBox, bool]]:
    """Carve the intersection from a rectangle, leaving at most two slabs per axis."""
    low, high = list(box[0]), list(box[1])
    if any(x > b or y < a for x, y, a, b in zip(low, high, *other, strict=True)):
        yield box, False
        return
    for i, (start, end) in enumerate(zip(*other, strict=True)):
        if low[i] < start:
            edge = high.copy()
            edge[i] = start - 1
            yield (tuple(low), tuple(edge)), False
            low[i] = start
        if high[i] > end:
            edge = low.copy()
            edge[i] = end + 1
            yield (tuple(edge), tuple(high)), False
            high[i] = end
    yield (tuple(low), tuple(high)), True


def _offset(cell: GridCell, box: GridBox) -> int:
    index = 0
    for x, low, high in zip(cell, *box, strict=True):
        index = index * (high - low + 1) + (x - low)
    return index


def _skip(ordinal: int, excluded: Sequence[int]) -> int:
    """Map a free ordinal through sorted holes, including adjacent runs."""
    if not excluded:
        return ordinal
    return ordinal + bisect_right(range(len(excluded)), ordinal, key=lambda k: excluded[k] - k)


@dataclass(frozen=True, slots=True)
class _Region:
    """A disjoint rectangle with holes, or a canonical list of explicit cells."""

    members: Membership
    box: GridBox | None
    cells: tuple[GridCell, ...]
    holes: tuple[int, ...]
    capacity: int

    def index(self, cell: GridCell) -> int | None:
        if self.box is None:
            pos = bisect_right(self.cells, cell) - 1
            return pos if pos >= 0 and self.cells[pos] == cell else None
        if not in_box(cell, self.box):
            return None
        index = _offset(cell, self.box)
        before = bisect_right(self.holes, index)
        return None if before and self.holes[before - 1] == index else index - before

    def cell(self, index: int) -> GridCell:
        if self.box is None:
            return self.cells[index]
        # Python integers can address the whole region even when its volume
        # exceeds int64. Only the final axis coordinates go into a tensor.
        index = _skip(index, self.holes)
        low, high = self.box
        result = list(low)
        for i in reversed(range(len(low))):
            index, offset = divmod(index, high[i] - low[i] + 1)
            result[i] += offset
        return tuple(result)


@lru_cache(maxsize=16)
def _partition(
    extent: GridBox,
    boxes: tuple[tuple[Zone, GridBox], ...],
    lists: tuple[tuple[Zone, tuple[GridCell, ...]], ...],
    walls: tuple[GridCell, ...],
) -> tuple[_Region, ...]:
    """Only overlapping boxes require splitting. Explicit points stay sparse."""
    explicit: dict[GridCell, set[Zone]] = defaultdict(set)
    for name, cells in lists:
        for cell in cells:
            explicit[cell].add(name)
    occupied = set(walls)
    points: dict[Membership, list[GridCell]] = defaultdict(list)
    for cell in sorted(explicit.keys() - occupied):
        members = explicit[cell]
        members.update(name for name, box in boxes if in_box(cell, box))
        points[frozenset(members)].append(cell)
    regions = [_Region(group, None, tuple(cells), (), len(cells)) for group, cells in points.items()]
    if not boxes:
        return tuple(regions)

    # Keep only a path through the subdivision on the stack. Never build a
    # Cartesian product of axis intervals or expand a box into its cells.
    occupied.update(explicit)
    pending: list[tuple[GridBox, Membership, int]] = [(extent, frozenset(), 0)]
    rank = len(extent[0])
    while pending:
        bounds, group, i = pending.pop()
        if i < len(boxes):
            name, box = boxes[i]
            for piece, inside in _cut(bounds, box):
                pending.append((piece, group.union([name]) if inside else group, i + 1))
            continue
        if not group:
            continue
        required = 2 * rank * (1 + len(regions))
        if required > MAX_REGION_COORDINATES:
            raise ValueError(
                f"Overlapping placement zones divide the grid into at least {1 + len(regions)} separate pieces on {rank} axes, "
                f"{required} coordinates in all. Each further overlap can multiply the pieces, so the division stops at "
                f"{MAX_REGION_COORDINATES} coordinates. Reduce the number of intersecting zones."
            )
        # Pay for wall and explicit-cell indexing once, outside the world loop.
        holes = tuple(sorted(_offset(cell, bounds) for cell in occupied if in_box(cell, bounds)))
        capacity = box_size(bounds) - len(holes)
        if capacity:
            regions.append(_Region(group, bounds, (), holes, capacity))
    return tuple(regions)


def placement_regions(arena: GridArena, zones: Sequence[Zone]) -> tuple[_Region, ...]:
    """Compile once for a canonical set of zones. Draw order is a separate input."""
    boxes: list[tuple[Zone, GridBox]] = []
    lists: list[tuple[Zone, tuple[GridCell, ...]]] = []
    for name in sorted(set(zones), key=lambda x: (x is not None, x)):
        zone = arena.zone(name)
        if isinstance(zone, BoxZone):
            boxes.append((name, zone.box))
        else:
            lists.append((name, zone.cells))
    extent = (0,) * len(arena.axes), tuple(size - 1 for size in arena.sizes)
    return _partition(extent, tuple(boxes), tuple(lists), arena.blocked)


def _next_priority(rng: Random, count: int, previous: float) -> float:
    """Log of the earliest of count independent exponential priorities.

    The order of iid continuous keys is a uniform permutation. The next gap
    after the minimum is exponential at the remaining population's rate.
    Keeping priorities in log space also works for volumes above float64.
    """
    gap = math.log(-math.log((rng.getrandbits(52) + 0.5) / (1 << 52))) - math.log(count)
    return max(previous, gap) + math.log1p(math.exp(-abs(previous - gap)))


def draw_ordered(regions: tuple[_Region, ...], zones: Sequence[Zone], occupied: set[GridCell], rng: Random) -> list[GridCell]:
    """Consume one common ranking across zones, advancing only the selected region."""
    removed: list[list[int]] = []
    priorities: dict[int, float] = {}
    for i, region in enumerate(regions):
        skips = sorted(offset for cell in occupied if (offset := region.index(cell)) is not None)
        removed.append(skips)
        if len(skips) < region.capacity:
            if len(regions) > 1:
                priorities[i] = _next_priority(rng, region.capacity - len(skips), -math.inf)
            else:
                priorities[i] = 0.0

    result = []
    for zone in zones:
        winner = min((i for i in priorities if zone in regions[i].members), key=priorities.__getitem__)
        selected, taken = regions[winner], removed[winner]
        count = selected.capacity - len(taken)
        # Choose an ordinal among *free* cells. Skip holes by binary search,
        # including adjacent holes which share the same free ordinal.
        ordinal = rng.randrange(count)
        index = _skip(ordinal, taken)
        result.append(selected.cell(index))
        insort(taken, index)
        if count == 1:
            del priorities[winner]
        elif len(regions) > 1:
            priorities[winner] = _next_priority(rng, count - 1, priorities[winner])
    return result
