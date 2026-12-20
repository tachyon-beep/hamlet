"""Physical connectivity of sparse, possibly very large, walled grids."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from math import prod

from townlet.config.arena_config import CellZone, FixedPlacement, GridArena, GridBox, GridCell, RandomPlacement


def _free_boxes(arena: GridArena) -> Iterator[GridBox]:
    """Split only slices containing walls. Each remaining box is internally connected.

    Even if each axis is huge, there are at most two empty intervals per
    wall per axis. A completely walled slab contributes no free boxes.
    """
    sizes = arena.sizes
    pending: list[tuple[GridCell, tuple[GridCell, ...]]] = [((), arena.blocked)]
    while pending:
        prefix, walls = pending.pop()
        axis = len(prefix)
        if len(walls) == prod(sizes[axis:]):
            continue
        slices: dict[int, list[GridCell]] = defaultdict(list)
        for cell in walls:
            slices[cell[axis]].append(cell)
        first = 0
        for value in sorted(slices):
            if first < value:
                yield _interval(sizes, prefix, first, value - 1)
            pending.append(((*prefix, value), tuple(slices[value])))
            first = value + 1
        if first < sizes[axis]:
            yield _interval(sizes, prefix, first, sizes[axis] - 1)


def _interval(sizes: GridCell, prefix: GridCell, first: int, last: int) -> GridBox:
    tail = sizes[len(prefix) + 1 :]
    return (*prefix, first, *([0] * len(tail))), (*prefix, last, *(size - 1 for size in tail))


def _adjacent(a: GridBox, b: GridBox, face: int, arena: GridArena, diagonals: bool) -> bool:
    """Cross a shared face or, with XY diagonals, a shared XY corner."""
    for axis, (lo, hi, other_lo, other_hi) in enumerate(zip(*a, *b, strict=True)):
        if axis == face or (lo <= other_hi and hi >= other_lo):
            continue
        if not diagonals or axis >= 2 or face >= 2:
            return False
        if hi + 1 == other_lo or other_hi + 1 == lo:
            continue
        edge = arena.axes[axis]
        if edge.boundary != "wrap" or min(lo, other_lo) != 0 or max(hi, other_hi) != edge.size - 1:
            return False
    return True


def _component(arena: GridArena, boxes: tuple[GridBox, ...], start: int, diagonals: bool) -> set[int]:
    """Flood boxes along matching edge coordinates. Only wrap joins opposite faces."""
    low_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    high_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (low, high) in enumerate(boxes):
        for axis, edge in enumerate(arena.axes):
            low_faces[axis, low[axis]].append(i)
            last = high[axis] + 1
            if last == edge.size and edge.boundary == "wrap":
                last = 0
            high_faces[axis, last].append(i)
    seen = {start}
    pending = [start]
    while pending:
        i = pending.pop()
        low, high = boxes[i]
        for axis, edge in enumerate(arena.axes):
            last = high[axis] + 1
            if last == edge.size and edge.boundary == "wrap":
                last = 0
            for others in (high_faces[axis, low[axis]], low_faces[axis, last]):
                for j in others:
                    if j not in seen and _adjacent(boxes[i], boxes[j], axis, arena, diagonals):
                        seen.add(j)
                        pending.append(j)
    return seen


def _placement_boxes(arena: GridArena, placement: FixedPlacement | RandomPlacement) -> Iterator[GridBox]:
    if isinstance(placement, FixedPlacement):
        cell = tuple(int(c) for c in placement.at)
        yield cell, cell
    elif placement.zone is None:
        yield (0,) * len(arena.axes), tuple(size - 1 for size in arena.sizes)
    else:
        zone = arena.zones[placement.zone]
        if isinstance(zone, CellZone):
            for cell in zone.cells:
                yield cell, cell
        else:
            yield zone.box


def first_intersection(boxes: Iterable[GridBox], targets: Iterable[GridBox]) -> GridCell | None:
    selected = tuple(targets)
    first = None
    for box in boxes:
        for other in selected:
            if all(lo <= other_hi and hi >= other_lo for lo, hi, other_lo, other_hi in zip(*box, *other, strict=True)):
                cell = tuple(max(a, b) for a, b in zip(box[0], other[0], strict=True))
                if first is None or cell < first:
                    first = cell
    return first


def isolated_boxes(arena: GridArena, diagonals: bool) -> tuple[GridCell, tuple[GridBox, ...]] | None:
    """Find free cells physically separated from the first possible spawn.

    An unwalled grid has one component. With walls, full substrate movement
    tests the geometry independently of the author's enabled choices.
    """
    if not arena.blocked:
        return None
    boxes = tuple(_free_boxes(arena))
    anchor = first_intersection(boxes, _placement_boxes(arena, arena.spawn))
    if anchor is None:
        # Placement validation reports a zone with no possible spawn.
        return None
    start = next(i for i, box in enumerate(boxes) if first_intersection([box], [(anchor, anchor)]) is not None)
    connected = _component(arena, boxes, start, diagonals)
    if len(connected) == len(boxes):
        return None
    return anchor, tuple(box for i, box in enumerate(boxes) if i not in connected)


def isolated_placement(boxes: tuple[GridBox, ...], arena: GridArena, placement: FixedPlacement | RandomPlacement) -> GridCell | None:
    return first_intersection(boxes, _placement_boxes(arena, placement))


def isolated_lattice(boxes: tuple[GridBox, ...], spacing: int) -> GridCell | None:
    """The first cell on an item sampling lattice in an isolated box."""
    first = None
    for low, high in boxes:
        cell = tuple(coordinate + (-coordinate) % spacing for coordinate in low)
        if all(c <= hi for c, hi in zip(cell, high, strict=True)) and (first is None or cell < first):
            first = cell
    return first
