"""Check local wall capacity without making an observer-by-grid table."""

import torch

from townlet.config.arena_config import GridArena, GridBox, GridCell, blocked_regions, box_size, in_box, wall_neighbors
from townlet.substrate.grid_geometry import DiscreteGridSubstrate, grid_vision_radius


def _axis_range(cell: int, lo: int, hi: int, size: int, wrap: bool) -> tuple[int, int]:
    """Nearest and furthest possible distance to one coordinate in a closed box."""
    a, b = abs(cell - lo), abs(cell - hi)
    if not wrap:
        return max(0, lo - cell, cell - hi), max(a, b)
    a, b = min(a, size - a), min(b, size - b)
    half = size // 2
    reaches_opposite = any(lo <= (cell + offset) % size <= hi for offset in (-half, half))
    return (0 if lo <= cell <= hi else min(a, b)), (half if reaches_opposite else max(a, b))


def _bounds(
    cells: tuple[GridCell, ...], box: GridBox, grid: DiscreteGridSubstrate, radius: int
) -> tuple[tuple[GridCell, ...], tuple[GridCell, ...]]:
    """Cells visible everywhere and cells visible somewhere inside the box."""
    axes = tuple(zip(*box, grid.sizes, grid.boundaries, strict=True))
    ranges = [
        [_axis_range(c, lo, hi, size, boundary == "wrap") for c, (lo, hi, size, boundary) in zip(cell, axes, strict=True)] for cell in cells
    ]
    # Same axis arithmetic, precision and reduction as DiscreteGridSubstrate.visible.
    distances = torch.tensor(ranges, dtype=torch.int64).transpose(1, 2).contiguous()
    flags = grid.within_radius(distances, radius).tolist()
    certain = tuple(cell for cell, (_, far) in zip(cells, flags, strict=True) if far)
    possible = tuple(cell for cell, (near, _) in zip(cells, flags, strict=True) if near)
    return certain, possible


def _covered_by_runs(cells: tuple[GridCell, ...], grid: DiscreteGridSubstrate, cap: int) -> bool:
    """A vision ball intersects an unwrapped straight wall in at most one interval."""
    occupied = set(cells)
    for axis, mode in enumerate(grid.boundaries):
        if mode == "wrap":
            continue
        runs = 0
        for cell in cells:
            if cell[:axis] + (cell[axis] - 1,) + cell[axis + 1 :] not in occupied:
                runs += 1
                if runs > cap:
                    break
        else:
            return True
    return False


def _separate_views(cells: tuple[GridCell, ...], grid: DiscreteGridSubstrate, radius: int) -> bool:
    """Can one anchor disprove simultaneous visibility? Never scan all pairs."""
    anchor = cells[0]
    budget = 2 * radius
    if grid.distance_metric == "euclidean":
        budget *= radius
    for other in cells[1:]:
        cost = 0
        for a, b, size, mode in zip(anchor, other, grid.sizes, grid.boundaries, strict=True):
            distance = abs(a - b)
            if mode == "wrap":
                distance = min(distance, size - distance)
            if grid.distance_metric == "chebyshev":
                cost = max(cost, distance)
            elif grid.distance_metric == "euclidean":
                # The closest integer midpoint splits d into floor(d/2)
                # and ceil(d/2). Their squared distances sum to ceil(d²/2).
                cost += (distance * distance + 1) // 2
            else:
                cost += distance
            if cost > budget:
                return True
    return False


def local_overflow(arena: GridArena, grid: DiscreteGridSubstrate, vision_range: float) -> tuple[GridCell, int] | None:
    """Find a free observer position exceeding the authored capacity, if any.

    Discard boxes where even making every uncertain cell a separate fragment
    would fit. Split only the remaining boxes, dropping invisible cells at
    every split. This checks all permitted positions, including wrap seams.
    """
    cells, cap = arena.blocked, arena.max_structure_regions
    if len(cells) <= cap or _covered_by_runs(cells, grid, cap):
        return None
    radius = grid_vision_radius(grid.sizes, vision_range)
    occupied = set(cells)
    if radius == 1 and grid.distance_metric != "chebyshev":
        # The only observers who see a wall stand on an adjacent free cell.
        adjacent = {c for cell in cells for c in wall_neighbors(cell, grid.sizes, grid.boundaries)} - occupied
        for point in sorted(adjacent):
            neighbors = tuple(occupied.intersection(wall_neighbors(point, grid.sizes, grid.boundaries)))
            count = len(blocked_regions(neighbors, grid.sizes, grid.boundaries))
            if count > cap:
                return point, count
        return None
    low = (0,) * len(grid.sizes)
    high = tuple(n - 1 for n in grid.sizes)
    pending = [(low, high, cells)]
    while pending:
        low, high, candidates = pending.pop()
        box = low, high
        if low == high and low in occupied:
            continue
        certain, possible = _bounds(candidates, box, grid, radius)
        if len(possible) <= cap:
            continue
        count = len(blocked_regions(certain, grid.sizes, grid.boundaries))
        if count + len(possible) - len(certain) <= cap:
            continue
        # With one cell to spare, overflow requires every candidate in view.
        # Only repeat this check after a split discards some candidates.
        if (
            len(possible) == cap + 1
            and (candidates is cells or len(possible) < len(candidates))
            and _separate_views(possible, grid, radius)
        ):
            continue
        if len(possible) == len(certain):
            # All observers in this box see exactly the same walls. At most
            # len(possible) positions can be occupied.
            if low not in occupied:
                return low, count
            if box_size(box) == sum(in_box(cell, box) for cell in possible):
                continue
        if _covered_by_runs(possible, grid, cap):
            continue
        axis = max(range(len(low)), key=lambda i: high[i] - low[i])
        mid = (low[axis] + high[axis]) // 2
        pending.append((low[:axis] + (mid + 1,) + low[axis + 1 :], high, possible))
        pending.append((low, high[:axis] + (mid,) + high[axis + 1 :], possible))
    return None
