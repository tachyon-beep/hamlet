"""Shared geometry for the existing discrete grid families."""

import math
from abc import abstractmethod
from collections.abc import Iterator
from fractions import Fraction
from functools import lru_cache

import torch

from townlet.config.arena_config import Boundary, GridCell, GridRegion, blocked_regions
from townlet.substrate.base import (
    SpatialSubstrate,
    reflect_grid_moves,
    require_entity_batch,
    require_position_batch,
    wrap_grid_moves,
)
from townlet.substrate.description import DistanceMetric, GridDescription, GridTopology


@lru_cache(maxsize=128)
def grid_vision_radius(sizes: tuple[int, ...], vision_range: float) -> int:
    """Round the declared decimal fraction up once, even for axes beyond binary64."""
    # Multiplying in float first makes 0.14 of a 100-cell axis cover eight cells.
    return max(1, math.ceil(Fraction(str(vision_range)) * max(sizes) / 2))


def _wide_grid_test(delta: torch.Tensor, limit: int, *, squared: bool) -> torch.Tensor:
    """Compare a sum (or sum of squares) too large for a single int64.

    Each length fits three 21-bit digits. Even the middle column of the
    square fits int64 across all axes admitted by the movement table.
    Subtract limit + 1 as we carry. The final sign tells whether the sum
    is within the inclusive boundary. All worlds stay on their device.
    """
    bits = 21
    mask = (1 << bits) - 1
    a, b, c = delta & mask, (delta >> bits) & mask, delta >> (2 * bits)
    columns: tuple[torch.Tensor, ...]
    if squared:
        columns = (a * a, 2 * a * b, b * b + 2 * a * c, 2 * b * c, c * c)
    else:
        columns = (a, b, c)
    remaining = limit + 1
    carry = (columns[0].sum(dim=-1) - (remaining & mask)) >> bits
    for column in columns[1:-1]:
        remaining >>= bits
        carry = (column.sum(dim=-1) + carry - (remaining & mask)) >> bits
    return columns[-1].sum(dim=-1) + carry < (remaining >> bits)


def _move(positions: torch.Tensor, deltas: torch.Tensor, sizes: tuple[int, ...], boundary: Boundary) -> torch.Tensor:
    if boundary == "wrap":
        return wrap_grid_moves(positions, deltas, sizes)
    if boundary == "bounce":
        return reflect_grid_moves(positions, deltas, sizes)
    endpoint = positions + deltas.long()
    high = endpoint.new_tensor([size - 1 for size in sizes])
    if boundary == "sticky":
        return torch.where((endpoint < 0) | (endpoint > high), positions, endpoint)
    return endpoint.clamp(min=endpoint.new_zeros(()), max=high)


class DiscreteGridSubstrate(SpatialSubstrate):
    """The shared edge rules, distance and visibility for existing grid topologies."""

    topology: GridTopology
    enable_diagonals: bool

    def __init__(
        self, sizes: tuple[int, ...], boundaries: tuple[Boundary, ...], distance_metric: DistanceMetric, blocked: tuple[GridCell, ...]
    ) -> None:
        if len(boundaries) != len(sizes):
            raise ValueError(f"Expected {len(sizes)} axis boundaries, got {len(boundaries)}.")
        if any(mode not in ("clamp", "wrap", "bounce", "sticky") for mode in boundaries):
            raise ValueError(f"Unknown boundary mode in {boundaries}.")
        self.sizes = sizes
        self.boundaries = boundaries
        self.distance_metric = distance_metric
        self._blocked = blocked
        self._wall_grids: dict[torch.device, torch.Tensor] = {}
        self._strides: dict[torch.device, torch.Tensor] = {}
        self._volume = math.prod(sizes)
        self._free_cells: dict[torch.device, torch.Tensor] = {}
        self._uniform_boundary: Boundary | None = None
        if len(set(boundaries)) == 1:
            self._uniform_boundary = boundaries[0]
        self._has_sticky = "sticky" in boundaries
        self._wrap_sizes = tuple(size if mode == "wrap" else 0 for size, mode in zip(sizes, boundaries, strict=True))
        self._periods: dict[torch.device, torch.Tensor] = {}

    def describe(self) -> GridDescription:
        return {
            "kind": "grid",
            "rank": len(self.sizes),
            "sizes": list(self.sizes),
            "boundaries": list(self.boundaries),
            "distance_metric": self.distance_metric,
            "topology": self.topology,
            "diagonals": self.enable_diagonals,
            "blocked": [list(cell) for cell in sorted(self._blocked)],
        }

    @abstractmethod
    def _uniform_positions(self, num_agents: int, device: torch.device, *, generator: torch.Generator) -> torch.Tensor:
        """Uniform cells over the whole grid, walls included: the unwalled draw."""

    def blocked_regions(self) -> tuple[GridRegion, ...]:
        return blocked_regions(self._blocked, self.sizes, self.boundaries)

    def lattice(self, spacing: int) -> Iterator[GridCell]:
        """Walk only eligible cells, in the same order as get_all_positions.

        3D visits x fastest. XY and ND visit the final coordinate fastest.
        Stop consuming as soon as the requested objects have been placed.
        """
        if spacing < 1:
            raise ValueError("Grid spacing must be positive")
        blocked = set(self._blocked)
        axes = list(reversed(range(len(self.sizes))))
        if self.topology == "cubic":
            axes.reverse()
        point = [0] * len(axes)
        while True:
            cell = tuple(point)
            if cell not in blocked:
                yield cell
            for axis in axes:
                point[axis] += spacing
                if point[axis] < self.sizes[axis]:
                    break
                point[axis] = 0
            else:
                return

    def free_cells(self) -> list[GridCell]:
        """Every cell an entity may occupy: the substrate's own cell order minus its walls."""
        blocked = set(self._blocked)
        cells = (tuple(int(c) for c in cell) for cell in self.get_all_positions())
        return [cell for cell in cells if cell not in blocked]

    def initialize_positions(self, num_agents: int, device: torch.device, *, generator: torch.Generator) -> torch.Tensor:
        """Uniform free cells. An unwalled grid keeps its per-axis draw unchanged."""
        if not self._blocked:
            return self._uniform_positions(num_agents, device, generator=generator)
        if self._volume > 2 * len(self._blocked):
            # Each draw succeeds with probability > 1/2. Avoid a table of every
            # free cell when the arena's volume can exceed even a 64-bit index.
            positions = self._uniform_positions(num_agents, device, generator=generator)
            missing = self._targets_blocked(positions).nonzero().flatten()
            while missing.numel():
                retry = self._uniform_positions(missing.numel(), device, generator=generator)
                positions[missing] = retry
                missing = missing[self._targets_blocked(retry)]
            return positions
        if device not in self._free_cells:
            self._free_cells[device] = torch.tensor(self.free_cells(), dtype=torch.long, device=device)
        free = self._free_cells[device]
        return free[torch.randint(0, len(free), (num_agents,), device=device, generator=generator)]

    def apply_movement(self, positions: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
        target = self._boundary_targets(positions, deltas)
        if self._blocked:
            return torch.where(self._targets_blocked(target).unsqueeze(-1), positions, target)
        return target

    def _targets_blocked(self, targets: torch.Tensor) -> torch.Tensor:
        device = targets.device
        if device not in self._wall_grids:
            coordinates = torch.tensor(sorted(self._blocked), dtype=torch.long, device=device)
            if self._volume <= torch.iinfo(torch.long).max and len(self._blocked) > 1:
                stride = self._volume
                strides = []
                for size in self.sizes:
                    stride //= size
                    strides.append(stride)
                self._strides[device] = coordinates.new_tensor(strides)
                keys = (coordinates * self._strides[device]).sum(-1)
                if self._volume <= keys.numel() * keys.element_size():
                    # Direct lookup when cheaper than the sorted index.
                    walls = torch.zeros(self._volume, dtype=torch.bool, device=device)
                    walls[keys] = True
                    self._wall_grids[device] = walls
                else:
                    self._wall_grids[device] = keys
            else:
                self._wall_grids[device] = coordinates
        walls = self._wall_grids[device]
        if device in self._strides:
            target_ids = (targets * self._strides[device]).sum(-1)
            if walls.dtype == torch.bool:
                return walls[target_ids]
            return walls[torch.searchsorted(walls, target_ids).clamp_max(len(walls) - 1)] == target_ids
        if len(walls) == 1:
            return (targets == walls[0]).all(-1)
        # The Cartesian product cannot be indexed with int64. Binary search the
        # actual coordinates lexicographically, without a query by wall expansion.
        first = torch.zeros_like(targets[..., 0])
        last = torch.full_like(first, len(walls) - 1)
        for _ in range((len(walls) - 1).bit_length()):
            mid = (first + last) // 2
            pivot = walls[mid]
            axis = (pivot != targets).long().argmax(-1, keepdim=True)
            below = (pivot.gather(-1, axis) < targets.gather(-1, axis)).squeeze(-1)
            first = torch.where(below & (first < last), mid + 1, first)
            last = torch.where(below, last, mid)
        return (targets == walls[first]).all(-1)

    def _boundary_targets(self, positions: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
        if self._uniform_boundary is not None:
            return _move(positions, deltas, self.sizes, self._uniform_boundary)
        return torch.cat(
            [
                _move(positions[..., axis : axis + 1], deltas[..., axis : axis + 1], (size,), mode)
                for axis, (size, mode) in enumerate(zip(self.sizes, self.boundaries, strict=True))
            ],
            dim=-1,
        )

    def mask_blocked_moves(self, masks: torch.Tensor, positions: torch.Tensor, movement_deltas: torch.Tensor) -> None:
        for axis, (size, mode) in enumerate(zip(self.sizes, self.boundaries, strict=True)):
            if mode == "clamp":
                coordinate = positions[:, axis : axis + 1]
                direction = movement_deltas[:, axis]
                masks &= ~(((coordinate == 0) & (direction < 0)) | ((coordinate == size - 1) & (direction > 0)))
        if self._has_sticky or self._blocked:
            origins = positions[:, None, :]
            targets = self._boundary_targets(origins, movement_deltas)
            if self._blocked:
                masks &= ~self._targets_blocked(targets)
        if self._has_sticky:
            moved = (targets != origins).any(dim=-1)
            for axis, mode in enumerate(self.boundaries):
                if mode in {"wrap", "bounce"}:
                    # A whole lap or a move on a singleton axis is legal even
                    # when that axis returns to its starting coordinate.
                    moved |= movement_deltas[:, axis] != 0
            masks &= moved | (movement_deltas == 0).all(dim=-1)

    def movement_is_possible(self, delta: tuple[float, ...]) -> bool:
        axes = tuple(zip(self.sizes, self.boundaries, delta, strict=True))
        if any(size == 1 and mode == "clamp" and step != 0 for size, mode, step in axes):
            return False
        return not self._has_sticky or any(step != 0 and (size > 1 or mode in {"wrap", "bounce"}) for size, mode, step in axes)

    def compute_distance(self, pos1: torch.Tensor, pos2: torch.Tensor) -> torch.Tensor:
        return self.measure_displacement(self.displacement(pos1, pos2), None)

    def displacement(self, origin: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.cell_displacement(origin, target).float()

    def cell_displacement(self, origin: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Subtract integer cell indices before any float conversion. Half-period ties go negative."""
        delta = target - origin
        if "wrap" in self.boundaries:
            if delta.device not in self._periods:
                self._periods[delta.device] = torch.tensor(self._wrap_sizes, device=delta.device, dtype=torch.long)
            period = self._periods[delta.device]
            # Crossing the seam is shorter whenever the complementary leg costs less.
            # A non-wrapping axis has period zero so either branch is an identity.
            around = period - delta.abs()
            delta = torch.where(delta >= around, delta - period, torch.where(-delta > around, delta + period, delta))
        return delta

    def _axis_deltas(self, self_pos: torch.Tensor, entity_pos: torch.Tensor) -> torch.Tensor:
        return self.displacement(self_pos.unsqueeze(1), entity_pos)

    def within_radius(self, offsets: torch.Tensor, radius: int) -> torch.Tensor:
        """Test integral cell distances before rounding any coordinates for publication."""
        if self.distance_metric == "chebyshev":
            return offsets.amax(dim=-1) <= radius
        span = max(self.sizes) - 1
        if self.distance_metric == "euclidean":
            if len(self.sizes) * span * span > torch.iinfo(torch.int64).max:
                return _wide_grid_test(offsets, radius * radius, squared=True)
            return offsets.square().sum(dim=-1) <= radius * radius
        if len(self.sizes) * span > torch.iinfo(torch.int64).max:
            return _wide_grid_test(offsets, radius, squared=False)
        return offsets.sum(dim=-1) <= radius

    def visible(self, self_pos: torch.Tensor, entity_pos: torch.Tensor, vision_range: float | None) -> torch.Tensor:
        require_position_batch(self_pos, self.position_dim, argument="self_pos")
        entity_count = require_entity_batch(entity_pos, self_pos, self.position_dim)
        if vision_range is None:
            return torch.ones((self_pos.shape[0], entity_count), dtype=torch.bool, device=self_pos.device)
        radius = grid_vision_radius(self.sizes, vision_range)
        cells = self.cell_displacement(self_pos.unsqueeze(1), entity_pos)
        return self.within_radius(cells.long().abs(), radius)

    def egocentric_delta(self, self_pos: torch.Tensor, entity_pos: torch.Tensor) -> torch.Tensor:
        require_position_batch(self_pos, self.position_dim, argument="self_pos")
        require_entity_batch(entity_pos, self_pos, self.position_dim)
        return self.normalize_displacement(self._axis_deltas(self_pos, entity_pos))

    def normalize_displacement(self, offsets: torch.Tensor) -> torch.Tensor:
        """Use the same per-axis unit for visible locations and wall extents."""
        deltas = offsets.float()
        return deltas / deltas.new_tensor([float(max(size - 1, 1)) for size in self.sizes])
