"""Shared geometry for the existing discrete grid families."""

import math
from abc import abstractmethod

import torch

from townlet.config.arena_config import Boundary, GridCell, GridRegion, blocked_regions
from townlet.substrate.base import (
    SpatialSubstrate,
    combine_metric,
    pairwise_axis_deltas,
    reflect_grid_moves,
    require_entity_batch,
    require_position_batch,
    wrap_grid_moves,
)
from townlet.substrate.description import DistanceMetric, GridDescription, GridTopology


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
        self._free_cells: dict[torch.device, torch.Tensor] = {}
        self._uniform_boundary: Boundary | None = None
        if len(set(boundaries)) == 1:
            self._uniform_boundary = boundaries[0]
        self._has_sticky = "sticky" in boundaries
        self._wrap_sizes = tuple(size if mode == "wrap" else math.inf for size, mode in zip(sizes, boundaries, strict=True))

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

    def free_cells(self) -> list[GridCell]:
        """Every cell an entity may occupy: the substrate's own cell order minus its walls."""
        blocked = set(self._blocked)
        cells = (tuple(int(c) for c in cell) for cell in self.get_all_positions())
        return [cell for cell in cells if cell not in blocked]

    def initialize_positions(self, num_agents: int, device: torch.device, *, generator: torch.Generator) -> torch.Tensor:
        """Uniform free cells. An unwalled grid keeps its per-axis draw unchanged."""
        if not self._blocked:
            return self._uniform_positions(num_agents, device, generator=generator)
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
            # Cache a device-local lookup. Its shape depends only on the compiled arena,
            # not on the number, order or state of the worlds using it.
            walls = torch.zeros(self.sizes, dtype=torch.bool, device=device)
            coordinates = torch.tensor(self._blocked, dtype=torch.long, device=device)
            walls[coordinates.unbind(dim=-1)] = True
            self._wall_grids[device] = walls
        return self._wall_grids[device][targets.unbind(dim=-1)]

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
        if pos2.dim() == 1:
            pos2 = pos2.unsqueeze(0)
        deltas = (pos1 - pos2).abs()
        if "wrap" in self.boundaries:
            wrapped = torch.minimum(deltas, deltas.new_tensor(self.sizes) - deltas)
            wraps = torch.tensor([mode == "wrap" for mode in self.boundaries], device=deltas.device)
            deltas = torch.where(wraps, wrapped, deltas)
        return combine_metric(deltas, self.distance_metric)

    def _axis_deltas(self, self_pos: torch.Tensor, entity_pos: torch.Tensor) -> torch.Tensor:
        wrap = None
        if "wrap" in self.boundaries:
            wrap = torch.tensor(self._wrap_sizes, dtype=torch.float32, device=self_pos.device)
        return pairwise_axis_deltas(self_pos, entity_pos, wrap)

    def displacement(self, origin: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self._axis_deltas(origin, target.expand_as(origin).unsqueeze(1)).squeeze(1)

    def visible(self, self_pos: torch.Tensor, entity_pos: torch.Tensor, vision_range: float | None) -> torch.Tensor:
        require_position_batch(self_pos, self.position_dim, argument="self_pos")
        entity_count = require_entity_batch(entity_pos, self_pos, self.position_dim)
        if vision_range is None:
            return torch.ones((self_pos.shape[0], entity_count), dtype=torch.bool, device=self_pos.device)
        radius = max(1, int(math.ceil(vision_range * (max(self.sizes) / 2.0))))
        return combine_metric(self._axis_deltas(self_pos, entity_pos).abs(), self.distance_metric) <= float(radius)

    def egocentric_delta(self, self_pos: torch.Tensor, entity_pos: torch.Tensor) -> torch.Tensor:
        require_position_batch(self_pos, self.position_dim, argument="self_pos")
        require_entity_batch(entity_pos, self_pos, self.position_dim)
        deltas = self._axis_deltas(self_pos, entity_pos)
        return deltas / deltas.new_tensor([float(max(size - 1, 1)) for size in self.sizes])
