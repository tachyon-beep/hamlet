"""Continuous coordinates shared by the low-rank and N-dimensional action menus."""

from __future__ import annotations

import warnings

import torch

from townlet.config.arena_config import Boundary
from townlet.config.stratum_config import validate_continuous_geometry
from townlet.substrate.base import (
    SpatialSubstrate,
    continuous_axis_deltas,
    movement_wall_bounds,
    reflect_continuous_moves,
    refuse_moves,
    require_entity_batch,
    require_move_batch,
    require_position_batch,
    wrap_continuous_moves,
)
from townlet.substrate.description import ContinuousDescription, DistanceMetric, describe_continuous


class ContinuousGeometry(SpatialSubstrate):
    """Keep world coordinates in binary64. Convert offsets to policy units only after subtraction."""

    position_dtype = torch.float64

    def __init__(
        self,
        bounds: list[tuple[float, float]],
        boundary: Boundary,
        movement_delta: float,
        interaction_radius: float,
        distance_metric: DistanceMetric,
    ) -> None:
        for i, (low, high) in enumerate(bounds):
            if low >= high:
                raise ValueError(f"Bound {i} invalid: min ({low}) must be < max ({high})")
            if high - low < interaction_radius:
                raise ValueError(
                    f"Dimension {i} range ({high - low}) < interaction_radius ({interaction_radius}). "
                    "Space too small for affordance interaction."
                )
        if boundary not in ("clamp", "wrap", "bounce", "sticky"):
            raise ValueError(f"Unknown boundary mode: {boundary}")
        if distance_metric not in ("euclidean", "manhattan", "chebyshev"):
            raise ValueError(f"Unknown distance metric: {distance_metric}")
        if movement_delta <= 0:
            raise ValueError(f"movement_delta must be positive, got {movement_delta}")
        if interaction_radius <= 0:
            raise ValueError(f"interaction_radius must be positive, got {interaction_radius}")
        validate_continuous_geometry(bounds, movement_delta, interaction_radius)
        if interaction_radius < movement_delta:
            warnings.warn(
                f"interaction_radius ({interaction_radius}) < movement_delta ({movement_delta}). "
                "Agent may step over affordances without interaction. "
                "This may be intentional for challenge, but verify configuration.",
                UserWarning,
            )
        self.dimensions = len(bounds)
        self.bounds = bounds
        self.boundary: Boundary = boundary
        self.wall_bounds = movement_wall_bounds(boundary, bounds)
        self.movement_delta = movement_delta
        self.interaction_radius = interaction_radius
        self.distance_metric = distance_metric
        self._longest_span = max(high - low for low, high in bounds)
        self._axes: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _coordinates(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if device not in self._axes:
            low, high = torch.tensor(self.bounds, dtype=self.position_dtype, device=device).unbind(dim=1)
            self._axes[device] = low, high, high - low
        return self._axes[device]

    def describe(self) -> ContinuousDescription:
        return describe_continuous(
            self.bounds, self.boundary, self.distance_metric, self.movement_delta, self.interaction_radius, action_discretization=None
        )

    @property
    def position_dim(self) -> int:
        return self.dimensions

    def initialize_positions(self, num_agents: int, device: torch.device, *, generator: torch.Generator) -> torch.Tensor:
        # Keep draw order and the number of words consumed per axis unchanged.
        unit = torch.stack([torch.rand(num_agents, device=device, generator=generator, dtype=torch.float32) for _ in self.bounds], dim=1)
        low, _, span = self._coordinates(device)
        return low + unit * span

    def apply_movement(self, positions: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
        low, high, span = self._coordinates(positions.device)
        if self.boundary == "wrap":
            return wrap_continuous_moves(positions, deltas, self.movement_delta, low, high, span)
        offsets = deltas.double() * self.movement_delta
        if self.boundary == "bounce":
            return reflect_continuous_moves(positions, offsets, low, high, span)
        proposed = positions + offsets
        if self.boundary == "sticky":
            return torch.where((proposed < low) | (proposed > high), positions, proposed).to(positions.dtype)
        return proposed.clamp(low, high).to(positions.dtype)

    @property
    def stride(self) -> float:
        return self.movement_delta

    def resolve_move(self, positions: torch.Tensor, moves: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        require_move_batch(positions, moves, self.position_dim)
        refused = ~torch.isfinite(moves)
        if bool(refused.any()):
            raise refuse_moves(moves, refused, "A move must be finite.")
        # Hand over standard moves. Scaling them here in float32 would lose the last partial lap.
        target = self.apply_movement(positions, moves)
        if self.boundary == "wrap":
            return target, moves
        low, high, _ = self._coordinates(positions.device)
        proposed = positions + moves.double() * self.movement_delta
        inside = (proposed >= low) & (proposed <= high)
        return target, torch.where(inside, moves, ((target - positions) / self.movement_delta).float())

    def compute_distance(self, pos1: torch.Tensor, pos2: torch.Tensor) -> torch.Tensor:
        return self.measure_displacement(self.displacement(pos1, pos2), None)

    def is_on_position(self, agent_positions: torch.Tensor, target_position: torch.Tensor) -> torch.Tensor:
        return self.compute_distance(agent_positions, target_position) <= self.interaction_radius

    def normalize_positions(self, positions: torch.Tensor) -> torch.Tensor:
        low, _, span = self._coordinates(positions.device)
        return ((positions - low) / span).float()

    def visible(self, self_pos: torch.Tensor, entity_pos: torch.Tensor, vision_range: float | None) -> torch.Tensor:
        require_position_batch(self_pos, self.position_dim, argument="self_pos")
        entity_count = require_entity_batch(entity_pos, self_pos, self.position_dim)
        if vision_range is None:
            return torch.ones((self_pos.shape[0], entity_count), dtype=torch.bool, device=self_pos.device)
        return self.compute_distance(self_pos.unsqueeze(1), entity_pos) <= vision_range * (self._longest_span / 2.0)

    def displacement(self, origin: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.boundary != "wrap":
            return target - origin
        low, high, _ = self._coordinates(origin.device)
        return continuous_axis_deltas(origin, target, low, high)

    def egocentric_delta(self, self_pos: torch.Tensor, entity_pos: torch.Tensor) -> torch.Tensor:
        require_position_batch(self_pos, self.position_dim, argument="self_pos")
        require_entity_batch(entity_pos, self_pos, self.position_dim)
        _, _, span = self._coordinates(self_pos.device)
        return (self.displacement(self_pos.unsqueeze(1), entity_pos) / span).float()
