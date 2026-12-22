"""Abstract base class for spatial substrates."""

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from townlet.config.arena_config import GridRegion
    from townlet.environment.action_config import ActionConfig
    from townlet.substrate.description import DistanceMetric, SubstrateDescription


class MoveRequestError(ValueError):
    """A requested move the substrate cannot carry out as written.

    ``rows`` index the batch the caller passed and ``values`` hold each row's whole
    vector. ``sites`` says what asked for each. The substrate knows only the row, so its
    caller raises the error again with the function, world and tick.
    """

    def __init__(self, rows: tuple[int, ...], values: tuple[tuple[float, ...], ...], reason: str, sites: tuple[str, ...]) -> None:
        super().__init__(rows, values, reason, sites)
        self.rows = rows
        self.values = values
        self.reason = reason
        self.sites = sites

    def __str__(self) -> str:
        shown = "; ".join(f"{site}: {value}" for site, value in zip(self.sites[:3], self.values[:3], strict=False))
        more = len(self.rows) - 3
        return f"{self.reason} Got {shown}{f' and {more} more' if more > 0 else ''}."


def refuse_moves(moves: torch.Tensor, refused: torch.Tensor, reason: str) -> MoveRequestError:
    """Read the refused rows to the host. Only a failing step pays for this."""
    rows = refused.any(-1).nonzero().flatten()
    values = tuple(tuple(float(x) for x in row) for row in moves[rows].tolist())
    indices = tuple(int(row) for row in rows.tolist())
    return MoveRequestError(indices, values, reason, tuple(f"row {row}" for row in indices))


def require_move_batch(positions: torch.Tensor, moves: torch.Tensor, position_dim: int) -> None:
    """Refuse a batch that is not one float32 vector of standard moves per position."""
    require_position_batch(positions, position_dim, argument="positions")
    if moves.shape != positions.shape:
        raise ValueError(f"moves must hold one move per position, shape {tuple(positions.shape)}, got {tuple(moves.shape)}")
    if moves.dtype != torch.float32:
        raise ValueError(f"moves must be float32 counts of standard moves, got {moves.dtype}")


def movement_wall_bounds(boundary: str, bounds: Iterable[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """Return inclusive axis limits only for modes whose walls restrict action legality."""
    return tuple(bounds) if boundary in {"clamp", "sticky"} else ()


def wrap_grid_moves(positions: torch.Tensor, deltas: torch.Tensor, sizes: tuple[int, ...] | list[int]) -> torch.Tensor:
    """Advance modulo the cell count without overflowing a signed coordinate."""
    periods = positions.new_tensor(sizes)
    origin = positions.remainder(periods)
    step = deltas.long().remainder(periods)
    room = periods - origin
    return torch.where(step >= room, step - room, origin + step)


def wrap_continuous_moves(
    positions: torch.Tensor, deltas: torch.Tensor, stride: float, low: torch.Tensor, high: torch.Tensor, span: torch.Tensor
) -> torch.Tensor:
    """Discard full turns before advancing from the stored position on each axis."""
    direction = deltas.double()
    # Split the authored stride so each product with a float32 action component
    # fits in float64. A single rounded product can lose the entire final partial lap.
    mantissa, exponent = math.frexp(stride)
    leading = math.ldexp(round(mantissa * 2**24), exponent - 24)
    step = (direction * leading).fmod(span)
    if stride != leading:
        tail = (direction * (stride - leading)).fmod(span)
        step = (step + tail).fmod(span)
    # An equivalent short step preserves the residual when a move is almost a full lap.
    step = torch.where(step.abs() > span / 2, step - span.copysign(step), step)
    # The stored endpoints can differ from the authored floats. Both denote the same seam.
    at_seam = (positions == low.to(positions.dtype)) | (positions == high.to(positions.dtype))
    origin = torch.where(at_seam, torch.where(step < 0, high, low), positions.double())
    proposed = origin + step
    # TwoSum retains the addition's roundoff. A sub-ULP overshoot at a large
    # endpoint can be a representable displacement from the opposite endpoint.
    added = proposed - origin
    error = (origin - (proposed - added)) + (step - added)
    beyond_high = (proposed - high) + error
    beyond_low = (proposed - low) + error
    wrapped = torch.where(beyond_high >= 0, low + beyond_high, torch.where(beyond_low < 0, high + beyond_low, proposed))
    stored = wrapped.to(positions.dtype)
    return torch.where(stored == high.to(positions.dtype), low.to(positions.dtype), stored)


def reflect_grid_moves(positions: torch.Tensor, deltas: torch.Tensor, sizes: tuple[int, ...] | list[int]) -> torch.Tensor:
    """Reflect integer travel independently on each closed cell interval."""
    edge = positions.new_tensor([size - 1 for size in sizes])
    # A singleton axis has no distance to travel. Use a nonzero divisor during the fold.
    span = edge.clamp_min(1)
    steps = deltas.long()
    traversals = torch.div(steps, span, rounding_mode="floor")
    remaining = steps.remainder(span)
    room = edge - positions
    # Split before adding, so even a full-width signed delta cannot overflow the endpoint.
    endpoint = torch.where(remaining <= room, positions + remaining, edge - (remaining - room))
    return torch.where(traversals.remainder(2) == 0, endpoint, edge - endpoint)


def reflect_continuous_moves(
    positions: torch.Tensor, offsets: torch.Tensor, low: torch.Tensor, high: torch.Tensor, span: torch.Tensor
) -> torch.Tensor:
    """Fold signed world-space travel before adding it to the stored position."""
    period = 2 * span
    # Use a signed remainder: mapping a tiny negative step to nearly a full period
    # can erase the step. Choose an equivalent displacement of at most one span.
    step = offsets.fmod(period)
    step = torch.where(step.abs() > span, step - period.copysign(step), step)
    origin = positions.double().clamp(low, high)
    proposed = origin + step
    reflected = torch.where(proposed < low, low + (low - proposed), torch.where(proposed > high, high - (proposed - high), proposed))
    return reflected.clamp(low, high).to(positions.dtype)


def _wrapped_axis_deltas(origin: torch.Tensor, target: torch.Tensor, low: torch.Tensor | float, high: torch.Tensor) -> torch.Tensor:
    """Shortest target-minus-origin offsets for broadcastable positions in one period per axis."""
    origin, target = origin.double(), target.double()
    high = high.double()
    direct = target - origin
    half = (high - low) / 2
    # Sum the two short legs at a seam instead of subtracting nearly equal long distances.
    # Opposite points take the negative half-period, as in the egocentric contract.
    return torch.where(
        direct >= half, (low - origin) + (target - high), torch.where(direct < -half, (high - origin) + (target - low), direct)
    )


def continuous_axis_deltas(origin: torch.Tensor, target: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Displacement in continuous world units, with normal PyTorch batch broadcasting."""
    # Endpoints must be the same representable coordinates as runtime positions.
    low, high = low.to(origin.dtype).double(), high.to(origin.dtype).double()
    return _wrapped_axis_deltas(origin, target, low, high).to(torch.promote_types(torch.result_type(origin, target), torch.float32))


def combine_metric(abs_deltas: torch.Tensor, distance_metric: str) -> torch.Tensor:
    """Reduce absolute per-axis deltas over the trailing coordinate dimension."""
    if distance_metric == "manhattan":
        return abs_deltas.sum(dim=-1)
    if distance_metric == "euclidean":
        distance: torch.Tensor = torch.linalg.vector_norm(abs_deltas.double(), dim=-1)
        return distance.to(abs_deltas.dtype if abs_deltas.is_floating_point() else torch.float32)
    if distance_metric == "chebyshev":
        if abs_deltas.shape[-1] == 0:
            return abs_deltas.sum(dim=-1)
        return abs_deltas.max(dim=-1)[0]
    raise ValueError(f"Unknown distance metric: {distance_metric}")


def require_position_batch(positions: torch.Tensor, position_dim: int, *, argument: str) -> None:
    """Refuse a position batch whose trailing width is not the substrate's position_dim."""
    if positions.dim() != 2 or positions.shape[1] != position_dim:
        raise ValueError(f"{argument} must have shape [batch, position_dim={position_dim}], got {tuple(positions.shape)}")


def require_entity_batch(entity_pos: torch.Tensor, self_pos: torch.Tensor, position_dim: int) -> int:
    """Refuse an entity batch that is neither shared ``[M, D]`` nor per-observer ``[N, M, D]``.

    Returns ``M``, the entity count per observer.
    """
    shared = entity_pos.dim() == 2 and entity_pos.shape[1] == position_dim
    per_observer = entity_pos.dim() == 3 and entity_pos.shape[0] == self_pos.shape[0] and entity_pos.shape[2] == position_dim
    if not (shared or per_observer):
        raise ValueError(
            f"entity_pos must have shape [entities, position_dim={position_dim}] or "
            f"[observers={self_pos.shape[0]}, entities, position_dim={position_dim}], got {tuple(entity_pos.shape)}"
        )
    return int(entity_pos.shape[-2])


class SpatialSubstrate(ABC):
    """Abstract interface for spatial substrates.

    A spatial substrate defines:
    - How positions are represented (dimensionality, dtype)
    - How positions are initialized (random, fixed, etc.)
    - How movement is applied (deltas, boundaries)
    - How distance is computed (Manhattan, Euclidean, graph distance)
    - How positions are encoded in observations

    Key insight: The substrate is OPTIONAL. Aspatial universes (pure state
    machines without positioning) are valid and reveal that meters (bars)
    are the true universe.

    Design Principles:
    - Conceptual Agnosticism: Don't assume 2D, Euclidean, or grid-based
    - Permissive Semantics: Allow 3D, hexagonal, continuous, graph, aspatial
    - Structural Enforcement: Validate tensor shapes, boundary behaviors
    """

    boundary: str | None
    distance_metric: DistanceMetric
    # Inclusive per-axis limits for boundary modes that restrict action legality.
    wall_bounds: tuple[tuple[float, float], ...]

    @property
    def stride(self) -> float:
        """The length of one standard move in world units."""
        return 1.0

    def measure_displacement(self, displacement: torch.Tensor, metric: str | None) -> torch.Tensor:
        """Reduce an already boundary-adjusted displacement without changing reach or visibility."""
        return combine_metric(displacement.abs(), self.distance_metric if metric is None else metric)

    @abstractmethod
    def describe(self) -> SubstrateDescription:
        """Return an owned, JSON-native description of this substrate's shape."""

    def blocked_regions(self) -> tuple[GridRegion, ...]:
        """Each blocked region publishes one structure token. Only grids have walls."""
        return ()

    def mask_blocked_moves(self, masks: torch.Tensor, positions: torch.Tensor, movement_deltas: torch.Tensor) -> None:
        """Remove blocked movements from the existing per-lane action mask."""
        if self.boundary == "sticky":
            origins = positions[:, None, :]
            endpoints = self.apply_movement(origins, movement_deltas)
            moved = (endpoints != origins).any(dim=-1)
            # Zero deltas represent passive and interaction slots in the composed action table.
            masks &= moved | (movement_deltas == 0).all(dim=-1)
            return
        for axis, (low, high) in enumerate(self.wall_bounds):
            coordinate = positions[:, axis : axis + 1]
            direction = movement_deltas[:, axis]
            masks &= ~(((coordinate == low) & (direction < 0)) | ((coordinate == high) & (direction > 0)))

    @property
    @abstractmethod
    def position_dim(self) -> int:
        """Dimensionality of position vectors.

        Returns:
            0 for aspatial (no positioning)
            2 for 2D grids
            3 for 3D grids
            N for N-dimensional continuous spaces
        """
        pass

    @property
    @abstractmethod
    def position_dtype(self) -> torch.dtype:
        """Data type of position tensors.

        Returns:
            torch.long for discrete grids (integer coordinates)
            torch.float64 for continuous spaces (float coordinates)

        This enables substrates to mix int and float positioning without dtype errors.

        Example:
            Grid2D: torch.long (positions are integers)
            Continuous2D: torch.float64 (positions are floats)
        """
        pass

    @abstractmethod
    def get_default_actions(self) -> list[ActionConfig]:
        """Return substrate's default action space.

        **CANONICAL ORDERING CONTRACT:**
        Every substrate emits its movement actions first, then INTERACT last. The
        composed action space (`universe/compilers/actions.py`) is then: substrate actions
        in this order, custom actions from the pack's `actions` declaration in authored
        order, then the declared object actions in the catalog's order. INTERACT
        is therefore the last *substrate* action, not `actions[-2]` of the composed space,
        and WAIT exists only when declared as a custom action. Read action IDs
        from the compiled artifact's action metadata.

        Aspatial substrates have no movement actions: [INTERACT] only.

        Returns:
            List of ActionConfig instances with substrate-provided actions.
            IDs are temporary (the action compiler assigns runtime IDs).

        Examples:
            Grid2D (diagonals): [UP, DOWN, LEFT, RIGHT, UP_LEFT, UP_RIGHT, DOWN_LEFT, DOWN_RIGHT, INTERACT]
            Grid3D (diagonals): [UP, DOWN, LEFT, RIGHT, UP_LEFT, UP_RIGHT, DOWN_LEFT, DOWN_RIGHT, UP_Z, DOWN_Z, INTERACT]
            GridND(7D): [DIM0_NEG, DIM0_POS, ..., DIM6_POS, INTERACT]
            Aspatial: [INTERACT] (no movement)
        """
        pass

    @abstractmethod
    def initialize_positions(self, num_agents: int, device: torch.device, *, generator: torch.Generator) -> torch.Tensor:
        """Initialize random positions for agents.

        Args:
            num_agents: Number of agents to initialize
            device: PyTorch device (cuda/cpu)
            generator: The stream to draw from: a world's own stream (item placement, spawn) or the
                batch's layout stream. There is no ambient option (S1)

        Returns:
            Tensor of shape [num_agents, position_dim]
            For aspatial substrates: [num_agents, 0]
        """
        pass

    @abstractmethod
    def apply_movement(
        self,
        positions: torch.Tensor,
        deltas: torch.Tensor,
    ) -> torch.Tensor:
        """Apply movement deltas to positions, respecting boundaries.

        Args:
            positions: [num_agents, position_dim] current positions
            deltas: [num_agents, position_dim] movement deltas

        Returns:
            [num_agents, position_dim] new positions after movement

        Boundary handling (clamp, wrap, bounce) is substrate-specific.
        """
        pass

    @abstractmethod
    def resolve_move(self, positions: torch.Tensor, moves: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve any requested vector against edges, walls and topology.

        Args:
            positions: [rows, position_dim] current positions
            moves: [rows, position_dim] float32 vectors counted in standard moves: one cell
                on a grid, one ``movement_delta`` in continuous space

        Returns:
            The new positions and the travelled vector, both [rows, position_dim].
            ``travelled`` is float32 in the unit of ``moves``: the distance covered along a
            wrapped axis, laps included, and the net change in position on any other. A row
            that nothing stopped or turned back returns its request bit for bit.

        Raises:
            MoveRequestError: a value that is not finite, or on a grid is not a whole
                number of cells that float32 can count exactly
        """

    @abstractmethod
    def compute_distance(
        self,
        pos1: torch.Tensor,
        pos2: torch.Tensor,
    ) -> torch.Tensor:
        """Compute distance between positions.

        Args:
            pos1: [num_agents, position_dim] or [position_dim]
            pos2: [num_agents, position_dim] or [position_dim]

        Returns:
            [num_agents] tensor of distances

        Distance metric is substrate-specific:
        - Grid: Manhattan, Euclidean, or Chebyshev
        - Graph: Shortest path distance
        - Aspatial: Zero (no meaningful distance)
        """
        pass

    # --- Vision contract -----------------------------------------------------
    #
    # The token path asks for `position_dim`, `normalize_positions`,
    # `egocentric_delta` and `visible`. POMDP changes token visibility, never the
    # serialized observation shape.

    @abstractmethod
    def normalize_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Normalize positions to the canonical [0, 1] coordinate range.

        Used by POMDP for position context in recurrent networks, which
        requires normalized positions regardless of how full observations
        are encoded.

        Args:
            positions: [num_agents, position_dim] agent positions

        Returns:
            [num_agents, position_dim] normalized to [0, 1]
            For aspatial substrates: [num_agents, 0] (empty)

        Example:
            Grid2D (8×8): position [3, 4] → [3/7, 4/7] ≈ [0.43, 0.57]
            Continuous2D: position [5.5, 3.2] on [0,10] → [0.55, 0.32]
            Aspatial: any position → [] (empty)
        """
        pass

    @abstractmethod
    def is_on_position(
        self,
        agent_positions: torch.Tensor,
        target_position: torch.Tensor,
    ) -> torch.Tensor:
        """Check if agents are on the target position (for interactions).

        Args:
            agent_positions: [num_agents, position_dim]
            target_position: [position_dim]

        Returns:
            [num_agents] bool tensor (True if on target)

        For discrete grids: exact match
        For continuous spaces: declared metric distance <= interaction_radius,
        using the shortest displacement on each wrapped axis
        For aspatial: always True (no positioning concept)
        """
        pass

    @abstractmethod
    def get_all_positions(self) -> list[list[int]] | list[list[float]]:
        """Return all valid positions in the substrate.

        Returns:
            List of positions, where each position is [x, y, ...] (position_dim elements).
            For aspatial substrates, returns empty list.
            For discrete grids (3×3), returns [[0,0], [0,1], [0,2], [1,0], ...] (9 positions) as ints.
            For continuous spaces, raises NotImplementedError (infinite positions).

        Used for affordance randomization to ensure valid placement.
        """
        pass

    @abstractmethod
    def get_capacity(self) -> int | None:
        """Return total number of positions without enumerating them.

        Returns:
            Total positions for finite substrates (discrete grids).
            None for infinite substrates (continuous spaces, aspatial).

        This is more efficient than len(get_all_positions()) for large discrete grids,
        as it calculates capacity analytically without generating all positions.

        Examples:
            - Grid2D (10×10): returns 100
            - GridND ([5,5,5,5]): returns 625
            - Continuous: returns None (infinite positions)
            - Aspatial: returns None (no positions)

        Used for capacity validation in affordance placement.
        """
        pass

    # The runtime asks the substrate for spatial-token visibility and egocentric offsets.

    @abstractmethod
    def visible(
        self,
        self_pos: torch.Tensor,
        entity_pos: torch.Tensor,
        vision_range: float | None,
    ) -> torch.Tensor:
        """Which entities each agent can see under the declared metric + boundary mode.

        Args:
            self_pos: [N, position_dim] observer positions
            entity_pos: [M, position_dim] entity positions shared by every observer, or
                [N, M, position_dim] per observer (row i is observer i's own entities)
            vision_range: normalized fraction of the longest axis (the POMDP meaning),
                or None for full observability (pass-all)

        Returns:
            [N, M] bool — True where the entity is within the vision radius of the
            observer. Distance is the DECLARED metric; only `wrap` boundary mode changes
            it (toroidal shortest path) — clamp/bounce/sticky are in-bounds position
            regimes with plain metric distance. Aspatial substrates return all-True
            (no positions, nothing to hide).
        """

    @abstractmethod
    def displacement(self, origin: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Signed per-axis ``target − origin`` in world units, the shortest path under wrap.

        Args:
            origin: [N, position_dim] positions
            target: [N, position_dim] or [1, position_dim] positions

        Returns:
            [N, position_dim] float32, undivided (``compute_distance`` is its declared-metric
            length). Aspatial returns zeros of width 0.
        """

    @abstractmethod
    def egocentric_delta(self, self_pos: torch.Tensor, entity_pos: torch.Tensor) -> torch.Tensor:
        """Per-axis ``entity − self`` deltas, shortest-path under wrap.

        Args:
            self_pos: [N, position_dim] observer positions
            entity_pos: [M, position_dim] shared, or [N, M, position_dim] per observer

        Returns:
            [N, M, position_dim] float32, divided by the same denominator as
            normalize_positions (span − 1 for grids, extent for continuous), so deltas
            land in [−1, 1]. Aspatial returns zeros of width 0.
        """
