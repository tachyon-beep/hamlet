"""N-dimensional grid substrate (N≥4 dimensions)."""

import warnings
from typing import Literal

import torch

from townlet.config.arena_config import Boundary, GridCell
from townlet.environment.action_config import ActionConfig
from townlet.substrate.grid_geometry import DiscreteGridSubstrate


class GridNDSubstrate(DiscreteGridSubstrate):
    """N-dimensional hypercube grid for abstract state spaces.

    GridND supports 4D to 100D discrete grid substrates. For 2D/3D grids,
    use Grid2DSubstrate or Grid3DSubstrate for better ergonomics.

    Coordinate system:
    - positions: [d0, d1, d2, ..., dN] where d0 is dimension 0, etc.
    - Origin: all zeros [0, 0, 0, ...]
    - Each dimension increases positively from 0 to (size - 1)

    Positions are observed in the canonical normalized [0, 1] coordinate range.

    Use cases:
    - High-dimensional RL research
    - Abstract state space experiments
    - Transfer learning from low-D to high-D
    """

    enable_diagonals = False  # Hypercube actions move along one axis at a time.

    def __init__(
        self,
        dimension_sizes: list[int],
        boundaries: tuple[Boundary, ...],
        distance_metric: Literal["manhattan", "euclidean", "chebyshev"],
        topology: Literal["hypercube"],
        *,
        blocked: tuple[GridCell, ...],
    ):
        """Initialize N-dimensional grid substrate.

        Args:
            dimension_sizes: Size of each dimension [d0_size, d1_size, ..., dN_size]
            boundaries: Per-axis boundary mode ("clamp", "wrap", "bounce", "sticky")
            distance_metric: Distance metric ("manhattan", "euclidean", "chebyshev")
            topology: Grid topology ("hypercube" for N-dimensional Cartesian grid)

        Raises:
            ValueError: If dimensions < 4 or any size <= 0

        Warnings:
            UserWarning: If dimensions >= 10 (action space size warning)
        """
        # Validate dimension count
        num_dims = len(dimension_sizes)
        if num_dims < 4:
            raise ValueError(
                f"GridND requires at least 4 dimensions, got {num_dims}. Use Grid2DSubstrate (2D) or Grid3DSubstrate (3D) instead."
            )

        if num_dims > 100:
            raise ValueError(f"GridND dimension count ({num_dims}) exceeds limit (100)")

        # Warn at N≥10 (action space grows large)
        if num_dims >= 10:
            warnings.warn(
                f"GridND with {num_dims} dimensions has {2 * num_dims + 2} actions. "
                f"Large action spaces may be challenging to train. "
                f"Verify this is intentional for your research.",
                UserWarning,
            )

        # Validate dimension sizes
        for i, size in enumerate(dimension_sizes):
            if size <= 0:
                raise ValueError(f"Dimension sizes must be positive. Dimension {i} has size {size}.")

        # Validate parameters

        if distance_metric not in ("manhattan", "euclidean", "chebyshev"):
            raise ValueError(f"Unknown distance metric: {distance_metric}")

        # Store configuration
        self.dimension_sizes = dimension_sizes
        super().__init__((*dimension_sizes,), boundaries, distance_metric, blocked)
        self.topology = topology  # NEW: Store topology

    @property
    def position_dim(self) -> int:
        """Return number of dimensions."""
        return len(self.dimension_sizes)

    @property
    def position_dtype(self) -> torch.dtype:
        """Grid positions are integers (discrete cells)."""
        return torch.long

    # Implementation methods
    def _uniform_positions(self, num_agents: int, device: torch.device, *, generator: torch.Generator) -> torch.Tensor:
        """Initialize random positions uniformly across N-dimensional grid.

        Returns:
            [num_agents, N] tensor of integer positions
        """
        return torch.stack(
            [
                torch.randint(0, dim_size, (num_agents,), device=device, generator=generator, dtype=torch.long)
                for dim_size in self.dimension_sizes
            ],
            dim=1,
        )

    def get_default_actions(self) -> list[ActionConfig]:
        """Return GridND's 2N+1 default actions with default costs.

        Returns:
            [DIM0_NEG, DIM0_POS, DIM1_NEG, DIM1_POS, ..., INTERACT]

        Example:
            4D grid: 8 movement + INTERACT = 9 actions
            7D grid: 14 movement + INTERACT = 15 actions
        """
        actions = []
        action_id = 0

        # Generate movement actions for each dimension
        n_dims = len(self.dimension_sizes)
        for dim_idx in range(n_dims):
            # Negative direction (DIM{N}_NEG)
            delta: list[int | float] = [0] * n_dims
            delta[dim_idx] = -1
            actions.append(
                ActionConfig(
                    id=action_id,
                    name=f"DIM{dim_idx}_NEG",
                    type="movement",
                    delta=delta,
                    costs={},
                    effects={},
                    description=f"Move -1 along dimension {dim_idx}",
                    icon=None,
                    source="substrate",
                    source_affordance=None,
                    enabled=True,
                )
            )
            action_id += 1

            # Positive direction (DIM{N}_POS)
            delta = [0] * n_dims
            delta[dim_idx] = 1
            actions.append(
                ActionConfig(
                    id=action_id,
                    name=f"DIM{dim_idx}_POS",
                    type="movement",
                    delta=delta,
                    costs={},
                    effects={},
                    description=f"Move +1 along dimension {dim_idx}",
                    icon=None,
                    source="substrate",
                    source_affordance=None,
                    enabled=True,
                )
            )
            action_id += 1

        # Core interactions
        actions.append(
            ActionConfig(
                id=action_id,
                name="INTERACT",
                type="interaction",
                delta=None,
                costs={},
                effects={},
                description="Interact with affordance at current position",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            )
        )
        action_id += 1

        return actions

    def _encode_relative(self, positions: torch.Tensor, affordances: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode positions as normalized coordinates [0, 1] per dimension."""
        num_agents = positions.shape[0]
        device = positions.device

        normalized = torch.zeros((num_agents, len(self.dimension_sizes)), dtype=torch.float32, device=device)

        for dim_idx, dim_size in enumerate(self.dimension_sizes):
            normalized[:, dim_idx] = positions[:, dim_idx].float() / max(dim_size - 1, 1)

        return normalized

    def normalize_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Normalize positions to the canonical [0, 1] coordinate range.

        Args:
            positions: [num_agents, position_dim] positions

        Returns:
            [num_agents, position_dim] normalized to [0, 1]
        """
        return self._encode_relative(positions, {})

    # --- Token visibility / egocentric contract (token-obs unit 3, Task 8) -----
    #
    # GridND uses the same longest-axis visibility radius as Grid2D/Grid3D.

    def is_on_position(self, agent_positions: torch.Tensor, target_position: torch.Tensor) -> torch.Tensor:
        """Check if agents are exactly on target position (exact match in N dimensions).

        Args:
            agent_positions: [num_agents, N] agent positions
            target_position: [N] target position

        Returns:
            [num_agents] boolean tensor (True if agent on target)
        """
        return (agent_positions == target_position).all(dim=-1)

    def get_all_positions(self) -> list[list[int]]:
        """Enumerate all positions in N-dimensional grid.

        Warning: Combinatorial explosion for high N or large grids!
        - 4D 3×3×3×3: 81 positions (manageable)
        - 10D 3^10: 59,049 positions (slow)
        - 10D 10^10: 10 billion positions (memory error)

        Returns:
            List of [N] positions

        Raises:
            MemoryError: If total positions > 10 million

        Warns:
            UserWarning: If total positions > 100,000
        """
        import itertools

        # Calculate total positions
        total_positions = 1
        for size in self.dimension_sizes:
            total_positions *= size

        # Error on absurd counts
        if total_positions > 10_000_000:
            raise MemoryError(
                f"get_all_positions() would generate {total_positions:,} positions. "
                f"This is too large for memory. Consider using initialize_positions() "
                f"for random sampling instead."
            )

        # Warn on large counts
        if total_positions > 100_000:
            warnings.warn(
                f"get_all_positions() generating {total_positions:,} positions. This may be slow and use significant memory.",
                UserWarning,
            )

        # Generate all combinations using Cartesian product
        ranges = [range(dim_size) for dim_size in self.dimension_sizes]
        return [list(coords) for coords in itertools.product(*ranges)]

    def get_capacity(self) -> int:
        """Calculate total positions analytically (product of dimension sizes).

        This is O(N) where N is number of dimensions, compared to O(∏ dimension_sizes)
        for get_all_positions(). For a 7D grid with [5,5,5,5,5,5,5], this is:
        - get_capacity(): 7 multiplications → instant
        - len(get_all_positions()): Generate 78,125 positions → ~50ms

        Returns:
            Total number of positions in the N-dimensional grid
        """
        capacity = 1
        for dim_size in self.dimension_sizes:
            capacity *= dim_size
        return capacity
