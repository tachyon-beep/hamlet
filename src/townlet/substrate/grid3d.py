"""3D cubic grid substrate with integer coordinates (x, y, z)."""

from typing import Literal

import torch

from townlet.config.arena_config import Boundary, GridCell
from townlet.environment.action_config import ActionConfig
from townlet.substrate.grid_geometry import DiscreteGridSubstrate


class Grid3DSubstrate(DiscreteGridSubstrate):
    """3D cubic grid substrate.

    Position representation: [x, y, z] where:
    - x ∈ [0, width)
    - y ∈ [0, height)
    - z ∈ [0, depth)

    Movement actions: 6 directions (±x, ±y, ±z)

    Observation encoding: Normalized coordinates [0, 1] (not one-hot)
    - Prevents dimension explosion (3 dims instead of width*height*depth)
    - Matches Continuous substrate encoding strategy
    - Network learns spatial relationships

    Boundary modes:
    - clamp: Hard walls (position clamped to bounds)
    - wrap: Toroidal wraparound (Pac-Man in 3D)
    - bounce: Elastic reflection
    - sticky: Stay in place when hitting boundary

    Distance metrics:
    - manhattan: L1 norm, |x1-x2| + |y1-y2| + |z1-z2| (matches 6-directional movement)
    - euclidean: L2 norm, sqrt((x1-x2)² + (y1-y2)² + (z1-z2)²) (straight-line distance)
    - chebyshev: L∞ norm, max(|x1-x2|, |y1-y2|, |z1-z2|) (king's move in 3D)
    """

    position_dim = 3
    position_dtype = torch.long

    def __init__(
        self,
        width: int,
        height: int,
        depth: int,
        boundaries: tuple[Boundary, ...],
        distance_metric: Literal["manhattan", "euclidean", "chebyshev"],
        topology: Literal["cubic"],
        enable_diagonals: bool,
        *,
        blocked: tuple[GridCell, ...],
    ):
        """Initialize 3D cubic grid.

        Args:
            width: Number of cells in X dimension
            height: Number of cells in Y dimension
            depth: Number of cells in Z dimension (floors/layers)
            boundaries: Per-axis boundary mode
            distance_metric: Distance calculation method
            topology: Grid topology ("cubic" for 3D Cartesian grid)
        """
        if width <= 0 or height <= 0 or depth <= 0:
            raise ValueError(f"Grid dimensions must be positive: {width}×{height}×{depth}\nExample: width: 8, height: 8, depth: 3")
        if distance_metric not in ("manhattan", "euclidean", "chebyshev"):
            raise ValueError(f"Unknown distance metric: {distance_metric}")

        self.width = width
        self.height = height
        self.depth = depth
        super().__init__(
            (
                width,
                height,
                depth,
            ),
            boundaries,
            distance_metric,
            blocked,
        )
        self.topology = topology  # NEW: Store topology
        self.enable_diagonals = enable_diagonals

    def _uniform_positions(self, num_agents: int, device: torch.device, *, generator: torch.Generator) -> torch.Tensor:
        """Randomly initialize positions in 3D grid."""
        return torch.stack(
            [
                torch.randint(0, self.width, (num_agents,), device=device, generator=generator),
                torch.randint(0, self.height, (num_agents,), device=device, generator=generator),
                torch.randint(0, self.depth, (num_agents,), device=device, generator=generator),
            ],
            dim=1,
        )

    def get_default_actions(self) -> list[ActionConfig]:
        """Return Grid3D's default actions, optionally including XY-plane diagonals."""
        actions: list[ActionConfig] = [
            # XY plane movement (cardinal)
            ActionConfig(
                id=0,
                name="UP",
                type="movement",
                delta=[0, -1, 0],
                costs={},
                effects={},
                description="Move one cell upward (north)",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
            ActionConfig(
                id=1,
                name="DOWN",
                type="movement",
                delta=[0, 1, 0],
                costs={},
                effects={},
                description="Move one cell downward (south)",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
            ActionConfig(
                id=2,
                name="LEFT",
                type="movement",
                delta=[-1, 0, 0],
                costs={},
                effects={},
                description="Move one cell left (west)",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
            ActionConfig(
                id=3,
                name="RIGHT",
                type="movement",
                delta=[1, 0, 0],
                costs={},
                effects={},
                description="Move one cell right (east)",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
        ]

        if self.enable_diagonals:
            actions.extend(
                [
                    ActionConfig(
                        id=4,
                        name="UP_LEFT",
                        type="movement",
                        delta=[-1, -1, 0],
                        costs={},
                        effects={},
                        description="Move one cell diagonally up-left (northwest)",
                        icon=None,
                        source="substrate",
                        source_affordance=None,
                        enabled=True,
                    ),
                    ActionConfig(
                        id=5,
                        name="UP_RIGHT",
                        type="movement",
                        delta=[1, -1, 0],
                        costs={},
                        effects={},
                        description="Move one cell diagonally up-right (northeast)",
                        icon=None,
                        source="substrate",
                        source_affordance=None,
                        enabled=True,
                    ),
                    ActionConfig(
                        id=6,
                        name="DOWN_LEFT",
                        type="movement",
                        delta=[-1, 1, 0],
                        costs={},
                        effects={},
                        description="Move one cell diagonally down-left (southwest)",
                        icon=None,
                        source="substrate",
                        source_affordance=None,
                        enabled=True,
                    ),
                    ActionConfig(
                        id=7,
                        name="DOWN_RIGHT",
                        type="movement",
                        delta=[1, 1, 0],
                        costs={},
                        effects={},
                        description="Move one cell diagonally down-right (southeast)",
                        icon=None,
                        source="substrate",
                        source_affordance=None,
                        enabled=True,
                    ),
                ]
            )

        # Z-axis movement (vertical)
        actions.extend(
            [
                ActionConfig(
                    id=len(actions),
                    name="UP_Z",
                    type="movement",
                    delta=[0, 0, -1],
                    costs={},
                    effects={},
                    description="Move one floor up (climb stairs)",
                    icon=None,
                    source="substrate",
                    source_affordance=None,
                    enabled=True,
                ),
                ActionConfig(
                    id=len(actions) + 1,
                    name="DOWN_Z",
                    type="movement",
                    delta=[0, 0, 1],
                    costs={},
                    effects={},
                    description="Move one floor down (descend stairs)",
                    icon=None,
                    source="substrate",
                    source_affordance=None,
                    enabled=True,
                ),
            ]
        )

        # Core interactions (same as Grid2D; WAIT is custom-only)
        actions.extend(
            [
                ActionConfig(
                    id=len(actions),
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
                ),
            ]
        )

        return actions

    def is_on_position(self, positions: torch.Tensor, target_position: torch.Tensor) -> torch.Tensor:
        """Check if agents are on target position (exact match in 3D)."""
        return (positions == target_position).all(dim=-1)

    def _encode_relative(
        self,
        positions: torch.Tensor,
        affordances: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Encode positions as normalized coordinates [0, 1].

        Args:
            positions: Agent positions [num_agents, 3]
            affordances: Affordance positions (currently unused)

        Returns:
            [num_agents, 3] normalized positions
        """
        num_agents = positions.shape[0]
        device = positions.device

        normalized = torch.zeros((num_agents, 3), dtype=torch.float32, device=device)
        normalized[:, 0] = positions[:, 0].float() / max(self.width - 1, 1)
        normalized[:, 1] = positions[:, 1].float() / max(self.height - 1, 1)
        normalized[:, 2] = positions[:, 2].float() / max(self.depth - 1, 1)

        return normalized

    # --- Token visibility / egocentric contract (token-obs unit 3, Task 8) -----

    def normalize_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Normalize positions to the canonical [0, 1] coordinate range.

        Args:
            positions: [num_agents, 3] grid positions

        Returns:
            [num_agents, 3] normalized to [0, 1]
        """
        return self._encode_relative(positions, {})

    def get_all_positions(self) -> list[list[int]]:
        """Get all valid positions in 3D grid."""
        positions = []
        for z in range(self.depth):
            for y in range(self.height):
                for x in range(self.width):
                    positions.append([x, y, z])
        return positions

    def get_capacity(self) -> int:
        """Calculate total positions analytically (width × height × depth)."""
        return self.width * self.height * self.depth
