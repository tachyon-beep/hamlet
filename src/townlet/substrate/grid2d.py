"""2D square grid substrate (replicates current HAMLET behavior)."""

from typing import Literal

import torch

from townlet.config.arena_config import Boundary, GridCell
from townlet.environment.action_config import ActionConfig
from townlet.substrate.grid_geometry import DiscreteGridSubstrate


class Grid2DSubstrate(DiscreteGridSubstrate):
    """2D square grid with configurable boundaries and distance metrics.

    This replicates the current hardcoded behavior of HAMLET (vectorized_env.py).

    Coordinate system:
    - positions: [x, y] where x is column, y is row
    - Origin: top-left corner is [0, 0]
    - x increases rightward, y increases downward

    Supported boundaries:
    - clamp: Hard walls (clamp to grid edge, current behavior)
    - wrap: Toroidal wraparound (Pac-Man style)
    - bounce: Elastic reflection (agent reflects back from boundary)
    - sticky: Sticky walls (agent stays in place when hitting boundary)

    Supported distance metrics:
    - manhattan: |x1-x2| + |y1-y2| (default, current behavior)
    - euclidean: sqrt((x1-x2)² + (y1-y2)²)
    - chebyshev: max(|x1-x2|, |y1-y2|)
    """

    def __init__(
        self,
        width: int,
        height: int,
        boundaries: tuple[Boundary, ...],
        distance_metric: Literal["manhattan", "euclidean", "chebyshev"],
        topology: Literal["square"],
        enable_diagonals: bool,
        *,
        blocked: tuple[GridCell, ...],
    ):
        """Initialize 2D grid substrate.

        Args:
            width: Grid width (number of columns)
            height: Grid height (number of rows)
            boundaries: Per-axis boundary mode ("clamp", "wrap", "bounce", "sticky")
            distance_metric: Distance metric ("manhattan", "euclidean", "chebyshev")
            topology: Grid topology ("square" for 2D Cartesian grid)
        """
        if width <= 0 or height <= 0:
            raise ValueError(f"Grid dimensions must be positive: width={width}, height={height}")

        if distance_metric not in ("manhattan", "euclidean", "chebyshev"):
            raise ValueError(f"Unknown distance metric: {distance_metric}")

        self.width = width
        self.height = height
        super().__init__(
            (
                width,
                height,
            ),
            boundaries,
            distance_metric,
            blocked,
        )
        self.topology = topology
        self.enable_diagonals = enable_diagonals

    @property
    def position_dim(self) -> int:
        """2D grid has 2-dimensional positions."""
        return 2

    @property
    def position_dtype(self) -> torch.dtype:
        """Grid positions are integers (discrete cells)."""
        return torch.long

    def _uniform_positions(self, num_agents: int, device: torch.device, *, generator: torch.Generator) -> torch.Tensor:
        """Initialize random positions uniformly across the grid."""
        return torch.stack(
            [
                torch.randint(0, self.width, (num_agents,), device=device, generator=generator),
                torch.randint(0, self.height, (num_agents,), device=device, generator=generator),
            ],
            dim=1,
        )

    def get_default_actions(self) -> list[ActionConfig]:
        """Return Grid2D's default actions.

        When enable_diagonals is true, this includes diagonals as well as cardinal moves.
        """
        actions: list[ActionConfig] = [
            ActionConfig(
                id=0,  # Temporary, reassigned by builder
                name="UP",
                type="movement",
                delta=[0, -1],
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
                delta=[0, 1],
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
                delta=[-1, 0],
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
                delta=[1, 0],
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
                        delta=[-1, -1],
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
                        delta=[1, -1],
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
                        delta=[-1, 1],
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
                        delta=[1, 1],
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

        # INTERACT always present (WAIT is custom-only via actions.yaml)
        actions.append(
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
            )
        )

        return actions

    def _encode_relative(
        self,
        positions: torch.Tensor,
        affordances: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Encode positions as normalized coordinates [0, 1].

        Args:
            positions: Agent positions [num_agents, 2]
            affordances: Affordance positions (currently unused)

        Returns:
            [num_agents, 2] normalized positions
        """
        num_agents = positions.shape[0]
        device = positions.device

        normalized = torch.zeros((num_agents, 2), dtype=torch.float32, device=device)
        normalized[:, 0] = positions[:, 0].float() / max(self.width - 1, 1)
        normalized[:, 1] = positions[:, 1].float() / max(self.height - 1, 1)

        return normalized

    # --- Token visibility / egocentric contract (token-obs unit 3, Task 8) -----

    def normalize_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Normalize positions to the canonical [0, 1] coordinate range.

        Used by POMDP for position context in recurrent networks.

        Args:
            positions: [num_agents, 2] grid positions

        Returns:
            [num_agents, 2] normalized to [0, 1]
        """
        return self._encode_relative(positions, {})

    def is_on_position(
        self,
        agent_positions: torch.Tensor,
        target_position: torch.Tensor,
    ) -> torch.Tensor:
        """Check if agents are exactly on target position (exact match)."""
        # For discrete grids, agents must be on exact cell
        distances = self.compute_distance(agent_positions, target_position)
        return distances == 0

    def get_all_positions(self) -> list[list[int]]:
        """Return all grid positions."""
        return [[x, y] for x in range(self.width) for y in range(self.height)]

    def get_capacity(self) -> int:
        """Calculate total positions analytically (width × height)."""
        return self.width * self.height
