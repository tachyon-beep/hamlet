"""Aspatial substrate (no positioning - pure state machine)."""

import torch

from townlet.environment.action_config import ActionConfig
from townlet.substrate.base import SpatialSubstrate
from townlet.substrate.description import AspatialDescription


class AspatialSubstrate(SpatialSubstrate):
    """Substrate with no spatial positioning (pure state machine).

    Key insight: The meters (bars) are the true universe. Spatial positioning
    is just an OPTIONAL overlay for navigation and affordance placement.

    An aspatial universe reveals this truth:
    - No concept of "position" or "distance"
    - All affordances are "everywhere and nowhere"
    - Agents interact directly without movement
    - Pure resource management (no navigation)

    Pedagogical value:
    - Reveals that positioning is a design choice, not fundamental
    - Simplifies universe design (no grid to configure)
    - Focuses learning on resource management, not navigation

    Use cases:
    - Abstract planning problems (no physical space)
    - Resource management games (Factorio-like)
    - State machines (FSM without spatial component)
    """

    boundary = None
    wall_bounds = ()

    def describe(self) -> AspatialDescription:
        return {"kind": "aspatial", "rank": 0}

    @property
    def position_dim(self) -> int:
        """Aspatial has zero-dimensional positions (no positioning)."""
        return 0

    @property
    def position_dtype(self) -> torch.dtype:
        """Aspatial positions use torch.long (empty tensors, but typed for consistency)."""
        return torch.long

    def initialize_positions(self, num_agents: int, device: torch.device, *, generator: torch.Generator) -> torch.Tensor:
        """Return empty position tensors (agents have no position)."""
        return torch.zeros((num_agents, 0), dtype=torch.long, device=device)

    def apply_movement(
        self,
        positions: torch.Tensor,
        deltas: torch.Tensor,
    ) -> torch.Tensor:
        """No movement possible in aspatial universe (return unchanged)."""
        return positions

    def resolve_move(self, positions: torch.Tensor, moves: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """No axis to move along (return both unchanged)."""
        return positions, moves

    def compute_distance(
        self,
        pos1: torch.Tensor,
        pos2: torch.Tensor,
    ) -> torch.Tensor:
        """Return zero distance (no spatial meaning in aspatial universe)."""
        num_agents = pos1.shape[0]
        return torch.zeros(num_agents, device=pos1.device)

    # --- Token visibility / egocentric contract -----

    def visible(self, self_pos: torch.Tensor, entity_pos: torch.Tensor, vision_range: float | None) -> torch.Tensor:
        """No positions, nothing to hide: every entity is visible to every agent."""
        return torch.ones((self_pos.shape[0], entity_pos.shape[-2]), dtype=torch.bool, device=self_pos.device)

    def displacement(self, origin: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """No positions: zero-width displacement."""
        return torch.zeros((origin.shape[0], 0), dtype=torch.float32, device=origin.device)

    def egocentric_delta(self, self_pos: torch.Tensor, entity_pos: torch.Tensor) -> torch.Tensor:
        """No positions: zero-width deltas."""
        return torch.zeros((self_pos.shape[0], entity_pos.shape[-2], 0), dtype=torch.float32, device=self_pos.device)

    def normalize_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Normalize positions to [0, 1] range (always relative encoding).

        Args:
            positions: [num_agents, position_dim] positions

        Returns:
            [num_agents, position_dim] normalized to [0, 1]
        """
        # Aspatial has no positions, return empty tensor
        num_agents = positions.shape[0]
        device = positions.device
        return torch.zeros((num_agents, 0), dtype=torch.float32, device=device)

    def is_on_position(
        self,
        agent_positions: torch.Tensor,
        target_position: torch.Tensor,
    ) -> torch.Tensor:
        """Return all True (agents are 'everywhere' in aspatial universe).

        In aspatial universes, there's no concept of being "on" a position.
        All agents can interact with all affordances at any time.
        """
        num_agents = agent_positions.shape[0]
        return torch.ones(num_agents, dtype=torch.bool, device=agent_positions.device)

    def get_all_positions(self) -> list[list[int]]:
        """Return empty list (aspatial has no positions)."""
        return []

    def get_capacity(self) -> None:
        """Return None (aspatial has no positions)."""
        return None

    def get_default_actions(self) -> list[ActionConfig]:
        """Return Aspatial's one default action (no movement).

        Returns:
            [INTERACT] only (no spatial movement; WAIT is a custom action when a pack declares it)
        """
        return [
            ActionConfig(
                id=0,
                name="INTERACT",
                type="interaction",
                delta=None,
                description="Interact with affordance (aspatial, no position required)",
                icon=None,
                source="substrate",
                source_affordance=None,
                enabled=True,
            ),
        ]
