"""ActionMaskBuilder — per-tick valid-action computation.

Extracted from ``VectorizedHamletEnv.get_action_masks`` to keep the env
shell focused on tick choreography. The builder is constructed once and
called every tick with the per-step state (positions, dones, item state,
affordance state). It carries no mutable state of its own; instances are
safe to share across ticks but not across env resets that change action
space or substrate.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from townlet.environment.action_builder import ComposedActionSpace
    from townlet.items import InventoryState, ItemActionHandler, ItemManager
    from townlet.substrate.base import SpatialSubstrate
    from townlet.world.affordance_layout import AffordanceLayout


class NoLegalActionError(ValueError):
    """A live world has no selectable action."""


class ActionMaskBuilder:
    """Compute per-agent action masks from current env state.

    The builder holds references to env-immutable structure (action space,
    substrate, action-id lookups, movement deltas) that does not change
    across ticks. Per-tick state is passed to :meth:`build`.
    """

    def __init__(
        self,
        *,
        action_space: ComposedActionSpace,
        device: torch.device,
        substrate: SpatialSubstrate,
        movement_deltas: torch.Tensor,
        action_ids: dict[str, int],
    ) -> None:
        self.action_space = action_space
        self.device = device
        self.substrate = substrate
        self.movement_deltas = movement_deltas
        self.action_ids = action_ids

    def build(
        self,
        *,
        num_agents: int,
        positions: torch.Tensor,
        dones: torch.Tensor | None,
        item_inventory: InventoryState | None,
        item_manager: ItemManager | None,
        item_handler: ItemActionHandler | None,
        affordance_layout: AffordanceLayout,
        affordance_open: Callable[[str], torch.Tensor],
        gated_actions: Iterable[int],
        custom_open: Callable[[int], torch.Tensor],
    ) -> torch.Tensor:
        """Compute action masks for the current tick.

        Args:
            num_agents: Population size for this tick.
            positions: ``[num_agents, position_dim]`` agent positions.
            dones: ``[num_agents]`` bool mask of terminated agents, or
                ``None`` if the env has not yet populated it.
            item_inventory: Current inventory state, or ``None`` when items
                are disabled.
            item_manager: Item registry, or ``None`` when items are disabled.
            item_handler: Custom action handler, or ``None``.
            affordance_layout: Positions in compiled slot order and deployed name lookup.
            affordance_open: Per-world schedule and predicate mask for an affordance.
            gated_actions: Enabled custom action IDs that have a nontrivial gate.
            custom_open: Per-world predicate mask for a gated custom action.

        Returns:
            ``[num_agents, action_dim]`` bool tensor; ``True`` is valid.
        """
        action_masks = self.action_space.get_base_action_mask(
            num_agents=num_agents,
            device=self.device,
        )

        if item_inventory is not None:
            try:
                get_action = self.action_space.get_action_by_name("GET")
            except ValueError:
                get_action = None

            if get_action is not None:
                get_action_id = get_action.id

                inventory_full = ~(item_inventory.slots == -1).any(dim=1)
                if inventory_full.any():
                    action_masks[inventory_full, get_action_id] = False

                if item_manager is not None:
                    for agent_idx in range(num_agents):
                        if not action_masks[agent_idx, get_action_id]:
                            continue

                        # Only an item of this agent's own world can be picked up (S1).
                        world = item_manager.world_of_agent(agent_idx)
                        if not item_manager.items_at(world, positions[agent_idx]):
                            action_masks[agent_idx, get_action_id] = False

            for slot_idx in range(item_inventory.max_items_per_agent):
                try:
                    use_id = self.action_space.get_action_by_name(f"USE_SLOT_{slot_idx}").id
                except ValueError:
                    use_id = None
                try:
                    drop_id = self.action_space.get_action_by_name(f"DROP_SLOT_{slot_idx}").id
                except ValueError:
                    drop_id = None

                if use_id is None and drop_id is None:
                    continue

                slot_items = item_inventory.slots[:, slot_idx]
                slot_empty = slot_items == -1
                if slot_empty.any():
                    if use_id is not None:
                        action_masks[slot_empty, use_id] = False
                    if drop_id is not None:
                        action_masks[slot_empty, drop_id] = False

        if item_handler is not None:
            item_handler.compute_custom_action_masks(self.action_space, action_masks, positions)

        self.substrate.mask_blocked_moves(action_masks, positions, self.movement_deltas)

        for action_id in gated_actions:
            action_masks[:, action_id] &= custom_open(action_id)

        # INTERACT — only valid when standing on an open affordance.
        interact_action_idx = self.action_ids.get("INTERACT")
        on_valid_affordance = torch.zeros(num_agents, dtype=torch.bool, device=self.device)

        for affordance_name, affordance_pos in affordance_layout.items():
            on_this_affordance = self.substrate.is_on_position(positions, affordance_pos)
            on_this_affordance &= affordance_open(affordance_name)
            on_valid_affordance |= on_this_affordance

        if interact_action_idx is not None:
            base_interact_mask = action_masks[:, interact_action_idx].clone()
            action_masks[:, interact_action_idx] = base_interact_mask & on_valid_affordance

        # Terminal agents lose all actions; this must run last so it overrides
        # everything above. Terminal conditions live in bars.yaml; the env's
        # `dones` flag is the single source of truth.
        if dones is not None:
            action_masks[dones] = False

        return action_masks
