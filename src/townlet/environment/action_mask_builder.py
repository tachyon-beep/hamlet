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
    from townlet.environment.vectorized_env import VectorizedHamletEnv
    from townlet.items import ItemActionHandler
    from townlet.substrate.base import SpatialSubstrate
    from townlet.world.affordance_layout import AffordanceLayout


class NoLegalActionError(ValueError):
    """A live world has no selectable action."""


def _gate_details(env: VectorizedHamletEnv, lane: int, key: str, slot: int | None) -> str:
    """Read bound state at the failed mask without calling a predicate or drawing again."""
    expression = env.level.level_expressions[key]
    origin = expression.origin
    state = []
    for symbol in sorted(expression.reads, key=lambda read: read.spelling):
        reading = env.vfs_registry.get(symbol.name, reader="engine")[lane]
        if slot is not None and symbol.own_row:
            reading = reading[slot]
        state.append(f"{symbol.spelling}={reading.tolist()}")
    return f"{key} {expression.ast.source_text} at {origin.location} ({origin.pointer}) {' '.join(state)}"


def exhausted_mask(env: VectorizedHamletEnv, masks: torch.Tensor, empty: torch.Tensor, *, phase: str, message: str) -> NoLegalActionError:
    """Attach private operator notes only to the exception. The observation and public error text stay unchanged."""
    error = NoLegalActionError(message)
    for lane in empty.nonzero().flatten().tolist():
        world = env.world_ids[lane]
        actor = None
        if env.runtime_registry is not None:
            actor = env.runtime_registry.get_snapshot_for_agent(lane).agent_id
        error.add_note(
            f"phase={phase} pack={env.config_pack_path} level={env.level_name} world={world} actor={actor} "
            f"episode={env.vfs_randomness.context.world_episode_seqs[lane]} tick={env.global_tick} mask={masks[lane].tolist()}"
        )
        for action in env.action_space.actions:
            if not action.enabled:
                reason = "disabled by level.enabled_actions"
            elif action.source == "custom" and action.id in env._action_predicates:
                reason = _gate_details(env, lane, f"actions:{action.name}:when", None)
            elif action.source == "item":
                reason = "no available item for this command"
            elif action.type == "movement":
                reason = f"movement blocked at {env.positions[lane].tolist()} delta={action.delta}"
            elif action.type == "interaction":
                reasons = []
                for name, position in env.affordance_layout.items():
                    on_target = env.substrate.is_on_position(env.positions, position)
                    if not bool(on_target[lane]):
                        reasons.append(f"{name} out of reach")
                    elif name in env._availability_predicates:
                        slot = env.affordance_slots[name]
                        key = f"levels/{env.level_name}/affordances:affordances[{slot}].available_when"
                        reasons.append(_gate_details(env, lane, key, slot))
                if not reasons:
                    reasons.append("no open target here")
                reason = ", ".join(reasons)
            else:
                reason = "masked without a declared exclusion"
            error.add_note(f"[{action.id}] {action.name} {reason}")
    return error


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
            item_handler: Object selection and predicates, or None.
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

        if item_handler is not None:
            item_handler.mask(self.action_ids, action_masks, dones)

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
        # everything above. The pack's `terminals` declare the conditions; the env's
        # `dones` flag is the single source of truth.
        if dones is not None:
            action_masks[dones] = False

        return action_masks
