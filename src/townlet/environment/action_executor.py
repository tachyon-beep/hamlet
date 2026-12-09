"""Action execution for :class:`VectorizedHamletEnv`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from townlet.environment.vectorized_env import VectorizedHamletEnv
    from townlet.vfs import VTCInteractionProgressResult


def clamp_rows(meters: torch.Tensor, rows: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """`meters` with only the `rows` agents' meters clamped to their declared bounds.

    The clamp rule (S1: the batch is independent worlds): a meter write made by an
    agent's own action (a movement or interaction cost, an interaction's effects) is
    clamped in that agent's row at once; every world's meters are clamped at
    `clamp_and_validate` each step. One world's action never clamps another world's
    meters, so the order in which a world's own writes meet its bounds never depends on
    what another world did.
    """
    clamped = torch.clamp(meters, low, high)
    return torch.where(rows.to(device=meters.device, dtype=torch.bool).unsqueeze(-1), clamped, meters)


class ActionExecutor:
    """Execute movement, custom, item, and affordance interaction actions."""

    def __init__(self, env: VectorizedHamletEnv) -> None:
        self._env = env
        # This step's interactions as one deployed-affordance slot per world, or -1 (S1):
        # `interacted_slot` is every successful interaction (an instant success or any
        # multi-tick progress tick), `completed_slot` the ones that completed (an instant
        # success or a multi-tick final tick). The expression functions `interacted()` and
        # `completed()` read them.
        self.interacted_slot = torch.full((env.num_agents,), -1, dtype=torch.long, device=env.device)
        self.completed_slot = torch.full((env.num_agents,), -1, dtype=torch.long, device=env.device)
        # This step's action per world where it acted (chosen, live on entry and legal at
        # entry), or -1. The expression function `acted()` reads it.
        self.acted_action = torch.full((env.num_agents,), -1, dtype=torch.long, device=env.device)

    def reset_interactions(self) -> None:
        """No interaction, and no action, at the episode's first instant."""
        self.interacted_slot = torch.full_like(self.interacted_slot, -1)
        self.completed_slot = torch.full_like(self.completed_slot, -1)
        self.acted_action = torch.full_like(self.acted_action, -1)

    def _execute_actions(self, actions: torch.Tensor) -> dict:
        """Execute directly from the current world state."""
        return self.execute(actions, availability=self._env._pre_action_availability(actions))

    def execute(self, actions: torch.Tensor, *, availability: Mapping[str, torch.Tensor] | None) -> dict:
        """Run both engine steps back to back, outside the phase schedule, with any
        availability snapshot taken before tick-scoped resets.

        ``step()`` runs them at their phases instead (``townlet.vfs.transition_graph``):
        ``move`` at the movement phase, ``interact`` at the interaction phase.
        """
        self.reset_interactions()
        self.move(actions)
        return self.interact(actions, availability=availability)

    def move(self, actions: torch.Tensor) -> None:
        """The movement engine step: movement and its costs, velocity, and item actions.

        The caller resets this step's interaction slots first (``reset_interactions``).
        """
        env = self._env
        custom_action_start_id = env.action_space.substrate_action_count
        # step() calls us before evaluating this transition's terminal conditions.
        # Capture entry eligibility: a live terminal-causing action executes once;
        # an already-completed row's action slot is transport only. Keep the actual
        # action vector intact for the separately active-masked VTC action phases.
        active_on_entry = torch.logical_not(env.dones)

        old_positions = env.positions.clone()

        substrate_mask = actions < custom_action_start_id
        active_substrate_mask = substrate_mask & active_on_entry
        if active_substrate_mask.any():
            movement_deltas = env._movement_deltas[actions[active_substrate_mask]]
            env.positions[active_substrate_mask] = env.substrate.apply_movement(env.positions[active_substrate_mask], movement_deltas)

        # Velocity is observable world state too, including on the final live step.
        velocity = env.substrate.egocentric_delta(old_positions, env.positions.unsqueeze(1)).squeeze(1)
        env._velocity = torch.where(active_on_entry.unsqueeze(-1), velocity, env._velocity)

        movement_actions = env._movement_deltas.ne(0).any(dim=1)
        movement_mask = torch.zeros(env.num_agents, dtype=torch.bool, device=env.device)
        if active_substrate_mask.any():
            movement_mask[active_substrate_mask] = movement_actions[actions[active_substrate_mask]]
        if movement_mask.any():
            movement_costs = torch.zeros(env.meter_count, device=env.device)
            for bar in env.bars_config.meters:
                idx = env.meter_name_to_index.get(bar.name)
                if idx is not None:
                    movement_costs[idx] = float(bar.depletion.move)

            env.meters[movement_mask] -= movement_costs.unsqueeze(0)
            env.meters = clamp_rows(env.meters, movement_mask, env.meter_bounds_min, env.meter_bounds_max)

        if env.item_handler is not None:
            current_ticks = env.step_counts.clone()
            try:
                get_action = env.action_space.get_action_by_name("GET")
            except ValueError:
                get_action = None

            if get_action is not None:
                get_action_id = get_action.id
                get_mask = (actions == get_action_id) & active_on_entry
                if get_mask.any():
                    for agent_idx in torch.where(get_mask)[0]:
                        env.item_handler.handle_get_action(
                            agent_idx=int(agent_idx.item()),
                            agent_position=env.positions[agent_idx],
                            current_tick=int(current_ticks[agent_idx].item()),
                            meters=env.meters,
                        )

            if env.item_inventory is not None:
                for slot_idx in range(env.item_inventory.max_items_per_agent):
                    use_action_name = f"USE_SLOT_{slot_idx}"
                    try:
                        use_action = env.action_space.get_action_by_name(use_action_name)
                    except ValueError:
                        use_action = None

                    if use_action is not None:
                        use_action_id = use_action.id
                        use_mask = (actions == use_action_id) & active_on_entry
                        if use_mask.any():
                            for agent_idx in torch.where(use_mask)[0]:
                                env.item_handler.handle_use_slot_action(
                                    agent_idx=int(agent_idx.item()),
                                    slot_idx=slot_idx,
                                    current_tick=int(current_ticks[agent_idx].item()),
                                    meters=env.meters,
                                )

                for slot_idx in range(env.item_inventory.max_items_per_agent):
                    drop_action_name = f"DROP_SLOT_{slot_idx}"
                    try:
                        drop_action = env.action_space.get_action_by_name(drop_action_name)
                    except ValueError:
                        drop_action = None

                    if drop_action is not None:
                        drop_action_id = drop_action.id
                        drop_mask = (actions == drop_action_id) & active_on_entry
                        if drop_mask.any():
                            for agent_idx in torch.where(drop_mask)[0]:
                                env.item_handler.handle_drop_slot_action(
                                    meters=env.meters,
                                    agent_idx=int(agent_idx.item()),
                                    slot_idx=slot_idx,
                                    agent_position=env.positions[agent_idx],
                                    current_tick=int(current_ticks[agent_idx].item()),
                                )

            for action_name in env.item_handler.custom_action_specs.keys():
                try:
                    action_id = env.action_space.get_action_by_name(action_name).id
                except ValueError:
                    continue
                action_mask = (actions == action_id) & active_on_entry
                if action_mask.any():
                    for agent_idx in torch.where(action_mask)[0]:
                        env.item_handler.handle_custom_action(
                            action_name=action_name,
                            agent_idx=int(agent_idx.item()),
                            agent_position=env.positions[agent_idx],
                            current_tick=int(current_ticks[agent_idx].item()),
                            meters=env.meters,
                        )

    def interact(self, actions: torch.Tensor, *, availability: Mapping[str, torch.Tensor] | None) -> dict:
        """The interaction engine step: INTERACT's base cost, then each co-located affordance
        resolves in declaration order, then multi-tick progress advances."""
        env = self._env
        substrate_mask = actions < env.action_space.substrate_action_count
        active_on_entry = torch.logical_not(env.dones)
        interact_action_idx = env.action_ids.get("INTERACT")

        successful_interactions = {}
        progress_advanced = False
        if interact_action_idx is not None:
            # Raw intent still dispatches interaction tracking, even if every
            # intending lane is done. Only entry-active intent can transact or pay.
            interact_intent = (actions == interact_action_idx) & substrate_mask
            interact_mask = interact_intent & active_on_entry
            if interact_intent.any():
                interaction_costs = torch.zeros(env.meter_count, device=env.device)
                for bar in env.bars_config.meters:
                    idx = env.meter_name_to_index.get(bar.name)
                    if idx is not None:
                        interaction_costs[idx] = float(bar.depletion.interact)

                env.meters[interact_mask] -= interaction_costs.unsqueeze(0)
                env.meters = clamp_rows(env.meters, interact_mask, env.meter_bounds_min, env.meter_bounds_max)

                if availability is None:
                    successful_interactions = env._handle_interactions(interact_mask)
                else:
                    successful_interactions = self._resolve_interactions(interact_mask, availability)
                progress_advanced = env.enable_temporal_mechanics and env.vtc_interaction_progress_program.has_multi_tick_affordances()

        if env.enable_temporal_mechanics and env.vtc_interaction_progress_program.has_multi_tick_affordances() and not progress_advanced:
            self._advance_vtc_interaction_progress({})

        return successful_interactions

    def _open_mask(self, name: str, availability: Mapping[str, torch.Tensor] | None) -> torch.Tensor:
        if availability is not None and name in availability:
            return availability[name]
        return self._env._affordance_open_mask(name)

    def _handle_interactions(self, interact_mask: torch.Tensor) -> dict:
        return self._resolve_interactions(interact_mask, None)

    def _resolve_interactions(self, interact_mask: torch.Tensor, availability: Mapping[str, torch.Tensor] | None) -> dict:
        """Handle INTERACT actions with multi-tick accumulation."""
        env = self._env
        if not env.enable_temporal_mechanics or not env.vtc_interaction_progress_program.has_multi_tick_affordances():
            return self._resolve_instant(interact_mask, availability)

        successful_interactions: dict[int, str] = {}
        multi_tick_interactions: dict[int, str] = {}
        interaction_agents_by_affordance: dict[str, list[int]] = {}

        layout = env.affordance_layout
        for affordance_name, affordance_pos in layout.items():
            at_affordance = (
                env.substrate.is_on_position(env.positions, affordance_pos) & interact_mask & self._open_mask(affordance_name, availability)
            )

            if not at_affordance.any():
                continue

            is_multi_tick = env.vtc_interaction_progress_program.contains_affordance(affordance_name)
            cost_mode = "per_tick" if is_multi_tick else "instant"
            # Gate on EVERY declared cost, not just money. The previous form read a
            # single hardcoded money meter, so an affordance declaring energy or mood
            # costs was affordable to an agent who could not pay them. Then the
            # affordance's `requires`, over the state as it stands now.
            at_affordance = at_affordance & env.affordance_engine.can_afford(affordance_name, env.meters, cost_mode=cost_mode)
            if at_affordance.any():
                at_affordance = env._affordance_requirement_mask(affordance_name, at_affordance)

            if not at_affordance.any():
                continue

            # Declaration order breaks ties between eligible co-located affordances.
            interact_mask = interact_mask & ~at_affordance
            slot = layout.slots[affordance_name]
            self.interacted_slot.masked_fill_(at_affordance, slot)
            if not is_multi_tick:
                self.completed_slot.masked_fill_(at_affordance, slot)
                agent_indices = torch.where(at_affordance)[0]
                for agent_idx in agent_indices:
                    successful_interactions[int(agent_idx.item())] = affordance_name
                env.meters = env.affordance_engine.apply_instant_interaction(
                    meters=env.meters,
                    affordance_name=affordance_name,
                    agent_mask=at_affordance,
                    current_tick=env.global_tick,
                )
                continue

            agent_indices = torch.where(at_affordance)[0]

            for agent_idx in agent_indices:
                agent_idx_int = int(agent_idx.item())
                successful_interactions[agent_idx_int] = affordance_name
                multi_tick_interactions[agent_idx_int] = affordance_name
                interaction_agents_by_affordance.setdefault(affordance_name, []).append(agent_idx_int)

        progress_result = self._advance_vtc_interaction_progress(multi_tick_interactions)
        # A multi-tick completion is the final tick of this step's own interaction.
        self.completed_slot = torch.where(progress_result.completion_mask, self.interacted_slot, self.completed_slot)

        for affordance_name, grouped_agent_indices in interaction_agents_by_affordance.items():
            agent_mask = torch.zeros(env.num_agents, dtype=torch.bool, device=env.device)
            agent_mask[torch.tensor(grouped_agent_indices, device=env.device, dtype=torch.long)] = True

            for ticks_done in torch.unique(progress_result.ticks_done[agent_mask]):
                if int(ticks_done.item()) <= 0:
                    continue
                tick_mask = agent_mask & (progress_result.ticks_done == ticks_done)
                completion_mask = tick_mask & progress_result.completion_mask
                env.meters = env.affordance_engine.apply_vtc_multi_tick_effects(
                    meters=env.meters,
                    affordance_name=affordance_name,
                    current_tick=int(ticks_done.item()) - 1,
                    agent_mask=tick_mask,
                    completion_mask=completion_mask,
                )

        return successful_interactions

    def _advance_vtc_interaction_progress(self, successful_interactions: dict[int, str]) -> VTCInteractionProgressResult:
        """Advance VTC-owned multi-tick progress and sync the environment state."""
        env = self._env
        result = env.vtc_interaction_progress_program.apply(
            interaction_affordances=successful_interactions,
            positions=env.positions,
            interaction_progress=env.interaction_progress,
            last_affordances=env.last_interaction_affordance,
            last_positions=env.last_interaction_position,
            active_mask=torch.logical_not(env.dones),
            device=env.device,
        )
        env.interaction_progress = result.interaction_progress
        env.last_interaction_affordance = result.last_affordances
        env.last_interaction_position = result.last_positions
        return result

    def _handle_instant_interactions(self, interact_mask: torch.Tensor) -> dict:
        return self._resolve_instant(interact_mask, None)

    def _resolve_instant(self, interact_mask: torch.Tensor, availability: Mapping[str, torch.Tensor] | None) -> dict:
        """Handle INTERACT action at affordances in instant mode."""
        env = self._env
        successful_interactions = {}

        layout = env.affordance_layout
        for affordance_name, affordance_pos in layout.items():
            at_affordance = (
                env.substrate.is_on_position(env.positions, affordance_pos) & interact_mask & self._open_mask(affordance_name, availability)
            )

            if not at_affordance.any():
                continue

            # Gate on EVERY declared cost. get_affordance_cost() returned only the
            # money component — and, despite its docstring promising a normalized
            # [0,1] value, returned the raw declared amount. Then the affordance's
            # `requires`, over the state as it stands now.
            at_affordance = at_affordance & env.affordance_engine.can_afford(affordance_name, env.meters, cost_mode="instant")
            if at_affordance.any():
                at_affordance = env._affordance_requirement_mask(affordance_name, at_affordance)

            if not at_affordance.any():
                continue

            interact_mask = interact_mask & ~at_affordance
            slot = layout.slots[affordance_name]
            self.interacted_slot.masked_fill_(at_affordance, slot)
            self.completed_slot.masked_fill_(at_affordance, slot)
            agent_indices = torch.where(at_affordance)[0]
            for agent_idx in agent_indices:
                successful_interactions[agent_idx.item()] = affordance_name

            env.meters = env.affordance_engine.apply_instant_interaction(
                meters=env.meters,
                affordance_name=affordance_name,
                agent_mask=at_affordance,
                current_tick=env.global_tick,
            )

        return successful_interactions
