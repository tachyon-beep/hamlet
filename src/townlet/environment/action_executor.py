"""Action execution for :class:`VectorizedHamletEnv`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from townlet.effects.context import ExecutionContext
from townlet.environment.null_managers import NullItemManager

if TYPE_CHECKING:
    from townlet.environment.vectorized_env import VectorizedHamletEnv
    from townlet.vfs import VTCInteractionProgressResult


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
        # Where a world acted (as `acted_action`) with a movement action this step, whether or
        # not the move changed its position. The expression function `acted_movement()` reads it.
        self.moved = torch.zeros((env.num_agents,), dtype=torch.bool, device=env.device)

    def reset_interactions(self) -> None:
        """No interaction, and no action, at the episode's first instant."""
        self.interacted_slot = torch.full_like(self.interacted_slot, -1)
        self.completed_slot = torch.full_like(self.completed_slot, -1)
        self.acted_action = torch.full_like(self.acted_action, -1)
        self.moved = torch.zeros_like(self.moved)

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
        if self._env._custom_action_lists:
            # Only a custom action's list reads the verdict here: no phase runs outside the schedule.
            self.acted_action = self._env._acted_on_entry(actions)
        self.move(actions)
        return self.interact(actions, availability=availability)

    def move(self, actions: torch.Tensor) -> None:
        """The movement engine step: movement and its costs, velocity, item actions and custom
        actions' command lists.

        The caller resets this step's interaction slots first (``reset_interactions``) and records
        where each world acted (``acted_action``).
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

        # The worlds whose item or custom-action list runs this step: committed once, below.
        listed = torch.zeros_like(active_on_entry)
        if env.item_handler is not None:
            try:
                get_action = env.action_space.get_action_by_name("GET")
            except ValueError:
                get_action = None

            if get_action is not None:
                get_action_id = get_action.id
                get_mask = (actions == get_action_id) & active_on_entry
                listed = listed | get_mask
                if get_mask.any():
                    for agent_idx in torch.where(get_mask)[0]:
                        env.item_handler.handle_get_action(
                            agent_idx=int(agent_idx.item()),
                            agent_position=env.positions[agent_idx],
                            current_tick=env.global_tick,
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
                        listed = listed | use_mask
                        if use_mask.any():
                            for agent_idx in torch.where(use_mask)[0]:
                                env.item_handler.handle_use_slot_action(
                                    agent_idx=int(agent_idx.item()),
                                    slot_idx=slot_idx,
                                    current_tick=env.global_tick,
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
                        listed = listed | drop_mask
                        if drop_mask.any():
                            for agent_idx in torch.where(drop_mask)[0]:
                                env.item_handler.handle_drop_slot_action(
                                    agent_idx=int(agent_idx.item()),
                                    slot_idx=slot_idx,
                                    agent_position=env.positions[agent_idx],
                                    current_tick=env.global_tick,
                                )

            for action_name in env.item_handler.custom_action_specs.keys():
                try:
                    action_id = env.action_space.get_action_by_name(action_name).id
                except ValueError:
                    continue
                action_mask = (actions == action_id) & active_on_entry
                listed = listed | action_mask
                if action_mask.any():
                    for agent_idx in torch.where(action_mask)[0]:
                        env.item_handler.handle_custom_action(
                            action_name=action_name,
                            agent_idx=int(agent_idx.item()),
                            agent_position=env.positions[agent_idx],
                            current_tick=env.global_tick,
                        )

        if env._custom_action_lists:
            listed = listed | self._run_custom_action_lists()

        if env.item_handler is not None or env._custom_action_lists:
            # Every list has run: commit those worlds once (declared bounds, every scope).
            env.vfs_registry.commit_worlds(listed)

    def _run_custom_action_lists(self) -> torch.Tensor:
        """Run each custom action's command list in the worlds where it acted; those worlds.

        The command executor runs one world per call, so the worlds are read to the host once
        per action, and the tick once per step.
        """
        env = self._env
        ran = torch.zeros_like(self.acted_action, dtype=torch.bool)
        for action_id, commands in env._custom_action_lists:
            acted = self.acted_action == action_id
            ran = ran | acted
            worlds = torch.nonzero(acted).flatten().tolist()
            if not worlds:
                continue
            for world in worlds:
                context = ExecutionContext(
                    vfs_registry=env.vfs_registry,
                    self_index=None,
                    target_index=world,
                    effect_manager=env.effect_manager,
                    streams=env.command_streams,
                    item_manager=env.item_manager or NullItemManager(),
                    scheduler=env.delayed_commands.scheduler,
                    current_tick=env.global_tick,
                    agent_positions=env.positions,
                    affordance_layout=env.affordance_layout,
                    substrate=env.substrate,
                )
                env.command_executor.execute_commands(commands, context)
        return ran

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
        multi_tick_slots: list[tuple[torch.Tensor, int]] = []

        layout = env.affordance_layout
        for affordance_name, affordance_pos in layout.items():
            at_affordance = (
                env.substrate.is_on_position(env.positions, affordance_pos) & interact_mask & self._open_mask(affordance_name, availability)
            )

            if not at_affordance.any():
                continue

            is_multi_tick = env.vtc_interaction_progress_program.contains_affordance(affordance_name)
            # The affordance's `requires`, over the state as it stands now, is the only gate.
            at_affordance = env._affordance_requirement_mask(affordance_name, at_affordance)

            if not at_affordance.any():
                continue

            # Declaration order breaks ties between eligible co-located affordances.
            interact_mask = interact_mask & ~at_affordance
            slot = layout.slots[affordance_name]
            if not is_multi_tick:
                agent_indices = torch.where(at_affordance)[0]
                for agent_idx in agent_indices:
                    successful_interactions[int(agent_idx.item())] = affordance_name
                env.affordance_engine.apply_instant_interaction(
                    affordance_name=affordance_name,
                    agent_mask=at_affordance,
                    current_tick=env.global_tick,
                )
                # The interaction's list has run and committed: count it.
                self.interacted_slot.masked_fill_(at_affordance, slot)
                self.completed_slot.masked_fill_(at_affordance, slot)
                continue
            multi_tick_slots.append((at_affordance, slot))

            agent_indices = torch.where(at_affordance)[0]

            for agent_idx in agent_indices:
                agent_idx_int = int(agent_idx.item())
                successful_interactions[agent_idx_int] = affordance_name
                multi_tick_interactions[agent_idx_int] = affordance_name
                interaction_agents_by_affordance.setdefault(affordance_name, []).append(agent_idx_int)

        progress_result = self._advance_vtc_interaction_progress(multi_tick_interactions)

        for affordance_name, grouped_agent_indices in interaction_agents_by_affordance.items():
            agent_mask = torch.zeros(env.num_agents, dtype=torch.bool, device=env.device)
            agent_mask[torch.tensor(grouped_agent_indices, device=env.device, dtype=torch.long)] = True

            for ticks_done in torch.unique(progress_result.ticks_done[agent_mask]):
                if int(ticks_done.item()) <= 0:
                    continue
                tick_mask = agent_mask & (progress_result.ticks_done == ticks_done)
                completion_mask = tick_mask & progress_result.completion_mask
                env.affordance_engine.apply_vtc_multi_tick_effects(
                    affordance_name=affordance_name,
                    current_tick=env.global_tick,
                    agent_mask=tick_mask,
                    completion_mask=completion_mask,
                )

        # Every multi-tick list has run and committed: count the interactions, and a completion
        # as the final tick of this step's own interaction.
        for at_affordance, slot in multi_tick_slots:
            self.interacted_slot.masked_fill_(at_affordance, slot)
        self.completed_slot = torch.where(progress_result.completion_mask, self.interacted_slot, self.completed_slot)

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

            # The affordance's `requires`, over the state as it stands now, is the only gate.
            at_affordance = env._affordance_requirement_mask(affordance_name, at_affordance)

            if not at_affordance.any():
                continue

            interact_mask = interact_mask & ~at_affordance
            slot = layout.slots[affordance_name]
            agent_indices = torch.where(at_affordance)[0]
            for agent_idx in agent_indices:
                successful_interactions[agent_idx.item()] = affordance_name

            env.affordance_engine.apply_instant_interaction(
                affordance_name=affordance_name,
                agent_mask=at_affordance,
                current_tick=env.global_tick,
            )
            # The interaction's list has run and committed: count it.
            self.interacted_slot.masked_fill_(at_affordance, slot)
            self.completed_slot.masked_fill_(at_affordance, slot)

        return successful_interactions
