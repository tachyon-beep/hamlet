"""Action execution for :class:`VectorizedHamletEnv`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from townlet.effects.context import ExecutionContext
from townlet.environment.null_managers import NullItemManager
from townlet.substrate.base import MoveRequestError

if TYPE_CHECKING:
    from townlet.environment.vectorized_env import VectorizedHamletEnv
    from townlet.items.action_handlers import ObjectSelection
    from townlet.vfs import VTCInteractionProgressResult
    from townlet.vfs.movement import MovementRunner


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
        self.interrupted_slot = torch.full_like(self.interacted_slot, -1)
        self.elapsed_ticks = torch.zeros_like(self.interacted_slot)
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
        self.interrupted_slot = torch.full_like(self.interacted_slot, -1)
        self.elapsed_ticks = torch.zeros_like(self.interacted_slot)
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
        self.record_actions(self._env._acted_on_entry(actions))
        self.move(actions, self.bind_objects(actions))
        return self.interact(actions, availability=availability)

    def record_actions(self, acted: torch.Tensor) -> None:
        """Keep where each world acted this step, and whether with a movement action.

        An illegal action does nothing, a cost included: only a world that acted moved.
        """
        self.acted_action = acted
        self.moved = (acted >= 0) & self._env._movement_actions[acted.clamp(min=0)]

    def bind_objects(self, actions: torch.Tensor) -> tuple[ObjectSelection, ...]:
        env = self._env
        if env.item_handler is None:
            return ()
        return env.item_handler.bind_actions(actions, env.action_ids, env.dones)

    def move(self, actions: torch.Tensor, selections: tuple[ObjectSelection, ...]) -> None:
        """The movement engine step: each agent's move, then item actions and custom actions'
        command lists.

        The caller resets this step's interaction slots first (``reset_interactions``) and records
        where each world acted (``record_actions``).
        """
        env = self._env
        # step() calls us before evaluating this transition's terminal conditions.
        # Capture entry eligibility: a live terminal-causing action executes once;
        # an already-completed row's action slot is transport only. Keep the actual
        # action vector intact for the separately active-masked VTC action phases.
        active_on_entry = torch.logical_not(env.dones)
        if env.movement_runner is not None:
            self._travel(env.movement_runner, actions, active_on_entry)

        # The worlds whose item or custom-action list runs this step: committed once, below.
        listed = torch.zeros_like(active_on_entry)
        if selections:
            handler = env.item_handler
            assert handler is not None
            ran = [choice.world for choice in selections if handler.execute_bound(choice, current_tick=env.global_tick)]
            listed[ran] = True

        if env._custom_action_lists:
            listed = listed | self._run_custom_action_lists()

        if env.item_handler is not None or env._custom_action_lists:
            # Every list has run: commit those worlds once (declared bounds, every scope).
            env.vfs_registry.commit_worlds(listed)

    def _travel(self, movement: MovementRunner, actions: torch.Tensor, live: torch.Tensor) -> None:
        """Decide every live agent's move, carry it out, then run what reacts to it.

        A failure leaves positions and the function's own writes as they were, so nothing of a move
        that cannot happen is ever read. The host reads one verdict from the substrate, and one for
        each result or write of a function that can be invalid.
        """
        env = self._env
        actions = torch.where(live, actions, 0)
        rows = live.unsqueeze(-1)
        asked = torch.where(rows, movement.vectors[actions], 0.0)
        decided, writes = asked, None
        if not movement.move.idle:
            decided, writes = movement.move.run(actions, live, (asked,), read=env._read_engine_value, context=env._movement_context)
        try:
            target, travelled = env.substrate.resolve_move(env.positions, decided)
        except MoveRequestError as error:
            names = movement.program.move.names
            chosen = actions[list(error.rows)].tolist()
            sites = tuple(
                f"function '{names[action]}' in world {env.world_ids[row]} at tick {env.global_tick}"
                for row, action in zip(error.rows, chosen, strict=True)
            )
            raise MoveRequestError(error.rows, error.values, error.reason, sites) from None
        if writes is not None:
            env._commit_movement_writes(writes)
        # A zero move can still respell a wrapped seam. An ended world keeps every bit.
        target = torch.where(rows, target, env.positions)
        # Velocity is observable world state too, including on the final live step.
        velocity = env.substrate.egocentric_delta(env.positions, target.unsqueeze(1)).squeeze(1)
        env._velocity = torch.where(rows, velocity, env._velocity)
        env.positions.copy_(target)
        if movement.observer is not None:
            movement.observer(actions, decided, travelled, live)
        if not movement.after_move.idle:
            _, writes = movement.after_move.run(
                actions, live, (asked, decided, travelled), read=env._read_engine_value, context=env._movement_context
            )
            env._commit_movement_writes(writes)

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
                progress_advanced = env.vtc_interaction_progress_program.has_multi_tick_affordances()

        if env.vtc_interaction_progress_program.has_multi_tick_affordances() and not progress_advanced:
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
        if not env.vtc_interaction_progress_program.has_multi_tick_affordances():
            return self._resolve_instant(interact_mask, availability)

        successful_interactions: dict[int, str] = {}
        multi_tick_interactions: dict[int, str] = {}
        multi_tick_slots: list[tuple[str, torch.Tensor, int]] = []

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
                self.elapsed_ticks.masked_fill_(at_affordance, 1)
                continue
            multi_tick_slots.append((affordance_name, at_affordance, slot))
            for index in at_affordance.nonzero().flatten().tolist():
                successful_interactions[index] = affordance_name
                multi_tick_interactions[index] = affordance_name

        progress_result = self._advance_vtc_interaction_progress(multi_tick_interactions)

        for name, agent_mask, _ in multi_tick_slots:
            env.affordance_engine.apply_vtc_multi_tick_effects(
                affordance_name=name,
                current_tick=env.global_tick,
                agent_mask=agent_mask,
                start_mask=agent_mask & (progress_result.ticks_done == 1),
                completion_mask=agent_mask & progress_result.completion_mask,
            )

        # Every multi-tick list has run and committed: count the interactions, and a completion
        # as the final tick of this step's own interaction.
        for _, at_affordance, slot in multi_tick_slots:
            self.interacted_slot.masked_fill_(at_affordance, slot)
        self.completed_slot = torch.where(progress_result.completion_mask, self.interacted_slot, self.completed_slot)
        self.elapsed_ticks = torch.where(progress_result.ticks_done > 0, progress_result.ticks_done, self.elapsed_ticks)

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
            self.elapsed_ticks.masked_fill_(at_affordance, 1)

        return successful_interactions
