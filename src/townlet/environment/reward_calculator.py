"""Evaluate the level's compiled reward program for :class:`VectorizedHamletEnv`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from townlet.vfs.namespace import Symbol, SymbolKind
from townlet.world.affordance_layout import AffordanceLayout
from townlet.world.expression.context import ExecutionContext, InteractionSlots
from townlet.world.expression.frame import Frame

if TYPE_CHECKING:
    from townlet.config.exploration_policy import IntrinsicTransitionContext
    from townlet.config.world_roster import WorldAcceptedEpisode
    from townlet.environment.vectorized_env import VectorizedHamletEnv
    from townlet.exploration.world_curiosity_state import CuriosityStepStamp
    from townlet.universe.compilers.rewards import CompiledRewards


class RewardCalculator:
    """Serve the compiled reward program its two evaluation points in the step.

    ``begin_step`` runs at the top of the step, over the committed entry state: it records
    which worlds are live on entry and, only when the program has potential terms, their
    potentials Phi(s). ``_apply_shaped_rewards`` runs at the step's reward point, over the
    successor, after the terminals have decided their winners.
    """

    def __init__(self, env: VectorizedHamletEnv) -> None:
        self._env = env
        self._frame = Frame(env.num_agents, ())
        self._columns = {meter.name: meter.index for meter in env.level.meter_metadata.meters}
        self.install(env.level.reward_program)
        self._active: torch.Tensor | None = None
        self._phi_entry: tuple[torch.Tensor, ...] | None = None

    def install(self, program: CompiledRewards) -> None:
        """Bind ``program`` to this env's worlds and resolve each of its reads' sources once."""
        self._runtime = program.bind(worlds=self._env.num_agents, device=self._env.device)
        # A meter read's column, or None for a registry variable.
        self._sources = {
            symbol: self._columns[symbol.name] if symbol.kind == SymbolKind.METER else None
            for symbol in self._runtime.reads | self._runtime.potential_reads
        }

    def begin_step(self, active_on_entry: torch.Tensor) -> None:
        self._active = active_on_entry
        self._phi_entry = None
        if self._runtime.has_potential:
            context = self._context(self._runtime.potential_reads, positions=self._runtime.potential_uses_positions, interactions=False)
            self._phi_entry = self._runtime.potential(context, active=active_on_entry)

    def _context(self, reads: frozenset[Symbol], *, positions: bool, interactions: bool) -> ExecutionContext:
        env = self._env
        frame = self._frame
        bound = {}
        for symbol in reads:
            column = self._sources[symbol]
            if column is not None:
                value = env.meters[:, column]
            else:
                value = env.vfs_registry.get(symbol.name, reader="engine")
            bound[symbol.spelling] = (symbol, frame.place(value, "world", symbol.element_rank))
        return ExecutionContext(
            frame,
            bound,
            env.device,
            env.positions.to(dtype=torch.float32) if positions else None,
            AffordanceLayout(env.affordance_positions.to(dtype=torch.float32), env.affordance_slots) if positions else None,
            None,
            None,
            None,
            substrate=env.substrate,
            meter_bounds=env._meter_bounds_by_name,
            interactions=(
                InteractionSlots(env._action_executor.completed_slot, env._action_executor.interacted_slot, env.affordance_slots, None)
                if interactions
                else None
            ),
        )

    def _calculate_shaped_rewards(
        self,
        *,
        active_on_entry: torch.Tensor,
        intrinsic_context: IntrinsicTransitionContext,
        intrinsic_stamp: CuriosityStepStamp,
        accepted: WorldAcceptedEpisode,
    ) -> torch.Tensor:
        """Reward the training transition with the curiosity runtime's intrinsic term."""
        env = self._env
        intrinsic_reward = env._exploration_runtime.reward(
            context=intrinsic_context,
            stamp=intrinsic_stamp,
            accepted=accepted,
            update_stats=True,
        )
        return self._apply_shaped_rewards(intrinsic_raw=intrinsic_reward.raw, runtime_intrinsic_scale=intrinsic_reward.scales)

    def _calculate_manual_rewards(self) -> torch.Tensor:
        env = self._env
        zero = torch.zeros(env.num_agents, dtype=env.meters.dtype, device=env.device)
        return self._apply_shaped_rewards(intrinsic_raw=zero, runtime_intrinsic_scale=zero.clone())

    def _apply_shaped_rewards(self, *, intrinsic_raw: torch.Tensor, runtime_intrinsic_scale: torch.Tensor) -> torch.Tensor:
        """Evaluate the program over the successor; the step's terminal winners are already decided."""
        env = self._env
        if self._active is None:
            raise RuntimeError("The reward point runs only inside a step that began at its entry state")
        runtime = self._runtime
        step = runtime.apply(
            self._context(runtime.reads, positions=runtime.uses_positions, interactions=True),
            draws=env._vfs_draws,
            winner=env._terminal_winner,
            active=self._active,
            phi_entry=self._phi_entry,
            intrinsic_raw=intrinsic_raw,
            runtime_intrinsic_scale=runtime_intrinsic_scale,
        )
        env.intrinsic_weights = step.intrinsic_weight
        env._last_reward_components = step.components
        return step.delivered
