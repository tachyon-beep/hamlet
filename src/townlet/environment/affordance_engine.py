"""
AffordanceEngine: Config-driven affordance interaction system.

This module processes affordance interactions using YAML configuration instead
of hardcoded logic.

Architecture:
- Load affordance configs at initialization
- Pre-build lookup maps and tensors for GPU performance
- Apply instant interactions (single-step effects)
- Apply multi-tick interactions (progressive effects)
- Handle operating hours and affordability checks

Teaching Value:
- Students can modify affordances by editing YAML, not Python
- Different affordance sets create different strategic environments
- Demonstrates data-driven game design

Status: Ready for integration with vectorized_env.py
"""

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch

from townlet.config.affordances_config import AffordanceParamConfig
from townlet.effects.executor import CommandExecutor, ExecutionContext
from townlet.effects.programs import CompiledAffordance
from townlet.environment.null_managers import NullItemManager
from townlet.substrate.base import SpatialSubstrate
from townlet.world.affordance_layout import AffordanceLayout

if TYPE_CHECKING:
    from townlet.effects.scheduler import Scheduler
    from townlet.effects.streams import CommandStreams
    from townlet.vfs.registry import VariableRegistry


class AffordanceEngine:
    """
    Config-driven affordance interaction processor.

    Handles instant and multi-tick affordance interactions based on YAML configuration.
    All operations are vectorized for GPU performance.
    """

    def __init__(
        self,
        affordance_config: tuple[AffordanceParamConfig, ...],
        num_agents: int,
        device: torch.device,
        vfs_registry: VariableRegistry,
        command_executor: CommandExecutor | None = None,  # NEW: Effects executor
        effect_manager: Any | None = None,  # NEW: EffectManager required for Effects commands
        item_manager: Any | None = None,  # NEW: ItemManager required for spawn_item
        *,
        streams: CommandStreams,
        scheduler: Scheduler,
        programs: Mapping[str, CompiledAffordance],
        agent_positions: Callable[[], torch.Tensor],
        affordance_layout: Callable[[], AffordanceLayout],
        substrate: SpatialSubstrate,
    ):
        """
        Initialize AffordanceEngine.

        Args:
            affordance_config: Tuple of affordances from compiled universe
            num_agents: Number of agents in parallel
            device: torch.device for GPU/CPU
            vfs_registry: The registry: the engine reads and writes meters (the agent state,
                with its declared bounds) and every other variable in it, in place
            programs: Lowered interaction programs keyed by affordance id
            command_executor: Effects command executor (optional)
            streams: The environment's per-world command streams, which affordance commands draw from
            scheduler: The environment's delayed-work scheduler, which affordance `delay` blocks join
            agent_positions: The env's agent positions, read when a command runs (after this
                step's movement)
            affordance_layout: The env's affordance layout, read when a command runs
            substrate: The level substrate, whose declared metric the position functions use
        """
        self.num_agents = num_agents
        self.agent_positions = agent_positions
        self.affordance_layout = affordance_layout
        self.substrate = substrate
        self.device = device

        invalid_affordance_types = sorted(
            {type(affordance).__name__ for affordance in affordance_config if not isinstance(affordance, AffordanceParamConfig)}
        )
        if invalid_affordance_types:
            raise TypeError("AffordanceEngine requires canonical AffordanceParamConfig entries; " f"received {invalid_affordance_types}.")
        self.affordances = affordance_config

        self.vfs_registry = vfs_registry
        self.command_executor = command_executor  # NEW
        self.effect_manager = effect_manager or NullEffectManager()
        self.streams = streams
        self.scheduler = scheduler
        self.item_manager = item_manager or NullItemManager()

        # Build lookup maps
        self._build_lookup_maps()

        self.compiled_affordances = programs

    def _build_lookup_maps(self) -> None:
        """
        Build efficient lookup maps for affordances.

        The affordance order is determined BY THE CONFIG FILE, not hardcoded.
        This makes the config the single source of truth.
        """
        # Map affordance name to index (order from config file)
        self.affordance_name_to_idx: dict[str, int] = {}
        self.affordance_map: dict[str, AffordanceParamConfig] = {}

        for idx, aff in enumerate(self.affordances):
            name = aff.name
            self.affordance_name_to_idx[name] = idx
            self.affordance_map[name] = aff

    def apply_instant_interaction(
        self,
        affordance_name: str,
        agent_mask: torch.Tensor,
        *,
        current_tick: int,
    ) -> None:
        """
        Apply instant affordance interaction to the registry's agent state, in place.

        The caller has resolved the interaction (``requires`` held for these agents); a
        cost is one of the affordance's commands.

        Args:
            affordance_name: Name of affordance (e.g., "Shower")
            agent_mask: [num_agents] bool mask of agents to apply to
            current_tick: Current global tick. REQUIRED and deliberately without a
                default — it seeds the effect command RNG and anchors the scheduler,
                so a missing value silently degrades to tick 0 with no error.

        Raises:
            ValueError: Unknown affordance or wrong interaction type.
        """
        affordance = self.affordance_map.get(affordance_name)
        if affordance is None:
            raise ValueError(f"Unknown affordance '{affordance_name}'. Known affordances: {sorted(self.affordance_map)}")

        if affordance.interaction_type != "instant":
            raise ValueError(
                f"Affordance '{affordance_name}' is {affordance.interaction_type}, "
                "not instant. Use apply_vtc_multi_tick_effects instead."
            )

        # Execute compiled Effects commands (on_start stage for instant affordances)
        self._execute_affordance_effects(affordance_name, "on_start", agent_mask, current_tick=current_tick)

        # The interaction's lists have run: commit the interacting worlds once.
        self.vfs_registry.commit_worlds(agent_mask)

    def apply_vtc_multi_tick_effects(
        self,
        *,
        affordance_name: str,
        current_tick: int,
        agent_mask: torch.Tensor,
        start_mask: torch.Tensor,
        completion_mask: torch.Tensor,
    ) -> None:
        """
        Apply VTC-selected multi-tick affordance effects for a single tick, to the
        registry's agent state in place.

        Args:
            affordance_name: Name of affordance (e.g., "Bed", "Job")
            current_tick: The world clock (``global_tick``), as every command list reads it;
                never the interaction's progress tick
            agent_mask: [num_agents] bool mask of agents to apply to
            start_mask: [num_agents] bool mask of agents starting or restarting the interaction
            completion_mask: [num_agents] bool mask of agents completed by the VTC rule
        """
        affordance = self.affordance_map.get(affordance_name)
        if affordance is None:
            return

        if affordance.interaction_type != "multi_tick":
            raise ValueError(
                f"Affordance '{affordance_name}' is {affordance.interaction_type}, "
                "not multi_tick. Use apply_instant_interaction instead."
            )

        if start_mask.shape != agent_mask.shape:
            raise ValueError(f"start_mask shape {tuple(start_mask.shape)} must match agent_mask shape {tuple(agent_mask.shape)}")
        if completion_mask.shape != agent_mask.shape:
            raise ValueError(f"completion_mask shape {tuple(completion_mask.shape)} must match agent_mask shape {tuple(agent_mask.shape)}")

        meters = self.vfs_registry.agent_state()
        agent_mask = agent_mask.to(device=meters.device, dtype=torch.bool)
        start_mask = start_mask.to(device=meters.device, dtype=torch.bool) & agent_mask
        completion_mask = completion_mask.to(device=meters.device, dtype=torch.bool) & agent_mask

        if self.compiled_affordances[affordance_name].on_start and start_mask.any():
            self._execute_affordance_effects(affordance_name, "on_start", start_mask, current_tick=current_tick)
        self._execute_affordance_effects(affordance_name, "per_tick", agent_mask, current_tick=current_tick)

        if completion_mask.any():
            self._execute_affordance_effects(affordance_name, "on_completion", completion_mask, current_tick=current_tick)

        # This tick's lists have run: commit the interacting worlds once.
        self.vfs_registry.commit_worlds(agent_mask)

    def get_affordance_action_map(self) -> dict[str, int]:
        """
        Get the mapping of affordance names to action indices.

        The environment should use this to build its action space,
        ensuring it's always in sync with the config file.

        Returns:
            Dict mapping affordance name to action index
            Example: {"Bed": 0, "Shower": 1, ...}
        """
        return self.affordance_name_to_idx.copy()

    def get_num_affordances(self) -> int:
        """Get the number of affordances defined in config."""
        return len(self.affordances)

    def get_duration_ticks(self, affordance_name: str) -> int:
        """
        Get the duration in ticks for a multi-tick affordance.

        Args:
            affordance_name: Name of affordance

        Returns:
            Number of duration ticks (1 for instant affordances)
        """
        affordance = self.affordance_map.get(affordance_name)
        if affordance is None:
            raise ValueError(f"Unknown affordance '{affordance_name}'. Known affordances: {sorted(self.affordance_map)}")
        if affordance.duration_ticks is None:
            return 1
        return int(affordance.duration_ticks)

    def _execute_affordance_effects(
        self,
        affordance_name: str,
        stage: str,
        agent_mask: torch.Tensor,
        current_tick: int,
    ) -> None:
        """Execute pre-compiled Effects commands for affordance lifecycle stage, in place.

        Args:
            affordance_name: Affordance name
            stage: Lifecycle stage (on_start, per_tick, on_completion, etc.)
            agent_mask: Boolean mask of agents interacting [batch]
        """
        if self.command_executor is None:
            return  # No Effects support

        if affordance_name not in self.compiled_affordances:
            return  # No compiled Effects

        compiled = self.compiled_affordances[affordance_name]
        commands = getattr(compiled, stage)

        if not commands:
            return  # No commands for this stage

        # Execute commands for each agent in mask
        for agent_idx in torch.where(agent_mask)[0]:
            context = ExecutionContext(
                vfs_registry=self.vfs_registry,
                self_index=None,  # Affordances don't have self yet
                target_index=agent_idx.item(),
                effect_manager=self.effect_manager,
                streams=self.streams,
                item_manager=self.item_manager,
                scheduler=self.scheduler,
                current_tick=current_tick,
                affordance_row=self.affordance_name_to_idx[affordance_name],
                agent_positions=self.agent_positions(),
                affordance_layout=self.affordance_layout(),
                substrate=self.substrate,
            )

            self.command_executor.execute_commands(commands, context)


class NullEffectManager:
    """Fallback EffectManager that raises on spawn when Effects are not configured."""

    def spawn_effect(self, *args: Any, **kwargs: Any) -> None:  # pragma: no cover - defensive only
        raise RuntimeError("EffectManager not configured; spawn_effect unavailable")
