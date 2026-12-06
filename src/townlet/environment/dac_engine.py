"""DACEngine — drive/reward backend.

The DACEngine compiles a level's ``drive.yaml`` (a
:class:`~townlet.config.drive_as_code.DriveAsCodeConfig`) into GPU-native
computation functions for per-step reward calculation. It is invoked by
``VTCRewardProgram`` as the ``reward_backend`` parameter, not directly by the
environment, so "DAC" here is a historical name for what is now simply the
project's drive/reward backend. The runtime entry point is
:meth:`DACEngine.calculate_rewards`.

Design:
- All operations vectorized across agents (batch dimension)
- Modifier evaluation uses torch.where for range lookups
- VFS integration via runtime registry with reader="engine"
- Intrinsic weight modulation for crisis suppression

Formula:
    total_reward = compose(extrinsic + (intrinsic * runtime_intrinsic_scale * effective_intrinsic_weight) + shaping)

``compose`` is the drive's ``composition`` block: tanh when ``normalize``, then the ``clip`` interval.

Where:
    effective_intrinsic_weight = base_weight * modifier1 * modifier2 * ...
"""

from collections.abc import Callable

import torch

from townlet.config.drive_as_code import DriveAsCodeConfig
from townlet.environment.reward_ledger import NonFiniteRewardError
from townlet.vfs.registry import VariableRegistry


class DACEngine:
    """Drive/reward backend compiled from a ``drive.yaml`` specification.

    Historically referred to as the "Drive As Code engine"; in the current
    runtime it is the only reward backend, invoked through
    ``VTCRewardProgram(reward_backend=DACEngine)``. The name is preserved
    to keep checkpoint provenance (``drive_hash``) and call-site greppability
    stable; a rename is deferred (see milestone hamlet-22ffae178f).

    Example:
        >>> engine = DACEngine(
        ...     dac_config=dac_config,
        ...     vfs_registry=vfs_registry,
        ...     device=torch.device("cpu"),
        ...     num_agents=4,
        ...     bar_index_map=bar_index_map,
        ...     level_name=level_name,
        ... )
        >>> total_rewards, intrinsic_weights, components = engine.calculate_rewards(
        ...     step_counts=step_counts,
        ...     dones=dones,
        ...     meters=meters,
        ...     intrinsic_raw=intrinsic_raw,
        ...     runtime_intrinsic_scale=runtime_intrinsic_scale,
        ... )
    """

    def __init__(
        self,
        dac_config: DriveAsCodeConfig,
        vfs_registry: VariableRegistry,
        device: torch.device,
        num_agents: int,
        bar_index_map: dict[str, int],
        *,
        level_name: str,
    ):
        """Initialize DAC engine.

        Args:
            dac_config: Parsed ``drive.yaml`` for the level being compiled.
            vfs_registry: VFS runtime registry for variable access
            device: PyTorch device (cpu or cuda)
            num_agents: Number of agents in population
            level_name: Compiled level owning this drive, used in reward diagnostics
            bar_index_map: Mapping from bar ID to meters tensor index (from universe metadata)
        """
        self.dac_config = dac_config
        self.vfs_registry = vfs_registry
        self.device = device
        self.num_agents = num_agents
        self.bar_index_map = bar_index_map
        self.level_name = level_name
        self.vfs_reader = "engine"  # DAC reads as engine, not agent

        # Compile modifiers into lookup tables
        self.modifiers = self._compile_modifiers()

        # Compile extrinsic strategy
        self.extrinsic_fn = self._compile_extrinsic()

        # Compile shaping bonuses
        self.shaping_fns = self._compile_shaping()

    def _compile_modifiers(self) -> dict[str, Callable]:
        """Compile modifiers into efficient lookup functions.

        Uses torch.where for GPU-optimized range evaluation.
        Modifiers return multipliers that can be chained together.

        Returns:
            Dictionary mapping modifier name to evaluation function
        """
        compiled: dict[str, Callable] = {}

        for mod_name, mod_config in self.dac_config.modifiers.items():

            def create_modifier_fn(config) -> Callable:
                # Pre-compute range boundaries and multipliers as tensors
                ranges = sorted(config.ranges, key=lambda r: r.min)

                def evaluate_modifier(meters: torch.Tensor) -> torch.Tensor:
                    """Evaluate modifier for all agents."""
                    bar_name = getattr(config, "bar", None)
                    var_name = getattr(config, "variable", None)

                    if bar_name:
                        bar_idx = self._get_bar_index(bar_name)
                        source_value = meters[:, bar_idx]
                    elif var_name:
                        try:
                            source_value = self.vfs_registry.get(var_name, reader=self.vfs_reader)
                        except KeyError:
                            available = list(self.vfs_registry.variables.keys())
                            raise KeyError(
                                f"VFS variable '{var_name}' referenced in modifier '{mod_name}' "
                                f"but not found in registry. Available: {available}"
                            ) from None
                    else:
                        raise ValueError(
                            f"Modifier {mod_name!r} has neither `bar` nor `variable` source. "
                            "drive.yaml modifiers must declare one or the other."
                        )

                    # The ranges are contiguous over [0, 1] (ModifierConfig), so each one's lower
                    # bound decides: a value below the lowest range takes the lowest range's
                    # multiplier, a value above the top range the top's.
                    multiplier = torch.full_like(source_value, ranges[0].multiplier, dtype=torch.float32)
                    for r in ranges[1:]:
                        multiplier = torch.where(source_value >= r.min, r.multiplier, multiplier)

                    return multiplier

                return evaluate_modifier

            compiled[mod_name] = create_modifier_fn(mod_config)

        return compiled

    def _compile_extrinsic(self) -> Callable:
        """Compile extrinsic strategy into computation function.

        Each strategy contributes its own formula; the listed modifiers and the done mask
        apply to every strategy the same way.

        Returns:
            Function that computes extrinsic rewards [num_agents]
        """
        strategy = self.dac_config.extrinsic
        formula = self._extrinsic_formula()
        modifier_fns = [self.modifiers[name] for name in strategy.apply_modifiers]

        def compute_extrinsic(meters: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
            reward = formula(meters).to(device=self.device, dtype=torch.float32)
            for modifier_fn in modifier_fns:
                reward = reward * modifier_fn(meters)
            # Dead agents get 0.0
            return torch.where(dones, torch.zeros_like(reward), reward)

        return compute_extrinsic

    def _extrinsic_formula(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """The strategy's own formula over normalized meters, before modifiers and the done mask."""
        strategy = self.dac_config.extrinsic

        def constant(value: float) -> torch.Tensor:
            return torch.full((self.num_agents,), value, device=self.device, dtype=torch.float32)

        if strategy.type == "multiplicative":

            def multiplicative(meters: torch.Tensor) -> torch.Tensor:
                reward = constant(strategy.base)
                for bar in strategy.bars:
                    reward = reward * meters[:, self._get_bar_index(bar)]
                return reward

            return multiplicative

        if strategy.type == "constant_base_with_shaped_bonus":

            def constant_base(meters: torch.Tensor) -> torch.Tensor:
                reward = constant(strategy.base_reward)
                for bar_bonus in strategy.bar_bonuses:
                    reward = reward + bar_bonus.scale * (meters[:, self._get_bar_index(bar_bonus.bar)] - bar_bonus.center)
                for variable_bonus in strategy.variable_bonuses:
                    reward = reward + variable_bonus.weight * self.vfs_registry.get(variable_bonus.variable, reader=self.vfs_reader)
                return reward

            return constant_base

        if strategy.type == "additive_unweighted":

            def additive(meters: torch.Tensor) -> torch.Tensor:
                reward = constant(strategy.base)
                for bar in strategy.bars:
                    reward = reward + meters[:, self._get_bar_index(bar)]
                return reward

            return additive

        if strategy.type == "weighted_sum":

            def weighted_sum(meters: torch.Tensor) -> torch.Tensor:
                reward = constant(strategy.base)
                for term in strategy.bar_bonuses:
                    reward = reward + term.scale * meters[:, self._get_bar_index(term.bar)]
                return reward

            return weighted_sum

        if strategy.type == "polynomial":

            def polynomial(meters: torch.Tensor) -> torch.Tensor:
                reward = constant(strategy.base)
                for term in strategy.bar_bonuses:
                    # CRIT-01: Clamp to non-negative to prevent NaN from negative^fractional
                    bar_value = torch.clamp(meters[:, self._get_bar_index(term.bar)], min=0.0)
                    reward = reward + term.scale * torch.pow(bar_value, term.center)
                return reward

            return polynomial

        if strategy.type == "threshold_based":

            def threshold_based(meters: torch.Tensor) -> torch.Tensor:
                reward = constant(strategy.base)
                for term in strategy.bar_bonuses:
                    reward = reward + torch.where(meters[:, self._get_bar_index(term.bar)] >= term.center, term.scale, 0.0)
                return reward

            return threshold_based

        if strategy.type == "aggregation":

            def aggregation(meters: torch.Tensor) -> torch.Tensor:
                bar_values = torch.stack([meters[:, self._get_bar_index(bar)] for bar in strategy.bars], dim=1)
                return constant(strategy.base) + torch.min(bar_values, dim=1).values

            return aggregation

        if strategy.type == "vfs_variable":

            def vfs_variable(meters: torch.Tensor) -> torch.Tensor:
                return self.vfs_registry.get(strategy.variable, reader=self.vfs_reader)

            return vfs_variable

        raise ValueError(f"Unsupported extrinsic strategy: {strategy.type!r}")

    def _compile_shaping(self) -> list[Callable]:
        """Compile shaping bonuses into computation functions.

        Returns:
            List of shaping bonus functions
        """
        shaping_fns = []

        for bonus_config in self.dac_config.shaping:
            if bonus_config.type == "approach_reward":
                # Use closure factory to capture config correctly
                def create_approach_reward_fn(config):
                    target_affordance = config.target_affordance
                    weight = config.weight
                    max_distance = config.max_distance

                    def compute_approach_reward(**kwargs) -> torch.Tensor:
                        """Compute approach reward bonus for all agents."""
                        # The compiler refuses an approach target the level does not deploy,
                        # so the target always has a position here.
                        agent_positions = kwargs["agent_positions"]
                        target_pos = kwargs["affordance_layout"][target_affordance]

                        distances = kwargs["substrate"].compute_distance(agent_positions, target_pos)

                        # Compute bonus: weight * (1.0 - distance / max_distance), clamped to [0, weight]
                        bonus = weight * (1.0 - distances / max_distance)
                        bonus = torch.clamp(bonus, min=0.0, max=weight)

                        return bonus

                    return compute_approach_reward

                shaping_fns.append(create_approach_reward_fn(bonus_config))

            elif bonus_config.type == "completion_bonus":
                # Use closure factory to capture config correctly
                def create_completion_bonus_fn(config):
                    weight = config.weight
                    target_affordance = config.affordance

                    def compute_completion_bonus(**kwargs) -> torch.Tensor:
                        """Compute completion bonus for all agents."""
                        completed = kwargs["completed_interactions"]
                        return torch.tensor(
                            [weight if completed.get(lane) == target_affordance else 0.0 for lane in range(self.num_agents)],
                            device=self.device,
                            dtype=torch.float32,
                        )

                    return compute_completion_bonus

                shaping_fns.append(create_completion_bonus_fn(bonus_config))

            elif bonus_config.type == "efficiency_bonus":
                # Use closure factory to capture config correctly
                def create_efficiency_bonus_fn(config):
                    weight = config.weight
                    bar_id = config.bar
                    threshold = config.threshold

                    def compute_efficiency_bonus(**kwargs) -> torch.Tensor:
                        """Compute efficiency bonus for all agents."""
                        # Extract kwargs
                        meters = kwargs.get("meters")

                        # Null check for missing kwarg
                        if meters is None:
                            return torch.zeros(self.num_agents, device=self.device)

                        # Get bar index
                        bar_idx = self._get_bar_index(bar_id)

                        # Get bar values
                        bar_values = meters[:, bar_idx]

                        # Bonus if bar >= threshold
                        above_threshold = bar_values >= threshold
                        bonus = torch.where(above_threshold, weight, 0.0)

                        return bonus

                    return compute_efficiency_bonus

                shaping_fns.append(create_efficiency_bonus_fn(bonus_config))

            elif bonus_config.type == "state_achievement":
                # Use closure factory to capture config correctly
                def create_state_achievement_fn(config):
                    weight = config.weight
                    conditions = config.conditions

                    def compute_state_achievement(**kwargs) -> torch.Tensor:
                        """Compute state achievement bonus for all agents."""
                        # Extract kwargs
                        meters = kwargs.get("meters")

                        # Null check for missing kwarg
                        if meters is None:
                            return torch.zeros(self.num_agents, device=self.device)

                        # Start with all agents meeting all conditions
                        all_conditions_met = torch.ones(self.num_agents, device=self.device, dtype=torch.bool)

                        # Check each condition
                        for condition in conditions:
                            # Get bar index
                            bar_idx = self._get_bar_index(condition.bar)

                            # Get bar values
                            bar_values = meters[:, bar_idx]

                            # Check if condition met
                            condition_met = bar_values >= condition.min_value

                            # Use logical AND to accumulate conditions
                            all_conditions_met = all_conditions_met & condition_met

                        # Convert boolean mask to bonus
                        bonus = torch.where(all_conditions_met, weight, 0.0)

                        return bonus

                    return compute_state_achievement

                shaping_fns.append(create_state_achievement_fn(bonus_config))

            elif bonus_config.type == "streak_bonus":
                # Use closure factory to capture config correctly
                def create_streak_bonus_fn(config):
                    weight = config.weight
                    target_affordance = config.affordance
                    min_streak = config.min_streak

                    def compute_streak_bonus(**kwargs) -> torch.Tensor:
                        """Compute streak bonus for all agents."""
                        # Extract kwargs
                        affordance_streak = kwargs.get("affordance_streak")

                        # Null check for missing kwarg
                        if affordance_streak is None:
                            return torch.zeros(self.num_agents, device=self.device)

                        # Check if target affordance exists in streak dict
                        if target_affordance not in affordance_streak:
                            return torch.zeros(self.num_agents, device=self.device)

                        # Get streak counts for target affordance
                        streak_counts = affordance_streak[target_affordance]

                        # Bonus if streak >= min_streak
                        meets_threshold = streak_counts >= min_streak
                        bonus = torch.where(meets_threshold, weight, 0.0)

                        return bonus

                    return compute_streak_bonus

                shaping_fns.append(create_streak_bonus_fn(bonus_config))

            elif bonus_config.type == "diversity_bonus":
                # Use closure factory to capture config correctly
                def create_diversity_bonus_fn(config):
                    weight = config.weight
                    min_unique = config.min_unique_affordances

                    def compute_diversity_bonus(**kwargs) -> torch.Tensor:
                        """Compute diversity bonus for all agents."""
                        # Extract kwargs
                        unique_affordances_used = kwargs.get("unique_affordances_used")

                        # Null check for missing kwarg
                        if unique_affordances_used is None:
                            return torch.zeros(self.num_agents, device=self.device)

                        # Bonus if unique_affordances_used >= min_unique
                        meets_threshold = unique_affordances_used >= min_unique
                        bonus = torch.where(meets_threshold, weight, 0.0)

                        return bonus

                    return compute_diversity_bonus

                shaping_fns.append(create_diversity_bonus_fn(bonus_config))

            elif bonus_config.type == "timing_bonus":
                # Use closure factory to capture config correctly
                def create_timing_bonus_fn(config):
                    weight = config.weight
                    time_ranges = config.time_ranges

                    def compute_timing_bonus(**kwargs) -> torch.Tensor:
                        """Compute timing bonus for all agents."""
                        # The compiler refuses a timing bonus on a level without a clock,
                        # so the hour is always supplied here.
                        current_hour = kwargs["current_hour"]
                        last_action_affordance = kwargs["last_action_affordance"]

                        # Initialize bonus to zeros
                        bonus = torch.zeros(self.num_agents, device=self.device)

                        # Check each time range
                        for time_range in time_ranges:
                            # Check if current_hour is in range
                            # Handle wrap-around (e.g., 22-6 means 22,23,0,1,2,3,4,5,6)
                            if time_range.start_hour <= time_range.end_hour:
                                # Normal range (e.g., 12-13)
                                in_time_window = (current_hour >= time_range.start_hour) & (current_hour <= time_range.end_hour)
                            else:
                                # Wrap-around range (e.g., 22-6)
                                in_time_window = (current_hour >= time_range.start_hour) | (current_hour <= time_range.end_hour)

                            # Check if last action matches affordance (string comparison, can't fully vectorize)
                            affordance_matches = torch.tensor(
                                [1.0 if aff == time_range.affordance else 0.0 for aff in last_action_affordance],
                                device=self.device,
                                dtype=torch.float32,
                            )

                            # Both conditions must be met
                            matches = in_time_window.float() * affordance_matches

                            # Add bonus for this time range
                            bonus = bonus + (matches * weight * time_range.multiplier)

                        return bonus

                    return compute_timing_bonus

                shaping_fns.append(create_timing_bonus_fn(bonus_config))

            elif bonus_config.type == "economic_efficiency":
                # Use closure factory to capture config correctly
                def create_economic_efficiency_fn(config):
                    weight = config.weight
                    money_bar_id = config.money_bar
                    min_balance = config.min_balance

                    def compute_economic_efficiency(**kwargs) -> torch.Tensor:
                        """Compute economic efficiency bonus for all agents."""
                        # Extract kwargs
                        meters = kwargs.get("meters")

                        # Null check for missing kwarg
                        if meters is None:
                            return torch.zeros(self.num_agents, device=self.device)

                        # Get money bar index
                        bar_idx = self._get_bar_index(money_bar_id)

                        # Get money bar values
                        money_values = meters[:, bar_idx]

                        # Bonus if money >= min_balance
                        above_threshold = money_values >= min_balance
                        bonus = torch.where(above_threshold, weight, 0.0)

                        return bonus

                    return compute_economic_efficiency

                shaping_fns.append(create_economic_efficiency_fn(bonus_config))

            elif bonus_config.type == "balance_bonus":
                # Use closure factory to capture config correctly
                def create_balance_bonus_fn(config):
                    weight = config.weight
                    bar_ids = config.bars
                    max_imbalance = config.max_imbalance

                    def compute_balance_bonus(**kwargs) -> torch.Tensor:
                        """Compute balance bonus for all agents."""
                        # Extract kwargs
                        meters = kwargs.get("meters")

                        # Null check for missing kwarg
                        if meters is None:
                            return torch.zeros(self.num_agents, device=self.device)

                        # Get bar indices
                        bar_indices = [self._get_bar_index(bar_id) for bar_id in bar_ids]

                        # Stack bar values: [num_agents, num_bars]
                        bar_values = torch.stack([meters[:, bar_idx] for bar_idx in bar_indices], dim=1)

                        # Compute imbalance: max - min across bars for each agent
                        imbalance = bar_values.max(dim=1).values - bar_values.min(dim=1).values

                        # Bonus if imbalance <= max_imbalance
                        bonus = torch.where(imbalance <= max_imbalance, weight, 0.0)

                        return bonus

                    return compute_balance_bonus

                shaping_fns.append(create_balance_bonus_fn(bonus_config))

            elif bonus_config.type == "crisis_avoidance":
                # Use closure factory to capture config correctly
                def create_crisis_avoidance_fn(config):
                    weight = config.weight
                    bar_id = config.bar
                    crisis_threshold = config.crisis_threshold

                    def compute_crisis_avoidance(**kwargs) -> torch.Tensor:
                        """Compute crisis avoidance bonus for all agents."""
                        # Extract kwargs
                        meters = kwargs.get("meters")

                        # Null check for missing kwarg
                        if meters is None:
                            return torch.zeros(self.num_agents, device=self.device)

                        # Get bar index
                        bar_idx = self._get_bar_index(bar_id)

                        # Get bar values
                        bar_values = meters[:, bar_idx]

                        # Bonus if bar > crisis_threshold (strictly above, not at)
                        above_crisis = bar_values > crisis_threshold
                        bonus = torch.where(above_crisis, weight, 0.0)

                        return bonus

                    return compute_crisis_avoidance

                shaping_fns.append(create_crisis_avoidance_fn(bonus_config))

            elif bonus_config.type == "vfs_variable":
                # Use closure factory to capture config correctly
                def create_vfs_variable_fn(config):
                    weight = config.weight
                    variable = config.variable

                    def compute_vfs_variable(**kwargs) -> torch.Tensor:
                        """Compute VFS variable bonus for all agents."""
                        # Read variable from VFS registry (no kwargs needed)
                        # NOTE: VFS registry raises KeyError if variable not found
                        # This is intentional - we don't return zeros like other bonuses
                        variable_value = self.vfs_registry.get(variable, reader=self.vfs_reader)

                        # Bonus: weight * variable_value
                        # Supports negative bonuses (weight or variable can be negative)
                        bonus: torch.Tensor = weight * variable_value

                        return bonus

                    return compute_vfs_variable

                shaping_fns.append(create_vfs_variable_fn(bonus_config))

        return shaping_fns

    def _get_bar_index(self, bar_id: str) -> int:
        """Get meter index from universe metadata.

        Args:
            bar_id: Bar identifier (e.g., "energy", "health")

        Returns:
            Index into the meters tensor

        Raises:
            KeyError: If bar_id not found in metadata
        """
        if bar_id not in self.bar_index_map:
            raise KeyError(f"Bar '{bar_id}' not found in universe metadata. " f"Available bars: {list(self.bar_index_map.keys())}")
        return self.bar_index_map[bar_id]

    def calculate_rewards(
        self,
        step_counts: torch.Tensor,
        dones: torch.Tensor,
        meters: torch.Tensor,
        intrinsic_raw: torch.Tensor,
        *,
        runtime_intrinsic_scale: torch.Tensor,
        terminal_reward: torch.Tensor,
        terminal_fired: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Calculate total rewards with DAC.

        Composes: extrinsic + (provider raw × runtime scale × drive base × modifiers) + shaping

        Args:
            step_counts: [num_agents] current step count
            dones: [num_agents] agent death flags
            meters: [num_agents, meter_count] normalized meter values
            intrinsic_raw: [num_agents] raw intrinsic curiosity values
            runtime_intrinsic_scale: [num_agents] finite nonnegative float32 runtime factors on the engine device
            **kwargs: Additional context (positions, affordance states, etc.)
                - agent_positions: torch.Tensor (num_agents, ndims)
                - affordance_layout: AffordanceLayout
                - last_action_affordance: list[str | None]
                - affordance_streak: dict[str, torch.Tensor]
                - unique_affordances_used: torch.Tensor
                - current_hour: torch.Tensor

        Returns:
            total_rewards: [num_agents] final rewards
            intrinsic_weights: [num_agents] authored modifier product, excluding runtime scale and drive base
            components: reward terms plus owned provider raw and runtime scale provenance;
                intrinsic_raw retains raw × drive base before modifiers, runtime scale and done masking

        Raises:
            RuntimeError: If input tensors are on different device than DACEngine
            TypeError: If runtime_intrinsic_scale is not a float32 tensor
            ValueError: If runtime_intrinsic_scale is invalid or the reward ledger contains non-finite values
        """

        if not isinstance(runtime_intrinsic_scale, torch.Tensor):
            raise TypeError("runtime_intrinsic_scale must be a torch.Tensor")
        if runtime_intrinsic_scale.shape != (self.num_agents,):
            raise ValueError(f"runtime_intrinsic_scale must have shape ({self.num_agents},), got {tuple(runtime_intrinsic_scale.shape)}")
        if runtime_intrinsic_scale.dtype != torch.float32:
            raise TypeError("runtime_intrinsic_scale must have dtype torch.float32")

        # Validate device consistency (ENV-007)
        # Compare device types robustly - cuda:0 == cuda (default device)
        def _same_device(a: torch.device, b: torch.device) -> bool:
            """Check if two devices are the same, handling cuda vs cuda:0."""
            if a.type != b.type:
                return False
            if a.type == "cuda":
                # cuda (no index) means device 0, same as cuda:0
                a_idx = a.index if a.index is not None else 0
                b_idx = b.index if b.index is not None else 0
                return a_idx == b_idx
            return True

        if not _same_device(meters.device, self.device):
            raise RuntimeError(
                f"Meters tensor on {meters.device} but DACEngine on {self.device}. " f"Ensure all tensors are on the same device."
            )
        if not _same_device(intrinsic_raw.device, self.device):
            raise RuntimeError(
                f"Intrinsic tensor on {intrinsic_raw.device} but DACEngine on {self.device}. " f"Ensure all tensors are on the same device."
            )
        if not _same_device(dones.device, self.device):
            raise RuntimeError(
                f"Dones tensor on {dones.device} but DACEngine on {self.device}. " f"Ensure all tensors are on the same device."
            )
        if not _same_device(runtime_intrinsic_scale.device, self.device):
            raise RuntimeError(f"runtime_intrinsic_scale on {runtime_intrinsic_scale.device} but DACEngine on {self.device}")
        # 1. Compute extrinsic reward
        extrinsic = self.extrinsic_fn(meters=meters, dones=dones)

        # 2. Compute intrinsic reward with modifiers
        intrinsic_raw_copy = intrinsic_raw.clone()
        runtime_scale = runtime_intrinsic_scale.clone()

        # Apply the runtime factor exactly once, independently of the authored drive base.
        intrinsic_weight = torch.ones(self.num_agents, device=self.device)
        selected = self.dac_config.intrinsic
        if selected.strategy == "none":
            intrinsic = torch.zeros_like(intrinsic_raw_copy)
        else:
            intrinsic = intrinsic_raw_copy * runtime_scale * selected.base_weight
            for modifier_name in selected.apply_modifiers:
                intrinsic_weight = intrinsic_weight * self.modifiers[modifier_name](meters)
            intrinsic = intrinsic * intrinsic_weight

        # Dead agents get 0.0 intrinsic
        intrinsic = torch.where(dones, torch.zeros_like(intrinsic), intrinsic)

        # 3. Compute shaping bonuses
        shaping_total = torch.zeros(self.num_agents, device=self.device)
        for shaping_fn in self.shaping_fns:
            bonus = shaping_fn(meters=meters, dones=dones, **kwargs)
            shaping_total += bonus

        # Dead agents get 0.0 shaping
        shaping_total = torch.where(dones, torch.zeros_like(shaping_total), shaping_total)

        # 4. Compose total reward: sum, then the authored composition (normalize, then clip).
        # The ordinary reward is zero on done lanes. Only the current terminal payment bypasses composition.
        component_sum = extrinsic + intrinsic + shaping_total
        total_reward = component_sum
        composition = self.dac_config.composition
        if composition.normalize:
            total_reward = torch.tanh(total_reward)
        if composition.clip is not None:
            total_reward = torch.clamp(total_reward, min=composition.clip.min, max=composition.clip.max)
        total_reward = torch.where(dones, terminal_reward, total_reward)
        extrinsic = torch.where(terminal_fired, terminal_reward, extrinsic)

        # 5. Build components dict for logging
        # intrinsic_raw: before modifier application (base_weight applied, not modifiers)
        # intrinsic: runtime-scaled, drive-weighted and terminal-masked contribution
        intrinsic_raw_weighted = (
            torch.zeros_like(intrinsic_raw_copy) if selected.strategy == "none" else intrinsic_raw_copy * selected.base_weight
        )

        # Account from the individual contributors, not the rounded float32 sum
        # used by the policy. Keep the subtraction and its consumers in float64.
        extrinsic_ledger, intrinsic_ledger, shaping_ledger = extrinsic.double(), intrinsic.double(), shaping_total.double()
        rows = torch.stack((total_reward, extrinsic_ledger, intrinsic_ledger, shaping_ledger), dim=1)
        residual = total_reward.double() - (extrinsic_ledger + intrinsic_ledger + shaping_ledger)
        finite = torch.isfinite(rows).all(dim=1) & torch.isfinite(residual) & torch.isfinite(intrinsic_raw) & torch.isfinite(runtime_scale)
        # Reuse the runtime-scale validation's host check. Inspect lane values only on refusal.
        if bool((~finite | (runtime_scale < 0)).any()):
            invalid = (~finite).nonzero().flatten()
            if invalid.numel():
                lane = int(invalid[0])
                delivered, e, i, s = rows[lane].tolist()
                raise NonFiniteRewardError(
                    f"Level {self.level_name!r} drive {self.dac_config.extrinsic.type!r} lane {lane}: "
                    f"non-finite reward ledger (delivered={delivered!r}, extrinsic={e!r}, intrinsic={i!r}, shaping={s!r}, "
                    f"provider_raw={float(intrinsic_raw[lane])!r}, runtime_intrinsic_scale={float(runtime_scale[lane])!r})"
                )
            raise ValueError("runtime_intrinsic_scale must contain only finite nonnegative values")
        components = {
            "extrinsic": extrinsic_ledger,
            "intrinsic": intrinsic_ledger,
            "intrinsic_raw": intrinsic_raw_weighted,  # Before modifiers, after base_weight
            "provider_intrinsic_raw": intrinsic_raw_copy,
            "runtime_intrinsic_scale": runtime_scale,
            "shaping": shaping_ledger,
            # Includes the rounding of the delivered reward as well as normalize/clip.
            "composition": residual,
        }
        return total_reward, intrinsic_weight, components
