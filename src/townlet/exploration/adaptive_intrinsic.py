"""Adaptive intrinsic exploration with variance-based annealing."""

from __future__ import annotations

import math
import re
import statistics
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

import torch

from townlet.config.terminals_config import TERMINAL_ID_PATTERN
from townlet.exploration.base import ExplorationStrategy
from townlet.exploration.rnd import PredictorServiceCounters, PredictorServiceReceipt, RNDExploration
from townlet.exploration.world_curiosity_state import ServiceClock, WorldRNGState
from townlet.training.state import BatchedAgentState


@dataclass
class _PreparedAdaptive:
    owner: object
    attributes: dict[str, Any]
    consumed: bool


@dataclass(frozen=True, slots=True)
class _MeasureWindow:
    mean: float
    variance: float
    gate_open: bool


def measure_window_reading(
    history: list[float],
    *,
    window: int,
    variance_threshold: float,
    target: float,
    better: Literal["higher", "lower"],
) -> _MeasureWindow | None:
    """Compute order-independent statistics from the exact ratios of the input floats."""
    if type(history) is not list or len(history) > window:
        raise ValueError("Adaptive history must be an owned list within the selected window")
    try:
        for value in history:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Adaptive measure history requires finite scalars")
        if len(history) < window:
            return None
        # A floating reduction can place an exactly equal mean one ULP past
        # the strict target, even for a window of zeros and ones.
        mean = float(statistics.mean(history))
        variance = float(statistics.variance(history))
    except OverflowError as error:
        raise ValueError("Adaptive history cannot be represented for variance computation") from error
    if not math.isfinite(variance) or not math.isfinite(mean):
        raise ValueError("Adaptive history variance/mean is nonfinite")
    if better == "higher":
        reached = mean > target
    else:
        reached = mean < target
    return _MeasureWindow(mean=mean, variance=variance, gate_open=variance < variance_threshold and reached)


def advance_measure_window(
    history: list[float],
    weight: float,
    sample: float,
    *,
    window: int,
    variance_threshold: float,
    target: float,
    better: Literal["higher", "lower"],
    decay_rate: float,
    min_weight: float,
) -> tuple[list[float], float]:
    """Advance a validated window by one eligible sample, without mutating its owner."""
    prospective = [*history, sample][-window:]
    reading = measure_window_reading(prospective, window=window, variance_threshold=variance_threshold, target=target, better=better)
    if reading is not None and reading.gate_open:
        weight = max(weight * decay_rate, min_weight)
    return prospective, weight


def validate_measure_weight(
    weight: float, reading: _MeasureWindow | None, *, initial_weight: float, min_weight: float, decay_rate: float
) -> None:
    """Validate a standalone or pre-completion weight against its own window."""
    if type(weight) not in (float, int) or not min_weight <= weight <= initial_weight:
        raise ValueError("Adaptive current weight is outside configured bounds")
    if reading is None and weight != initial_weight:
        raise ValueError("Adaptive weight must remain initial until the first full measure window")
    if reading is not None and reading.gate_open and weight > max(min_weight, initial_weight * decay_rate):
        raise ValueError("Adaptive weight does not reflect the open measure gate")


ADAPTIVE_STATE_SCHEMA = "adaptive-intrinsic-state-v6"


class AdaptiveIntrinsicExploration(ExplorationStrategy):
    """Anneal RND on stable, sufficiently good samples of a declared measure.

    The target and variance threshold are in the measure's units and squared
    units respectively. The selected direction determines which side of the
    target permits decay.
    """

    def __init__(
        self,
        *,
        obs_dim: int,
        embed_dim: int,
        rnd_learning_rate: float,
        rnd_training_batch_size: int,
        initial_intrinsic_weight: float,
        min_intrinsic_weight: float,
        variance_threshold: float,
        progress_measure: str,
        progress_better: Literal["higher", "lower"],
        target: float,
        measure_window: int,
        decay_rate: float,
        epsilon_start: float,
        epsilon_min: float,
        epsilon_decay: float,
        device: torch.device,
        rng: WorldRNGState | None,
        service_clock_unit: Literal["vector_tick", "world_eligible_admission"],
        cardinality: int,
    ):
        self.initial_intrinsic_weight = initial_intrinsic_weight
        self.current_intrinsic_weight = initial_intrinsic_weight
        self.min_intrinsic_weight = min_intrinsic_weight
        self.variance_threshold = variance_threshold
        self.progress_measure = progress_measure
        self.progress_better = progress_better
        self.target = target
        self.measure_window = measure_window
        self.decay_rate = decay_rate
        self.device = device
        self.measure_history: list[float] = []
        self._validate_config(self._config())
        self.rnd = RNDExploration(
            obs_dim=obs_dim,
            embed_dim=embed_dim,
            learning_rate=rnd_learning_rate,
            training_batch_size=rnd_training_batch_size,
            epsilon_start=epsilon_start,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
            device=device,
            rng=rng,
            service_clock_unit=service_clock_unit,
            cardinality=cardinality,
        )

    @staticmethod
    def _validate_config(config: dict[str, Any]) -> None:
        name = config["progress_measure"]
        if type(name) is not str or re.fullmatch(TERMINAL_ID_PATTERN, name) is None:
            raise ValueError("Adaptive progress_measure requires a declared measure name")
        if config["progress_better"] not in ("higher", "lower"):
            raise ValueError("Adaptive progress_better must be higher or lower")
        if type(config["measure_window"]) is not int or config["measure_window"] < 2:
            raise ValueError("Adaptive measure_window must be at least 2 for a sample variance")
        for key in ("initial_intrinsic_weight", "min_intrinsic_weight", "variance_threshold", "target", "decay_rate"):
            value = config[key]
            try:
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"Adaptive {key} must be a finite scalar")
            except OverflowError as error:
                raise ValueError(f"Adaptive {key} must be a finite scalar") from error
        if not 0 <= config["min_intrinsic_weight"] <= min(1, config["initial_intrinsic_weight"]):
            raise ValueError("Adaptive minimum weight must be in [0, 1] and no greater than the initial weight")
        if config["variance_threshold"] <= 0 or not 0 < config["decay_rate"] < 1:
            raise ValueError("Adaptive variance_threshold must be positive and decay_rate must be in (0, 1)")

    def _config(self) -> dict[str, Any]:
        return {
            "initial_intrinsic_weight": self.initial_intrinsic_weight,
            "min_intrinsic_weight": self.min_intrinsic_weight,
            "variance_threshold": self.variance_threshold,
            "progress_measure": self.progress_measure,
            "progress_better": self.progress_better,
            "target": self.target,
            "measure_window": self.measure_window,
            "decay_rate": self.decay_rate,
        }

    @property
    def service_clock_unit(self) -> Literal["vector_tick", "world_eligible_admission"]:
        return self.rnd.service_clock_unit

    def predictor_service_counters(self) -> PredictorServiceCounters:
        return self.rnd.predictor_service_counters()

    def admit_and_service_at(self, observations: torch.Tensor, *, clock: ServiceClock) -> PredictorServiceReceipt:
        return self.rnd.admit_and_service_at(observations, clock=clock)

    def admit_and_service(self, observations: torch.Tensor, *, vector_tick: int) -> PredictorServiceReceipt:
        return self.rnd.admit_and_service(observations, vector_tick=vector_tick)

    def select_actions(
        self,
        q_values: torch.Tensor,
        agent_states: BatchedAgentState,
        action_masks: torch.Tensor | None = None,
        *,
        draws: torch.Tensor,
    ) -> torch.Tensor:
        """Select actions using epsilon-greedy with action masking (delegates to RND).

        Args:
            q_values: Q-values for each action [batch, num_actions]
            agent_states: Current state (contains per-agent epsilons)
            action_masks: Optional action validity masks [batch, num_actions] bool

        Returns:
            actions: [batch] selected actions
        """
        return self.rnd.select_actions(q_values, agent_states, action_masks, draws=draws)

    def compute_intrinsic_rewards(
        self,
        observations: torch.Tensor,
        update_stats: bool = False,
    ) -> torch.Tensor:
        """Compute intrinsic rewards (normalized RND novelty).

        The curiosity bank returns the current scale alongside the raw novelty.
        The reward composer applies that scale once.

        Args:
            observations: [batch, obs_dim] state observations
            update_stats: If True, update running mean/std statistics (use during training rollouts)

        Returns:
            [batch] normalized intrinsic rewards (unweighted)
        """
        return self.rnd.compute_intrinsic_rewards(observations, update_stats=update_stats)

    def update(self, batch: dict[str, torch.Tensor]) -> None:
        """Update RND predictor network from experience batch.

        Args:
            batch: Experience batch with 'observations' key
        """
        self.rnd.update(batch)

    def update_on_episode_end(self, measure_value: float) -> None:
        """Observe one eligible world, publishing its history and weight together."""
        self.window_reading(self.measure_history)
        self.measure_history, self.current_intrinsic_weight = advance_measure_window(
            self.measure_history,
            self.current_intrinsic_weight,
            measure_value,
            window=self.measure_window,
            variance_threshold=self.variance_threshold,
            target=self.target,
            better=self.progress_better,
            decay_rate=self.decay_rate,
            min_weight=self.min_intrinsic_weight,
        )

    def window_reading(self, history: list[float]) -> _MeasureWindow | None:
        """Use the same statistics and strict decision for training, telemetry and restore."""
        return measure_window_reading(
            history,
            window=self.measure_window,
            variance_threshold=self.variance_threshold,
            target=self.target,
            better=self.progress_better,
        )

    def get_intrinsic_weight(self) -> float:
        """Get current intrinsic weight (for logging/visualization)."""
        return self.current_intrinsic_weight

    def decay_epsilon(self) -> None:
        """Decay epsilon (delegates to RND)."""
        self.rnd.decay_epsilon()

    def checkpoint_state(self) -> dict[str, Any]:
        """Current native snapshot with independent nested tensors and history."""
        return deepcopy(
            {
                "schema": ADAPTIVE_STATE_SCHEMA,
                "rnd_state": self.rnd.checkpoint_state(),
                **self._config(),
                "current_intrinsic_weight": self.current_intrinsic_weight,
                "measure_history": self.measure_history,
            }
        )

    def validate_state(self, state: dict[str, Any]) -> None:
        self.prepare_state(state)

    def with_restore_configuration(self, state: dict[str, Any]) -> AdaptiveIntrinsicExploration:
        """Configure independently owned nested Adam without installing learning."""
        try:
            owned = deepcopy(state)
            if type(owned) is not dict or owned.keys() != self.checkpoint_state().keys() or owned["schema"] != ADAPTIVE_STATE_SCHEMA:
                raise ValueError("Adaptive restore configuration requires complete current native state")
            candidate = deepcopy(self)
            candidate.rnd = self.rnd.with_restore_configuration(owned["rnd_state"])
            candidate.validate_state(owned)
            return candidate
        except (KeyError, TypeError, RuntimeError, AttributeError, OverflowError) as error:
            raise ValueError("Adaptive restore configuration is malformed") from error

    def prepare_state(self, state: dict[str, Any]) -> _PreparedAdaptive:
        """Validate all outer semantics before preparing nested learned state."""
        try:
            state = deepcopy(state)
            if not isinstance(state, dict) or state.keys() != self.checkpoint_state().keys() or state["schema"] != ADAPTIVE_STATE_SCHEMA:
                raise ValueError("Adaptive requires complete current native state")
            config = {name: state[name] for name in self._config()}
            self._validate_config(config)
            if config != self._config():
                raise ValueError("Adaptive checkpoint configuration differs from destination")
            weight = state["current_intrinsic_weight"]
            validate_measure_weight(
                weight,
                self.window_reading(state["measure_history"]),
                initial_weight=self.initial_intrinsic_weight,
                min_weight=self.min_intrinsic_weight,
                decay_rate=self.decay_rate,
            )
            candidate = deepcopy(self)
            candidate.rnd.load_state(state["rnd_state"])
            candidate.current_intrinsic_weight = weight
            candidate.measure_history = state["measure_history"]
            return _PreparedAdaptive(self, candidate.__dict__, False)
        except (KeyError, TypeError, RuntimeError, AttributeError, OverflowError) as error:
            raise ValueError("Adaptive checkpoint is malformed") from error

    def prepare_learning_reset(self, *, fresh: AdaptiveIntrinsicExploration) -> _PreparedAdaptive:
        """Reset owned adaptive learning while retaining the inner service lifetime."""
        if type(fresh) is not AdaptiveIntrinsicExploration or fresh is self:
            raise ValueError("Adaptive reset requires a distinct actual adaptive factory candidate")
        self.validate_state(self.checkpoint_state())
        fresh.validate_state(fresh.checkpoint_state())
        if self._config() != fresh._config() or self.device != fresh.device:
            raise ValueError("Adaptive reset candidate differs from retained authored configuration")
        if fresh.measure_history or fresh.current_intrinsic_weight != fresh.initial_intrinsic_weight:
            raise ValueError("Adaptive reset candidate must have fresh history and initial weight")
        prepared_rnd = self.rnd.prepare_learning_reset(fresh=fresh.rnd)
        candidate = deepcopy(self)
        # The nested handle is bound to the old inner owner. Its already-owned
        # attributes become the off-side inner candidate without touching live state.
        candidate.rnd.__dict__ = prepared_rnd.attributes
        prepared_rnd.consumed = True
        candidate.measure_history = []
        candidate.current_intrinsic_weight = self.initial_intrinsic_weight
        return _PreparedAdaptive(self, candidate.__dict__, False)

    def install_state(self, prepared: _PreparedAdaptive) -> None:
        if type(prepared) is not _PreparedAdaptive or prepared.owner is not self or prepared.consumed:
            raise ValueError("Adaptive prepared state belongs to another destination or was consumed")
        prepared.consumed = True
        self.__dict__ = prepared.attributes

    def load_state(self, state: dict[str, Any]) -> None:
        self.install_state(self.prepare_state(state))
