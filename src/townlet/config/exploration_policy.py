"""Authored exploration policy and the current delegated runtime boundary.

The explorer uses learner behaviour and declared curiosity, without choosing presets.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, fields, replace
from functools import wraps
from threading import RLock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast

import torch
from torch import Tensor

from townlet.config.intrinsic_config import INTRINSIC_CONFIG_ADAPTER, CuriosityScope, IntrinsicStrategyConfig
from townlet.config.learner_config import EpsilonGreedyConfig

if TYPE_CHECKING:
    from townlet.config.world_roster import WorldAcceptedEpisode
    from townlet.exploration.epsilon_greedy import EpsilonGreedyExploration
    from townlet.exploration.parent_custody import RestoreInstallationOutcome, RuntimeParentCustody
    from townlet.exploration.world_curiosity_state import CuriosityStepStamp

Strategy = Literal["none", "rnd", "adaptive_rnd", "count_based", "icm"]
STRATEGIES = ("none", "rnd", "adaptive_rnd", "count_based", "icm")
EXPLORATION_RUNTIME_SCHEMA = "exploration-runtime-state-v3"
EXPLORATION_RUNTIME_DIAGNOSTIC_SCHEMA = "exploration-runtime-diagnostic-v3"
EXPLORATION_RUNTIME_FAILURE_SCHEMA = "exploration-runtime-failure-diagnostic-v3"


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("exploration authoring mappings require string keys")
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise ValueError(f"exploration authoring requires portable values, got {type(value).__name__}")


def _portable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_portable(item) for item in value]
    return value


def _identity(value: Any) -> str:
    return hashlib.sha256(json.dumps(_portable(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


@dataclass(frozen=True)
class ResolvedExplorationPolicy:
    """Executable epsilon schedule and the selected learner's immutable declaration."""

    epsilon_start: float
    epsilon_end: float
    epsilon_decay: float
    progress_measure: str | None
    progress_better: Literal["higher", "lower"] | None
    authored_parameters: Mapping[str, Any]
    predictor_cardinality: int | None

    def __post_init__(self) -> None:
        for name in ("epsilon_start", "epsilon_end", "epsilon_decay"):
            _number(getattr(self, name), name, False, 0.0)
        if self.epsilon_end > self.epsilon_start or self.epsilon_start > 1 or not 0 < self.epsilon_decay < 1:
            raise ValueError("invalid exploration epsilon schedule")
        if not isinstance(self.authored_parameters, Mapping) or set(self.authored_parameters) != {"learner_intrinsic"}:
            raise ValueError("authored_parameters requires exactly the learner intrinsic declaration")
        intrinsic = INTRINSIC_CONFIG_ADAPTER.validate_python(_portable(self.authored_parameters["learner_intrinsic"]))
        object.__setattr__(self, "authored_parameters", _freeze({"learner_intrinsic": intrinsic.model_dump()}))
        if self.progress_measure is None:
            if self.progress_better is not None or self.strategy == "adaptive_rnd":
                raise ValueError("adaptive_rnd and progress direction require a progress_measure")
        elif not isinstance(self.progress_measure, str) or not self.progress_measure or self.progress_better not in ("higher", "lower"):
            raise ValueError("Progress requires a measure name and an explicit direction")
        if self.strategy in ("rnd", "adaptive_rnd", "icm"):
            _number(self.predictor_cardinality, "predictor_cardinality", True, 1)
            if self.curiosity_scope == "per_world" and self.predictor_cardinality != 1:
                raise ValueError("private predictors require cardinality one")
        elif self.predictor_cardinality is not None:
            raise ValueError("predictor cardinality requires a neural curiosity provider")

    @property
    def _intrinsic(self) -> Mapping[str, Any]:
        return cast(Mapping[str, Any], self.authored_parameters["learner_intrinsic"])

    @property
    def strategy(self) -> Strategy:
        return cast(Strategy, self._intrinsic["strategy"])

    @property
    def curiosity_scope(self) -> CuriosityScope:
        return "shared" if self.strategy == "none" else cast(CuriosityScope, self._intrinsic["scope"])

    @property
    def service_clock_unit(self) -> Literal["vector_tick", "world_eligible_admission"]:
        return "world_eligible_admission" if self.curiosity_scope == "per_world" else "vector_tick"

    @property
    def scope_guarantee(self) -> Literal["shared_population_state", "world_id_owned_state"]:
        return "world_id_owned_state" if self.curiosity_scope == "per_world" else "shared_population_state"

    @property
    def reward_observation_phase(self) -> Literal["successor_postphysics"]:
        return "successor_postphysics"

    @property
    def predictor_observation_phase(self) -> Literal["eligible_predecessor"]:
        return "eligible_predecessor"

    @property
    def predictor_input_kind(self) -> Literal["observation", "transition"]:
        return "transition" if self.strategy == "icm" else "observation"

    @property
    def provider_parameters(self) -> Mapping[str, Any]:
        if self.strategy == "rnd":
            return cast(Mapping[str, Any], self._intrinsic["rnd_config"])
        if self.strategy == "adaptive_rnd":
            return MappingProxyType({**self._intrinsic["rnd_config"], **self._intrinsic["adaptive_config"]})
        if self.strategy == "icm":
            return cast(Mapping[str, Any], self._intrinsic["icm_config"])
        if self.strategy == "count_based":
            return cast(Mapping[str, Any], self._intrinsic["count_config"])
        return MappingProxyType({})

    @property
    def predictor_batch_size(self) -> int:
        return cast(int, self.provider_parameters["predictor_batch_size"])

    @property
    def initial_intrinsic_weight(self) -> float:
        return 0.0 if self.strategy == "none" else self._intrinsic["initial_weight"]

    @property
    def intrinsic_base_weight(self) -> float:
        return 0.0 if self.strategy == "none" else self._intrinsic["base_weight"]

    @property
    def min_intrinsic_weight(self) -> float:
        return cast(float, self.provider_parameters["min_weight"])

    @property
    def max_pending_rows(self) -> int:
        cardinality = self.predictor_cardinality
        if cardinality is None:
            raise ValueError("selected provider has no predictor service")
        return max(2 * cardinality, self.predictor_batch_size)

    @property
    def policy_identity(self) -> str:
        """Hash executable values without authoring metadata or inactive progress settings."""
        payload = self.to_dict()
        if self.strategy != "adaptive_rnd":
            del payload["progress_measure"], payload["progress_better"]
        return _identity({"schema": "exploration-policy-v4", **payload})

    def ownership_telemetry(self) -> dict[str, str]:
        return {
            "curiosity_scope": self.curiosity_scope,
            "service_clock_unit": self.service_clock_unit,
            "scope_guarantee": self.scope_guarantee,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay": self.epsilon_decay,
            "progress_measure": self.progress_measure,
            "progress_better": self.progress_better,
            "authored_parameters": _portable(self.authored_parameters),
            "predictor_cardinality": self.predictor_cardinality,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ResolvedExplorationPolicy:
        if not isinstance(payload, Mapping) or set(payload) != {field.name for field in fields(cls)}:
            raise ValueError("exploration policy requires the complete current field set")
        return cls(**dict(payload))


@dataclass(frozen=True, init=False)
class IntrinsicTransitionContext:
    """Owned detached transition snapshot. Tensor access returns independent copies."""

    _predecessor: Tensor
    _actions: Tensor
    _successor: Tensor
    _active_on_entry: Tensor
    vector_tick: int

    def __init__(self, *, predecessor: Tensor, actions: Tensor, successor: Tensor, active_on_entry: Tensor, vector_tick: int):
        if predecessor.ndim != 2 or successor.shape != predecessor.shape:
            raise ValueError("transition predecessor/successor shape must be [N,D]")
        rows = predecessor.shape[0]
        if actions.shape != (rows,) or active_on_entry.shape != (rows,):
            raise ValueError("transition actions/active_on_entry shape must be [N]")
        if actions.dtype != torch.long or active_on_entry.dtype != torch.bool:
            raise ValueError("transition actions must be int64 and active_on_entry bool")
        if not predecessor.is_floating_point() or successor.dtype != predecessor.dtype:
            raise ValueError("transition observations require matching floating dtypes")
        if any(item.device != predecessor.device for item in (actions, successor, active_on_entry)):
            raise ValueError("transition tensors must share a device")
        if not torch.isfinite(predecessor).all() or not torch.isfinite(successor).all():
            raise ValueError("transition observations must be finite")
        _number(vector_tick, "vector_tick", True, 0)
        for name, value in (
            ("predecessor", predecessor),
            ("actions", actions),
            ("successor", successor),
            ("active_on_entry", active_on_entry),
        ):
            object.__setattr__(self, f"_{name}", value.detach().clone())
        object.__setattr__(self, "vector_tick", vector_tick)

    @property
    def predecessor(self) -> Tensor:
        return self._predecessor.clone()

    @property
    def actions(self) -> Tensor:
        return self._actions.clone()

    @property
    def successor(self) -> Tensor:
        return self._successor.clone()

    @property
    def active_on_entry(self) -> Tensor:
        return self._active_on_entry.clone()


@dataclass(frozen=True)
class IntrinsicStepHandoff:
    """One genuine reward event delivered unchanged to its population service owner."""

    context: IntrinsicTransitionContext
    stamp: CuriosityStepStamp
    accepted: WorldAcceptedEpisode

    def __post_init__(self) -> None:
        from townlet.config.world_roster import WorldAcceptedEpisode
        from townlet.exploration.world_curiosity_state import CuriosityStepStamp

        if not isinstance(self.context, IntrinsicTransitionContext):
            raise TypeError("handoff requires an actual transition context")
        if type(self.stamp) is not CuriosityStepStamp or type(self.accepted) is not WorldAcceptedEpisode:
            raise TypeError("handoff requires actual stamp and accepted token objects")


@dataclass(frozen=True)
class ExplorationServiceReceipt:
    provider: str
    admitted_rows: int
    consumed_rows: int
    dropped_rows: int
    pending_rows: int
    optimizer_updates: int
    mandatory_service_updates: int
    last_loss: float
    # Sums over this call's updates of host losses each update already read (telemetry only):
    # the objective, and ICM's unweighted inverse cross-entropy and forward error.
    loss_sum: float
    inverse_loss_sum: float
    forward_loss_sum: float

    def __post_init__(self) -> None:
        if self.provider not in STRATEGIES:
            raise ValueError("invalid exploration receipt provider")
        for name in ("admitted_rows", "consumed_rows", "dropped_rows", "pending_rows", "optimizer_updates", "mandatory_service_updates"):
            _number(getattr(self, name), name, True, 0)
        for name in ("last_loss", "loss_sum", "inverse_loss_sum", "forward_loss_sum"):
            _number(getattr(self, name), name, False, 0)
        if self.mandatory_service_updates > self.optimizer_updates:
            raise ValueError("mandatory_service_updates exceeds optimizer_updates")


def _number(value: Any, location: str, integer: bool, minimum: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{location}: expected finite numeric value")
    if integer and not isinstance(value, int):
        raise ValueError(f"{location}: expected integer")
    if value < minimum:
        raise ValueError(f"{location}: must be >= {minimum}")


def resolve_exploration_policy(
    learner_intrinsic: IntrinsicStrategyConfig,
    *,
    behaviour: EpsilonGreedyConfig,
    worlds: int,
    progress_measure: str | None,
    progress_better: Literal["higher", "lower"] | None,
) -> ResolvedExplorationPolicy:
    """Project learner curiosity with learner behaviour and world geometry."""
    cardinality = None
    if learner_intrinsic.strategy in ("rnd", "adaptive_rnd", "icm"):
        cardinality = 1
        if learner_intrinsic.scope == "shared":
            cardinality = worlds
    return ResolvedExplorationPolicy(
        epsilon_start=behaviour.start,
        epsilon_end=behaviour.end,
        epsilon_decay=behaviour.decay,
        progress_measure=progress_measure,
        progress_better=progress_better,
        authored_parameters={"learner_intrinsic": learner_intrinsic.model_dump()},
        predictor_cardinality=cardinality,
    )


def _runtime_require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _runtime_keys(value: Any, names: tuple[str, ...], location: str) -> None:
    _runtime_require(isinstance(value, Mapping) and set(value) == set(names), f"{location}: exact current fields required")


def _runtime_operation(method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    def invoke(self: ExplorationRuntime, *args: Any, **kwargs: Any) -> Any:
        from townlet.exploration.parent_custody import (
            _begin_installation,
            _finish_installation,
            _incorporate_bank_result,
            _runtime_call,
        )
        from townlet.exploration.rng_custody import process_rng_domain

        cell = publication = None
        try:
            # Only restore calls have pre-admission bookkeeping. Ordinary calls
            # resolve their retained scope and wait inside the normal domain gate.
            if method.__name__ == "install_restore" or self._world_restore_context is not None:
                with process_rng_domain()._installation_metadata(), self._lock:
                    if method.__name__ == "install_restore":
                        prepared = kwargs.get("prepared")
                        if type(prepared) is PreparedExplorationRestore:
                            publication = self._restores.get(prepared)
                        if publication is not None:
                            cell = _begin_installation(publication.outcome, self)
                    overlay = self._world_restore_context
                    if overlay is not None:
                        permitted: tuple[str, ...]
                        if overlay[1].operation == "prepare":
                            permitted = ("prepare_restore",)
                        else:
                            permitted = ("install_restore",)
                        _runtime_require(
                            not self._world_restore_used and method.__name__ in permitted, "restore overlay permits one selected call"
                        )
                        self._world_restore_used = True
            with _runtime_call(self, method.__name__):
                if self._operation_active:
                    raise RuntimeError("reentrant runtime operation")
                if self._completion_preflight_active and method.__name__ != "prepare_completion":
                    raise RuntimeError("runtime completion preflight is active")
                previous = self._installation_active
                if cell is not None:
                    self._installation_active = cell
                self._operation_active = True
                try:
                    result = method(self, *args, **kwargs)
                finally:
                    try:
                        if cell is not None:
                            assert publication is not None
                            _incorporate_bank_result(cell, publication.bank_outcome, self._bank)
                            cell.runtime_handle_consumed = self._restores is publication.empty_handles
                    finally:
                        self._operation_active = False
                        if cell is not None:
                            self._installation_active = previous
            if cell is not None:
                cell.returned_normally = True
            return result
        finally:
            if cell is not None:
                _finish_installation(cell)

    return invoke


class _ParentCommit(TypedDict):
    batch_episode: int
    completion_content: tuple[tuple[str, str], ...]
    epsilon_before: float
    epsilon_after: float


class _ParentCadence(TypedDict):
    schema: Literal["parent-global-epsilon-cadence-v1"]
    last_committed: _ParentCommit | None


class PreparedExplorationRestore:
    """Identity-only receiver capability; all publication data stays in its owner."""

    __slots__ = ()


@dataclass(frozen=True)
class _ExplorationPublication:
    revision: int
    bank_revision: int
    bank_handle: Any
    state: tuple[EpsilonGreedyExploration, _ParentCadence]
    mode: str
    accepted: Any
    parent_restore: Any
    next_revision: int
    empty_handles: dict[PreparedExplorationRestore, Any]
    outcome: RestoreInstallationOutcome
    bank_outcome: RestoreInstallationOutcome
    attempt: Any


class ExplorationRuntime:
    """One BANK and one global selector, with separate authenticated parent cadence.

    Parent callbacks are required integration contracts, not implementations of
    POP/runner authority. Issuer callbacks retain the real BANK owner; those
    external references and unrelated action RNG users require parent quiescence.
    Historical available payloads are not executable current runtime transports.
    """

    def __init__(
        self,
        *,
        policy: ResolvedExplorationPolicy,
        descriptor: Any,
        device: torch.device | str,
        validate_accepted_episode: Callable[..., None],
        issuer_factory: Callable[..., Any],
        report_allocation: Callable[..., None],
        validate_committed_batch: Callable[..., None],
        validate_parent_cadence: Callable[..., None],
    ):
        # BANK/PF import policy types from this module: defer their imports.
        from townlet.exploration import curiosity_checkpoint as checkpoint
        from townlet.exploration.provider_factory import make_policy_selector
        from townlet.exploration.scoped_curiosity import CuriosityBank, allocation_estimate

        _runtime_require(isinstance(policy, ResolvedExplorationPolicy), "actual resolved exploration policy required")
        _runtime_require(callable(validate_committed_batch) and callable(validate_parent_cadence), "parent cadence callbacks required")
        self._lock = RLock()
        self._completion_preflight_active = False
        self._operation_active = True
        self._installation_active: Any = None
        self._world_restore_context: tuple[Any, Any] | None = None
        self._world_restore_used = False
        self._revision = 0
        self._restores: dict[PreparedExplorationRestore, _ExplorationPublication] = {}
        self._codec = checkpoint
        self._policy = ResolvedExplorationPolicy.from_dict(policy.to_dict())
        self._validate_committed_batch = validate_committed_batch
        self._validate_parent_cadence = validate_parent_cadence
        self._report = report_allocation
        try:
            self._bank = CuriosityBank(
                policy=self._policy,
                descriptor=descriptor,
                device=device,
                validate_accepted_episode=validate_accepted_episode,
                issuer_factory=issuer_factory,
                report_allocation=report_allocation,
            )
            self._restore_receiver = (self._bank, self._bank._issuer)
            self._estimate = allocation_estimate(policy=self._policy, descriptor=self._bank.descriptor, device=self._bank.device)
            self._state: tuple[EpsilonGreedyExploration, _ParentCadence] = (
                make_policy_selector(self._policy),
                {"schema": "parent-global-epsilon-cadence-v1", "last_committed": None},
            )
        finally:
            self._operation_active = False

    def _invalidate(self) -> None:
        self._revision += 1
        self._restores.clear()

    def retain_parent_custody(self) -> AbstractContextManager[RuntimeParentCustody]:
        """Retain runtime/BANK exclusion before entering a genuine parent invocation."""
        from townlet.exploration.parent_custody import _retain_runtime

        return _retain_runtime(self)

    def restore_installation_outcome(self, *, prepared: PreparedExplorationRestore) -> RestoreInstallationOutcome:
        """Return the preallocated first-attempt observation, without native work.

        Cache this object before install. Its sealed result remains immutable
        after consumption/poison or a lawful unconsumed standalone retry.
        """
        from townlet.exploration.parent_custody import _check_installation_lookup, _validate_installation_outcome

        with self._lock:
            _check_installation_lookup(self, busy=self._operation_active or self._installation_active is not None)
            _runtime_require(
                type(prepared) is PreparedExplorationRestore and prepared in self._restores, "foreign or consumed runtime restore"
            )
            outcome = self._restores[prepared].outcome
            _validate_installation_outcome(outcome, self)
            return outcome

    def validate_restore_receiver(self, *, curiosity_owner: Any) -> None:
        """Authenticate the original BANK/issuer association without an invocation."""
        from townlet.exploration.parent_custody import _check_installation_lookup

        with self._lock:
            _check_installation_lookup(self, busy=self._operation_active or self._installation_active is not None)
            _runtime_require(
                curiosity_owner is self._bank
                and self._bank is self._restore_receiver[0]
                and self._bank._issuer is self._restore_receiver[1],
                "restore receiver is not this runtime's actual BANK owner",
            )

    @contextmanager
    def correlate_world_restore(self, *, attempt: Any) -> Iterator[None]:
        """One C-issued prepare/install call under authentic retained ENV custody."""
        from townlet.environment.restore_attempt import runtime_restore_context

        with self._lock:
            _runtime_require(not self._operation_active and self._world_restore_context is None, "runtime restore overlay is not idle")
            with runtime_restore_context(attempt=attempt, runtime=self) as context:
                self._world_restore_context = (attempt, context)
                self._world_restore_used = False
                try:
                    yield
                    _runtime_require(self._world_restore_used, "restore overlay did not execute its selected call")
                finally:
                    self._world_restore_context = None
                    self._world_restore_used = False

    def _bank_call(self, method: str, **kwargs: Any) -> Any:
        from townlet.exploration.parent_custody import _forward_bank

        revision = self._bank.mutation_revision
        try:
            return _forward_bank(self, method, kwargs)
        finally:
            if self._bank.mutation_revision != revision:
                self._invalidate()

    @property
    def epsilon(self) -> float:
        """The sole harmless reentrant observation; never reads a provider."""
        with self._lock:
            return self._state[0].epsilon

    def _epsilon_tensor(self, batch_size: int, device: torch.device | str) -> Tensor:
        _runtime_require(type(batch_size) is int and batch_size >= 0, "epsilon batch_size must be a nonnegative integer")
        selected = torch.device(device)
        _runtime_require(selected == self._bank.device, "epsilon tensor device differs from selected runtime")
        return torch.full((batch_size,), self._state[0].epsilon, dtype=torch.float32, device=selected)

    @_runtime_operation
    def epsilon_tensor(self, *, batch_size: int, device: torch.device | str) -> Tensor:
        return self._epsilon_tensor(batch_size, device)

    @_runtime_operation
    def select_actions(self, q_values: Tensor, agent_states: Any, action_masks: Tensor | None, *, draws: Tensor) -> Tensor:
        from townlet.training.state import BatchedAgentState

        _runtime_require(isinstance(agent_states, BatchedAgentState), "actual BatchedAgentState required")
        _runtime_require(
            isinstance(q_values, Tensor)
            and q_values.layout == torch.strided
            and q_values.ndim == 2
            and q_values.is_floating_point()
            and q_values.shape[1] == self._bank.descriptor.action_dim
            and q_values.device == self._bank.device
            and bool(torch.isfinite(q_values).all()),
            "Q values must be finite selected-device [N,A] floating tensors",
        )
        count = q_values.shape[0]
        observations = agent_states.observations
        _runtime_require(
            isinstance(observations, Tensor)
            and observations.layout == torch.strided
            and observations.shape == (count, self._bank.descriptor.observation_dim)
            and observations.device == q_values.device,
            "selection observation geometry mismatch",
        )
        for name in ("actions", "rewards", "dones", "epsilons", "intrinsic_rewards", "survival_times"):
            value = getattr(agent_states, name)
            _runtime_require(
                isinstance(value, Tensor) and value.layout == torch.strided and value.shape == (count,) and value.device == q_values.device,
                f"selection {name} geometry mismatch",
            )
        _runtime_require(torch.device(agent_states.device) == q_values.device, "selection state device mismatch")
        if action_masks is not None:
            _runtime_require(
                isinstance(action_masks, Tensor)
                and action_masks.layout == torch.strided
                and action_masks.dtype == torch.bool
                and action_masks.shape == q_values.shape
                and action_masks.device == q_values.device
                and bool(action_masks.any(dim=1).all()),
                "selection masks must be bool [N,A] with a legal action per presented row",
            )
        _runtime_require(
            isinstance(draws, Tensor)
            and draws.layout == torch.strided
            and draws.shape == (count, 2)
            and draws.is_floating_point()
            and draws.device == q_values.device
            and bool(((draws >= 0) & (draws < 1)).all()),
            "selection draws must be [N,2] uniforms in [0,1), one row per presented row",
        )
        if count == 0:
            return torch.empty(0, dtype=torch.int64, device=q_values.device)
        view = BatchedAgentState(
            observations=observations,
            actions=agent_states.actions,
            rewards=agent_states.rewards,
            dones=agent_states.dones,
            epsilons=self._epsilon_tensor(count, q_values.device),
            intrinsic_rewards=agent_states.intrinsic_rewards,
            survival_times=agent_states.survival_times,
            device=q_values.device,
            info=agent_states.info,
        )
        try:
            actions = self._state[0].select_actions(q_values, view, action_masks, draws=draws)
            _runtime_require(
                isinstance(actions, Tensor)
                and actions.dtype == torch.int64
                and actions.shape == (count,)
                and actions.device == q_values.device
                and bool(((actions >= 0) & (actions < q_values.shape[1])).all()),
                "selector returned invalid actions",
            )
            return actions
        finally:
            self._invalidate()

    @_runtime_operation
    def begin_episode(self, *, accepted: Any) -> Any:
        return self._bank_call("begin_episode", accepted=accepted)

    @_runtime_operation
    def prepare_step_stamp(self, *, accepted: Any, world_ids: tuple[str, ...], active_on_entry: Tensor, vector_tick: int) -> Any:
        return self._bank_call(
            "prepare_step_stamp", accepted=accepted, world_ids=world_ids, active_on_entry=active_on_entry, vector_tick=vector_tick
        )

    @_runtime_operation
    def reward(self, *, context: IntrinsicTransitionContext, stamp: Any, accepted: Any, update_stats: bool) -> Any:
        return self._bank_call("reward", context=context, stamp=stamp, accepted=accepted, update_stats=update_stats)

    @_runtime_operation
    def admit_and_service(self, *, context: IntrinsicTransitionContext, stamp: Any, accepted: Any) -> Any:
        return self._bank_call("admit_and_service", context=context, stamp=stamp, accepted=accepted)

    def reward_readings(self) -> dict[str, dict[str, float]]:
        """Each backend's last host state readings (telemetry), as of its last reward computation."""
        return self._bank.reward_readings

    def last_service_losses(self) -> tuple[float, int, float, float, int]:
        """Telemetry of the last ``admit_and_service``: loss sum and the updates it covers, ICM inverse and forward sums and ICM updates."""
        return self._bank.last_service_losses

    @contextmanager
    def completion_preflight(self) -> Iterator[None]:
        """Retain runtime/BANK custody across preparation and ENV validation."""
        from townlet.exploration.rng_custody import process_rng_domain

        with process_rng_domain().admission(lineage=None), self._lock:
            if self._operation_active or self._completion_preflight_active:
                raise RuntimeError("nested completion preflight")
            self._completion_preflight_active = True
            try:
                with self._bank._stage_completion():
                    yield
                    revision = self._bank.mutation_revision
                if self._bank.mutation_revision != revision:
                    self._invalidate()
            finally:
                self._completion_preflight_active = False

    @_runtime_operation
    def prepare_completion(
        self,
        *,
        accepted: Any,
        boundary_key: int,
        completion_content: Any,
        outcomes: tuple[Any, ...],
        participated_world_ids: tuple[str, ...],
    ) -> Any:
        return self._bank_call(
            "prepare_completion",
            accepted=accepted,
            boundary_key=boundary_key,
            completion_content=completion_content,
            outcomes=outcomes,
            participated_world_ids=participated_world_ids,
        )

    @_runtime_operation
    def commit_completion(self, *, prepared: Any) -> Any:
        return self._bank_call("commit_completion", prepared=prepared)

    @_runtime_operation
    def prepare_empty_episode_evidence(self, *, accepted: Any) -> Any:
        return self._bank_call("prepare_empty_episode_evidence", accepted=accepted)

    @_runtime_operation
    def quarantine_episode(self, *, accepted: Any, reason: str) -> None:
        self._bank_call("quarantine_episode", accepted=accepted, reason=reason)

    @_runtime_operation
    def reset_learning_for_transfer(self, *, boundary: Any) -> int:
        from townlet.environment.vectorized_env import TokenTransferBoundary

        if type(boundary) is not TokenTransferBoundary:
            raise ValueError("token transfer requires its destination environment boundary")
        boundary.validate(role="exploration", owner=self)
        return int(self._bank_call("reset_learning_for_transfer", boundary=boundary))

    @_runtime_operation
    def fresh_learning_for_transfer(self, *, boundary: Any) -> tuple[int, int]:
        """Return the new BANK epoch and total retired destination pending rows."""
        from townlet.environment.vectorized_env import TokenTransferBoundary

        if type(boundary) is not TokenTransferBoundary:
            raise ValueError("token transfer requires its destination environment boundary")
        boundary.validate(role="exploration", owner=self)
        epoch, rows = self._bank_call("fresh_learning_for_transfer", boundary=boundary)
        return epoch, rows

    @_runtime_operation
    def snapshot_world(self, *, world_id: str) -> dict[str, Any]:
        result = self._bank_call("snapshot_world", world_id=world_id)
        if not isinstance(result, dict) or any(not isinstance(key, str) for key in result):
            raise TypeError("BANK snapshot must be a dictionary with string keys")
        return cast(dict[str, Any], result)

    def _report_extra(self, operation: str, canonical_bytes: int, tensor_bytes: int) -> None:
        self._report(
            replace(
                self._estimate,
                operation=operation,
                known_tensor_bytes=tensor_bytes,
                components=(("runtime_owned_input_and_callback_views", tensor_bytes),),
                assumptions=(f"canonical outcome payload bytes={canonical_bytes}; immutable scalar/string metadata",),
                unknown_components=("runtime Python objects and callback-retained copies", "caller input and prior prepared states"),
            )
        )

    def _fresh(self, revision: int, bank_revision: int) -> None:
        _runtime_require(
            self._revision == revision and self._bank.mutation_revision == bank_revision,
            "runtime or BANK changed during callback/preparation",
        )

    @_runtime_operation
    def commit_batch_episode(self, *, batch_episode: int, outcomes: tuple[Any, ...]) -> None:
        from townlet.training.episode import LaneOutcome, freeze_lane_outcome

        _runtime_require(type(batch_episode) is int and batch_episode >= 0, "parent batch key must be a nonnegative integer")
        _runtime_require(
            type(outcomes) is tuple and all(isinstance(event, LaneOutcome) for event in outcomes), "actual parent outcomes required"
        )
        _runtime_require(
            all(type(event.batch_episode) is int and event.batch_episode == batch_episode for event in outcomes),
            "parent outcome batch mismatch",
        )
        indexes = tuple(event.outcome.agent_idx for event in outcomes)
        _runtime_require(all(type(index) is int and index >= 0 for index in indexes), "invalid parent outcome lane")
        _runtime_require(len(set(indexes)) == len(indexes), "duplicate parent outcome lane")
        revision, bank_revision = self._revision, self._bank.mutation_revision
        # Report before owning tensors; BANK's separate completion has no role here.
        outcome_bytes = sum(
            tensor.numel() * tensor.element_size()
            for event in outcomes
            for tensor in (event.outcome.final_observation, event.outcome.final_state)
        )
        self._report_extra("runtime_parent_commit", outcome_bytes, 2 * outcome_bytes)
        owned = deepcopy(outcomes)
        canonical = tuple((item.payload.hex(), item.fingerprint) for item in map(freeze_lane_outcome, owned))
        view = deepcopy(owned)
        result = self._validate_committed_batch(batch_episode=batch_episode, outcomes=view)
        _runtime_require(result is None, "parent committed-batch validator must return None")
        observed = tuple((item.payload.hex(), item.fingerprint) for item in map(freeze_lane_outcome, view))
        _runtime_require(self._codec.same(observed, canonical), "parent callback changed outcome view")
        self._fresh(revision, bank_revision)
        selector, cadence = self._state
        last = cadence["last_committed"]
        if last is not None:
            _runtime_require(batch_episode >= last["batch_episode"], "stale parent batch key")
            if batch_episode == last["batch_episode"]:
                _runtime_require(self._codec.same(last["completion_content"], canonical), "changed committed parent outcome content")
                return
        before = selector.epsilon
        after = max(self._policy.epsilon_end, before * self._policy.epsilon_decay)
        next_cadence: _ParentCadence = {
            "schema": "parent-global-epsilon-cadence-v1",
            "last_committed": {
                "batch_episode": batch_episode,
                "completion_content": canonical,
                "epsilon_before": before,
                "epsilon_after": after,
            },
        }
        next_selector = copy(selector)
        next_selector.epsilon = after
        next_state = (next_selector, next_cadence)
        # Retire restore handles before publishing the selector and its receipt together.
        self._invalidate()
        self._state = next_state

    def _validate_selector_cadence(self, policy: ResolvedExplorationPolicy, selector: Any, cadence: Any) -> None:
        _runtime_keys(selector, ("epsilon", "epsilon_decay", "epsilon_min"), "selector")
        for key, value in selector.items():
            _number(value, f"selector.{key}", False, 0)
        _runtime_require(policy.epsilon_end <= selector["epsilon"] <= policy.epsilon_start, "selector epsilon outside selected schedule")
        _runtime_require(
            selector["epsilon_decay"] == policy.epsilon_decay and selector["epsilon_min"] == policy.epsilon_end,
            "selector schedule differs from policy",
        )
        _runtime_keys(cadence, ("schema", "last_committed"), "cadence")
        _runtime_require(cadence["schema"] == "parent-global-epsilon-cadence-v1", "unsupported parent cadence schema")
        record = cadence["last_committed"]
        if record is None:
            _runtime_require(selector["epsilon"] == policy.epsilon_start, "uncommitted parent cadence requires initial epsilon")
            return
        _runtime_keys(record, ("batch_episode", "completion_content", "epsilon_before", "epsilon_after"), "last parent commit")
        _runtime_require(type(record["batch_episode"]) is int and record["batch_episode"] >= 0, "invalid retained parent batch key")
        for key in ("epsilon_before", "epsilon_after"):
            _number(record[key], f"cadence.{key}", False, 0)
            _runtime_require(policy.epsilon_end <= record[key] <= policy.epsilon_start, "retained epsilon outside policy bounds")
        _runtime_require(
            record["epsilon_after"] == max(policy.epsilon_end, record["epsilon_before"] * policy.epsilon_decay)
            and selector["epsilon"] == record["epsilon_after"],
            "selector and parent cadence recurrence disagree",
        )
        content = record["completion_content"]
        _runtime_require(type(content) is tuple, "canonical parent completion content must be a tuple")
        for item in content:
            _runtime_require(
                type(item) is tuple and len(item) == 2 and all(type(value) is str and bool(value) for value in item),
                "parent content requires complete canonical payload and fingerprint pairs",
            )
            try:
                payload = bytes.fromhex(item[0])
            except ValueError as error:
                raise ValueError("parent outcome payload must be canonical hex") from error
            _runtime_require(payload.hex() == item[0], "parent outcome payload must be canonical hex")

    def _parse(self, state: Any) -> tuple[Any, dict[str, Any], _ParentCadence]:
        if isinstance(state, Mapping):
            _runtime_require(
                state.get("schema") not in (EXPLORATION_RUNTIME_FAILURE_SCHEMA, EXPLORATION_RUNTIME_DIAGNOSTIC_SCHEMA),
                "diagnostics are not restore transport",
            )
            bank = state.get("bank")
            if isinstance(bank, Mapping):
                _runtime_require(
                    bank.get("schema") not in (self._codec.CURIOSITY_FAILURE_SCHEMA, self._codec.CURIOSITY_DIAGNOSTIC_SCHEMA),
                    "BANK diagnostics are not restore transport",
                )
        _runtime_keys(state, ("schema", "policy", "bank", "selector", "cadence"), "exploration runtime")
        _runtime_require(state["schema"] == EXPLORATION_RUNTIME_SCHEMA, "unsupported exploration runtime schema")
        policy = ResolvedExplorationPolicy.from_dict(state["policy"])
        _runtime_require(self._codec.same(policy.to_dict(), state["policy"]), "runtime policy must roundtrip completely")
        _runtime_require(self._codec.same(policy.to_dict(), self._policy.to_dict()), "complete receiving runtime policy mismatch")
        _runtime_require(isinstance(state["bank"], Mapping), "current BANK transport required")
        _runtime_require(self._codec.same(state["bank"].get("policy"), policy.to_dict()), "runtime and BANK policy disagree")
        self._validate_selector_cadence(policy, state["selector"], state["cadence"])
        record = state["cadence"]["last_committed"]
        if record is None:
            size = 0
        else:
            size = sum(len(item[0]) // 2 for item in record["completion_content"])
        self._report_extra("runtime_prepare", size, self._codec.tensor_bytes(state))
        owned = self._codec.owned(state)
        # The report callback precedes allocation. Check the owned metadata too,
        # so a callback cannot change authoring after preflight unnoticed. BANK
        # still exclusively validates the complete owned native subtree.
        _runtime_keys(owned, ("schema", "policy", "bank", "selector", "cadence"), "exploration runtime")
        _runtime_require(owned["schema"] == EXPLORATION_RUNTIME_SCHEMA, "runtime schema changed during allocation reporting")
        _runtime_require(self._codec.same(owned["policy"], policy.to_dict()), "runtime policy changed during allocation reporting")
        _runtime_require(
            isinstance(owned["bank"], Mapping) and self._codec.same(owned["bank"].get("policy"), policy.to_dict()),
            "runtime and owned BANK policy disagree",
        )
        self._validate_selector_cadence(policy, owned["selector"], owned["cadence"])
        return owned["bank"], owned["selector"], cast(_ParentCadence, owned["cadence"])

    def _correlate_cadence(self, cadence: _ParentCadence, *, mode: str, accepted: Any, parent_restore: Any) -> None:
        revision, bank_revision = self._revision, self._bank.mutation_revision
        view = self._codec.owned(cadence)
        overlay = self._world_restore_context
        if overlay is not None:
            _runtime_require(parent_restore is overlay[1].prepared, "runtime cadence names another prepared world")
            overlay[1].scope.validate_prepared_restore(prepared=parent_restore)
        result = self._validate_parent_cadence(cadence=view, mode=mode, accepted=accepted, parent_restore=parent_restore)
        if overlay is not None:
            overlay[1].scope.validate_prepared_restore(prepared=parent_restore)
        _runtime_require(result is None, "parent cadence validator must return None")
        _runtime_require(self._codec.same(view, cadence), "parent callback changed cadence view")
        self._fresh(revision, bank_revision)

    @_runtime_operation
    def checkpoint_state(self) -> dict[str, Any]:
        return self._checkpoint_payload("checkpoint_state")

    @_runtime_operation
    def failure_diagnostic_state(self) -> dict[str, Any]:
        """Full current observation of local runtime failure; never a resume payload."""
        state = self._checkpoint_payload("failure_diagnostic_state")
        state["schema"] = EXPLORATION_RUNTIME_FAILURE_SCHEMA
        state["failure_reason"] = "runtime_failure"
        return state

    @_runtime_operation
    def diagnostic_state(self) -> dict[str, Any]:
        """Full nonresumable observation; BANK availability does not assert child health."""
        state = self._checkpoint_payload("diagnostic_state")
        state["schema"] = EXPLORATION_RUNTIME_DIAGNOSTIC_SCHEMA
        state["failure_reason"] = state["bank"]["failure_reason"]
        return state

    def _checkpoint_payload(self, bank_method: str) -> dict[str, Any]:
        selector, cadence = self._state
        owned_cadence = self._codec.owned(cadence)
        selector_state = selector.checkpoint_state()
        self._validate_selector_cadence(self._policy, selector_state, owned_cadence)
        bank_state = self._bank_call(bank_method)
        return dict(
            schema=EXPLORATION_RUNTIME_SCHEMA,
            policy=self._policy.to_dict(),
            bank=bank_state,
            selector=selector_state,
            cadence=owned_cadence,
        )

    def _retain(
        self,
        *,
        bank_handle: Any,
        selector_state: dict[str, Any],
        cadence: _ParentCadence,
        mode: str,
        accepted: Any,
        parent_restore: Any,
        revision: int,
        bank_revision: int,
        token: PreparedExplorationRestore,
        outcome: RestoreInstallationOutcome,
    ) -> PreparedExplorationRestore:
        from townlet.exploration.provider_factory import make_policy_selector

        selector = make_policy_selector(self._policy)
        # Strict separate-global validation happened off-side; native BANK data
        # never passes through this selector's permissive loader.
        selector.load_state(selector_state)
        state = (selector, cadence)
        bank_outcome = self._bank.restore_installation_outcome(prepared=bank_handle)
        attempt = None
        if self._world_restore_context is not None:
            attempt = self._world_restore_context[0]
        publication = _ExplorationPublication(
            revision,
            bank_revision,
            bank_handle,
            state,
            mode,
            accepted,
            parent_restore,
            revision + 1,
            {},
            outcome,
            bank_outcome,
            attempt,
        )
        self._correlate_cadence(cadence, mode=mode, accepted=accepted, parent_restore=parent_restore)
        self._fresh(revision, bank_revision)
        self._restores[token] = publication
        return token

    @_runtime_operation
    def validate_restore_data(self, *, state: Any, mode: str) -> None:
        """Validate current native data without parent authority or install handles."""
        revision, bank_revision = self._revision, self._bank.mutation_revision
        bank_state, _, _ = self._parse(state)
        self._fresh(revision, bank_revision)
        self._bank_call("validate_restore_data", state=bank_state, mode=mode)
        self._fresh(revision, bank_revision)

    @_runtime_operation
    def prepare_restore(
        self, *, state: Any, mode: str, accepted: Any, parent_restore: Any, validate_parent_restore: Any
    ) -> PreparedExplorationRestore:
        from townlet.exploration.parent_custody import _new_installation_outcome

        token = PreparedExplorationRestore()
        outcome = _new_installation_outcome(self, token, runtime=True)
        revision, bank_revision = self._revision, self._bank.mutation_revision
        bank_state, selector, cadence = self._parse(state)
        self._correlate_cadence(cadence, mode=mode, accepted=accepted, parent_restore=parent_restore)
        self._fresh(revision, bank_revision)
        handle = self._bank_call(
            "prepare_restore",
            state=bank_state,
            mode=mode,
            accepted=accepted,
            parent_restore=parent_restore,
            validate_parent_restore=validate_parent_restore,
        )
        return self._retain(
            bank_handle=handle,
            selector_state=selector,
            cadence=cadence,
            mode=mode,
            accepted=accepted,
            parent_restore=parent_restore,
            revision=revision,
            bank_revision=bank_revision,
            token=token,
            outcome=outcome,
        )

    @_runtime_operation
    def install_restore(self, *, prepared: PreparedExplorationRestore) -> None:
        from townlet.exploration.parent_custody import _forward_bank

        _runtime_require(type(prepared) is PreparedExplorationRestore and prepared in self._restores, "foreign or consumed runtime restore")
        publication = self._restores[prepared]
        attempt = None
        if self._world_restore_context is not None:
            attempt = self._world_restore_context[0]
        _runtime_require(publication.attempt is attempt, "composed runtime restore requires its original live attempt")
        self._fresh(publication.revision, publication.bank_revision)
        self._correlate_cadence(
            publication.state[1], mode=publication.mode, accepted=publication.accepted, parent_restore=publication.parent_restore
        )
        self._fresh(publication.revision, publication.bank_revision)
        # Guard stays active inside BANK's final accepted-token authentication.
        # Its own handle/freshness checks remain authoritative. No fallible work,
        # callback, loader, allocation or corrective check follows its publish.
        _forward_bank(self, "install_restore", {"prepared": publication.bank_handle})
        active = self._installation_active
        if active is not None:
            active.runtime_publication = 3
            active.refresh()
        self._state = publication.state
        self._revision = publication.next_revision
        self._restores = publication.empty_handles
        if active is not None:
            active.runtime_publication = 2
            active.runtime_handle_consumed = True
            active.refresh()


def build_exploration(
    *,
    policy: ResolvedExplorationPolicy,
    descriptor: Any,
    device: torch.device | str,
    validate_accepted_episode: Callable[..., None],
    issuer_factory: Callable[..., Any],
    report_allocation: Callable[..., None],
    validate_committed_batch: Callable[..., None],
    validate_parent_cadence: Callable[..., None],
) -> ExplorationRuntime:
    """Construct the current selected runtime; all owner dependencies are explicit."""
    return ExplorationRuntime(
        policy=policy,
        descriptor=descriptor,
        device=device,
        validate_accepted_episode=validate_accepted_episode,
        issuer_factory=issuer_factory,
        report_allocation=report_allocation,
        validate_committed_batch=validate_committed_batch,
        validate_parent_cadence=validate_parent_cadence,
    )
