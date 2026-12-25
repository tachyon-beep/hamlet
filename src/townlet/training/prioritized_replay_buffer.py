"""Prioritized replay with matching estimators and stable handles.

Both sample APIs share one owned, checkpointed NumPy generator.
Qualified batches use monotonic IDs scoped to this buffer/checkpoint history.
Only the current wire format may restore active rows.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from typing import Any

import numpy as np
import torch

from townlet.exploration.rng_custody import RNGOperation, process_rng_domain
from townlet.training import per_sampling
from townlet.training.replay_contract import (
    FlatReplayRequest,
    HistoricalLegalityUnavailable,
    PreparedReplay,
    ReplayBatch,
    ReplayPrefix,
    ReplayReadiness,
    ReplayRequest,
    StagedReplayData,
    clone_transport,
    replay_device_prepare,
    replay_device_sample,
    replay_local,
    replay_mutation,
    replay_read,
    replay_row_selector,
    validate_successor_masks,
)
from townlet.training.replay_stages import EligibleSlots, PriorityRule, StagedReplay, StageRuns, check_priorities, mapped_priorities
from townlet.training.reward_evidence import RewardLayout, layout_record, require_evidence, require_layout

PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION = 18  # Priorities and unit IDs are tensors, so a save is read as data.
PRIORITIZED_REPLAY_BUFFER_KIND = "prioritized"


def _per_tensor_spec(name: str, size: int, obs_dim: int) -> tuple[tuple[int, ...], torch.dtype]:
    if name in ("observations", "next_observations"):
        return (size, obs_dim), torch.float32
    if name == "actions":
        return (size,), torch.int64
    if name == "dones":
        return (size,), torch.bool
    if name == "rewards":
        return (size,), torch.float32
    raise ValueError(f"Unknown PER tensor field {name!r}")


_PER_TENSOR_FIELDS = ("observations", "actions", "rewards", "next_observations", "dones")
_STORAGE_FIELDS = (*_PER_TENSOR_FIELDS, "reward_evidence", "next_action_masks", "legality_recorded", "collected_stage")
_PER_RING_STATE_KEYS = frozenset(
    {
        "replay_kind",
        "format_version",
        "capacity",
        "alpha",
        "beta",
        "beta_initial",
        "beta_annealing",
        "priorities",
        "max_priority",
        "position",
        "size_current",
        *_PER_TENSOR_FIELDS,
    }
)
_PER_ROW_STATE_KEYS = _PER_RING_STATE_KEYS | {
    "action_dim",
    "legality_mode",
    "next_action_masks",
    "legality_recorded",
    "collected_stage",
    "reward_evidence",
    "reward_layout",
}
PRIORITIZED_REPLAY_BUFFER_STATE_KEYS = _PER_ROW_STATE_KEYS | {
    "unit_ids",
    "next_unit_id",
    "sampling_mode",
    "sampling_origin",
    "sampling_objective_unit",
    "sampling_weight_rule",
    "sampling_rng",
}
_MAX_UNIT_COUNTER = 2**63 - 1
_BIT_GENERATORS: dict[str, type[np.random.BitGenerator]] = {
    "PCG64": np.random.PCG64,
    "PCG64DXSM": np.random.PCG64DXSM,
    "MT19937": np.random.MT19937,
    "Philox": np.random.Philox,
    "SFC64": np.random.SFC64,
}


@dataclass(frozen=True)
class _SamplerConfiguration:
    mode: str
    origin: str
    objective_unit: str
    weight_rule: str
    rng: np.random.Generator


@dataclass(frozen=True, slots=True)
class PrioritizedReplayBatch(ReplayBatch):
    """A batch of flat delivered transitions."""

    def __post_init__(self) -> None:
        ReplayBatch.__post_init__(self)
        if self.observations.ndim != 2:
            raise ValueError("prioritized batches contain flat transition rows")


@dataclass(frozen=True)
class _PrioritizedRows:
    observations: torch.Tensor | None
    actions: torch.Tensor | None
    rewards: torch.Tensor | None
    reward_evidence: torch.Tensor | None
    reward_layout: RewardLayout | None
    next_observations: torch.Tensor | None
    dones: torch.Tensor | None
    next_action_masks: torch.Tensor | None
    legality_recorded: torch.Tensor | None
    collected_stage: torch.Tensor | None


@dataclass(frozen=True)
class _ValidatedPrioritizedState(_PrioritizedRows):
    beta: float
    priorities: np.ndarray
    max_priority: float
    position: int
    size_current: int
    obs_dim: int | None
    action_dim: int | None
    legality_mode: str
    unit_ids: np.ndarray
    next_unit_id: int
    sampler: _SamplerConfiguration


@dataclass(frozen=True)
class _PrioritizedRestoreCandidate(_PrioritizedRows):
    beta: float
    priorities: np.ndarray
    max_priority: float
    position: int
    size_current: int
    action_dim: int | None
    legality_mode: str
    unit_ids: np.ndarray
    next_unit_id: int
    sampler: _SamplerConfiguration
    stage_runs: StageRuns


@dataclass(frozen=True)
class _NativePrioritizedPayload:
    material: _PrioritizedRestoreCandidate
    reverse: dict[int, int]
    configuration: tuple[float, float, bool]


class PrioritizedReplayBuffer(StagedReplay):
    """Physical ring storage."""

    _flat_wire_version = PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION

    def _init_custody(self, device: torch.device) -> None:
        self._init_device_custody(device)

    _local_cuda_contracts = MappingProxyType(
        {
            "push": "PRIORITIZED_REPLAY_BUFFER_PUSH_CUDA",
            "push_recorded": "PRIORITIZED_REPLAY_BUFFER_PUSH_RECORDED_CUDA",
            "declare_unconstrained_action_dim": "PRIORITIZED_REPLAY_BUFFER_DECLARE_UNCONSTRAINED_ACTION_DIM_CUDA",
            "readiness": "PRIORITIZED_REPLAY_BUFFER_READINESS_CUDA",
            "serialize": "PRIORITIZED_REPLAY_BUFFER_SERIALIZE_CUDA",
            "validate_serialized": "PRIORITIZED_REPLAY_BUFFER_VALIDATE_SERIALIZED_CUDA",
            "update_priorities": "PRIORITIZED_REPLAY_BUFFER_UPDATE_PRIORITIES_CUDA",
            "update_unit_priorities": "PRIORITIZED_REPLAY_BUFFER_UPDATE_UNIT_PRIORITIES_CUDA",
        }
    )

    def _replay_children(self, value: object) -> tuple[object, ...]:
        if isinstance(value, (_ValidatedPrioritizedState, _PrioritizedRestoreCandidate, _SamplerConfiguration, _NativePrioritizedPayload)):
            return tuple(getattr(value, field.name) for field in fields(value))
        return super()._replay_children(value)

    def _replay_inventory(
        self, route: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> tuple[torch.device | None, tuple[object, ...]]:
        if route == "load_prepared":
            return self._flat_install_inventory(self._replay_argument(args, kwargs, 0, "candidate"))
        retained = tuple(getattr(self, name) for name in _STORAGE_FIELDS)
        if route in ("push", "push_recorded"):
            return self._push_inventory(route, args, kwargs, retained, size=self.size_current)
        if route == "declare_unconstrained_action_dim":
            width = kwargs.get("action_dim")
            return (self.device, (self.actions,)) if self.action_dim is None and type(width) is int and width > 0 else (None, ())
        if route in ("update_priorities", "update_unit_priorities"):
            return None, (self._replay_argument(args, kwargs, 1, "td_errors"),)
        if route == "readiness":
            return None, (self.legality_recorded,)
        if route == "serialize":
            return None, (retained if self.size_current else ())
        if route in ("validate_serialized", "prepare_serialized", "stage_native_restore"):
            return self._transport_inventory(
                self._replay_argument(args, kwargs, 0, "state"),
                "prepare_serialized" if route == "stage_native_restore" else route,
                kwargs.get("expected_obs_dim"),
                count_field="size_current",
            )
        if route == "materialize_validated":
            state = self._replay_argument(args, kwargs, 0, "state")
            if not isinstance(state, _ValidatedPrioritizedState):
                return None, ()
            values = (state, *retained)
            count = state.size_current
            if isinstance(count, int) and not isinstance(count, bool) and count > 0:
                return self.device, values
            return None, values
        if route in ("sample", "sample_batch"):
            return self._sample_inventory(
                route,
                args,
                kwargs,
                retained,
                size=self._eligible_rows(),
                mode=self._sampler.mode,
                with_replacement=self._sampler.mode == per_sampling.INDEPENDENT,
                strict=False,
            )
        return None, retained

    def __init__(
        self,
        capacity: int,
        alpha: float,
        beta: float,
        beta_annealing: bool,
        device: torch.device,
        *,
        sampling_mode: str,
        rng: np.random.Generator,
        reward_layout: RewardLayout | None = None,
    ):
        self.capacity, self.alpha, self.beta = capacity, alpha, beta
        self.beta_initial, self.beta_annealing, self.device = beta, beta_annealing, device
        self.observations: torch.Tensor | None = None
        self.actions: torch.Tensor | None = None
        self.rewards: torch.Tensor | None = None
        self.reward_layout = reward_layout
        self.reward_evidence: torch.Tensor | None = None
        self.next_observations: torch.Tensor | None = None
        self.dones: torch.Tensor | None = None
        self.next_action_masks: torch.Tensor | None = None
        self.legality_recorded: torch.Tensor | None = None
        self.collected_stage: torch.Tensor | None = None
        self._stage_runs = StageRuns(())
        self.action_dim: int | None = None
        self.legality_mode = "unconstrained"
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.max_priority = 1.0
        self.position = self.size_current = 0
        self.unit_ids = np.full(capacity, -1, dtype=np.int64)
        self.next_unit_id = 0
        self._id_to_slot: dict[int, int] = {}
        self._sampler = self._make_sampler(sampling_mode=sampling_mode, rng=rng, origin="authored")
        self._installation_identity = object()
        self._init_custody(device)

    @replay_mutation
    def configure_sampling(self, *, sampling_mode: str, rng: np.random.Generator, origin: str) -> None:
        """Own an explicit configured Generator without advancing the caller's RNG."""
        self._sampler = self._make_sampler(sampling_mode=sampling_mode, rng=rng, origin=origin)

    @classmethod
    def _make_sampler(cls, *, sampling_mode: str, rng: np.random.Generator, origin: str) -> _SamplerConfiguration:
        if not isinstance(rng, np.random.Generator):
            raise ValueError("PER sampling requires an explicit numpy.random.Generator")
        state = {
            "sampling_mode": sampling_mode,
            "sampling_origin": origin,
            "sampling_objective_unit": "transition",
            "sampling_weight_rule": per_sampling.WEIGHT_RULES.get(sampling_mode) if isinstance(sampling_mode, str) else None,
            "sampling_rng": {
                "ownership": "owned_numpy_generator",
                "bit_generator": type(rng.bit_generator).__name__,
                "state": copy.deepcopy(rng.bit_generator.state),
            },
        }
        return cls._validate_sampler(state)

    @staticmethod
    def _closed_mapping(value: object, keys: tuple[str, ...], field: str, *, prefix: ReplayPrefix) -> Mapping[str, Any]:
        if prefix.planning and isinstance(value, Mapping):
            for key in value:
                prefix.opaque(key)
        if not isinstance(value, Mapping) or set(value) != set(keys):
            raise ValueError(f"PER {field} has an invalid closed key set")
        return value

    @classmethod
    def _restore_generator(cls, kind: str, raw: object, *, prefix: ReplayPrefix) -> np.random.Generator:
        """Validate known engine state, then install it on an off-side engine."""
        if type(kind) is not str or kind not in _BIT_GENERATORS:
            raise ValueError("PER sampling_rng bit_generator kind is unsupported")
        keys: tuple[str, ...]
        if kind == "MT19937":
            keys = ("bit_generator", "state")
        elif kind == "Philox":
            keys = ("bit_generator", "state", "buffer", "buffer_pos", "has_uint32", "uinteger")
        else:
            keys = ("bit_generator", "state", "has_uint32", "uinteger")
        state = cls._closed_mapping(raw, keys, "sampling_rng.state", prefix=prefix)
        if type(state["bit_generator"]) is not str or state["bit_generator"] != kind:
            raise ValueError("PER sampling_rng engine kind disagrees with its state")

        def array(value: object, dtype: np.dtype, shape: tuple[int, ...], field: str) -> None:
            if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != shape:
                raise ValueError(f"PER sampling_rng {field} dtype/shape is invalid")

        if kind in ("PCG64", "PCG64DXSM"):
            nested = cls._closed_mapping(state["state"], ("state", "inc"), "sampling_rng.state.state", prefix=prefix)
            prefix.scalar(
                nested["state"], lambda value: cls._require_int(value, "sampling_rng.state.state.state", minimum=0, maximum=2**128 - 1)
            )
            increment = prefix.scalar(
                nested["inc"], lambda value: cls._require_int(value, "sampling_rng.state.state.inc", minimum=1, maximum=2**128 - 1)
            )
            if increment % 2 != 1:
                raise ValueError("PER sampling_rng PCG increment must be odd")
        elif kind == "MT19937":
            nested = cls._closed_mapping(state["state"], ("key", "pos"), "sampling_rng.state.state", prefix=prefix)
            array(nested["key"], np.dtype(np.uint32), (624,), "MT19937 key")
            prefix.require(lambda: bool(np.any(nested["key"])), "PER sampling_rng MT19937 key cannot be all zero", (nested["key"],))
            prefix.scalar(nested["pos"], lambda value: cls._require_int(value, "sampling_rng.state.state.pos", minimum=0, maximum=624))
        elif kind == "Philox":
            nested = cls._closed_mapping(state["state"], ("counter", "key"), "sampling_rng.state.state", prefix=prefix)
            array(nested["counter"], np.dtype(np.uint64), (4,), "Philox counter")
            array(nested["key"], np.dtype(np.uint64), (2,), "Philox key")
            array(state["buffer"], np.dtype(np.uint64), (4,), "Philox buffer")
            prefix.scalar(state["buffer_pos"], lambda value: cls._require_int(value, "sampling_rng.state.buffer_pos", minimum=0, maximum=4))
        else:
            nested = cls._closed_mapping(state["state"], ("state",), "sampling_rng.state.state", prefix=prefix)
            array(nested["state"], np.dtype(np.uint64), (4,), "SFC64 state")
        if kind != "MT19937":
            prefix.scalar(state["has_uint32"], lambda value: cls._require_int(value, "sampling_rng.state.has_uint32", minimum=0, maximum=1))
            prefix.scalar(
                state["uinteger"], lambda value: cls._require_int(value, "sampling_rng.state.uinteger", minimum=0, maximum=2**32 - 1)
            )
        # Zero is an explicit restore-only placeholder, immediately replaced by
        # the complete validated saved state. No draw uses this placeholder.
        prefix.values.append(state)
        prefix.finish()
        engine = _BIT_GENERATORS[kind](0)
        try:
            engine.state = copy.deepcopy(dict(state))
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f"PER sampling_rng {kind} state is invalid") from error
        return np.random.Generator(engine)

    @classmethod
    def _sampler_validation(cls, state: Mapping[str, Any], *, prefix: ReplayPrefix) -> _SamplerConfiguration:
        mode, origin = state["sampling_mode"], state["sampling_origin"]
        if type(mode) is not str or mode not in per_sampling.WEIGHT_RULES:
            raise ValueError("PER sampling_mode is unsupported")
        if type(origin) is not str or origin != "authored":
            raise ValueError("PER sampling_origin is unsupported")
        if type(state["sampling_objective_unit"]) is not str or state["sampling_objective_unit"] != "transition":
            raise ValueError("PER sampling_objective_unit must be transition")
        if type(state["sampling_weight_rule"]) is not str or state["sampling_weight_rule"] != per_sampling.WEIGHT_RULES[mode]:
            raise ValueError("PER sampling_weight_rule contradicts sampling_mode")
        descriptor = cls._closed_mapping(state["sampling_rng"], ("ownership", "bit_generator", "state"), "sampling_rng", prefix=prefix)
        ownership = descriptor["ownership"]
        if type(ownership) is not str:
            raise ValueError("PER sampling_rng ownership must be a string")
        if ownership != "owned_numpy_generator":
            raise ValueError("PER sampling_rng ownership is unsupported")
        rng = cls._restore_generator(descriptor["bit_generator"], descriptor["state"], prefix=prefix)
        prefix.finish()
        return _SamplerConfiguration(mode, origin, "transition", per_sampling.WEIGHT_RULES[mode], rng)

    @classmethod
    def _validate_sampler(cls, state: Mapping[str, Any]) -> _SamplerConfiguration:
        return cls._sampler_validation(state, prefix=ReplayPrefix(planning=False))

    @staticmethod
    def _sampler_metadata(sampler: _SamplerConfiguration) -> dict[str, Any]:
        descriptor = {
            "ownership": "owned_numpy_generator",
            "bit_generator": type(sampler.rng.bit_generator).__name__,
            "state": copy.deepcopy(sampler.rng.bit_generator.state),
        }
        return {
            "sampling_mode": sampler.mode,
            "sampling_origin": sampler.origin,
            "sampling_objective_unit": sampler.objective_unit,
            "sampling_weight_rule": sampler.weight_rule,
            "sampling_rng": descriptor,
        }

    @classmethod
    def _clone_sampler(cls, sampler: _SamplerConfiguration) -> _SamplerConfiguration:
        return cls._validate_sampler(cls._sampler_metadata(sampler))

    @property
    @replay_read
    def installation_identity(self) -> object:
        """Opaque local identity of the most recent successful replay installation."""
        return self._installation_identity

    @property
    @replay_read
    def retained_transitions(self) -> int:
        return self.size_current

    def _highest_stage(self) -> int:
        return self._stage_runs.highest

    @property
    def _oldest_slot(self) -> int:
        return (self.position - self.size_current) % self.capacity

    def _eligible_rows(self) -> int:
        if self._eligible_stages is None:
            return self.size_current
        return self._stage_runs.eligible_rows(self._eligible_stages)

    def _population(self) -> tuple[np.ndarray, EligibleSlots | None]:
        """Priorities a draw may use, with the slots they came from when a stage restricts them."""
        if self._eligible_stages is None:
            return self.priorities[: self.size_current].astype(np.float64), None
        eligible = self._stage_runs.eligible_slots(self._eligible_stages, oldest=self._oldest_slot, capacity=self.capacity)
        if not eligible.count:
            raise ValueError("Cannot sample: no retained example was collected in an eligible stage")
        return eligible.gather(self.priorities).astype(np.float64), eligible

    def _validate_push(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
        *,
        prefix: ReplayPrefix,
    ) -> int:
        if observations.ndim != 2 or observations.dtype != torch.float32 or observations.shape[1] < 1:
            raise ValueError("observations must be 2D with dtype torch.float32 and positive observation width")
        if next_observations.ndim != 2 or next_observations.dtype != torch.float32:
            raise ValueError("next_observations must be 2D with dtype torch.float32")
        if actions.ndim != 1 or actions.dtype != torch.int64:
            raise ValueError("actions must be 1D with dtype torch.int64")
        if not isinstance(rewards, torch.Tensor) or rewards.ndim != 1 or rewards.dtype != torch.float32:
            raise ValueError("rewards must be 1D with dtype torch.float32")
        if dones.ndim != 1 or dones.dtype != torch.bool:
            raise ValueError("dones must be 1D with dtype torch.bool")
        batch_size, obs_dim = observations.shape
        if batch_size > self.capacity:
            raise ValueError(f"batch_size ({batch_size}) exceeds buffer capacity ({self.capacity})")
        if actions.shape[0] != batch_size or rewards.shape[0] != batch_size or dones.shape[0] != batch_size:
            raise ValueError("PER transition batch tensors must have the same leading dimension.")
        if next_observations.shape != observations.shape:
            raise ValueError(
                f"next_observations shape {tuple(next_observations.shape)} must equal observations shape {tuple(observations.shape)}"
            )
        if self.observations is not None and obs_dim != self.observations.shape[1]:
            raise ValueError(f"observations obs_dim ({obs_dim}) != current buffer obs_dim ({self.observations.shape[1]})")
        prefix.require(lambda: not bool((actions < 0).any()), "actions must be nonnegative", (actions,))
        for name, value in (
            ("observations", observations),
            ("next_observations", next_observations),
            ("rewards", rewards),
        ):
            prefix.require(lambda: bool(torch.isfinite(value).all()), f"{name} must contain only finite values", (value,))
        return batch_size

    @replay_local(mutation=True, ordinary_serialization=False)
    def push(
        self, observations: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, next_observations: torch.Tensor, dones: torch.Tensor
    ) -> None:
        """Retain the explicitly unconstrained public adapter and dictionary sample. Its rows belong to stage 0."""
        stage = self._unstaged_adapter()
        masks = None
        if self.action_dim is not None:
            masks = torch.ones((*dones.shape, self.action_dim), dtype=torch.bool, device=dones.device)
        self._push(observations, actions, rewards, next_observations, dones, masks, None, stage)

    @replay_local(mutation=True, ordinary_serialization=False)
    def push_recorded(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
        next_action_masks: torch.Tensor,
        reward_evidence: torch.Tensor | None = None,
        *,
        collected_stage: int,
    ) -> None:
        stage = self._admitted_stage(collected_stage)
        if not isinstance(next_action_masks, torch.Tensor) or next_action_masks.ndim != 2:
            raise ValueError("next_action_masks must be a bool tensor of shape [batch, action_dim]")
        validate_successor_masks(next_action_masks, dones, action_dim=next_action_masks.shape[1])
        self._push(observations, actions, rewards, next_observations, dones, next_action_masks, reward_evidence, stage)

    @replay_local(mutation=True, ordinary_serialization=False)
    def declare_unconstrained_action_dim(self, *, action_dim: int) -> None:
        """Explicitly declare all actions legal for existing unconstrained live rows."""
        self._require_int(action_dim, "action_dim", minimum=1, maximum=2**63 - 1)
        if self.action_dim is not None:
            if self.action_dim != action_dim:
                raise ValueError("action_dim differs from current buffer vocabulary")
            return
        if self.actions is not None and bool((self.actions[: self.size_current] >= action_dim).any()):
            raise ValueError("existing unconstrained actions exceed the supplied action vocabulary")
        masks = torch.ones((self.capacity, action_dim), dtype=torch.bool, device=self._effective_replay_device)
        recorded = torch.zeros(self.capacity, dtype=torch.bool, device=self._effective_replay_device)
        recorded[: self.size_current].fill_(True)
        self.next_action_masks, self.legality_recorded = masks, recorded
        self.action_dim, self.legality_mode = action_dim, "recorded"

    @staticmethod
    def _insertion_priority(maximum: float) -> np.float32:
        """Validate the actual storage conversion, without changing saved metadata."""
        if not math.isfinite(maximum) or maximum <= 0:
            raise ValueError("PER max_priority must be finite and positive for insertion")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            priority = np.float32(maximum)
        if not np.isfinite(priority) or priority <= 0:
            raise ValueError("PER max_priority must convert to a positive finite float32 insertion priority")
        return priority

    def _push_commit_metadata(self, batch: int, *, prefix: ReplayPrefix) -> np.float32:
        counter = self.next_unit_id
        prefix.opaque(counter)
        if counter > _MAX_UNIT_COUNTER - batch:
            raise OverflowError("PER unit ID counter exhausted before insertion")
        maximum = self.max_priority
        prefix.opaque(maximum)
        return self._insertion_priority(maximum)

    def _push(self, observations, actions, rewards, next_observations, dones, masks, reward_evidence, stage) -> None:
        prefix = ReplayPrefix(planning=False)
        batch_size = self._validate_push(observations, actions, rewards, next_observations, dones, prefix=prefix)
        require_evidence(self.reward_layout, reward_evidence, rewards, prefix=None)
        width = None
        if masks is not None:
            prefix.masks(masks, dones, action_dim=masks.shape[1])
            width = masks.shape[1]
        action_dim = self._push_action_dim(actions, width, size=self.size_current, prefix=prefix)
        if not batch_size:
            return
        insertion_priority = self._push_commit_metadata(batch_size, prefix=prefix)
        values = {
            "observations": observations,
            "actions": actions,
            "rewards": rewards,
            "next_observations": next_observations,
            "dones": dones,
        }
        if reward_evidence is not None:
            values["reward_evidence"] = reward_evidence
        values["legality_recorded"] = torch.full((batch_size,), masks is not None, dtype=torch.bool, device=dones.device)
        values["collected_stage"] = torch.full((batch_size,), stage, dtype=torch.int32, device=dones.device)
        if masks is not None:
            values["next_action_masks"] = masks
        moved = {name: value.detach().to(self._effective_replay_device).clone() for name, value in values.items()}
        storage = {name: getattr(self, name) for name in _STORAGE_FIELDS}
        for name, value in moved.items():
            if storage[name] is None:
                storage[name] = torch.zeros((self.capacity, *value.shape[1:]), dtype=value.dtype, device=self._effective_replay_device)
        physical = (np.arange(batch_size, dtype=np.int64) + self.position) % self.capacity
        indices = torch.from_numpy(physical.copy()).to(self._effective_replay_device)
        priorities, unit_ids = self.priorities.copy(), self.unit_ids.copy()
        priorities[physical] = insertion_priority
        unit_ids[physical] = np.arange(self.next_unit_id, self.next_unit_id + batch_size, dtype=np.int64)
        size = min(self.size_current + batch_size, self.capacity)
        # A valid Python maximum may round upward when stored. Preserve it at
        # restore, then cover all actual committed priorities after insertion.
        maximum = max(self.max_priority, float(priorities[:size].max()))
        reverse = self._id_to_slot.copy()
        for slot in physical:
            previous = int(self.unit_ids[slot])
            if previous >= 0:
                reverse.pop(previous)
            reverse[int(unit_ids[slot])] = int(slot)
        if action_dim is not None and self.action_dim is None and self.size_current:
            storage["next_action_masks"][: self.size_current].fill_(True)
            storage["legality_recorded"][: self.size_current].fill_(True)
        for name, value in moved.items():
            storage[name][indices] = value
        for name, value in storage.items():
            setattr(self, name, value)
        self.priorities, self.unit_ids, self._id_to_slot = priorities, unit_ids, reverse
        self.max_priority = maximum
        self.next_unit_id += batch_size
        self._stage_runs.append(batch_size, stage, evicted=max(0, self.size_current + batch_size - self.capacity))
        self.position = (self.position + batch_size) % self.capacity
        self.size_current = size
        self.action_dim = action_dim
        if action_dim is None:
            self.legality_mode = "unconstrained"
        else:
            self.legality_mode = "recorded"

    @replay_device_sample
    def sample(self, batch_size: int, *, lineage: RNGOperation | None) -> dict:
        """Draw physical indices and float32 weights using the configured sampler."""
        if (
            not isinstance(batch_size, (bool, np.bool_))
            and isinstance(batch_size, (int, np.integer))
            and batch_size > 0
            and self._sampler.mode == per_sampling.SUCCESSIVE
            and self._eligible_rows() < batch_size
        ):
            raise ValueError(f"Buffer size ({self._eligible_rows()}) < batch_size ({batch_size})")
        priorities, eligible = self._population()
        receipt = per_sampling.sample_float32_units(
            priorities,
            alpha=self.alpha,
            beta=self.beta,
            batch_size=batch_size,
            mode=self._sampler.mode,
            rng=self._sampler.rng,
        )
        indices = receipt.indices.copy()
        if eligible is not None:
            indices = eligible.slots(indices)
        # Retain the existing dictionary dtype without silently overflowing a
        # mathematically valid float64 correction at this narrower boundary.
        with np.errstate(over="ignore", under="ignore"):
            weights = receipt.weights.astype(np.float32)
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            position = int(np.flatnonzero(~np.isfinite(weights) | (weights <= 0))[0])
            raise ValueError(f"PER weight at physical index {indices[position]} is not positive finite representable float32")
        selected = torch.tensor(indices, dtype=torch.long, device=self._effective_replay_device)
        select_rows = replay_row_selector(selected, transport=False)
        result: dict[str, torch.Tensor | np.ndarray] = {
            name: select_rows(getattr(self, name)) for name in ("observations", "actions", "rewards", "next_observations", "dones")
        }
        result.update(weights=torch.tensor(weights, dtype=torch.float32, device=self._effective_replay_device), indices=indices)
        if self.reward_evidence is not None:
            result["reward_evidence"] = select_rows(self.reward_evidence).clone()
        if self.next_action_masks is not None:
            assert self.legality_recorded is not None
            result["next_action_masks"] = select_rows(self.next_action_masks)
            result["legality_recorded"] = select_rows(self.legality_recorded)
        return result

    def _check_request(self, request: ReplayRequest) -> None:
        if type(request) is not FlatReplayRequest:
            raise ValueError("prioritized replay supports flat transition requests")
        if not request.matches(sampling_mode=self._sampler.mode):
            raise ValueError("PER request sampling_mode differs from configured mode; use configure_sampling explicitly")

    @replay_local(mutation=False, ordinary_serialization=False)
    def readiness(self, request: ReplayRequest) -> ReplayReadiness:
        return self._readiness(request)

    def _readiness(self, request: ReplayRequest) -> ReplayReadiness:
        self._check_request(request)
        qualified = (
            self.action_dim is not None and self.legality_recorded is not None and bool(self.legality_recorded[: self.size_current].all())
        )
        eligible = self._eligible_rows()
        if qualified:
            sampleable = eligible
        else:
            sampleable = 0
        if self.size_current and not eligible:
            return ReplayReadiness(False, self.size_current, eligible, sampleable, "no_eligible_examples")
        if eligible < request.min_transitions:
            return ReplayReadiness(False, self.size_current, eligible, sampleable, "warmup")
        if not sampleable or (self._sampler.mode == per_sampling.SUCCESSIVE and sampleable < request.batch_size):
            return ReplayReadiness(False, self.size_current, eligible, sampleable, "batch_unavailable")
        return ReplayReadiness(True, self.size_current, eligible, sampleable, "ready")

    @replay_device_sample
    def sample_batch(self, request: ReplayRequest, *, lineage: RNGOperation | None) -> PrioritizedReplayBatch:
        ready = self._readiness(request)
        if not ready.ready:
            raise ValueError(
                f"prioritized replay unavailable: {ready.reason}; "
                f"retained={ready.retained_transitions}, sampleable={ready.sampleable_units}"
            )
        priorities, eligible = self._population()
        receipt = per_sampling.sample_units(
            priorities,
            alpha=self.alpha,
            beta=self.beta,
            batch_size=request.batch_size,
            mode=self._sampler.mode,
            rng=self._sampler.rng,
        )
        if eligible is not None:
            receipt = replace(receipt, indices=eligible.slots(receipt.indices))
        indices, weights = receipt.indices, receipt.weights
        selected = torch.tensor(indices, dtype=torch.int64, device=self._effective_replay_device)
        select_rows = replay_row_selector(selected, transport=True)
        return PrioritizedReplayBatch(
            reward_layout=self.reward_layout,
            reward_evidence=None if self.reward_evidence is None else select_rows(self.reward_evidence),
            **{
                name: select_rows(getattr(self, name))
                for name in ("observations", "actions", "rewards", "next_observations", "dones", "next_action_masks", "legality_recorded")
            },
            loss_mask=torch.ones(request.batch_size, dtype=torch.bool, device=self._effective_replay_device),
            lengths=torch.ones(request.batch_size, dtype=torch.int64, device=self._effective_replay_device),
            unit_ids=torch.from_numpy(self.unit_ids[indices].copy()).to(self._effective_replay_device),
            weights=torch.from_numpy(weights.copy()).to(self._effective_replay_device),
            sampling=receipt,
        )

    @replay_local(mutation=True, ordinary_serialization=False)
    def update_priorities(self, indices: np.ndarray, td_errors: torch.Tensor) -> None:
        """Update immediate physical slots; durable callers use stable unit IDs."""
        priorities, maximum = self._prepare_priority_update(indices, td_errors, stable=False)
        self.priorities, self.max_priority = priorities, maximum

    @replay_local(mutation=True, ordinary_serialization=False)
    def update_unit_priorities(self, unit_ids: np.ndarray, td_errors: torch.Tensor) -> None:
        """Reject retired IDs rather than updating a new occupant of their slot."""
        priorities, maximum = self._prepare_priority_update(unit_ids, td_errors, stable=True)
        self.priorities, self.max_priority = priorities, maximum

    def _prepare_priority_update(self, indices: np.ndarray, td_errors: torch.Tensor, *, stable: bool) -> tuple[np.ndarray, float]:
        if stable:
            field = "unit_ids"
        else:
            field = "indices"
        if not isinstance(indices, np.ndarray) or indices.ndim != 1 or indices.dtype.kind not in "iu":
            raise ValueError(f"PER {field} must be a one-dimensional integer array")
        if stable and indices.dtype != np.int64:
            raise ValueError("PER unit_ids must have dtype int64")
        if not isinstance(td_errors, torch.Tensor) or td_errors.ndim != 1 or td_errors.shape != indices.shape or td_errors.is_complex():
            raise ValueError(f"PER td_errors shape/length must match {field} and contain real values")
        values = td_errors.detach().to(device="cpu", dtype=torch.float64).numpy()
        if not np.isfinite(values).all():
            position = int(np.flatnonzero(~np.isfinite(values))[0])
            raise ValueError(f"PER td_errors at {field}[{position}]={indices[position]} is not finite")
        slots = []
        for position, raw in enumerate(indices):
            index = int(raw)
            if stable:
                if index not in self._id_to_slot:
                    raise ValueError(f"PER stale or unknown unit ID {index} at unit_ids[{position}]")
                slots.append(self._id_to_slot[index])
            else:
                if not 0 <= index < self.size_current:
                    raise ValueError(f"PER indices[{position}]={index} is outside the active physical slots")
                slots.append(index)
        with np.errstate(over="ignore", invalid="ignore"):
            candidates = (np.abs(values) + 1e-6).astype(np.float32)
        invalid = np.flatnonzero(~np.isfinite(candidates) | (candidates <= 0))
        if invalid.size:
            position = int(invalid[0])
            raise ValueError(f"PER priority at {field}[{position}]={indices[position]} is not positive finite representable float32")
        reduced: dict[int, float] = {}
        for slot, priority in zip(slots, candidates, strict=True):
            if slot in reduced:
                reduced[slot] = max(reduced[slot], float(priority))
            else:
                reduced[slot] = float(priority)
        priorities = self.priorities.copy()
        for slot, priority in reduced.items():
            priorities[slot] = priority
        maximum = self.max_priority
        if reduced:
            maximum = max(maximum, max(reduced.values()))
        return priorities, maximum

    @replay_mutation
    def remap_priorities(self, rule: PriorityRule, *, active_stage: int) -> None:
        """Apply a stage change's rule to every retained priority, eligible or not, and to the running maximum."""
        stages = self._stage_runs.column(oldest=self._oldest_slot)
        mapped, maximum = mapped_priorities(
            rule, self.priorities[: self.size_current], stages, maximum=self.max_priority, active_stage=active_stage
        )
        with np.errstate(over="ignore", under="ignore"):
            stored = mapped.astype(np.float32)
        check_priorities(stored, stages)
        maximum = max(maximum, float(stored.max(initial=0.0)))
        self._insertion_priority(maximum)
        priorities = self.priorities.copy()
        priorities[: self.size_current] = stored
        self.priorities, self.max_priority = priorities, maximum

    @replay_mutation
    def anneal_beta(self, total_steps: int, current_step: int) -> None:
        if self.beta_annealing:
            if total_steps <= 0:
                return
            progress = min(current_step / total_steps, 1.0)
            self.beta = self.beta_initial + (1.0 - self.beta_initial) * progress

    @replay_read
    def size(self) -> int:
        return self.size_current

    @replay_read
    def __len__(self) -> int:
        return self.size_current

    @replay_mutation
    def clear(self) -> None:
        """Clear active storage, keeping the current annealed beta."""
        priorities = np.zeros(self.capacity, dtype=np.float32)
        unit_ids = np.full(self.capacity, -1, dtype=np.int64)
        reverse: dict[int, int] = {}
        self.size_current = self.position = 0
        for name in _STORAGE_FIELDS:
            setattr(self, name, None)
        self.action_dim, self.legality_mode = None, "unconstrained"
        self.priorities, self.unit_ids, self._id_to_slot = priorities, unit_ids, reverse
        self._stage_runs = StageRuns(())
        self.max_priority = 1.0

    @replay_read
    def stats(self) -> dict[str, Any]:
        memory_bytes = sum(value.numel() * value.element_size() for name in _STORAGE_FIELDS if (value := getattr(self, name)) is not None)
        # Retain the old empty/unallocated memory report; allocated arrays include priorities.
        if self.observations is not None:
            memory_bytes += self.priorities.nbytes
        return {
            "size": self.size_current,
            "capacity": self.capacity,
            "occupancy_ratio": self.size_current / self.capacity if self.capacity > 0 else 0.0,
            "memory_bytes": memory_bytes,
            "device": str(self.device),
            "beta": self.beta,
            "max_priority": self.max_priority,
            "priority_mean": float(self.priorities[: self.size_current].mean()) if self.size_current else 0.0,
        }

    @replay_local(mutation=False, ordinary_serialization=True)
    def serialize(self) -> dict:
        """Keep physical ring rows aligned with capacity-length priorities and position."""
        empty = self.size_current == 0
        state = {
            "replay_kind": PRIORITIZED_REPLAY_BUFFER_KIND,
            "reward_layout": layout_record(self.reward_layout),
            "format_version": PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION,
            "capacity": self.capacity,
            "alpha": self.alpha,
            "beta": self.beta,
            "beta_initial": self.beta_initial,
            "beta_annealing": self.beta_annealing,
            "priorities": torch.from_numpy(self.priorities.copy()),
            "max_priority": self.max_priority,
            "position": self.position,
            "size_current": self.size_current,
            "action_dim": None if empty else self.action_dim,
            "legality_mode": "unconstrained" if empty else self.legality_mode,
            "unit_ids": torch.from_numpy(self.unit_ids.copy()),
            "next_unit_id": self.next_unit_id,
            **self._sampler_metadata(self._sampler),
        }
        for name in _STORAGE_FIELDS:
            value = getattr(self, name)
            if empty or value is None:
                state[name] = None
            else:
                state[name] = value[: self.size_current].detach().cpu().clone()
        return state

    @staticmethod
    def _require_int(value: object, field: str, *, minimum: int, maximum: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"PER checkpoint {field} must be an integer; got {value!r}. Regenerate the checkpoint.")
        if not minimum <= value <= maximum:
            raise ValueError(f"PER checkpoint {field}={value} is outside [{minimum}, {maximum}]. Regenerate the checkpoint.")
        return value

    @staticmethod
    def _require_float(value: object, field: str, *, minimum: float, maximum: float) -> float:
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
            raise ValueError(f"PER checkpoint {field} must be a finite number; got {value!r}. Regenerate the checkpoint.")
        result = float(value)
        if not minimum <= result <= maximum:
            raise ValueError(f"PER checkpoint {field}={result} is outside [{minimum}, {maximum}]. Regenerate the checkpoint.")
        return result

    @staticmethod
    def _require_tensor(
        state: Mapping[str, Any], field: str, *, dtype: torch.dtype, shape: tuple[int, ...], prefix: ReplayPrefix
    ) -> torch.Tensor:
        value = state[field]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"PER checkpoint {field} must be a tensor; got {type(value).__name__}. Regenerate the checkpoint.")
        if value.dtype is not dtype:
            raise ValueError(f"PER checkpoint {field} dtype is {value.dtype}; expected {dtype}. Regenerate the checkpoint.")
        if tuple(value.shape) != shape:
            raise ValueError(f"PER checkpoint {field} shape is {tuple(value.shape)}; expected {shape}. Regenerate the checkpoint.")
        if dtype.is_floating_point:
            prefix.require(
                lambda: bool(torch.isfinite(value).all()),
                f"PER checkpoint {field} must contain only finite values. Regenerate the checkpoint.",
                (value,),
            )
        return prefix.tensor(value)

    @staticmethod
    def _require_cpu_column(state: Mapping[str, Any], field: str, *, dtype: torch.dtype, capacity: int) -> np.ndarray:
        """View one capacity-length column of the ring in its CPU transport."""
        value = state[field]
        if type(value) is not torch.Tensor:
            raise ValueError(f"PER checkpoint {field} must be a tensor; got {type(value).__name__}. Regenerate the checkpoint.")
        if value.dtype is not dtype:
            raise ValueError(f"PER checkpoint {field} dtype is {value.dtype}; expected {dtype}. Regenerate the checkpoint.")
        if tuple(value.shape) != (capacity,):
            raise ValueError(f"PER checkpoint {field} shape is {tuple(value.shape)}; expected {(capacity,)}. Regenerate the checkpoint.")
        if value.device.type != "cpu":
            raise ValueError(f"PER checkpoint {field} must be on the CPU; got {value.device}. Regenerate the checkpoint.")
        return value.detach().numpy()

    @classmethod
    def _validate_identity(cls, state: Mapping[str, Any], capacity: int, size: int, *, prefix: ReplayPrefix) -> tuple[np.ndarray, int]:
        unit_ids = cls._require_cpu_column(state, "unit_ids", dtype=torch.int64, capacity=capacity)
        counter = prefix.scalar(
            state["next_unit_id"], lambda value: cls._require_int(value, "next_unit_id", minimum=0, maximum=_MAX_UNIT_COUNTER)
        )
        live = unit_ids[:size]
        prefix.require(
            lambda: not (np.any(live < 0) or np.any(live >= counter) or len(np.unique(live)) != size),
            "PER live unit_ids must be unique nonnegative IDs strictly below next_unit_id",
            (unit_ids,),
        )
        prefix.require(lambda: not bool(np.any(unit_ids[size:] != -1)), "PER inactive unit_ids must use -1", (unit_ids,))
        if prefix.planning:
            return unit_ids, counter
        return unit_ids.copy(), counter

    def _validate_checkpoint_ring(self, state: Mapping[str, Any], prefix: ReplayPrefix) -> tuple[int, float, int, int, np.ndarray, float]:
        capacity = prefix.scalar(state["capacity"], lambda value: self._require_int(value, "capacity", minimum=1, maximum=2**63 - 1))
        if capacity != self.capacity:
            raise ValueError(
                f"PER checkpoint capacity is {capacity}; current capacity is {self.capacity}. "
                "Regenerate the checkpoint for this configuration."
            )
        alpha = prefix.scalar(state["alpha"], lambda value: self._require_float(value, "alpha", minimum=0.0, maximum=1.0))
        if alpha != self.alpha:
            raise ValueError(f"PER checkpoint alpha is {alpha}; current alpha is {self.alpha}. Regenerate the checkpoint.")
        initial = prefix.scalar(state["beta_initial"], lambda value: self._require_float(value, "beta_initial", minimum=0.0, maximum=1.0))
        if initial != self.beta_initial:
            raise ValueError(
                f"PER checkpoint beta_initial is {initial}; current beta_initial is {self.beta_initial}. Regenerate the checkpoint."
            )
        annealing = state["beta_annealing"]
        if type(annealing) is not bool:
            raise ValueError("PER checkpoint beta_annealing must be a boolean. Regenerate the checkpoint.")
        if annealing != self.beta_annealing:
            raise ValueError(
                f"PER checkpoint beta_annealing is {annealing}; current beta_annealing is {self.beta_annealing}. Regenerate the checkpoint."
            )
        beta = prefix.scalar(state["beta"], lambda value: self._require_float(value, "beta", minimum=initial, maximum=1.0))
        if not annealing and beta != initial:
            raise ValueError("PER checkpoint beta must equal beta_initial when beta annealing is disabled. Regenerate the checkpoint.")
        size = prefix.scalar(state["size_current"], lambda value: self._require_int(value, "size_current", minimum=0, maximum=capacity))
        position = prefix.scalar(state["position"], lambda value: self._require_int(value, "position", minimum=0, maximum=capacity - 1))
        if size < capacity and position != size:
            raise ValueError(f"PER checkpoint position is {position}; expected {size} before wrap. Regenerate the checkpoint.")
        priorities = self._require_cpu_column(state, "priorities", dtype=torch.float32, capacity=capacity)
        prefix.require(
            lambda: bool(np.isfinite(priorities).all()),
            "PER checkpoint priorities must contain only finite values. Regenerate the checkpoint.",
            (priorities,),
        )
        prefix.require(
            lambda: not (np.any(priorities[:size] <= 0) or np.any(priorities[size:] < 0)),
            "PER checkpoint priorities are outside the valid positive/zero ranges. Regenerate the checkpoint.",
            (priorities,),
        )
        maximum = prefix.scalar(
            state["max_priority"], lambda value: self._require_float(value, "max_priority", minimum=0.0, maximum=float("inf"))
        )
        if maximum <= 0:
            raise ValueError("PER checkpoint max_priority must be positive. Regenerate the checkpoint.")
        prefix.require(
            lambda: not (size and maximum < float(priorities[:size].max())),
            "PER checkpoint max_priority is below an active priority. Regenerate the checkpoint.",
            (priorities,),
        )
        return capacity, beta, size, position, priorities, maximum

    def _serialized_validation(
        self, state: Mapping[str, Any], *, expected_obs_dim: int | None, prefix: ReplayPrefix
    ) -> _ValidatedPrioritizedState:
        if not isinstance(state, Mapping):
            raise ValueError(f"Prioritized replay checkpoint payload must be a mapping; got {type(state).__name__}.")
        version = state.get("format_version")
        if type(version) is not int or version != PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION:
            prefix.scalar(version, lambda value: None)
            raise ValueError(f"PER checkpoint requires current format_version {PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}; got {version!r}")
        expected_keys = PRIORITIZED_REPLAY_BUFFER_STATE_KEYS
        kind = state.get("replay_kind")
        prefix.opaque(kind)
        if kind != PRIORITIZED_REPLAY_BUFFER_KIND:
            raise ValueError(
                f"PER checkpoint replay_kind is {state.get('replay_kind')!r}; expected 'prioritized'. Regenerate the checkpoint."
            )
        prefix.keys(state, expected_keys)
        if set(state) != expected_keys:
            raise ValueError(
                f"PER checkpoint key set mismatch: missing={sorted(expected_keys - set(state))}, "
                f"unknown={sorted(set(state) - expected_keys)}. Regenerate the checkpoint."
            )
        require_layout(self.reward_layout, state["reward_layout"], prefix)
        capacity, beta, size, position, priorities, maximum = self._validate_checkpoint_ring(state, prefix)
        self._insertion_priority(maximum)
        mode = state["legality_mode"]
        if type(mode) is not str or mode not in ("unconstrained", "recorded"):
            raise ValueError("PER checkpoint legality_mode is unsupported")
        geometry = state["action_dim"]
        if mode == "recorded":
            prefix.scalar(geometry, lambda value: self._require_int(value, "action_dim", minimum=1, maximum=2**63 - 1))
            if self.action_dim is not None and geometry != self.action_dim:
                raise ValueError("PER checkpoint action_dim differs from current buffer vocabulary")
        elif geometry is not None:
            raise ValueError("Unconstrained PER cannot claim an action width")
        tensors: dict[str, Any] = dict.fromkeys(_STORAGE_FIELDS)
        obs_dim = None
        if not size:
            if any(state[name] is not None for name in _STORAGE_FIELDS):
                raise ValueError("Empty PER checkpoint tensor fields must be null. Regenerate the checkpoint.")
            if geometry is not None or mode != "unconstrained":
                raise ValueError("Unallocated empty PER cannot claim captured action metadata")
        else:
            observations = state["observations"]
            if not isinstance(observations, torch.Tensor) or observations.ndim != 2:
                raise ValueError("PER checkpoint observations must be a 2D tensor. Regenerate the checkpoint.")
            obs_dim = observations.shape[1]
            if obs_dim <= 0:
                raise ValueError("PER checkpoint observations obs_dim must be positive. Regenerate the checkpoint.")
            prefix.opaque(expected_obs_dim)
            if expected_obs_dim is not None and obs_dim != expected_obs_dim:
                raise ValueError(
                    f"PER checkpoint obs_dim is {obs_dim}; expected current obs_dim {expected_obs_dim}. Regenerate the checkpoint."
                )
            if self.observations is not None and obs_dim != self.observations.shape[1]:
                raise ValueError(
                    f"PER checkpoint obs_dim is {obs_dim}; current buffer obs_dim is {self.observations.shape[1]}. "
                    "Regenerate the checkpoint."
                )
            for name in _PER_TENSOR_FIELDS:
                shape, dtype = _per_tensor_spec(name, size, obs_dim)
                tensors[name] = self._require_tensor(state, name, dtype=dtype, shape=shape, prefix=prefix)
                if tensors[name].device != observations.device:
                    raise ValueError("PER checkpoint row tensor devices must agree")
            prefix.require(
                lambda: not bool((tensors["actions"] < 0).any()), "PER checkpoint actions must be nonnegative", (tensors["actions"],)
            )
            evidence = state["reward_evidence"]
            require_evidence(self.reward_layout, evidence, tensors["rewards"], prefix=prefix)
            if evidence is not None:
                tensors["reward_evidence"] = prefix.tensor(evidence)
            recorded = self._require_tensor(state, "legality_recorded", dtype=torch.bool, shape=(size,), prefix=prefix)
            if recorded.device != observations.device:
                raise ValueError("PER checkpoint legality devices must agree with rows")
            tensors["legality_recorded"] = recorded
            stages = self._require_tensor(state, "collected_stage", dtype=torch.int32, shape=(size,), prefix=prefix)
            if stages.device != observations.device:
                raise ValueError("PER checkpoint collected_stage device must agree with rows")
            prefix.require(lambda: not bool((stages < 0).any()), "PER checkpoint collected_stage must be nonnegative", (stages,))
            tensors["collected_stage"] = stages
            if mode == "recorded":
                assert geometry is not None
                masks = self._require_tensor(state, "next_action_masks", dtype=torch.bool, shape=(size, geometry), prefix=prefix)
                prefix.masks(masks, tensors["dones"], action_dim=geometry)
                if not prefix.planning and not bool(recorded.all()):
                    raise HistoricalLegalityUnavailable("current PER contains unrecorded successor legality")
                prefix.values.append(recorded)
                prefix.require(
                    lambda: not bool((tensors["actions"] >= geometry).any()),
                    "PER checkpoint actions exceed the declared vocabulary",
                    (tensors["actions"],),
                )
                tensors["next_action_masks"] = masks
            else:
                if state["next_action_masks"] is not None:
                    raise ValueError("Unconstrained PER cannot claim recorded masks or partial capture")
                prefix.require(
                    lambda: not bool(recorded.any()), "Unconstrained PER cannot claim recorded masks or partial capture", (recorded,)
                )
        unit_ids, counter = self._validate_identity(state, capacity, size, prefix=prefix)
        sampler = self._sampler_validation(state, prefix=prefix)
        prefix.finish()
        return _ValidatedPrioritizedState(
            **tensors,
            reward_layout=self.reward_layout,
            beta=beta,
            priorities=priorities.copy(),
            max_priority=maximum,
            position=position,
            size_current=size,
            obs_dim=obs_dim,
            action_dim=geometry,
            legality_mode=mode,
            unit_ids=unit_ids,
            next_unit_id=counter,
            sampler=sampler,
        )

    def _validate_serialized(self, state: Mapping[str, Any], *, expected_obs_dim: int | None) -> _ValidatedPrioritizedState:
        return self._serialized_validation(state, expected_obs_dim=expected_obs_dim, prefix=ReplayPrefix(planning=False))

    def _materialize_serialized(self, state: _ValidatedPrioritizedState) -> _PrioritizedRestoreCandidate:
        if not isinstance(state, _ValidatedPrioritizedState):
            raise ValueError("PER materialization requires validated replay state")
        owned = clone_transport(
            {
                "replay_kind": PRIORITIZED_REPLAY_BUFFER_KIND,
                "reward_layout": layout_record(state.reward_layout),
                "format_version": PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION,
                "capacity": self.capacity,
                "alpha": self.alpha,
                "beta": state.beta,
                "beta_initial": self.beta_initial,
                "beta_annealing": self.beta_annealing,
                "priorities": state.priorities,
                "max_priority": state.max_priority,
                "position": state.position,
                "size_current": state.size_current,
                "action_dim": state.action_dim,
                "legality_mode": state.legality_mode,
                "unit_ids": state.unit_ids,
                "next_unit_id": state.next_unit_id,
                **self._sampler_metadata(state.sampler),
                **{name: getattr(state, name) for name in _STORAGE_FIELDS},
            }
        )
        # The copies are private, so each column becomes a tensor in place. Validation refuses anything else.
        for name in ("priorities", "unit_ids"):
            if type(owned[name]) is np.ndarray:
                owned[name] = torch.from_numpy(owned[name])
        # A prior DTO is not authorization: validate a new owned snapshot against
        # the current destination before preparing storage or issuing its token.
        state = self._validate_serialized(owned, expected_obs_dim=state.obs_dim)
        storage: dict[str, torch.Tensor | None] = {}
        for name in _STORAGE_FIELDS:
            value = getattr(state, name)
            if value is None:
                storage[name] = None
            else:
                allocated = torch.zeros((self.capacity, *value.shape[1:]), dtype=value.dtype, device=self._effective_replay_device)
                allocated[: state.size_current].copy_(value.to(self._effective_replay_device))
                storage[name] = allocated
        stage_runs = StageRuns(())
        if state.collected_stage is not None:
            oldest = (state.position - state.size_current) % self.capacity
            stage_runs = StageRuns.from_column(state.collected_stage.cpu().numpy(), oldest=oldest)
        return _PrioritizedRestoreCandidate(
            **storage,
            reward_layout=self.reward_layout,
            beta=state.beta,
            priorities=state.priorities.copy(),
            max_priority=state.max_priority,
            position=state.position,
            size_current=state.size_current,
            action_dim=state.action_dim,
            legality_mode=state.legality_mode,
            unit_ids=state.unit_ids.copy(),
            next_unit_id=state.next_unit_id,
            sampler=self._clone_sampler(state.sampler),
            stage_runs=stage_runs,
        )

    def _prepare_serialized(self, state: Mapping[str, Any], *, expected_obs_dim: int | None) -> _PrioritizedRestoreCandidate:
        return self._materialize_serialized(self._validate_serialized(state, expected_obs_dim=expected_obs_dim))

    @replay_local(mutation=False, ordinary_serialization=False)
    def validate_serialized(self, state: Mapping[str, Any], *, expected_obs_dim: int | None) -> _ValidatedPrioritizedState:
        """Validate the current PER wire format without mutating live storage."""
        return self._validate_serialized(state, expected_obs_dim=expected_obs_dim)

    @replay_device_prepare
    def materialize_validated(self, state: _ValidatedPrioritizedState, *, lineage: RNGOperation | None) -> object:
        return self._materialize_serialized(state)

    @replay_device_prepare
    def prepare_serialized(self, state: Mapping[str, Any], *, expected_obs_dim: int | None, lineage: RNGOperation | None) -> object:
        return self._prepare_serialized(state, expected_obs_dim=expected_obs_dim)

    def load_prepared(self, candidate: object, *, lineage: RNGOperation | None) -> None:
        with self._device_operation("install", lineage, "load_prepared", (candidate,), {}, mutation=False) as lease:
            if type(candidate) is not PreparedReplay:
                raise ValueError("Prepared replay is foreign, fabricated or already consumed")
            self._validate_replay(candidate, lease)
            material = self._prepared_payload(candidate)
            if not isinstance(material, _PrioritizedRestoreCandidate):
                raise ValueError("PER installation requires a prepared restore candidate")
            storage = {name: None if (value := getattr(material, name)) is None else value.detach().clone() for name in _STORAGE_FIELDS}
            priorities, unit_ids = material.priorities.copy(), material.unit_ids.copy()
            reverse = {int(unit): slot for slot, unit in enumerate(unit_ids[: material.size_current])}
            sampler = self._clone_sampler(material.sampler)

            installation_identity = object()

            def publish() -> None:
                for name, value in storage.items():
                    setattr(self, name, value)
                self.beta, self.priorities, self.max_priority = material.beta, priorities, material.max_priority
                self.position, self.size_current = material.position, material.size_current
                self.action_dim, self.legality_mode = material.action_dim, material.legality_mode
                self._stage_runs, self._eligible_stages = material.stage_runs.copy(), None
                self.unit_ids, self.next_unit_id, self._id_to_slot = unit_ids, material.next_unit_id, reverse
                self._sampler = sampler

            self._validate_replay(candidate, lease)
            self._publish_replay(candidate, publish)
            self._installation_identity = installation_identity

    def stage_native_restore(
        self, state: Mapping[str, Any], *, expected_obs_dim: int, parent_plan: object, lineage: RNGOperation | None
    ) -> StagedReplayData:
        """Own complete PER storage and the reverse index before native publication."""
        from townlet.population.vectorized import validate_native_population_data

        validate_native_population_data(plan=parent_plan, owner=self)
        with self._device_operation(
            "prepare", lineage, "stage_native_restore", (state,), {"expected_obs_dim": expected_obs_dim}, mutation=False
        ):
            validate_native_population_data(plan=parent_plan, owner=self)
            if (
                not isinstance(state, Mapping)
                or "format_version" not in state
                or type(state["format_version"]) is not int
                or state["format_version"] != PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
            ):
                raise ValueError(f"Native PER restore requires current format_version {PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}")
            material = self._prepare_serialized(state, expected_obs_dim=expected_obs_dim)
            payload = _NativePrioritizedPayload(
                material,
                {int(unit): slot for slot, unit in enumerate(material.unit_ids[: material.size_current])},
                (self.alpha, self.beta_initial, self.beta_annealing),
            )
            data = self._issue_native_replay_data(payload, parent_plan=parent_plan)
        return data

    def install_native_restore(
        self, data: object, *, parent_plan: object, attempt: object, restored: object, lineage: RNGOperation | None
    ) -> None:
        """Assign preallocated PER state under the actual source-entered C finalizer."""
        from townlet.environment.restore_attempt import validate_restore_finalizer

        with self._owner_operation(mutation=False):
            self._native_replay_payload(data, parent_plan=parent_plan)
            validate_restore_finalizer(attempt=attempt, owner=self, restored=restored)
        with self._device_operation("install", lineage, "install_native_restore", (data,), {}, mutation=False):
            payload = self._native_replay_payload(data, parent_plan=parent_plan)
            validate_restore_finalizer(attempt=attempt, owner=self, restored=restored)
            if not isinstance(payload, _NativePrioritizedPayload) or not isinstance(data, StagedReplayData):
                raise ValueError("Native PER installation requires its owned storage data")
            if payload.configuration != (self.alpha, self.beta_initial, self.beta_annealing):
                raise ValueError("Native PER configuration changed after staging")
            material = payload.material

            installation_identity = object()

            def publish() -> None:
                for name in _STORAGE_FIELDS:
                    setattr(self, name, getattr(material, name))
                self.beta, self.priorities, self.max_priority = material.beta, material.priorities, material.max_priority
                self.position, self.size_current = material.position, material.size_current
                self.action_dim, self.legality_mode = material.action_dim, material.legality_mode
                self._stage_runs, self._eligible_stages = material.stage_runs.copy(), None
                self.unit_ids, self.next_unit_id, self._id_to_slot = material.unit_ids, material.next_unit_id, payload.reverse
                self._sampler = material.sampler

            self._publish_native_replay_data(data, publish)
            self._installation_identity = installation_identity

    def load_from_serialized(self, state: Mapping[str, Any], *, lineage: RNGOperation | None) -> None:
        validated = self.validate_serialized(state, expected_obs_dim=None)
        with process_rng_domain().hold_restore_membership(lineage=lineage):
            self.load_prepared(self.materialize_validated(validated, lineage=lineage), lineage=lineage)
