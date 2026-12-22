"""Uniform replay with owned successor legality.

The original push/sample pair explicitly serves unconstrained public callers.
Constrained producers use push_recorded with actual successor action sets.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any

import numpy as np
import torch

from townlet.exploration.rng_custody import RNGOperation, process_rng_domain
from townlet.training.replay_contract import (
    FlatReplayRequest,
    HistoricalLegalityUnavailable,
    ModeSamplingReceipt,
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
from townlet.training.replay_stages import EligibleSlots, StagedReplay, StageRuns
from townlet.training.reward_evidence import RewardLayout, layout_record, require_evidence, require_layout

REPLAY_BUFFER_FORMAT_VERSION = 10  # Each row records the practice stage it was collected in.
REPLAY_BUFFER_KIND = "standard"
_ROW_FIELDS = ("observations", "actions", "rewards", "next_observations", "dones")
_STORAGE_FIELDS = (*_ROW_FIELDS, "reward_evidence", "next_action_masks", "legality_recorded", "collected_stage")
REPLAY_BUFFER_STATE_KEYS = frozenset({"replay_kind", "format_version", "capacity", "size", "position", *_ROW_FIELDS}) | {
    "action_dim",
    "legality_mode",
    "next_action_masks",
    "legality_recorded",
    "collected_stage",
    "reward_evidence",
    "reward_layout",
}


@dataclass(frozen=True, slots=True)
class UniformReplayBatch(ReplayBatch):
    """A batch of flat delivered transitions."""

    def __post_init__(self) -> None:
        ReplayBatch.__post_init__(self)
        if self.observations.ndim != 2:
            raise ValueError("uniform batches contain flat transition rows")


@dataclass(frozen=True)
class _ReplayRows:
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
class _ReplayRestoreCandidate(_ReplayRows):
    size: int
    position: int
    has_wrapped: bool
    action_dim: int | None
    legality_mode: str
    stage_runs: StageRuns


@dataclass(frozen=True)
class _ValidatedReplayState(_ReplayRows):
    size: int
    position: int
    obs_dim: int | None
    action_dim: int | None
    legality_mode: str


@dataclass(frozen=True, slots=True)
class _RowBlock:
    """A private, contiguous CPU copy of newly written ring slots."""

    start: int
    count: int
    columns: dict[str, torch.Tensor]

    def tail(self, offset: int) -> _RowBlock:
        return _RowBlock(self.start + offset, self.count - offset, {name: value[offset:] for name, value in self.columns.items()})


@dataclass(frozen=True, slots=True)
class CapturedRows:
    """Immutable boundary data. Assemble the public physical ring only when requested."""

    header: dict[str, Any]
    _blocks: tuple[_RowBlock, ...]
    copied_rows: int
    copied_bytes: int

    def materialize(self) -> dict[str, Any]:
        result = deepcopy(self.header)
        physical = sorted(self._blocks, key=lambda x: x.start)
        for name in _STORAGE_FIELDS:
            if not self._blocks or name not in self._blocks[0].columns:
                result[name] = None
                continue
            # Cat makes one independent allocation even for a single block.
            result[name] = torch.cat([b.columns[name] for b in physical])
        return result


class ReplayBuffer(StagedReplay):
    """FIFO uniform storage."""

    _flat_wire_version = REPLAY_BUFFER_FORMAT_VERSION

    def _init_custody(self, device: torch.device) -> None:
        self._init_device_custody(device)

    _local_cuda_contracts = MappingProxyType(
        {
            "push": "REPLAY_BUFFER_PUSH_CUDA",
            "push_recorded": "REPLAY_BUFFER_PUSH_RECORDED_CUDA",
            "readiness": "REPLAY_BUFFER_READINESS_CUDA",
            "serialize": "REPLAY_BUFFER_SERIALIZE_CUDA",
            "capture_rows": "REPLAY_BUFFER_SERIALIZE_CUDA",
            "validate_serialized": "REPLAY_BUFFER_VALIDATE_SERIALIZED_CUDA",
            "load_from_serialized": "REPLAY_BUFFER_LOAD_VALIDATION_CUDA",
        }
    )

    def _replay_children(self, value: object) -> tuple[object, ...]:
        if isinstance(value, (_ValidatedReplayState, _ReplayRestoreCandidate)):
            return tuple(getattr(value, field.name) for field in fields(value))
        return super()._replay_children(value)

    def _replay_inventory(
        self, route: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> tuple[torch.device | None, tuple[object, ...]]:
        if route == "load_prepared":
            return self._flat_install_inventory(self._replay_argument(args, kwargs, 0, "candidate"))
        retained = tuple(getattr(self, name) for name in _STORAGE_FIELDS)
        if route in ("push", "push_recorded"):
            return self._push_inventory(route, args, kwargs, retained, size=self.size)
        if route == "readiness":
            return None, (self.legality_recorded,)
        if route == "serialize":
            return None, (retained if self.size else ())
        if route in ("validate_serialized", "prepare_serialized", "load_from_serialized", "stage_native_restore"):
            return self._transport_inventory(
                self._replay_argument(args, kwargs, 0, "state"),
                "prepare_serialized" if route == "stage_native_restore" else route,
                kwargs.get("expected_obs_dim"),
                count_field="size",
            )
        if route == "materialize_validated":
            state = self._replay_argument(args, kwargs, 0, "state")
            if not isinstance(state, _ValidatedReplayState):
                return None, ()
            values = (state, *retained)
            if type(state.size) is int and state.size > 0:
                return self.device, values
            return None, values
        if route in ("sample", "sample_batch"):
            return self._sample_inventory(
                route, args, kwargs, retained, size=self._eligible_rows(), mode=None, with_replacement=False, strict=True
            )
        return None, retained

    def __init__(self, capacity: int, device: torch.device, *, reward_layout: RewardLayout | None = None):
        self.capacity = capacity
        self.device = device
        self.position = self.size = 0
        self._captured_rows: CapturedRows | None = None
        self._capture_versions: tuple[tuple[int, int], ...] | None = None
        self._written = 0
        self.has_wrapped = False
        self.action_dim: int | None = None
        self.legality_mode = "unconstrained"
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
        self._init_custody(device)

    @property
    @replay_read
    def retained_transitions(self) -> int:
        return self.size

    def _highest_stage(self) -> int:
        return self._stage_runs.highest

    def _eligible_rows(self) -> int:
        if self._eligible_stages is None:
            return self.size
        return self._stage_runs.eligible_rows(self._eligible_stages)

    def _eligible_slots(self, eligible: tuple[bool, ...]) -> EligibleSlots:
        return self._stage_runs.eligible_slots(eligible, oldest=(self.position - self.size) % self.capacity, capacity=self.capacity)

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
            raise ValueError("observations must be float32 [batch, obs_dim] with positive observation width")
        batch_size, obs_dim = observations.shape
        if batch_size > self.capacity:
            raise ValueError(f"batch_size ({batch_size}) exceeds buffer capacity ({self.capacity})")
        if next_observations.shape != observations.shape or next_observations.dtype != torch.float32:
            raise ValueError("next_observations must match observations shape and float32 dtype")
        for name, value, dtype in (
            ("actions", actions, torch.int64),
            ("rewards", rewards, torch.float32),
            ("dones", dones, torch.bool),
        ):
            if not isinstance(value, torch.Tensor) or value.shape != (batch_size,) or value.dtype != dtype:
                raise ValueError(f"{name} must have shape ({batch_size},) and dtype {dtype}")
        prefix.require(lambda: not bool((actions < 0).any()), "actions must be nonnegative", (actions,))
        if self.observations is not None and obs_dim != self.observations.shape[1]:
            raise ValueError(f"observations obs_dim ({obs_dim}) != current buffer obs_dim ({self.observations.shape[1]})")
        for name, tensor_value in (
            ("observations", observations),
            ("next_observations", next_observations),
            ("rewards", rewards),
        ):
            prefix.require(lambda: bool(torch.isfinite(tensor_value).all()), f"{name} must contain only finite values", (tensor_value,))
        return batch_size

    @replay_local(mutation=True, ordinary_serialization=False)
    def push(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:
        """Preserve the unconstrained public adapter without claiming capture.

        After an action vocabulary has been supplied, this adapter explicitly
        declares every action in it legal. Constrained callers use push_recorded.
        Its rows belong to stage 0, the only stage without a practice plan.
        """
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
        """Store delivered rewards, actual successor action sets and the stage the rows were collected in."""
        stage = self._admitted_stage(collected_stage)
        if not isinstance(next_action_masks, torch.Tensor) or next_action_masks.ndim != 2:
            raise ValueError("next_action_masks must be a bool tensor of shape [batch, action_dim]")
        validate_successor_masks(next_action_masks, dones, action_dim=next_action_masks.shape[1])
        self._push(observations, actions, rewards, next_observations, dones, next_action_masks, reward_evidence, stage)

    def _push(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        dones: torch.Tensor,
        masks: torch.Tensor | None,
        reward_evidence: torch.Tensor | None,
        stage: int,
    ) -> None:
        prefix = ReplayPrefix(planning=False)
        batch_size = self._validate_push(observations, actions, rewards, next_observations, dones, prefix=prefix)
        require_evidence(self.reward_layout, reward_evidence, rewards, prefix=None)
        width = None
        if masks is not None:
            prefix.masks(masks, dones, action_dim=masks.shape[1])
            width = masks.shape[1]
        action_dim = self._push_action_dim(actions, width, size=self.size, prefix=prefix)
        if batch_size == 0:
            return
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
        moved = {name: value.detach().to(self._effective_replay_device).clone() for name, value in values.items()}
        if masks is not None:
            moved["next_action_masks"] = masks.detach().to(self._effective_replay_device).clone()
        storage = {name: getattr(self, name) for name in _STORAGE_FIELDS}
        for name, value in moved.items():
            if storage[name] is None:
                storage[name] = torch.zeros((self.capacity, *value.shape[1:]), dtype=value.dtype, device=self._effective_replay_device)
        if action_dim is not None and self.action_dim is None and self.size:
            # Earlier live calls explicitly used the unconstrained adapter.
            storage["next_action_masks"][: self.size].fill_(True)
            storage["legality_recorded"][: self.size].fill_(True)
        indices = (torch.arange(batch_size, device=self._effective_replay_device) + self.position) % self.capacity
        if self._captured_rows is not None and self._row_versions() != self._capture_versions:
            self._captured_rows = None
        for name, value in moved.items():
            storage[name][indices] = value
        for name, value in storage.items():
            setattr(self, name, value)
        self.action_dim = action_dim
        if action_dim is not None:
            self.legality_mode = "recorded"
        else:
            self.legality_mode = "unconstrained"
        self._stage_runs.append(batch_size, stage, evicted=max(0, self.size + batch_size - self.capacity))
        self.position = (self.position + batch_size) % self.capacity
        self.size = min(self.size + batch_size, self.capacity)
        if self._captured_rows is not None:
            self._written += batch_size
            self._capture_versions = self._row_versions()
        self.has_wrapped = self.size == self.capacity

    def _indices(self, batch_size: int) -> torch.Tensor:
        self._require_int(batch_size, "batch_size", minimum=0, maximum=2**63 - 1)
        if self.size < batch_size:
            raise ValueError(f"Buffer size ({self.size}) < batch_size ({batch_size})")
        if self.observations is None:
            raise ValueError("Cannot sample an unallocated empty replay buffer")
        if self._eligible_stages is None:
            return torch.randperm(self.size, device=self._effective_replay_device)[:batch_size]
        eligible = self._eligible_slots(self._eligible_stages)
        if eligible.count < batch_size:
            raise ValueError(f"Eligible rows ({eligible.count}) < batch_size ({batch_size})")
        positions = torch.randperm(eligible.count, device=self._effective_replay_device)[:batch_size]
        return torch.from_numpy(eligible.slots(positions.cpu().numpy())).to(self._effective_replay_device)

    @replay_device_sample
    def sample(self, batch_size: int, *, lineage: RNGOperation | None) -> dict[str, torch.Tensor]:
        """Preserve the public without-replacement transition dictionary adapter."""
        indices = self._indices(batch_size)
        select_rows = replay_row_selector(indices, transport=False)
        result = {
            name: select_rows(getattr(self, name)).clone() for name in ("observations", "actions", "rewards", "next_observations", "dones")
        }
        result["mask"] = torch.ones(batch_size, dtype=torch.bool, device=self._effective_replay_device)
        if self.reward_evidence is not None:
            result["reward_evidence"] = select_rows(self.reward_evidence).clone()
        if self.next_action_masks is not None:
            assert self.legality_recorded is not None
            result["next_action_masks"] = select_rows(self.next_action_masks).clone()
            result["legality_recorded"] = select_rows(self.legality_recorded).clone()
        return result

    @staticmethod
    def _check_request(request: ReplayRequest) -> None:
        if type(request) is not FlatReplayRequest or not request.matches(sampling_mode=None):
            raise ValueError("uniform replay supports flat transitions sampled uniformly without replacement")

    @replay_local(mutation=False, ordinary_serialization=False)
    def readiness(self, request: ReplayRequest) -> ReplayReadiness:
        return self._readiness(request)

    def _readiness(self, request: ReplayRequest) -> ReplayReadiness:
        self._check_request(request)
        qualified = self.action_dim is not None and self.legality_recorded is not None and bool(self.legality_recorded[: self.size].all())
        eligible = self._eligible_rows()
        if qualified:
            sampleable = eligible
        else:
            sampleable = 0
        if self.size and not eligible:
            return ReplayReadiness(False, self.size, eligible, sampleable, "no_eligible_examples")
        if eligible < request.min_transitions:
            return ReplayReadiness(False, self.size, eligible, sampleable, "warmup")
        if sampleable < request.batch_size:
            return ReplayReadiness(False, self.size, eligible, sampleable, "batch_unavailable")
        return ReplayReadiness(True, self.size, eligible, sampleable, "ready")

    @replay_device_sample
    def sample_batch(self, request: ReplayRequest, *, lineage: RNGOperation | None) -> UniformReplayBatch:
        ready = self._readiness(request)
        if not ready.ready:
            raise ValueError(
                f"uniform replay unavailable: {ready.reason}; retained={ready.retained_transitions}, sampleable={ready.sampleable_units}"
            )
        indices = self._indices(request.batch_size)
        select_rows = replay_row_selector(indices, transport=True)
        weights = np.ones(request.batch_size, dtype=np.float64)
        receipt = ModeSamplingReceipt(
            indices.detach().cpu().numpy().astype(np.int64, copy=True),
            weights,
            ready.sampleable_units,
            1.0 / (ready.sampleable_units - np.arange(request.batch_size, dtype=np.float64)),
            "transition",
            "unit_weights",
            mode="uniform_without_replacement",
        )
        assert self.observations is not None and self.actions is not None and self.rewards is not None
        assert self.next_observations is not None and self.dones is not None
        assert self.next_action_masks is not None and self.legality_recorded is not None
        return UniformReplayBatch(
            reward_layout=self.reward_layout,
            reward_evidence=None if self.reward_evidence is None else select_rows(self.reward_evidence),
            observations=select_rows(self.observations),
            actions=select_rows(self.actions),
            rewards=select_rows(self.rewards),
            next_observations=select_rows(self.next_observations),
            dones=select_rows(self.dones),
            next_action_masks=select_rows(self.next_action_masks),
            legality_recorded=select_rows(self.legality_recorded),
            loss_mask=torch.ones(request.batch_size, dtype=torch.bool, device=self._effective_replay_device),
            lengths=torch.ones(request.batch_size, dtype=torch.int64, device=self._effective_replay_device),
            unit_ids=indices,
            weights=torch.from_numpy(weights.copy()).to(self._effective_replay_device),
            sampling=receipt,
        )

    @replay_read
    def __len__(self) -> int:
        return self.size

    @replay_mutation
    def clear(self) -> None:
        """Deallocate active replay."""
        self._captured_rows = None
        self.size = self.position = 0
        self.has_wrapped = False
        self.action_dim = None
        self.legality_mode = "unconstrained"
        for name in _STORAGE_FIELDS:
            setattr(self, name, None)
        self._stage_runs = StageRuns(())

    @replay_read
    def stats(self) -> dict[str, Any]:
        memory_bytes = sum(value.numel() * value.element_size() for name in _STORAGE_FIELDS if (value := getattr(self, name)) is not None)
        occupancy_ratio = self.size / self.capacity if self.capacity > 0 else 0.0
        return {
            "size": self.size,
            "capacity": self.capacity,
            "occupancy_ratio": occupancy_ratio,
            "memory_bytes": memory_bytes,
            "device": str(self.device),
        }

    def _row_versions(self) -> tuple[tuple[int, int], ...] | None:
        """Invalidate reuse if independent code modified or replaced the live ring."""
        versions = []
        for name in _STORAGE_FIELDS:
            column = getattr(self, name)
            if column is not None:
                if column.is_inference():
                    return None
                versions.append((id(column), column._version))
        return tuple(versions)

    def _header(self) -> dict[str, Any]:
        return {
            "replay_kind": REPLAY_BUFFER_KIND,
            "reward_layout": layout_record(self.reward_layout),
            "format_version": REPLAY_BUFFER_FORMAT_VERSION,
            "capacity": self.capacity,
            "size": self.size,
            "position": self.position,
            "action_dim": self.action_dim,
            "legality_mode": self.legality_mode,
        }

    def _copy_block(self, start: int, count: int, *, expected_obs_dim: int) -> _RowBlock:
        columns = {
            name: value[start : start + count].detach().to("cpu", copy=True)
            for name in _STORAGE_FIELDS
            if (value := getattr(self, name)) is not None
        }
        # Validate only new rows. Earlier blocks were validated at capture and
        # have no alias to the mutable producer or to a published checkpoint.
        prefix = ReplayPrefix(planning=False)
        observations = columns["observations"]
        actions, rewards, dones = columns["actions"], columns["rewards"], columns["dones"]
        if observations.shape != (count, expected_obs_dim):
            raise ValueError("Captured replay row count or observation width disagrees with this run")
        self._validate_push(observations, actions, rewards, columns["next_observations"], dones, prefix=prefix)
        if self.action_dim is None or self.legality_mode != "recorded" or bool((actions >= self.action_dim).any()):
            raise ValueError("Captured replay requires recorded actions within the declared vocabulary")
        recorded = columns["legality_recorded"]
        if recorded.dtype != torch.bool or recorded.shape != (count,) or not bool(recorded.all()):
            raise HistoricalLegalityUnavailable("Captured replay contains unrecorded successor legality")
        stages = columns["collected_stage"]
        if stages.dtype != torch.int32 or stages.shape != (count,) or bool((stages < 0).any()):
            raise ValueError("Captured replay requires one nonnegative int32 collected_stage per row")
        prefix.masks(columns["next_action_masks"], dones, action_dim=self.action_dim)
        require_evidence(self.reward_layout, columns.get("reward_evidence"), rewards, prefix=prefix)
        return _RowBlock(start, count, columns)

    @replay_local(mutation=False, ordinary_serialization=True)
    def capture_rows(self, *, expected_obs_dim: int) -> CapturedRows:
        """Own newly committed rows. Keep older slots even if the live ring wraps later."""
        self._require_int(self.size, "size", minimum=0, maximum=self.capacity)
        self._require_int(self.position, "position", minimum=0, maximum=self.capacity - 1)
        if self.size < self.capacity and self.position != self.size:
            raise ValueError(f"Replay checkpoint position is {self.position}, expected {self.size} for a partially filled buffer")
        header = self._header()
        versions = self._row_versions()
        prior = self._captured_rows
        if prior is not None and (
            versions is None
            or self._capture_versions != versions
            or self._written >= self.size
            or prior.header["capacity"] != self.capacity
            or prior.header["legality_mode"] != self.legality_mode
            or prior.header["action_dim"] != self.action_dim
            or prior.header["reward_layout"] != header["reward_layout"]
            or (prior.header["position"] + self._written) % self.capacity != self.position
            or min(self.capacity, prior.header["size"] + self._written) != self.size
        ):
            prior = None
        blocks: tuple[_RowBlock, ...] = ()
        count = self.size
        if prior is not None:
            count = self._written
            blocks = prior._blocks
            discard = prior.header["size"] + count - self.size
            if discard:
                first = 0
                while discard >= blocks[first].count:
                    discard -= blocks[first].count
                    first += 1
                blocks = (blocks[first].tail(discard), *blocks[first + 1 :])
        if blocks and blocks[0].columns["observations"].shape[1] != expected_obs_dim:
            raise ValueError("Captured replay observation width disagrees with this run")
        start = (self.position - count) % self.capacity
        first_count = min(count, self.capacity - start)
        written = 0
        for offset, size in ((start, first_count), (0, count - first_count)):
            if size:
                block = self._copy_block(offset, size, expected_obs_dim=expected_obs_dim)
                blocks = (*blocks, block)
                written += sum(x.numel() * x.element_size() for x in block.columns.values())
        snapshot = CapturedRows(header, blocks, count, written)
        self._captured_rows, self._capture_versions, self._written = snapshot, versions, 0
        return snapshot

    @replay_local(mutation=False, ordinary_serialization=True)
    def serialize(self) -> dict[str, Any]:
        """Own active rows in physical order so RNG draws keep selecting the same rows."""
        state = self._header()
        for name in _STORAGE_FIELDS:
            value = getattr(self, name)
            if value is None or self.size == 0:
                state[name] = None
            else:
                state[name] = value[: self.size].detach().cpu().clone()
        return state

    @staticmethod
    def _require_tensor(
        state: Mapping[str, Any], field: str, *, dtype: torch.dtype, shape: tuple[int, ...], prefix: ReplayPrefix
    ) -> torch.Tensor:
        value = state[field]
        if not isinstance(value, torch.Tensor) or value.dtype != dtype or tuple(value.shape) != shape:
            raise ValueError(f"Replay checkpoint {field} must be a tensor of shape {shape} and dtype {dtype}")
        if dtype.is_floating_point:
            prefix.require(
                lambda: bool(torch.isfinite(value).all()), f"Replay checkpoint {field} must contain only finite values", (value,)
            )
        return prefix.tensor(value)

    @staticmethod
    def _require_int(value: object, field: str, *, minimum: int, maximum: int) -> int:
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"Replay checkpoint {field} must be an integer in [{minimum}, {maximum}]; got {value!r}")
        return value

    def _serialized_validation(
        self, state: Mapping[str, Any], *, expected_obs_dim: int | None, prefix: ReplayPrefix
    ) -> _ValidatedReplayState:
        if not isinstance(state, Mapping):
            raise ValueError("Replay buffer checkpoint payload must be a mapping")
        version = state.get("format_version")
        if type(version) is not int or version != REPLAY_BUFFER_FORMAT_VERSION:
            prefix.scalar(version, lambda value: None)
            raise ValueError(f"Cannot load replay buffer checkpoint with format_version {version!r}")
        expected_keys = REPLAY_BUFFER_STATE_KEYS
        prefix.keys(state, expected_keys)
        if set(state) != expected_keys:
            raise ValueError(
                f"Replay checkpoint key set mismatch: missing={sorted(expected_keys - set(state))}, "
                f"unknown={sorted(set(state) - expected_keys)}"
            )
        require_layout(self.reward_layout, state["reward_layout"], prefix)
        kind = state["replay_kind"]
        prefix.opaque(kind)
        if kind != REPLAY_BUFFER_KIND:
            raise ValueError("Replay checkpoint replay_kind must be standard")
        capacity = prefix.scalar(state["capacity"], lambda value: self._require_int(value, "capacity", minimum=1, maximum=2**63 - 1))
        if capacity != self.capacity:
            raise ValueError(f"Replay checkpoint capacity is {capacity}; current capacity is {self.capacity}")
        size = prefix.scalar(state["size"], lambda value: self._require_int(value, "size", minimum=0, maximum=capacity))
        position = prefix.scalar(state["position"], lambda value: self._require_int(value, "position", minimum=0, maximum=capacity - 1))
        if size < capacity and position != size:
            raise ValueError(f"Replay checkpoint position is {position}; expected {size} for a partially filled buffer")
        tensors: dict[str, Any] = dict.fromkeys(_STORAGE_FIELDS)
        mode = state["legality_mode"]
        if type(mode) is not str or mode not in ("recorded", "unconstrained"):
            raise ValueError("Replay checkpoint legality_mode is unsupported")
        action_dim = state["action_dim"]
        if mode == "recorded":
            prefix.scalar(action_dim, lambda value: self._require_int(value, "action_dim", minimum=1, maximum=2**63 - 1))
            if self.action_dim is not None and self.action_dim != action_dim:
                raise ValueError("Replay checkpoint action_dim differs from current buffer vocabulary")
        elif action_dim is not None:
            raise ValueError("Unconstrained replay without supplied masks cannot claim an action width")
        if size == 0:
            if any(state[name] is not None for name in _STORAGE_FIELDS):
                raise ValueError("Empty replay checkpoint tensor fields must be null")
            if action_dim is not None or mode != "unconstrained":
                raise ValueError("Unallocated empty replay cannot claim a captured action vocabulary")
            prefix.finish()
            return _ValidatedReplayState(
                **tensors,
                reward_layout=self.reward_layout,
                size=0,
                position=0,
                obs_dim=None,
                action_dim=None,
                legality_mode="unconstrained",
            )
        observations = state["observations"]
        if not isinstance(observations, torch.Tensor) or observations.ndim != 2 or observations.shape[1] < 1:
            raise ValueError("Replay checkpoint observations must be [rows, obs_dim] with positive width")
        obs_dim = observations.shape[1]
        prefix.opaque(expected_obs_dim)
        if expected_obs_dim is not None and obs_dim != expected_obs_dim:
            raise ValueError(f"Replay checkpoint obs_dim is {obs_dim}; expected current obs_dim {expected_obs_dim}")
        if self.observations is not None and self.observations.shape[1] != obs_dim:
            raise ValueError("Replay checkpoint observation width differs from current storage")
        shape: tuple[int, ...]
        for name in _ROW_FIELDS:
            if name in ("observations", "next_observations"):
                shape = (size, obs_dim)
            else:
                shape = (size,)
            if name == "actions":
                dtype = torch.int64
            elif name == "dones":
                dtype = torch.bool
            else:
                dtype = torch.float32
            tensors[name] = self._require_tensor(state, name, dtype=dtype, shape=shape, prefix=prefix)
            if tensors[name].device != observations.device:
                raise ValueError("Replay checkpoint row tensor devices must agree")
        prefix.require(
            lambda: not bool((tensors["actions"] < 0).any()), "Replay checkpoint actions must be nonnegative", (tensors["actions"],)
        )
        evidence = state["reward_evidence"]
        require_evidence(self.reward_layout, evidence, tensors["rewards"], prefix=prefix)
        if evidence is not None:
            tensors["reward_evidence"] = prefix.tensor(evidence)
        recorded = self._require_tensor(state, "legality_recorded", dtype=torch.bool, shape=(size,), prefix=prefix)
        if recorded.device != observations.device:
            raise ValueError("Replay checkpoint legality devices must agree with rows")
        tensors["legality_recorded"] = recorded
        stages = self._require_tensor(state, "collected_stage", dtype=torch.int32, shape=(size,), prefix=prefix)
        if stages.device != observations.device:
            raise ValueError("Replay checkpoint collected_stage device must agree with rows")
        prefix.require(lambda: not bool((stages < 0).any()), "Replay checkpoint collected_stage must be nonnegative", (stages,))
        tensors["collected_stage"] = stages
        if mode == "recorded":
            assert action_dim is not None
            masks = self._require_tensor(state, "next_action_masks", dtype=torch.bool, shape=(size, action_dim), prefix=prefix)
            prefix.masks(masks, tensors["dones"], action_dim=action_dim)
            if not prefix.planning and not bool(recorded.all()):
                raise HistoricalLegalityUnavailable("current replay contains unrecorded successor legality")
            prefix.values.append(recorded)
            prefix.require(
                lambda: not bool((tensors["actions"] >= action_dim).any()),
                "Replay checkpoint actions exceed the declared vocabulary",
                (tensors["actions"],),
            )
            tensors["next_action_masks"] = masks
        else:
            if state["next_action_masks"] is not None:
                raise ValueError("Unconstrained replay cannot claim recorded masks or partial capture")
            prefix.require(
                lambda: not bool(recorded.any()), "Unconstrained replay cannot claim recorded masks or partial capture", (recorded,)
            )
        prefix.finish()
        return _ValidatedReplayState(
            **tensors,
            reward_layout=self.reward_layout,
            size=size,
            position=position,
            obs_dim=obs_dim,
            action_dim=action_dim,
            legality_mode=mode,
        )

    def _validate_serialized(self, state: Mapping[str, Any], *, expected_obs_dim: int | None) -> _ValidatedReplayState:
        return self._serialized_validation(state, expected_obs_dim=expected_obs_dim, prefix=ReplayPrefix(planning=False))

    def _materialize_serialized(self, state: _ValidatedReplayState) -> _ReplayRestoreCandidate:
        if not isinstance(state, _ValidatedReplayState):
            raise ValueError("uniform materialization requires validated replay state")
        owned = clone_transport(
            {
                "replay_kind": REPLAY_BUFFER_KIND,
                "reward_layout": layout_record(state.reward_layout),
                "format_version": REPLAY_BUFFER_FORMAT_VERSION,
                "capacity": self.capacity,
                "size": state.size,
                "position": state.position,
                "action_dim": state.action_dim,
                "legality_mode": state.legality_mode,
                **{name: getattr(state, name) for name in _STORAGE_FIELDS},
            }
        )
        # Validation DTOs carry data, not current destination authority. Own the
        # mutable bytes first, then repeat all content and live-target checks.
        state = self._validate_serialized(owned, expected_obs_dim=state.obs_dim)
        storage: dict[str, Any] = {}
        for name in _STORAGE_FIELDS:
            value = getattr(state, name)
            if value is None:
                storage[name] = None
            else:
                allocated = torch.zeros((self.capacity, *value.shape[1:]), dtype=value.dtype, device=self._effective_replay_device)
                allocated[: state.size].copy_(value.to(self._effective_replay_device))
                storage[name] = allocated
        stage_runs = StageRuns(())
        if state.collected_stage is not None:
            stage_runs = StageRuns.from_column(state.collected_stage.cpu().numpy(), oldest=(state.position - state.size) % self.capacity)
        return _ReplayRestoreCandidate(
            **storage,
            reward_layout=self.reward_layout,
            size=state.size,
            position=state.position,
            has_wrapped=state.size == self.capacity,
            action_dim=state.action_dim,
            legality_mode=state.legality_mode,
            stage_runs=stage_runs,
        )

    def _prepare_serialized(self, state: Mapping[str, Any], *, expected_obs_dim: int | None) -> _ReplayRestoreCandidate:
        return self._materialize_serialized(self._validate_serialized(state, expected_obs_dim=expected_obs_dim))

    @replay_local(mutation=False, ordinary_serialization=False)
    def validate_serialized(self, state: Mapping[str, Any], *, expected_obs_dim: int) -> _ValidatedReplayState:
        """Validate the current uniform replay format without installing it."""
        return self._validate_serialized(state, expected_obs_dim=expected_obs_dim)

    @replay_device_prepare
    def materialize_validated(self, state: _ValidatedReplayState, *, lineage: RNGOperation | None) -> object:
        """Revalidate owned DTO bytes against the current destination before issuance."""
        return self._materialize_serialized(state)

    @replay_device_prepare
    def prepare_serialized(self, state: Mapping[str, Any], *, expected_obs_dim: int | None, lineage: RNGOperation | None) -> object:
        return self._prepare_serialized(state, expected_obs_dim=expected_obs_dim)

    def load_prepared(self, candidate: object, *, lineage: RNGOperation | None) -> None:
        """Transfer one prepared storage candidate."""
        with self._device_operation("install", lineage, "load_prepared", (candidate,), {}, mutation=False) as lease:
            if type(candidate) is not PreparedReplay:
                raise ValueError("Prepared replay is foreign, fabricated or already consumed")
            self._validate_replay(candidate, lease)
            material = self._prepared_payload(candidate)
            if not isinstance(material, _ReplayRestoreCandidate):
                raise ValueError("uniform installation requires a prepared restore candidate")
            storage = {name: None if (value := getattr(material, name)) is None else value.detach().clone() for name in _STORAGE_FIELDS}

            def publish() -> None:
                self._captured_rows = None
                for name, value in storage.items():
                    setattr(self, name, value)
                self.size, self.position, self.has_wrapped = material.size, material.position, material.has_wrapped
                self.action_dim, self.legality_mode = material.action_dim, material.legality_mode
                self._stage_runs, self._eligible_stages = material.stage_runs.copy(), None

            self._validate_replay(candidate, lease)
            self._publish_replay(candidate, publish)

    def stage_native_restore(
        self, state: Mapping[str, Any], *, expected_obs_dim: int, parent_plan: object, lineage: RNGOperation | None
    ) -> StagedReplayData:
        """Own all destination storage before the native child publication cut."""
        from townlet.population.vectorized import validate_native_population_data

        validate_native_population_data(plan=parent_plan, owner=self)
        with self._device_operation(
            "prepare", lineage, "stage_native_restore", (state,), {"expected_obs_dim": expected_obs_dim}, mutation=False
        ):
            validate_native_population_data(plan=parent_plan, owner=self)
            material = self._prepare_serialized(state, expected_obs_dim=expected_obs_dim)
            data = self._issue_native_replay_data(material, parent_plan=parent_plan)
        # Genuine prepare completion must succeed before the opaque data escapes.
        return data

    def install_native_restore(
        self, data: object, *, parent_plan: object, attempt: object, restored: object, lineage: RNGOperation | None
    ) -> None:
        """Publish preallocated storage under the genuine fixed native finalizer."""
        from townlet.environment.restore_attempt import validate_restore_finalizer

        with self._owner_operation(mutation=False):
            self._native_replay_payload(data, parent_plan=parent_plan)
            validate_restore_finalizer(attempt=attempt, owner=self, restored=restored)
        with self._device_operation("install", lineage, "install_native_restore", (data,), {}, mutation=False):
            material = self._native_replay_payload(data, parent_plan=parent_plan)
            validate_restore_finalizer(attempt=attempt, owner=self, restored=restored)
            if not isinstance(material, _ReplayRestoreCandidate) or not isinstance(data, StagedReplayData):
                raise ValueError("Native uniform installation requires its owned storage data")

            def publish() -> None:
                self._captured_rows = None
                for name in _STORAGE_FIELDS:
                    setattr(self, name, getattr(material, name))
                self.size, self.position, self.has_wrapped = material.size, material.position, material.has_wrapped
                self.action_dim, self.legality_mode = material.action_dim, material.legality_mode
                self._stage_runs, self._eligible_stages = material.stage_runs.copy(), None

            self._publish_native_replay_data(data, publish)

    def load_from_serialized(self, state: Mapping[str, Any], *, lineage: RNGOperation | None) -> None:
        """Restore active transitions."""
        with self._local_operation("load_from_serialized", (state,), {}, mutation=False):
            validated = self._validate_serialized(state, expected_obs_dim=None)
        with process_rng_domain().hold_restore_membership(lineage=lineage):
            self.load_prepared(self.materialize_validated(validated, lineage=lineage), lineage=lineage)
