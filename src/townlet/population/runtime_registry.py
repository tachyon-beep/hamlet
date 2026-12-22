"""Agent runtime tensors and JSON-safe telemetry receipts."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal, get_args

import torch

from townlet.environment.reward_ledger import require_composition
from townlet.measures import EpisodeMeasures
from townlet.training.clock_ledger import ClockLedger
from townlet.training.episode import CompletionReason, require_terminal_ending
from townlet.universe.compilers.terminals import EventRecord, validate_event_record

TrainingStatus = Literal["completed", "interrupted", "failed", "no_work"]


def _count(value: int) -> bool:
    return type(value) is int and value >= 0


def _validate_identifier(value: str, field: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(f"{field} must encode as UTF-8") from error


@dataclass(frozen=True, slots=True, kw_only=True)
class OwnedSinkLane:
    lane_index: int
    agent_id: str
    world_id: str
    world_episode_seq: int
    live_transitions: int
    native_completion: bool
    completion_reason: CompletionReason
    terminal_id: str | None
    events: tuple[EventRecord, ...]
    total_reward: float
    extrinsic_reward: float
    intrinsic_reward: float
    shaping_reward: float
    adjustment_reward: float
    composition_reward: float
    runtime_intrinsic_scale: float | None

    def __post_init__(self) -> None:
        if not all(_count(value) for value in (self.lane_index, self.world_episode_seq, self.live_transitions)):
            raise ValueError("Owned lane positions, sequences and live transitions must be nonnegative integers")
        _validate_identifier(self.agent_id, "Owned lane agent ID")
        _validate_identifier(self.world_id, "Owned lane world ID")
        if type(self.native_completion) is not bool or (self.native_completion and not self.live_transitions):
            raise ValueError("Native completion requires an independently confirmed lane with eligible transitions")
        if type(self.completion_reason) is not str or self.completion_reason not in get_args(CompletionReason):
            raise ValueError("Unknown owned lane completion reason")
        require_terminal_ending(self.completion_reason, self.terminal_id)
        previous = 0
        for event in self.events:
            validate_event_record(event)
            if (
                not event["matched"]
                or (event["world_id"], event["world_episode_seq"]) != (self.world_id, self.world_episode_seq)
                or not previous < event["tick"] <= self.live_transitions
                or event["terminal_id"] != (self.terminal_id if event["tick"] == self.live_transitions else None)
            ):
                raise ValueError("Lane event identity, order or selected stop disagrees with its completion")
            previous = event["tick"]
        if self.terminal_id is not None and previous != self.live_transitions:
            raise ValueError("An authored terminal requires its selected event")
        if not self.native_completion and self.completion_reason not in ("shutdown", "failure"):
            raise ValueError("Synthetic lane endings require shutdown or failure")
        require_composition(
            self.total_reward,
            self.extrinsic_reward,
            self.intrinsic_reward,
            self.shaping_reward,
            self.adjustment_reward,
            self.composition_reward,
        )
        # A world's own runtime scale exists exactly when it took an eligible transition.
        scale = self.runtime_intrinsic_scale
        if (scale is None) != (self.live_transitions == 0) or (
            scale is not None and (type(scale) is not float or not math.isfinite(scale) or scale < 0)
        ):
            raise ValueError("Owned lane runtime intrinsic scale must be its own finite nonnegative reading")


@dataclass(frozen=True, slots=True, kw_only=True)
class OwnedSinkBatch:
    """A settled publication boundary with deltas in the ClockLedger units."""

    batch_episode: int
    clocks: ClockLedger
    lanes: tuple[OwnedSinkLane, ...]
    measurements: EpisodeMeasures | None
    curiosity: dict[str, str | int]
    committed_checkpoint_sequence: int | None
    loaded_model_run_id: str | None
    loaded_checkpoint_sequence: int | None
    loaded_model_age_optimizer_updates: int | None
    mean_absolute_td_error: float | None
    td_optimizer_update: int | None
    #: What the batch decided about the next practice stage and the kept model, None without such a declaration.
    practice: dict[str, Any] | None
    candidate: dict[str, Any] | None

    def __post_init__(self) -> None:
        loaded = (self.loaded_model_run_id, self.loaded_checkpoint_sequence, self.loaded_model_age_optimizer_updates)
        if any(value is None for value in loaded) and any(value is not None for value in loaded):
            raise ValueError("Loaded model provenance requires run ID, checkpoint sequence and age")
        if self.loaded_model_run_id is not None:
            _validate_identifier(self.loaded_model_run_id, "Loaded model run ID")
        numbers = (
            self.batch_episode,
            self.committed_checkpoint_sequence,
            self.loaded_checkpoint_sequence,
            self.loaded_model_age_optimizer_updates,
        )
        if not _count(self.batch_episode) or any(not _count(value) for value in numbers if value is not None):
            raise ValueError("Owned batch indices and ages must be nonnegative integers")
        if (
            type(self.clocks) is not ClockLedger
            or type(self.lanes) is not tuple
            or any(type(lane) is not OwnedSinkLane for lane in self.lanes)
            or type(self.curiosity) is not dict
        ):
            raise ValueError("Owned batches require immutable clocks, lane outcomes and curiosity ownership")
        object.__setattr__(self, "curiosity", dict(self.curiosity))
        td, update = self.mean_absolute_td_error, self.td_optimizer_update
        if (td is None) != (update is None):
            raise ValueError("Owned TD metric requires its successful optimizer update index")
        if td is not None and (type(td) is not float or td < 0 or not math.isfinite(td)):
            raise ValueError("Owned mean absolute TD error must be finite and nonnegative")
        if update is not None and (not _count(update) or not 0 < self.clocks.optimizer_updates <= update):
            raise ValueError("Owned TD index must refer to a successful update in this batch")
        indices = [lane.lane_index for lane in self.lanes]
        if indices != sorted(set(indices)) or any(
            len(set(identities)) != len(indices)
            for identities in ([lane.agent_id for lane in self.lanes], [lane.world_id for lane in self.lanes])
        ):
            raise ValueError("Owned batch lanes must be ordered by unique index and have distinct agent and world IDs")
        if any(lane.live_transitions > self.clocks.vector_ticks for lane in self.lanes):
            raise ValueError("Owned lane survival exceeds batch vector ticks")
        if sum(lane.live_transitions for lane in self.lanes) != self.clocks.eligible_transitions:
            raise ValueError("Owned lane survival disagrees with batch eligible transitions")
        if self.clocks.completed_batch_episodes > 1 or (
            self.clocks.completed_batch_episodes and (not self.lanes or any(not lane.native_completion for lane in self.lanes))
        ):
            raise ValueError("Committed batch count disagrees with native lane completions")
        if self.measurements is not None and (
            not self.clocks.completed_batch_episodes or self.measurements.world_ids != tuple(lane.world_id for lane in self.lanes)
        ):
            raise ValueError("Measurements require the committed batch's ordered worlds")

    def to_payload(self) -> dict[str, Any]:
        payload = {field.name: getattr(self, field.name) for field in fields(self) if field.name != "measurements"}
        payload["clocks"] = asdict(self.clocks)
        payload["curiosity"] = dict(self.curiosity)
        payload["lanes"] = [asdict(lane) for lane in self.lanes]
        for row in payload["lanes"]:
            row["events"] = list(row["events"])
        if self.measurements is not None:
            payload.update(self.measurements.metadata())
            payload["measures"] = self.measurements.aggregates()
            self.measurements.attach_worlds(payload["lanes"])
        payload["native_completions"] = sum(lane.native_completion for lane in self.lanes)
        payload["intrinsic_scale_summary"] = self.intrinsic_scale_summary()
        return payload

    def intrinsic_scale_summary(self) -> dict[str, Any]:
        """A derived display value; per-world scales stay authoritative and nothing reads this back."""
        scales = [lane.runtime_intrinsic_scale for lane in self.lanes if lane.runtime_intrinsic_scale is not None]
        if self.curiosity["curiosity_scope"] == "shared":
            return {"statistic": "shared_population_scale", "value": scales[0] if scales else None}
        value: float | None = None
        if scales:
            value = math.fsum(scales) / len(scales)
        return {"statistic": "mean_of_private_world_scales", "value": value}


def verify_owned_sink_reconciliation(expected: OwnedSinkBatch, *, sql: object, tensorboard: object, registry: object) -> dict[str, Any]:
    """Return export input only after all three independently read receipts agree."""
    payload = expected.to_payload()
    canonical = json.dumps(payload, sort_keys=True, allow_nan=False)
    for sink, receipt in (("SQL", sql), ("TensorBoard", tensorboard), ("registry", registry)):
        try:
            matches = json.dumps(receipt, sort_keys=True, allow_nan=False) == canonical
        except (TypeError, ValueError) as error:
            raise ValueError(f"{sink} owned batch receipt is invalid") from error
        if not matches:
            raise ValueError(f"{sink} owned batch receipt disagrees with the expected outcomes and clocks")
    return payload


@dataclass
class AgentTelemetrySnapshot:
    agent_id: str
    survival_time: int
    curriculum_stage: int
    epsilon: float
    intrinsic_weight: float
    timestamp_unix: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "live_transitions": int(self.survival_time),
            "curriculum_stage": int(self.curriculum_stage),
            "epsilon": float(self.epsilon),
            "intrinsic_weight": float(self.intrinsic_weight),
            "timestamp_unix": float(self.timestamp_unix),
        }


class AgentRuntimeRegistry:
    def __init__(self, agent_ids: list[str], device: torch.device):
        if not agent_ids:
            raise ValueError("agent_ids must contain at least one entry")

        self._agent_ids = agent_ids
        self.device = device
        self._owned_batch: OwnedSinkBatch | None = None
        self.owned_terminal_status: TrainingStatus | None = None
        num_agents = len(agent_ids)
        self._survival_time = torch.zeros(num_agents, dtype=torch.long, device=device)
        self._curriculum_stage = torch.ones(num_agents, dtype=torch.long, device=device)
        self._epsilon = torch.zeros(num_agents, dtype=torch.float32, device=device)
        self._intrinsic_weight = torch.zeros(num_agents, dtype=torch.float32, device=device)

    def record_owned_batch(self, batch: OwnedSinkBatch, *, survival_by_agent: Mapping[str, int]) -> None:
        """Check the registry reading at the caller's confirmed tick boundary."""
        for lane in batch.lanes:
            if lane.lane_index >= len(self._agent_ids) or lane.agent_id != self._agent_ids[lane.lane_index]:
                raise ValueError("Registry agent identity disagrees with owned lane")
            survival = survival_by_agent.get(lane.agent_id)
            if type(survival) is not int or survival != lane.live_transitions:
                raise ValueError("Registry survival disagrees with owned lane")
        self._owned_batch = batch

    def get_owned_batch(self, batch_episode: int) -> dict[str, Any] | None:
        """Return the current independently checked registry batch receipt."""
        if self._owned_batch is not None and self._owned_batch.batch_episode == batch_episode:
            return self._owned_batch.to_payload()
        return None

    def record_owned_terminal(self, *, status: TrainingStatus) -> None:
        if type(status) is not str or status not in get_args(TrainingStatus):
            raise ValueError("Unknown terminal training status")
        self.owned_terminal_status = status

    def get_curriculum_stage_tensor(self) -> torch.Tensor:
        return self._curriculum_stage

    def get_curriculum_stage(self, agent_idx: int) -> int:
        return int(self._curriculum_stage[agent_idx].item())

    def get_survival_time_tensor(self) -> torch.Tensor:
        return self._survival_time

    def get_survival_time(self, agent_idx: int) -> int:
        return int(self._survival_time[agent_idx].item())

    def get_epsilon(self, agent_idx: int) -> float:
        return float(self._epsilon[agent_idx].item())

    def get_intrinsic_weight(self, agent_idx: int) -> float:
        return float(self._intrinsic_weight[agent_idx].item())

    def record_survival_time(self, agent_idx: int, steps: int | torch.Tensor) -> None:
        """Record survival time for an agent."""
        self._survival_time[agent_idx] = self._ensure_tensor(steps, dtype=torch.long)

    def set_curriculum_stage(self, agent_idx: int, stage: int | torch.Tensor) -> None:
        self._curriculum_stage[agent_idx] = self._ensure_tensor(stage, dtype=torch.long)

    def set_epsilon(self, agent_idx: int, epsilon: float | torch.Tensor) -> None:
        self._epsilon[agent_idx] = self._ensure_tensor(epsilon, dtype=torch.float32)

    def set_intrinsic_weight(self, agent_idx: int, weight: float | torch.Tensor) -> None:
        self._intrinsic_weight[agent_idx] = self._ensure_tensor(weight, dtype=torch.float32)

    def get_snapshot_for_agent(self, agent_idx: int) -> AgentTelemetrySnapshot:
        return AgentTelemetrySnapshot(
            agent_id=self._agent_ids[agent_idx],
            survival_time=int(self._survival_time[agent_idx].item()),
            curriculum_stage=int(self._curriculum_stage[agent_idx].item()),
            epsilon=self._epsilon[agent_idx].item(),
            intrinsic_weight=self._intrinsic_weight[agent_idx].item(),
            timestamp_unix=time.time(),
        )

    def _ensure_tensor(self, value: float | int | torch.Tensor | list[float], dtype: torch.dtype) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(self.device, dtype=dtype)
        if isinstance(value, float | int):
            return torch.tensor(value, device=self.device, dtype=dtype)
        if isinstance(value, list):
            return torch.tensor(value, device=self.device, dtype=dtype)
        raise TypeError(f"Unsupported value type: {type(value)!r}")
