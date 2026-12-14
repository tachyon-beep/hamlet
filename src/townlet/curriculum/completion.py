"""Completion-driven lane clocks and atomic handoffs."""

import os
import threading
import weakref
from abc import abstractmethod
from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import torch

from townlet.curriculum.base import CurriculumManager, PreparedCurriculumOutcomes, PreparedNativeCurriculum
from townlet.training.episode import (
    EXTERNAL_TRUNCATION_REASONS,
    FrozenLaneOutcome,
    LaneOutcome,
    completion_success,
    freeze_lane_outcome,
    lane_outcome_from_state,
    lane_outcome_state,
)

CURRICULUM_STATE_VERSION = 6


def nonnegative_integer(value: Any) -> bool:
    """Curriculum clocks are exact integer counts."""
    return type(value) is int and value >= 0


class CompletionCurriculum(CurriculumManager):
    """Completion ownership for the lane clocks.

    Effects and their identity receipts live in one owned state object. Preparing
    is pure; installing that object is the single learning-state mutation point.
    Telemetry is prepared alongside it and can be drained independently.

    The state is bounded by the population, never by episodes run: per lane its
    clocks and latest completion (the world cursor), plus the latest commit
    group's identity receipts for equal-retry detection. An older identity is
    refused by the lane cursor, so no longer history is needed.
    """

    def __init__(self) -> None:
        self._state: dict[str, Any] = {}
        self._owner_token = object()
        self.num_agents = 0
        self.transition_events: list[dict[str, Any]] = []
        self._native_states: weakref.WeakKeyDictionary[PreparedNativeCurriculum, dict[str, Any]] = weakref.WeakKeyDictionary()
        self._native_participant: Any = None

    @abstractmethod
    def _initial_lane(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def _validate_lane(self, lane: dict[str, Any]) -> bool:
        raise NotImplementedError

    @abstractmethod
    def _advance_lane(self, lane: dict[str, Any], event: LaneOutcome) -> None:
        """Apply one counted outcome; externally truncated outcomes never reach this."""
        raise NotImplementedError

    def initialize_population(self, num_agents: int) -> None:
        """Start a new population and invalidate every prior in-process receipt."""
        if type(num_agents) is not int or num_agents <= 0:
            raise ValueError("num_agents must be a positive integer")
        self.num_agents = num_agents
        self._state = {
            "version": CURRICULUM_STATE_VERSION,
            "completion": {
                "generation": 0,
                "lanes": [self._initial_lane() for _ in range(num_agents)],
                "last_commit": [],
                "metrics": [None] * num_agents,
            },
        }
        self._owner_token = object()
        self.transition_events = []

    def _body(self) -> dict[str, Any]:
        if not self.num_agents:
            raise RuntimeError("Initialize the population first")
        body: dict[str, Any] = self._state["completion"]
        return body

    def _advance_history_cursor(self, event: LaneOutcome, latest: dict[int, LaneOutcome], lane_by_world: dict[str, int]) -> None:
        index = event.outcome.agent_idx
        if not 0 <= index < self.num_agents:
            raise ValueError("Completion lane outside initialized population")
        previous = latest.get(index)
        if (
            lane_by_world.get(event.world_id, index) != index
            or previous is not None
            and (
                event.world_id != previous.world_id
                or event.world_episode_seq <= previous.world_episode_seq
                or event.batch_episode <= previous.batch_episode
            )
        ):
            raise ValueError("New completion does not follow this lane's world cursor")
        latest[index] = event
        lane_by_world[event.world_id] = index

    def prepare_episode_outcomes(self, outcomes: Sequence[LaneOutcome]) -> PreparedCurriculumOutcomes:
        """Freeze the complete batch and refuse conflicting retries without effects."""
        body = self._body()
        if not isinstance(outcomes, Sequence):
            raise ValueError("Completion outcomes must be a sequence")
        frozen = tuple(freeze_lane_outcome(event) for event in outcomes)
        known = {row["identity"]: row["fingerprint"] for row in body["last_commit"]}
        latest = {index: lane_outcome_from_state(metric["event"]) for index, metric in enumerate(body["metrics"]) if metric is not None}
        lane_by_world = {event.world_id: index for index, event in latest.items()}
        for reading in frozen:
            event = reading.to_outcome()
            identity = (event.batch_episode, event.outcome.agent_idx)
            if identity in known:
                if known[identity] != reading.fingerprint:
                    raise ValueError("Completion identity reused with changed content")
                continue
            self._advance_history_cursor(event, latest, lane_by_world)
            known[identity] = reading.fingerprint
        return PreparedCurriculumOutcomes(owner_token=self._owner_token, generation=body["generation"], outcomes=frozen)

    def commit_prepared_episode_outcomes(self, prepared: PreparedCurriculumOutcomes) -> None:
        """Install one candidate state; a completely applied equal retry is a no-op."""
        body = self._body()
        if not isinstance(prepared, PreparedCurriculumOutcomes) or prepared.owner_token is not self._owner_token:
            raise ValueError("Prepared outcomes belong to a different owner")
        if not nonnegative_integer(prepared.generation) or not isinstance(prepared.outcomes, tuple):
            raise ValueError("Invalid prepared generation/content")
        if prepared.generation > body["generation"]:
            raise ValueError("Prepared outcomes claim a future generation")
        # Revalidate even a manually forged/replaced dataclass before trusting it.
        try:
            events = tuple(reading.to_outcome() for reading in prepared.outcomes)
        except AttributeError as error:
            raise ValueError("Invalid prepared outcome") from error
        verified = self.prepare_episode_outcomes(events)
        if verified.outcomes != prepared.outcomes:
            raise ValueError("Prepared content is not canonical")
        known = {row["identity"]: row["fingerprint"] for row in body["last_commit"]}
        if all(
            known.get((event.batch_episode, event.outcome.agent_idx)) == reading.fingerprint
            for event, reading in zip(events, prepared.outcomes, strict=True)
        ):
            return
        if prepared.generation != body["generation"]:
            raise ValueError("Prepared outcomes have a stale generation")
        generation = body["generation"] + 1
        next_body = {
            **body,
            "generation": generation,
            "lanes": deepcopy(body["lanes"]),
            "last_commit": [],
            "metrics": body["metrics"].copy(),
        }
        candidate = {**self._state, "completion": next_body}
        latest = {index: lane_outcome_from_state(metric["event"]) for index, metric in enumerate(body["metrics"]) if metric is not None}
        lane_by_world = {event.world_id: index for index, event in latest.items()}
        for event, reading in zip(events, prepared.outcomes, strict=True):
            identity = (event.batch_episode, event.outcome.agent_idx)
            if identity in known:
                continue
            index = event.outcome.agent_idx
            self._advance_history_cursor(event, latest, lane_by_world)
            metric = next_body["metrics"][index]
            counted, previous_fraction = None, 0.0
            if metric is not None:
                counted, previous_fraction = metric["counted_fraction"], metric["previous_fraction"]
            # A cut made by the operator or the step budget says nothing about survival:
            # it moves the world cursor without advancing the lane clock.
            if event.outcome.reason not in EXTERNAL_TRUNCATION_REASONS:
                if counted is not None:
                    previous_fraction = counted
                counted = event.outcome.survival_time / event.planned_horizon
                self._advance_lane(next_body["lanes"][index], event)
            next_body["metrics"][index] = {
                "event": lane_outcome_state(event),
                "counted_fraction": counted,
                "previous_fraction": previous_fraction,
            }
            next_body["last_commit"].append({"identity": identity, "fingerprint": reading.fingerprint, "payload": reading.payload})
            known[identity] = reading.fingerprint
        self._state = candidate

    def validate_committed_episode_outcomes(
        self,
        *,
        prepared: PreparedCurriculumOutcomes,
        identities: tuple[tuple[int, int], ...],
        outcomes: tuple[FrozenLaneOutcome, ...],
    ) -> None:
        """Confirm the actual parent batch against the latest owned publication."""
        body = self._body()
        rows, generation = body["last_commit"], body["generation"]
        if (
            prepared.owner_token is not self._owner_token
            or prepared.generation not in (generation - 1, generation)
            or prepared.outcomes != outcomes
            or not outcomes
            or len(identities) != len(outcomes)
            or len(rows) != len(outcomes)
        ):
            raise RuntimeError("Curriculum did not retain the actual population completions")
        if any(
            row["identity"] != identity or row["fingerprint"] != reading.fingerprint or row["payload"] != reading.payload
            for row, identity, reading in zip(rows, identities, outcomes, strict=True)
        ):
            raise RuntimeError("Curriculum did not retain the actual population completions")

    def checkpoint_state(self) -> dict[str, Any]:
        """Read a fully independent current-native snapshot."""
        self._body()
        return deepcopy(self._state)

    def validate_checkpoint_state(self, state: dict[str, Any]) -> None:
        """Reject obsolete, malformed or contradictory state before installation."""
        self._body()
        if not isinstance(state, dict) or set(state) != {"version", "completion"}:
            raise ValueError("Expected exact current curriculum schema")
        if type(state["version"]) is not int or state["version"] != CURRICULUM_STATE_VERSION:
            raise ValueError(f"Unsupported curriculum state version: {state['version']!r}; expected {CURRICULUM_STATE_VERSION}")
        body = state["completion"]
        if not isinstance(body, dict) or set(body) != {"generation", "lanes", "last_commit", "metrics"}:
            raise ValueError("Invalid current completion schema")
        if not nonnegative_integer(body["generation"]):
            raise ValueError("Invalid completion generation")
        lanes, metrics, rows = body["lanes"], body["metrics"], body["last_commit"]
        if not isinstance(lanes, list) or len(lanes) != self.num_agents or not isinstance(metrics, list) or len(metrics) != self.num_agents:
            raise ValueError("Checkpoint population mismatch")
        if not isinstance(rows, list) or bool(rows) != (body["generation"] > 0):
            raise ValueError("Latest commit group contradicts the completion generation")
        initial = self._initial_lane()
        latest: dict[int, LaneOutcome] = {}
        worlds: set[str] = set()
        for index, (lane, metric) in enumerate(zip(lanes, metrics, strict=True)):
            if (
                type(lane) is not dict
                or set(lane) != set(initial)
                or any(type(lane[key]) is not type(value) for key, value in initial.items())
                or not self._validate_lane(lane)
            ):
                raise ValueError("Invalid curriculum lane")
            if metric is None:
                if lane != initial:
                    raise ValueError("Untouched lane cannot invent completed clocks")
                continue
            if type(metric) is not dict or set(metric) != {"event", "counted_fraction", "previous_fraction"}:
                raise ValueError("Invalid curriculum lane metrics")
            event = lane_outcome_from_state(metric["event"])
            counted, previous = metric["counted_fraction"], metric["previous_fraction"]
            if (
                event.outcome.agent_idx != index
                or event.world_id in worlds
                or type(previous) is not float
                or not 0.0 <= previous <= 1.0
                or (counted is not None and (type(counted) is not float or not 0.0 <= counted <= 1.0))
                or (counted is None and (previous != 0.0 or lane != initial))
            ):
                raise ValueError("Curriculum metrics contradict their lane")
            worlds.add(event.world_id)
            latest[index] = event
        committed: dict[int, FrozenLaneOutcome] = {}
        identities: set[tuple[int, int]] = set()
        for row in rows:
            if type(row) is not dict or set(row) != {"identity", "fingerprint", "payload"}:
                raise ValueError("Invalid latest commit entry")
            if type(row["payload"]) is not bytes or type(row["fingerprint"]) is not str:
                raise ValueError("Invalid latest commit payload")
            reading = FrozenLaneOutcome(payload=row["payload"], fingerprint=row["fingerprint"])
            event = reading.to_outcome()
            identity = row["identity"]
            if (
                type(identity) is not tuple
                or len(identity) != 2
                or any(type(value) is not int for value in identity)
                or identity != (event.batch_episode, event.outcome.agent_idx)
                or freeze_lane_outcome(event) != reading
                or event.outcome.agent_idx not in latest
                or identity in identities
            ):
                raise ValueError("Latest commit entry contradicts canonical event content")
            identities.add(identity)
            committed[event.outcome.agent_idx] = reading
        if any(freeze_lane_outcome(latest[index]) != reading for index, reading in committed.items()):
            raise ValueError("Curriculum metrics contradict the latest commit group")

    def load_state(self, state: dict[str, Any]) -> None:
        """Own and validate the entire current snapshot before replacing live state."""
        owned = deepcopy(state)
        self.validate_checkpoint_state(owned)
        self._state, self._owner_token, self.transition_events = owned, object(), []

    def prepare_native_state(self, state: dict[str, Any], *, parent_plan: Any) -> PreparedNativeCurriculum:
        """Prepare data only; this never grants or performs live installation."""
        from townlet.exploration.rng_custody import process_rng_domain
        from townlet.population.vectorized import validate_native_population_data

        validate_native_population_data(plan=parent_plan, owner=self)
        baseline, token = self._state, self._owner_token
        generation = self._body()["generation"]
        tensors: list[torch.Tensor] = []

        def inventory(value: Any) -> None:
            if type(value) is torch.Tensor:
                if value.__dict__ or value.layout != torch.strided or value.device.type not in ("cpu", "cuda"):
                    raise ValueError("Native curriculum requires ordinary strided CPU/CUDA tensors without overrides")
                tensors.append(value)
                return
            if type(value) is dict and all(type(key) is str for key in value):
                for item in value.values():
                    inventory(item)
                return
            if type(value) in (list, tuple):
                for item in value:
                    inventory(item)
                return
            if value is None or type(value) in (str, bytes, bool, int, float):
                return
            raise ValueError("Native curriculum requires ordinary portable state")

        def own(value: Any) -> Any:
            if type(value) is torch.Tensor:
                if (
                    value.__dict__
                    or value.layout != torch.strided
                    or value.device.type not in ("cpu", "cuda")
                    or (value.device.type == "cuda" and value.device.index not in devices)
                ):
                    raise ValueError("Native curriculum tensor changed outside the admitted device inventory")
                return torch.Tensor.clone(torch.Tensor.detach(value))
            if type(value) is dict and all(type(key) is str for key in value):
                return {key: own(item) for key, item in value.items()}
            if type(value) is list:
                return [own(item) for item in value]
            if type(value) is tuple:
                return tuple(own(item) for item in value)
            if value is None or type(value) in (str, bytes, bool, int, float):
                return value
            raise ValueError("Native curriculum requires ordinary portable state")

        inventory(state)
        domain = process_rng_domain()
        with domain.admission(lineage=None) as gate:
            devices = tuple(sorted({gate.resolve_cuda(value.device) for value in tensors if value.device.type == "cuda"}))
            if self._native_participant is None:
                self._native_participant = domain.register(owner=self, cuda_devices=devices, entrypoints=frozenset({"prepare"}))
            else:
                gate.enroll(participant=self._native_participant, cuda_devices=devices)
            with domain.device_invocation(
                participant=self._native_participant, operation_kind="prepare", lineage=None, cuda_devices=devices
            ):
                validate_native_population_data(plan=parent_plan, owner=self)
                owned = own(state)
                self.validate_checkpoint_state(owned)
                prepared = object.__new__(PreparedNativeCurriculum)
                self._native_states[prepared] = {
                    "plan": weakref.ref(parent_plan),
                    "pid": os.getpid(),
                    "thread": threading.current_thread(),
                    "baseline": baseline,
                    "token": token,
                    "generation": generation,
                    "state": owned,
                    "new_token": object(),
                    "events": [],
                    "consumed": False,
                }
                self._native_state_record(prepared, parent_plan)
        return prepared

    def _native_state_record(self, prepared: PreparedNativeCurriculum, parent_plan: Any) -> dict[str, Any]:
        from townlet.population.vectorized import validate_native_population_data

        if type(prepared) is PreparedNativeCurriculum:
            record = self._native_states.get(prepared)
        else:
            record = None
        if (
            record is None
            or record["consumed"]
            or record["plan"]() is not parent_plan
            or record["pid"] != os.getpid()
            or record["thread"] is not threading.current_thread()
        ):
            raise ValueError("Foreign, consumed or cross-execution native curriculum preparation")
        validate_native_population_data(plan=parent_plan, owner=self)
        if (
            record["baseline"] is not self._state
            or record["token"] is not self._owner_token
            or record["generation"] != self._body()["generation"]
        ):
            raise ValueError("Native curriculum preparation is stale")
        return record

    def install_native_state(self, *, prepared: PreparedNativeCurriculum, parent_plan: Any, attempt: Any, restored: Any) -> None:
        """Assignment-publish owned data without replacing this registered owner."""
        from townlet.environment.restore_attempt import validate_restore_finalizer

        record = self._native_state_record(prepared, parent_plan)
        validate_restore_finalizer(attempt=attempt, owner=self, restored=restored)
        record["consumed"] = True
        self._state, self._owner_token, self.transition_events = record["state"], record["new_token"], record["events"]

    def _stage_info(self, agent_idx: int) -> dict[str, Any]:
        body = self._body()
        if type(agent_idx) is not int or not 0 <= agent_idx < self.num_agents:
            raise ValueError("Invalid curriculum lane")
        lane = body["lanes"][agent_idx]
        metric = body["metrics"][agent_idx]
        info: dict[str, Any] = {
            "current_stage": lane["stage"],
            "steps_at_stage": lane["dwell"],
            "episodes_at_stage": lane["episodes_at_stage"],
            "survival_rate": 0.0,
            "survival_baseline": 0.0,
            "learning_progress": 0.0,
            "completion_reason": None,
            "survival_time": None,
            "terminal_id": None,
            "terminal_outcome": None,
            "success": None,
            "likely_transition_soon": False,
        }
        if metric is not None:
            event = lane_outcome_from_state(metric["event"])
            ending = event.outcome
            # Report the actual latest episode separately from the duration history.
            # A cut has a duration but leaves the last counted fraction untouched.
            info.update(
                completion_reason=ending.reason,
                survival_time=ending.survival_time,
                terminal_id=ending.terminal,
                terminal_outcome=ending.terminal_outcome,
                success=completion_success(ending.reason, ending.terminal, ending.terminal_outcome),
            )
            fraction = metric["counted_fraction"]
            if fraction is not None:
                info.update(
                    survival_rate=fraction,
                    survival_baseline=fraction,
                    learning_progress=fraction - metric["previous_fraction"],
                )
            info.update(
                {
                    key: getattr(event, key)
                    for key in (
                        "reward_total",
                        "reward_extrinsic",
                        "reward_intrinsic",
                        "reward_shaping",
                        "reward_composition",
                        "policy_entropy",
                        "world_id",
                        "world_episode_seq",
                    )
                }
            )
        return info
