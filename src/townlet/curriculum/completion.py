"""Completion-driven lane clocks and atomic handoffs."""

import math
import os
import threading
import weakref
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

import torch

from townlet.config.measures_config import EpisodeLength, MeasureConfig, OutcomeRate, TerminalRate
from townlet.curriculum.base import CurriculumManager, NativeLaneProgress, PreparedCurriculumOutcomes, PreparedNativeCurriculum
from townlet.training.episode import (
    FrozenLaneOutcome,
    LaneOutcome,
    completion_success,
    freeze_lane_outcome,
    lane_outcome_from_state,
    lane_outcome_state,
)

CURRICULUM_STATE_VERSION = 7


def nonnegative_integer(value: Any) -> bool:
    """Generation and episode counters are exact integers."""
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
    def _advance_lane(self, lane: dict[str, Any], sample: float) -> None:
        """Apply one sample from the selected progress measure."""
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
            event.world_id in lane_by_world
            and lane_by_world[event.world_id] != index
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
        selected = {(event.progress_measure, event.progress_better) for event in latest.values()}
        # Simulate only the numeric clocks before the runner freezes an episode.
        preview = [lane.copy() for lane in body["lanes"]]
        last = {index: metric["measure_value"] for index, metric in enumerate(body["metrics"]) if metric is not None}
        for reading in frozen:
            event = reading.to_outcome()
            selected.add((event.progress_measure, event.progress_better))
            if len(selected) > 1:
                raise ValueError("A curriculum clock cannot combine different progress measures or directions")
            identity = (event.batch_episode, event.outcome.agent_idx)
            if identity in known:
                if known[identity] != reading.fingerprint:
                    raise ValueError("Completion identity reused with changed content")
                continue
            self._advance_history_cursor(event, latest, lane_by_world)
            if event.progress_value is not None:
                index = event.outcome.agent_idx
                previous = last.get(index)
                if previous is not None and not math.isfinite(event.progress_value - previous):
                    raise ValueError("Curriculum learning progress must be finite")
                self._advance_lane(preview[index], event.progress_value)
                last[index] = event.progress_value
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
            counted = previous = None
            if metric is not None:
                counted, previous = metric["measure_value"], metric["previous_value"]
            # A cut or an unselected measure moves the cursor without a sample.
            if event.progress_value is not None:
                previous, counted = counted, event.progress_value
                self._advance_lane(next_body["lanes"][index], counted)
            next_body["metrics"][index] = {
                "event": lane_outcome_state(event),
                "measure_value": counted,
                "previous_value": previous,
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
        lane_by_world: dict[str, int] = {}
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
            if not rows or type(metric) is not dict or set(metric) != {"event", "measure_value", "previous_value"}:
                raise ValueError("Invalid curriculum lane metrics")
            event = lane_outcome_from_state(metric["event"])
            counted, previous = metric["measure_value"], metric["previous_value"]
            samples = lane["episodes_at_stage"]
            # Standalone callers may use zero-based sequences. Native boundaries
            # additionally correlate against the positive ENV sequence below.
            available = min(event.world_episode_seq, event.batch_episode) + int(event.progress_value is not None)
            if (
                event.outcome.agent_idx >= self.num_agents
                or event.world_id in lane_by_world
                or samples > available
                or any(value is not None and (type(value) is not float or not math.isfinite(value)) for value in (counted, previous))
                or (counted is None) != (samples == 0)
                or (previous is None) != (samples < 2)
                or (previous is not None and not math.isfinite(counted - previous))
                or (event.progress_measure is None and samples != 0)
                or (event.progress_value is not None and counted != event.progress_value)
                or (samples == 0 and lane != initial)
                or (samples == 1 and lane["measure_total"] != counted)
                or (samples == 2 and lane["measure_total"] != previous + counted)
            ):
                raise ValueError("Curriculum metrics contradict their lane")
            lane_by_world[event.world_id] = index
            latest[index] = event
        if len({(event.progress_measure, event.progress_better) for event in latest.values()}) > 1:
            raise ValueError("Curriculum lanes have different progress measures or directions")
        committed: dict[int, FrozenLaneOutcome] = {}
        retained: dict[int, list[float]] = {}
        cursors: dict[int, LaneOutcome] = {}
        retained_worlds: dict[str, int] = {}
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
                or event.world_id not in lane_by_world
                or identity in identities
            ):
                raise ValueError("Latest commit entry contradicts canonical event content")
            # The receipt keeps its original physical row. Live clocks may
            # have been rebound to another row by a completed-world restore.
            index = lane_by_world[event.world_id]
            self._advance_history_cursor(event, cursors, retained_worlds)
            if (event.progress_measure, event.progress_better) != (latest[index].progress_measure, latest[index].progress_better):
                raise ValueError("Curriculum receipt has a different progress measure or direction")
            if event.progress_value is not None:
                if index not in retained:
                    retained[index] = []
                retained[index].append(event.progress_value)
            identities.add(identity)
            committed[index] = reading
        for index, samples_in_group in retained.items():
            if (
                len(samples_in_group) > lanes[index]["episodes_at_stage"]
                or metrics[index]["measure_value"] != samples_in_group[-1]
                or len(samples_in_group) >= 2
                and metrics[index]["previous_value"] != samples_in_group[-2]
            ):
                raise ValueError("Curriculum samples contradict the latest commit group")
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

    def bind_native_boundary(
        self,
        *,
        prepared: PreparedNativeCurriculum,
        parent_plan: Any,
        world: Mapping[str, Any],
        destination_world_ids: tuple[str, ...],
        measure: MeasureConfig | None,
    ) -> dict[str, NativeLaneProgress]:
        """Bind producer clocks by world ID without rewriting the historical receipts."""
        body = self._native_state_record(prepared, parent_plan)["state"]["completion"]
        # POP separately verifies this successor against completed_batch_episodes.
        if body["generation"] != world["next_batch_episode"]:
            raise ValueError("Curriculum generation disagrees with the completed batch count")
        last = world["last_closed_episode"]
        if last is not None:
            content = tuple((row["payload"].hex(), row["fingerprint"]) for row in body["last_commit"])
            if content != last["completion_content"]:
                raise ValueError("Curriculum receipts disagree with the completed world content")
        producer = tuple(world["destination_lane_binding"]["world_ids"])
        rows = {name: index for index, name in enumerate(producer)}
        if set(rows) != set(destination_world_ids) or len(producer) != self.num_agents:
            raise ValueError("Curriculum world membership differs from the receiving population")
        progress = {}
        for name, lane, metric in zip(producer, body["lanes"], body["metrics"], strict=True):
            count = lane["episodes_at_stage"]
            latest: tuple[float, ...] = ()
            if metric is not None:
                event = metric["event"]
                available = event["world_episode_seq"] - int(event["progress_value"] is None)
                if event["world_id"] != name or count > available:
                    raise ValueError("Curriculum lane history disagrees with its accepted world sequence")
                latest = tuple(value for value in (metric["previous_value"], metric["measure_value"]) if value is not None)
            if measure is not None and count:
                total = lane["measure_total"]
                older_count = count - len(latest)
                older_total = total - sum(latest)
                if isinstance(measure.source, (OutcomeRate, TerminalRate)):
                    if not total.is_integer() or not 0 <= older_total <= older_count or any(value not in (0.0, 1.0) for value in latest):
                        raise ValueError("Curriculum rate total contradicts the retained samples")
                elif isinstance(measure.source, EpisodeLength):
                    if not total.is_integer() or older_total < older_count or any(not value.is_integer() or value < 1 for value in latest):
                        raise ValueError("Curriculum duration total contradicts the retained samples")
            progress[name] = NativeLaneProgress(count=count, latest=latest)
        for key in ("lanes", "metrics"):
            body[key] = [body[key][rows[name]] for name in destination_world_ids]
        return progress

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
            "measure_total": lane["measure_total"],
            "episodes_at_stage": lane["episodes_at_stage"],
            "measure_name": None,
            "measure_better": None,
            "measure_value": None,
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
            # A cut has a duration but leaves the last counted sample untouched.
            info.update(
                measure_name=event.progress_measure,
                measure_better=event.progress_better,
                measure_value=metric["measure_value"],
                completion_reason=ending.reason,
                survival_time=ending.survival_time,
                terminal_id=ending.terminal,
                terminal_outcome=ending.terminal_outcome,
                success=completion_success(ending.reason, ending.terminal, ending.terminal_outcome),
            )
            if metric["previous_value"] is not None:
                delta = metric["measure_value"] - metric["previous_value"]
                if event.progress_better == "lower":
                    delta = -delta
                info["learning_progress"] = delta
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
