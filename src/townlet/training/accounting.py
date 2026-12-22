"""One launch's attempt, its published save, and totals at that exact save."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal, get_args

from townlet.config.world_roster import canonical_hash
from townlet.training.clock_ledger import ClockLedger
from townlet.training.episode import FrozenLaneOutcome
from townlet.training.load_modes import CheckpointRef, digest_identity
from townlet.training.opportunity import TrainingOpportunity

StopReason = Literal[
    "boundary",
    "inspection",
    "episode_limit",
    "episode_limit_already_reached",
    "budget_reached",
    "budget_cut",
    "budget_already_exhausted",
    "no_fitting_tick",
    "shutdown",
    "failure",
    "zero_updates_at_horizon",
]


def delta(after: ClockLedger, before: ClockLedger) -> ClockLedger:
    """Never treat replay occupancy (which can fall) as a cumulative clock."""
    return ClockLedger(**{field.name: getattr(after, field.name) - getattr(before, field.name) for field in fields(ClockLedger)})


def checkpoint_description(ref: CheckpointRef | None) -> dict[str, Any] | None:
    if ref is None:
        return None
    return {"path": str(ref.path.resolve()), "sequence": ref.sequence, "sha256": ref.sha256, "next_episode": ref.next_episode}


def record_budget_cut(previous: str | None, *, batch_episode: int, requested_budget: int) -> str:
    """Commit to imposed cuts in order, independently of policy decisions and interruptions."""
    return canonical_hash({"previous": previous, "batch_episode": batch_episode, "requested_budget": requested_budget})


@dataclass(frozen=True, slots=True)
class WorkBoundary:
    clocks: ClockLedger
    replay_rows: int
    budget_cuts: int
    budget_cut_digest: str | None

    @classmethod
    def from_checkpoint(cls, payload: Mapping[str, Any]) -> WorkBoundary:
        population = payload["population_state"]
        replay = population["replay_buffer"]
        size_key = {"standard": "size", "prioritized": "size_current", "sequential": "num_transitions"}[replay["replay_kind"]]
        evidence = payload["training_evidence"]
        return cls(_clocks(population["clock_ledger"]), replay[size_key], evidence["budget_cuts"], evidence["budget_cut_digest"])


@dataclass(frozen=True, slots=True)
class TrainingEvidence:
    """An immutable launch reading. Attempted and retained clocks are deltas from starting."""

    seed: int
    declared_episodes: int
    requested_episodes: int
    requested_budget: int | None
    first_tick_cost: int
    starting_sequence: int
    starting: ClockLedger
    attempted: ClockLedger
    retained: ClockLedger
    lifetime: ClockLedger
    replay_rows: int
    budget_cuts: int
    budget_cut_digest: str | None
    interruptions: int
    stop_reason: StopReason
    diagnosis: str | None

    @property
    def unused_budget(self) -> int | None:
        return None if self.requested_budget is None else self.requested_budget - self.lifetime.eligible_transitions

    @property
    def status(self) -> str:
        if self.stop_reason == "boundary":
            return "running"
        if self.stop_reason in ("failure", "zero_updates_at_horizon"):
            return "failed"
        if self.stop_reason == "shutdown":
            return "interrupted"
        if self.stop_reason == "no_fitting_tick":
            return "no_work"
        return "completed"

    @property
    def exit_code(self) -> int:
        return {"completed": 0, "failed": 1, "interrupted": 2, "no_work": 2}[self.status]

    def evidence(self) -> dict[str, Any]:
        record: dict[str, Any] = {"status": self.status, "unused_budget": self.unused_budget}
        for field in fields(TrainingEvidence):
            value = getattr(self, field.name)
            if isinstance(value, ClockLedger):
                value = asdict(value)
            record[field.name] = value
        return record


@dataclass(frozen=True, slots=True)
class TrainingResult(TrainingEvidence):
    run_id: str
    level: str
    checkpoint: dict[str, Any] | None
    opportunity: TrainingOpportunity

    def to_dict(self) -> dict[str, Any]:
        limits = asdict(self.opportunity)
        limits["limiting_factors"] = list(self.opportunity.limiting_factors)
        return {
            "schema": "training-receipt-v1",
            **self.evidence(),
            "run_id": self.run_id,
            "level": self.level,
            "checkpoint": self.checkpoint,
            "opportunity": limits,
            "exit_code": self.exit_code,
        }


def _clocks(record: object) -> ClockLedger:
    if type(record) is not dict or record.keys() != {field.name for field in fields(ClockLedger)}:
        raise ValueError("training_evidence requires complete clock readings")
    return ClockLedger(**record)


def _validate_budget_cuts(checkpoint: Mapping[str, Any], result: TrainingEvidence) -> None:
    if result.budget_cuts:
        digest_identity(result.budget_cut_digest, "training_evidence.budget_cut_digest")
    elif result.budget_cut_digest is not None:
        raise ValueError("training_evidence claims a history without budget cuts")
    # A launch can add at most one cut, on its final accepted batch. If the
    # launch retained nothing, the latest batch belongs to an earlier launch.
    completed = result.lifetime.completed_batch_episodes
    latest = checkpoint["curriculum_state"]["completion"]["last_commit"]
    if bool(latest) != bool(completed):
        raise ValueError("training_evidence disagrees with the last committed outcomes")
    ended_on_budget = any(FrozenLaneOutcome(row["payload"], row["fingerprint"]).to_outcome().outcome.reason == "budget" for row in latest)
    new_cut = ended_on_budget and result.retained.completed_batch_episodes > 0
    if (
        result.budget_cuts > result.starting.completed_batch_episodes + int(new_cut)
        or (ended_on_budget and not result.budget_cuts)
        or (completed and result.budget_cuts == completed and not ended_on_budget)
        or (result.stop_reason == "budget_cut" and not new_cut)
        or (result.stop_reason == "budget_reached" and new_cut)
    ):
        raise ValueError("training_evidence budget cuts disagree with the accepted batches")
    if new_cut:
        if result.requested_budget is None or result.unused_budget is None or not 0 <= result.unused_budget < result.first_tick_cost:
            raise ValueError("training_evidence budget cut does not exhaust this launch's budget")
        if result.budget_cuts == 1 and result.budget_cut_digest != record_budget_cut(
            None, batch_episode=completed - 1, requested_budget=result.requested_budget
        ):
            raise ValueError("training_evidence disagrees with the first budget cut")


def validate_training_evidence(checkpoint: Mapping[str, Any]) -> None:
    """Validate a standalone publication without consulting mutable run counters."""
    data = checkpoint["training_evidence"]
    names = {field.name for field in fields(TrainingEvidence)}
    if type(data) is not dict or data.keys() != names | {"status", "unused_budget"}:
        raise ValueError("checkpoint training_evidence requires the complete current record")
    values = {key: data[key] for key in names}
    for key in ("starting", "attempted", "retained", "lifetime"):
        values[key] = _clocks(values[key])
    for key in (
        "seed",
        "declared_episodes",
        "requested_episodes",
        "first_tick_cost",
        "starting_sequence",
        "replay_rows",
        "budget_cuts",
        "interruptions",
    ):
        if type(data[key]) is not int or data[key] < 0:
            raise ValueError(f"invalid training_evidence.{key}")
    for key in ("requested_budget", "unused_budget"):
        if data[key] is not None and (type(data[key]) is not int or data[key] < 0):
            raise ValueError(f"invalid training_evidence.{key}")
    if data["stop_reason"] not in get_args(StopReason) or data["stop_reason"] == "failure":
        raise ValueError("invalid training_evidence stop_reason")
    if data["diagnosis"] is not None and (type(data["diagnosis"]) is not str or not data["diagnosis"].strip()):
        raise ValueError("invalid training_evidence diagnosis")
    result = TrainingEvidence(**values)
    run = checkpoint["run_identity"]
    boundary = WorkBoundary.from_checkpoint(checkpoint)
    sequence = checkpoint["checkpoint_boundary"]["checkpoint_sequence"]
    if sequence and result.starting_sequence >= sequence:
        raise ValueError("training_evidence must start before this publication")
    _validate_budget_cuts(checkpoint, result)
    if (
        result.seed != run["seed"]
        or result.first_tick_cost != run["worlds"]
        or result.declared_episodes != run["episodes"]
        or result.lifetime != boundary.clocks
        or result.replay_rows != boundary.replay_rows
        or result.replay_rows > result.lifetime.eligible_transitions
        or result.budget_cuts > result.lifetime.completed_batch_episodes
        or result.lifetime.completed_batch_episodes > result.requested_episodes
        or result.retained != delta(result.lifetime, result.starting)
        or (result.starting_sequence == 0 and result.starting != ClockLedger())
        or data["unused_budget"] != result.unused_budget
        or data["status"] != result.status
        or result.requested_budget == 0
        or (result.diagnosis is not None and result.retained.optimizer_updates > 0)
        or (result.attempted != result.retained and result.stop_reason != "shutdown")
        or (result.stop_reason in ("episode_limit_already_reached", "budget_already_exhausted"))
        or (result.stop_reason == "episode_limit" and result.lifetime.completed_batch_episodes != result.requested_episodes)
        or (
            result.stop_reason in ("budget_cut", "budget_reached")
            and (
                result.requested_budget is None
                or not result.retained.vector_ticks
                or result.unused_budget is None
                or result.unused_budget >= run["worlds"]
            )
        )
        or (
            result.stop_reason == "zero_updates_at_horizon"
            and (
                checkpoint["declared_horizon_verdict"]["status"] != "failed"
                or result.diagnosis != checkpoint["declared_horizon_verdict"]["diagnosis"]
            )
        )
        or (result.stop_reason == "inspection" and result.requested_episodes != 0)
        or (result.stop_reason == "budget_cut" and result.budget_cuts == 0)
        or (result.stop_reason == "shutdown" and not result.interruptions)
        or (
            result.stop_reason == "no_fitting_tick"
            and (result.retained.vector_ticks or result.unused_budget is None or result.unused_budget >= run["worlds"])
        )
    ):
        raise ValueError("checkpoint training_evidence disagrees with the saved run, replay or learner clocks")
    result.starting.validate_settled(world_count=run["worlds"])
    result.lifetime.validate_settled(world_count=run["worlds"])
    discarded = delta(result.attempted, result.retained)
    for clocks in (result.starting, result.retained, discarded):
        if (
            not clocks.vector_ticks <= clocks.eligible_transitions <= run["worlds"] * clocks.vector_ticks
            or clocks.optimizer_updates > clocks.vector_ticks
            or clocks.completed_batch_episodes > clocks.vector_ticks
            or clocks.predictor_admitted_rows > clocks.eligible_transitions
        ):
            raise ValueError("training_evidence clocks exceed the available vector ticks")
    if discarded.completed_batch_episodes or (not discarded.vector_ticks and discarded != ClockLedger()):
        raise ValueError("training_evidence discarded work must belong to an open batch")
