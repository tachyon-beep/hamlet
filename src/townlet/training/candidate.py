"""The trained model a run keeps for its results, separate from the save it resumes from."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Literal, get_args

from torch import Tensor

from townlet.config.world_roster import canonical_hash
from townlet.curriculum.practice_program import CandidateProgram
from townlet.world.expression.domain import ExpressionDomainError

if TYPE_CHECKING:
    from townlet.universe.compiled import CompiledUniverse

type Weights = dict[str, Tensor]
#: ``rule_failed``: the rule has no value for these scores, for example after a division by zero.
CandidateOutcome = Literal["not_due", "no_score", "kept", "selected", "rule_failed"]
SelectionReason = Literal["first_score", "rule"]


def candidate_rule_hash(level: CompiledUniverse.LevelMetadata) -> str | None:
    """Identify the rule and the measure it compares. Scores of two different measures have no order."""
    program = level.candidate_program
    if program is None:
        return None
    assert level.measures is not None
    return canonical_hash({"candidate": level.candidate_hash, "measure": level.measures.measures[program.measure].model_dump(mode="json")})


@dataclass(frozen=True, slots=True)
class Candidate:
    """One selected model with the training evidence that chose it.

    The score comes from episodes the learner trained on. The weights are those held when the batch
    was accepted, so they need not have chosen every action behind the score.
    """

    batch_episode: int
    stage: int
    score: float
    samples: int
    measure: str
    optimizer_updates: int
    reason: SelectionReason
    replaced_batch: int | None
    """The batch whose candidate this one replaced."""
    rule_hash: str
    weights: Weights

    def summary(self) -> dict[str, Any]:
        """Everything but the weights."""
        return {field.name: getattr(self, field.name) for field in fields(self) if field.name != "weights"}


@dataclass(frozen=True, slots=True)
class CandidateDecision:
    """What one accepted batch meant for the selection."""

    batch_episode: int
    stage: int
    score: float | None
    samples: int
    outcome: CandidateOutcome
    failure: str | None


@dataclass(frozen=True, slots=True)
class CandidateState:
    """The candidates the current rule holds, and those an earlier rule left behind.

    Comparing within the run holds one model. Comparing within a stage holds one per stage that gave a score.
    """

    rule_hash: str | None
    held: tuple[Candidate, ...]
    closed: tuple[Candidate, ...]

    @classmethod
    def initial(cls, rule_hash: str | None) -> CandidateState:
        return cls(rule_hash, (), ())

    def continued_under(self, rule_hash: str | None) -> CandidateState:
        """Start a new selection when the rule changed. The old rule's models stay as closed history."""
        if rule_hash == self.rule_hash:
            return self
        return CandidateState(rule_hash, (), (*self.closed, *self.held))

    def held_for(self, program: CandidateProgram, stage: int) -> Candidate | None:
        """The model that a score at ``stage`` competes with: the run's only one, or that stage's own."""
        return next((entry for entry in self.held if program.compare_within == "run" or entry.stage == stage), None)

    def accept(
        self,
        program: CandidateProgram,
        *,
        batch_episode: int,
        stage: int,
        score: float | None,
        samples: int,
        optimizer_updates: int,
        capture: Callable[[], Weights],
    ) -> tuple[CandidateState, CandidateDecision]:
        """Judge one accepted batch at the stage it practised. ``capture`` copies the weights, and runs only for a selection."""
        assert self.rule_hash is not None

        def decided(outcome: CandidateOutcome, failure: str | None) -> CandidateDecision:
            return CandidateDecision(batch_episode, stage, score, samples, outcome, failure)

        if (batch_episode + 1) % program.every:
            return self, decided("not_due", None)
        if score is None or samples < program.min_samples:
            return self, decided("no_score", None)
        best = self.held_for(program, stage)
        reason: SelectionReason = "first_score"
        if best is not None:
            reason = "rule"
            try:
                replaces = program.replaces(
                    score=score, samples=samples, stage=stage, best_score=best.score, best_samples=best.samples, best_stage=best.stage
                )
            except ExpressionDomainError as error:
                # Choosing a model must never stop the training it only reads.
                return self, decided("rule_failed", str(error))
            if not replaces:
                return self, decided("kept", None)
        chosen = Candidate(
            batch_episode=batch_episode,
            stage=stage,
            score=score,
            samples=samples,
            measure=program.measure,
            optimizer_updates=optimizer_updates,
            reason=reason,
            replaced_batch=None if best is None else best.batch_episode,
            rule_hash=self.rule_hash,
            weights=capture(),
        )
        held = tuple(entry for entry in self.held if entry is not best)
        return replace(self, held=(*held, chosen)), decided("selected", None)

    def to_state(self) -> dict[str, Any]:
        return {
            "rule_hash": self.rule_hash,
            "held": [{**entry.summary(), "weights": dict(entry.weights)} for entry in self.held],
            "closed": [{**entry.summary(), "weights": dict(entry.weights)} for entry in self.closed],
        }

    @classmethod
    def from_state(cls, state: object, *, completed_batches: int, optimizer_updates: int) -> CandidateState:
        """Read a saved selection. Refuse a model chosen by work the save does not contain."""
        if not isinstance(state, Mapping) or set(state) != {"rule_hash", "held", "closed"}:
            raise ValueError("Candidate state requires exactly rule_hash, held and closed")
        rule_hash = state["rule_hash"]
        if rule_hash is not None and (type(rule_hash) is not str or not rule_hash):
            raise ValueError("Candidate state rule_hash must be null or a nonempty string")
        if type(state["held"]) is not list or type(state["closed"]) is not list:
            raise ValueError("Candidate state held and closed must be lists")
        held, closed = (
            tuple(_candidate(entry, completed_batches=completed_batches, optimizer_updates=optimizer_updates) for entry in state[name])
            for name in ("held", "closed")
        )
        if any(entry.rule_hash != rule_hash for entry in held) or len({entry.stage for entry in held}) != len(held):
            raise ValueError("Held candidates must follow the recorded rule, with at most one per stage")
        return cls(rule_hash, held, closed)


def _candidate(state: object, *, completed_batches: int, optimizer_updates: int) -> Candidate:
    names = {field.name for field in fields(Candidate)}
    if not isinstance(state, Mapping) or set(state) != names:
        raise ValueError(f"A saved candidate requires exactly {sorted(names)}")
    for name, limit in (
        ("batch_episode", completed_batches - 1),
        ("stage", None),
        ("samples", None),
        ("optimizer_updates", optimizer_updates),
    ):
        value = state[name]
        if type(value) is not int or value < 0 or (limit is not None and value > limit):
            raise ValueError(f"A saved candidate has {name}={value!r}, outside the work this save contains")
    replaced = state["replaced_batch"]
    if replaced is not None and (type(replaced) is not int or not 0 <= replaced < state["batch_episode"]):
        raise ValueError("A saved candidate must replace one from an earlier batch, or none")
    if type(state["score"]) is not float or not math.isfinite(state["score"]):
        raise ValueError("A saved candidate requires a finite score")
    if state["reason"] not in get_args(SelectionReason) or (state["reason"] == "first_score") != (replaced is None):
        raise ValueError("A saved candidate's reason disagrees with the candidate it replaced")
    if any(type(state[name]) is not str or not state[name] for name in ("measure", "rule_hash")):
        raise ValueError("A saved candidate requires its measure and rule")
    weights = state["weights"]
    if type(weights) is not dict or not weights or any(type(k) is not str or not isinstance(v, Tensor) for k, v in weights.items()):
        raise ValueError("A saved candidate requires its model weights by name")
    return Candidate(**state)
