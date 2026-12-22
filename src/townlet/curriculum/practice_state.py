"""Where one learner stands in its practice plan, moved on once by each accepted batch."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

from townlet.curriculum.practice_program import PracticeProgram, PracticeTransition


def _count(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Practice state {name} must be a nonnegative integer, got {value!r}")
    return value


def _sample(value: object) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise ValueError(f"A practice sample must be a finite float, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class PracticeDecision:
    """What one accepted batch decided, with the evidence the rules read."""

    batch_episode: int
    stage: int
    """The stage the batch practised."""
    next_stage: int
    samples_added: int
    window_count: int
    window_sum: float
    batches_at_stage: int
    samples_at_stage: int
    transition: PracticeTransition | None

    @property
    def changed(self) -> bool:
        return self.transition is not None


@dataclass(frozen=True, slots=True)
class PracticeState:
    """The active stage and the evidence gathered for leaving it."""

    completed_batches: int
    stage: int
    window: tuple[float, ...]
    batches_at_stage: int
    samples_at_stage: int
    changes: int

    @classmethod
    def initial(cls, program: PracticeProgram) -> PracticeState:
        return cls(completed_batches=0, stage=program.initial_stage, window=(), batches_at_stage=0, samples_at_stage=0, changes=0)

    def accept(
        self, program: PracticeProgram, *, batch_episode: int, samples: Sequence[float | None]
    ) -> tuple[PracticeState, PracticeDecision]:
        """Add one accepted batch. ``samples`` has one entry per world in roster order, None for a world that supplies none.

        The caller keeps the returned state, so repeating an acknowledgement cannot add evidence twice.
        """
        if batch_episode != self.completed_batches:
            raise ValueError(f"Practice expects batch {self.completed_batches} next, got {batch_episode}")
        added = [_sample(value) for value in samples if value is not None]
        window = (*self.window, *added)[-program.window_size :]
        batches, total = self.batches_at_stage + 1, self.samples_at_stage + len(added)
        transition = None
        if added:
            transition = program.next_stage(self.stage, window=window, batches_at_stage=batches, samples_at_stage=total)
        decision = PracticeDecision(
            batch_episode=batch_episode,
            stage=self.stage,
            next_stage=self.stage if transition is None else transition.target,
            samples_added=len(added),
            window_count=len(window),
            window_sum=math.fsum(window),
            batches_at_stage=batches,
            samples_at_stage=total,
            transition=transition,
        )
        if transition is None:
            return PracticeState(batch_episode + 1, self.stage, window, batches, total, self.changes), decision
        if program.clear_on_change:
            window = ()
        return PracticeState(batch_episode + 1, transition.target, window, 0, 0, self.changes + 1), decision

    def to_state(self) -> dict[str, Any]:
        return {**{field.name: getattr(self, field.name) for field in fields(self)}, "window": list(self.window)}

    @classmethod
    def from_state(cls, program: PracticeProgram, state: object, *, completed_batches: int) -> PracticeState:
        """Read a saved state, or refuse one that this plan could not have reached by ``completed_batches``."""
        names = {field.name for field in fields(cls)}
        if not isinstance(state, Mapping) or set(state) != names:
            raise ValueError(f"Practice state requires exactly {sorted(names)}")
        if type(state["window"]) is not list:
            raise ValueError("Practice state window must be a list")
        window = tuple(_sample(value) for value in state["window"])
        counts = {name: _count(state[name], name) for name in names - {"window", "stage"}}
        result = cls(stage=program.require_stage(state["stage"]), window=window, **counts)
        if result.completed_batches != completed_batches:
            raise ValueError(f"Practice state follows {result.completed_batches} accepted batches, but the learner has {completed_batches}")
        if len(window) > program.window_size:
            raise ValueError(f"Practice state holds {len(window)} samples, more than its declared window of {program.window_size}")
        carried = result.changes > 0 and not program.clear_on_change  # The window can hold samples from before the last change.
        if (
            result.batches_at_stage + result.changes > completed_batches
            or (not result.batches_at_stage and result.samples_at_stage)
            or (not result.changes and (result.stage != program.initial_stage or result.batches_at_stage != completed_batches))
            or (not carried and len(window) != min(result.samples_at_stage, program.window_size))
        ):
            raise ValueError("Practice state counters contradict its window, its stage or the accepted batches")
        return result
