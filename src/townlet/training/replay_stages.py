"""Which retained examples a learner may draw, by the practice stage each was collected in.

An example keeps its collection stage for as long as it is retained. Eligibility is a table over those
stages, derived from the author's rule and the active stage, and never saved. No table means every
example is eligible, and drawing then works exactly as it would without stages.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from townlet.training.replay_contract import ReplayCustody, replay_mutation, replay_read

MAX_STAGE = 2**31 - 1

type PriorityRule = Callable[[Tensor, Tensor, float], Tensor]


def check_stage(value: object, name: str) -> int:
    if type(value) is not int or not 0 <= value <= MAX_STAGE:
        raise ValueError(f"{name} must be an integer in [0, {MAX_STAGE}]; got {value!r}")
    return value


def check_eligible_stages(eligible: object) -> tuple[bool, ...] | None:
    if eligible is None:
        return None
    if type(eligible) is not tuple or not eligible or any(type(flag) is not bool for flag in eligible):
        raise ValueError("eligible stages must be a nonempty tuple with one bool per stage, or None when every stage is eligible")
    return eligible


@dataclass(frozen=True, slots=True)
class EligibleSlots:
    """Eligible ring slots in ascending physical order, held as contiguous pieces."""

    starts: np.ndarray
    ends: np.ndarray  # Running count of eligible slots through each piece.

    @property
    def count(self) -> int:
        return int(self.ends[-1]) if self.ends.size else 0

    def slots(self, positions: np.ndarray) -> np.ndarray:
        """Turn positions among the eligible slots into physical slots."""
        piece = np.searchsorted(self.ends, positions, side="right")
        before = np.concatenate((np.zeros(1, dtype=np.int64), self.ends))[piece]
        return np.asarray(self.starts[piece] + positions - before, dtype=np.int64)

    def gather(self, column: np.ndarray) -> np.ndarray:
        lengths = np.diff(self.ends, prepend=0)
        return np.concatenate([column[start : start + length] for start, length in zip(self.starts, lengths, strict=True)])


class StageRuns:
    """Collection stages of a ring's rows, oldest first, as (rows, stage) runs.

    Rows arrive in order and leave in order, so there is one run per retained stage change. Finding the
    eligible slots reads the runs and never scans the rows.
    """

    def __init__(self, runs: Iterable[tuple[int, int]]) -> None:
        self._runs = deque(runs)

    @classmethod
    def from_column(cls, stages: np.ndarray, *, oldest: int) -> StageRuns:
        """Rebuild the runs from one stage per active physical slot."""
        ordered = np.concatenate((stages[oldest:], stages[:oldest]))
        if not ordered.size:
            return cls(())
        edges = np.concatenate(([0], np.flatnonzero(np.diff(ordered)) + 1, [ordered.size]))
        return cls((int(end - start), int(ordered[start])) for start, end in zip(edges[:-1], edges[1:], strict=True))

    def copy(self) -> StageRuns:
        return StageRuns(self._runs)

    @property
    def highest(self) -> int:
        """The highest retained stage, or -1 when nothing is retained."""
        return max([-1, *(stage for _, stage in self._runs)])

    def append(self, rows: int, stage: int, *, evicted: int) -> None:
        if self._runs and self._runs[-1][1] == stage:
            self._runs[-1] = (self._runs[-1][0] + rows, stage)
        else:
            self._runs.append((rows, stage))
        while evicted:
            count, oldest = self._runs.popleft()
            if count > evicted:
                self._runs.appendleft((count - evicted, oldest))
            evicted -= min(count, evicted)

    def eligible_rows(self, eligible: tuple[bool, ...]) -> int:
        return sum(count for count, stage in self._runs if eligible[stage])

    def eligible_slots(self, eligible: tuple[bool, ...], *, oldest: int, capacity: int) -> EligibleSlots:
        pieces: list[tuple[int, int]] = []
        slot = oldest
        for count, stage in self._runs:
            if eligible[stage]:
                first = min(count, capacity - slot)
                pieces.append((slot, first))
                if count > first:
                    pieces.append((0, count - first))
            slot = (slot + count) % capacity
        pieces.sort()
        starts = np.asarray([start for start, _ in pieces], dtype=np.int64)
        return EligibleSlots(starts, np.cumsum([length for _, length in pieces], dtype=np.int64))

    def column(self, *, oldest: int) -> np.ndarray:
        """One stage per active physical slot."""
        ordered = np.repeat(
            np.asarray([stage for _, stage in self._runs], dtype=np.int64), np.asarray([count for count, _ in self._runs], dtype=np.int64)
        )
        return np.roll(ordered, oldest)


class StagedReplay(ReplayCustody):
    """Replay storage whose examples each remember their collection stage."""

    _eligible_stages: tuple[bool, ...] | None = None

    def _highest_stage(self) -> int:
        raise NotImplementedError("Replay storage must report its highest retained stage")

    @property
    @replay_read
    def eligible_stages(self) -> tuple[bool, ...] | None:
        """One flag per stage, or None when every stage is eligible."""
        return self._eligible_stages

    @replay_mutation
    def set_eligible_stages(self, eligible: tuple[bool, ...] | None) -> None:
        """Choose which collection stages later draws may use. Retained examples do not change."""
        table = check_eligible_stages(eligible)
        if table is not None:
            highest = self._highest_stage()
            if highest >= len(table):
                raise ValueError(f"eligible stages cover {len(table)} stage(s), but replay retains an example from stage {highest}")
            if all(table):
                table = None
        self._eligible_stages = table

    def _admitted_stage(self, stage: object) -> int:
        checked = check_stage(stage, "collected_stage")
        if self._eligible_stages is not None and checked >= len(self._eligible_stages):
            raise ValueError(f"collected_stage {checked} is outside the {len(self._eligible_stages)} declared stage(s)")
        return checked

    def _unstaged_adapter(self) -> int:
        """Direct callers without a practice plan collect everything in its only stage."""
        if self._eligible_stages is not None:
            raise ValueError("replay restricted by stage requires recorded examples that name their collection stage")
        return 0


def mapped_priorities(
    rule: PriorityRule, priorities: np.ndarray, stages: np.ndarray, *, maximum: float, active_stage: int
) -> tuple[np.ndarray, float]:
    """Apply a stage-change rule to every retained priority, and to the running maximum as an active-stage example.

    The rule receives copies, so a refusal or an exception leaves the caller's state as it was.
    """
    check_stage(active_stage, "active_stage")
    values = torch.from_numpy(np.append(priorities.astype(np.float64), maximum))
    collected = torch.from_numpy(np.append(stages.astype(np.int64), np.int64(active_stage)))
    result = rule(values, collected, maximum)
    if not isinstance(result, Tensor) or result.dtype != torch.float64 or result.shape != values.shape:
        raise ValueError(f"the replay priority rule must return one float64 priority per example, shape {tuple(values.shape)}")
    mapped = result.detach().cpu().numpy().copy()
    check_priorities(mapped, collected.numpy())
    return mapped[:-1], float(mapped[-1])


def check_priorities(mapped: np.ndarray, stages: np.ndarray) -> None:
    bad = np.flatnonzero(~np.isfinite(mapped) | (mapped <= 0))
    if bad.size:
        index = int(bad[0])
        raise ValueError(
            f"the replay priority rule must give finite positive {mapped.dtype.name} priorities; "
            f"it gave {mapped[index]} to an example collected in stage {int(stages[index])}"
        )
