"""A stage change reaches recurrent windows that replay has not drawn yet.

Recurrent replay gives a window its own priority when its sequence length is first drawn. These tests compare it
with flat replay, which holds a priority for every row from the start, and with a plain model of every window.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
import torch

from tests.test_townlet.helpers.checkpoint_publication import assert_checkpoint_equal
from tests.test_townlet.regressions.fixtures.replay_trace import CPU, WITH, add_rows, new_buffer
from townlet.training.replay_contract import (
    AnchorTransitionPriority,
    SequentialPrioritizedReplayPolicy,
    SequentialReplayRequest,
    WindowMeanPriority,
)
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer

MAX_ABS = WindowMeanPriority(type="window_mean", priority_reduction="max_abs")
SHAPES = [(sequence, retention) for sequence in ("adaptive_prefix", "fixed_full") for retention in ("transition_tail", "whole_episode")]


def _buffer(sequence: str, retention: str, *, capacity: int, objective: Any = MAX_ABS) -> SequentialReplayBuffer:
    policy = SequentialPrioritizedReplayPolicy(
        type="sequential_prioritized",
        sampling_mode=WITH,
        sequence_mode=sequence,
        retention_mode=retention,
        sequence_objective=objective,
    )
    return SequentialReplayBuffer.for_prioritized_replay(
        capacity,
        CPU,
        options=policy,
        action_dim=3,
        legality_mode="captured",
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        beta_episode_horizon=20,
        completed_episodes=0,
        rng=np.random.Generator(np.random.PCG64(11)),
        origin="authored",
    )


def _draw(buffer: SequentialReplayBuffer, *, length: int = 3, batch: int = 4) -> Any:
    return buffer.sample_batch(SequentialReplayRequest(batch, 1, length, buffer.replay_options), lineage=None)


def _learn(buffer: SequentialReplayBuffer, batch: Any, size: float) -> None:
    buffer.update_priorities(batch.unit_ids, torch.full_like(batch.rewards, size, dtype=torch.float64), loss_mask=batch.loss_mask)


def _held(buffer: SequentialReplayBuffer, length: int) -> dict[tuple[int, int], float]:
    """Priority of each window, named by its first and last row."""
    (domain,) = [domain for domain in buffer._priority.domains if domain.sequence_length == length]
    return {(first, last): float(value) for (_, first, last), value in zip(domain.window_keys, domain.priorities, strict=True)}


def _demote(active: int) -> Any:
    return lambda priority, stage, maximum: torch.where(stage == active, priority, priority * 0.25)


def _by_stage(priority: torch.Tensor, stage: torch.Tensor, maximum: float) -> torch.Tensor:
    return priority * torch.tensor([0.5, 1.0, 0.125], dtype=torch.float64)[stage]


CHANGES = {
    "one": [(1, _demote(1))],
    "back_again": [(1, _demote(1)), (0, _demote(0))],
    "raise_after_demotion": [(1, _demote(1)), (2, lambda p, s, m: torch.full_like(p, m))],
    "by_stage": [(1, _by_stage), (2, _by_stage), (1, _by_stage)],
    "lower_everything": [(1, lambda p, s, m: p * 0.5), (2, _demote(2))],
}


@pytest.mark.parametrize("changes", CHANGES)
@pytest.mark.parametrize("before", range(4), ids=lambda count: f"drawn_after_{count}_changes")
def test_undrawn_windows_hold_what_flat_replay_holds(before: int, changes: str) -> None:
    """With one window per row, both kinds must agree whenever the first draw happens."""
    flat, recurrent = new_buffer("prioritized_with_replacement", capacity=64), _buffer("adaptive_prefix", "whole_episode", capacity=64)
    pair, start, stage = (("prioritized", flat), ("sequential", recurrent)), 0, 0
    for step in range(len(CHANGES[changes]) + 1):
        for name, buffer in pair:
            add_rows(name, buffer, start, 5, collected_stage=stage)
        start += 5
        if step == before:
            _draw(recurrent)
        if step < len(CHANGES[changes]):
            stage, rule = CHANGES[changes][step]
            for _, buffer in pair:
                buffer.remap_priorities(rule, active_stage=stage)
    _draw(recurrent)
    held = _held(recurrent, 3)
    assert [held[(max(row - row % 5, row - 2), row)] for row in range(start)] == flat.priorities[:start].tolist()
    assert len(set(held.values())) > 1 or changes == "raise_after_demotion"
    assert recurrent._priority.max_priority == flat.max_priority >= max(held.values())


class _Model:
    """Every window of every length, written out by the documented rule and nothing else."""

    def __init__(self, sequence: str, retention: str, capacity: int) -> None:
        self.sequence, self.retention, self.capacity = sequence, retention, capacity
        self.episodes: list[dict[str, Any]] = []
        self.lengths: dict[int, dict[tuple[int, int], float]] = {}
        self.maximum, self.moved = 1.0, False

    def _windows(self, length: int) -> list[tuple[dict[str, Any], tuple[int, int]]]:
        found = []
        for episode in self.episodes:
            first = episode["rows"][0]
            for last in episode["rows"]:
                if self.sequence == "adaptive_prefix" or last - first + 1 >= length:
                    found.append((episode, (max(first, last - length + 1), last)))
        return found

    def refresh(self, *lengths: int) -> None:
        old, entering = self.maximum, []
        for length in {*self.lengths, *lengths}:
            before = self.lengths.get(length, {})
            self.lengths[length] = {}
            for episode, window in self._windows(length):
                if window in before:
                    self.lengths[length][window] = before[window]
                else:
                    value = episode["start"] if self.moved else old
                    self.lengths[length][window] = value
                    entering.append(value)
        self.maximum = max([old, *entering])

    def add(self, start: int, count: int, stage: int) -> None:
        self.episodes.append({"rows": list(range(start, start + count)), "stage": stage, "start": self.maximum})
        while (excess := sum(len(episode["rows"]) for episode in self.episodes) - self.capacity) > 0:
            if self.retention == "whole_episode" or excess >= len(self.episodes[0]["rows"]):
                self.episodes.pop(0)
            else:
                self.episodes[0]["rows"] = self.episodes[0]["rows"][excess:]
        self.refresh()

    def learn(self, length: int, windows: list[tuple[int, int]], priority: float) -> None:
        for window in windows:
            self.lengths[length][window] = priority
        self.maximum = max(self.maximum, priority)

    def change(self, factors: list[float], active: int) -> None:
        stages = {row: episode["stage"] for episode in self.episodes for row in episode["rows"]}
        for held in self.lengths.values():
            held.update({window: value * factors[stages[window[1]]] for window, value in held.items()})
        for episode in self.episodes:
            episode["start"] *= factors[episode["stage"]]
        retained = [value for held in self.lengths.values() for value in held.values()]
        if not self.lengths:
            retained = [episode["start"] for episode in self.episodes]
        self.maximum = max([self.maximum * factors[active], *retained])
        self.moved = self.moved or any(factors[stage] != 1.0 for stage in {active, *stages.values()})


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(("sequence", "retention"), SHAPES)
def test_every_window_follows_the_rule_through_trimming_new_lengths_and_restore(sequence: str, retention: str, seed: int) -> None:
    choose = np.random.default_rng(seed)
    buffer, model = _buffer(sequence, retention, capacity=21), _Model(sequence, retention, 21)
    start, stage, changes, trimmed = 0, 0, 0, 0
    for step in range(60):
        action = choose.choice(["add", "draw", "change", "restore"], p=[0.45, 0.25, 0.2, 0.1])
        if step < 3 or action == "add":
            count = int(choose.integers(3, 8))
            add_rows("sequential", buffer, start, count, collected_stage=stage)
            model.add(start, count, stage)
            start += count
            trimmed += buffer.episodes[0]["start_offset"] > 0
        elif action == "draw" and step > 12:
            length, size = int(choose.choice([2, 3])), float(choose.choice([0.25, 0.75, 3.0]))
            model.refresh(length)
            batch = _draw(buffer, length=length)
            assert _held(buffer, length) == model.lengths[length]
            rows = batch.rewards.long().tolist()
            drawn = [(row[0], row[count - 1]) for row, count in zip(rows, batch.lengths.tolist(), strict=True)]
            _learn(buffer, batch, size)
            model.learn(length, drawn, size + 1e-6)
        elif action == "change":
            stage = int(choose.choice([value for value in range(3) if value != stage]))
            factors = [float(value) for value in choose.choice([0.125, 0.5, 1.0, 2.0], size=3)]
            buffer.remap_priorities(lambda p, s, m, f=factors: p * torch.tensor(f, dtype=torch.float64)[s], active_stage=stage)
            model.change(factors, stage)
            changes += 1
        elif action == "restore":
            saved = buffer.serialize()
            buffer = _buffer(sequence, retention, capacity=21)
            buffer.load_from_serialized(copy.deepcopy(saved), lineage=None)
            assert_checkpoint_equal(buffer.serialize(), saved)
        assert {domain.sequence_length: _held(buffer, domain.sequence_length) for domain in buffer._priority.domains} == model.lengths
        assert buffer._priority.max_priority == model.maximum
        assert model.maximum >= max((value for held in model.lengths.values() for value in held.values()), default=0.0)
    assert set(model.lengths) == {2, 3} and changes > 3
    assert bool(trimmed) == (retention == "transition_tail")


def test_a_demoted_episode_stays_demoted_when_eviction_shortens_its_windows() -> None:
    buffer = _buffer("adaptive_prefix", "transition_tail", capacity=12)
    add_rows("sequential", buffer, 0, 6, collected_stage=0)
    _draw(buffer)
    buffer.remap_priorities(_demote(1), active_stage=1)
    add_rows("sequential", buffer, 6, 8, collected_stage=1)
    held = _held(buffer, 3)
    assert held[(2, 2)] == held[(2, 3)] == 0.25  # Their contexts began at row 0 and 1, now evicted.
    assert {value for (_, last), value in held.items() if last < 6} == {0.25}
    assert {value for (_, last), value in held.items() if last >= 6} == {1.0}


def test_a_length_first_drawn_after_the_change_follows_it() -> None:
    buffer = _buffer("fixed_full", "whole_episode", capacity=64)
    add_rows("sequential", buffer, 0, 5, collected_stage=0)
    _learn(buffer, _draw(buffer, length=3), 7.0)
    buffer.remap_priorities(_demote(1), active_stage=1)
    raised = buffer._priority.max_priority
    assert raised == 7.0 + 1e-6
    add_rows("sequential", buffer, 5, 5, collected_stage=1)
    _learn(buffer, _draw(buffer, length=3), 11.0)
    _draw(buffer, length=2)
    held = _held(buffer, 2)
    # Row 0 to 4 were collected at 1.0. Rows 5 to 9 were collected at the maximum of that time, not of now.
    assert {value for (_, last), value in held.items() if last < 5} == {0.25}
    assert {value for (_, last), value in held.items() if last >= 5} == {raised}


def test_the_maximum_covers_what_windows_hold_and_rises_when_a_higher_start_enters() -> None:
    """The rule moves only the maximum. The one window has learned a low priority, but its episode started at 1."""
    buffer = _buffer("fixed_full", "whole_episode", capacity=64)
    add_rows("sequential", buffer, 0, 3, collected_stage=0)
    _learn(buffer, _draw(buffer, length=3), 0.25)
    learned = 0.25 + 1e-6
    buffer.remap_priorities(lambda p, s, m: p * torch.tensor([1.0, 0.125], dtype=torch.float64)[s], active_stage=1)
    assert _held(buffer, 3) == {(0, 2): learned} and buffer._priority.max_priority == learned
    add_rows("sequential", buffer, 3, 3, collected_stage=1)
    assert _held(buffer, 3)[(3, 5)] == learned
    _draw(buffer, length=2)
    assert _held(buffer, 2) == {(0, 1): 1.0, (1, 2): 1.0, (3, 4): learned, (4, 5): learned}
    assert buffer._priority.max_priority == 1.0
    restored = _buffer("fixed_full", "whole_episode", capacity=64)
    restored.load_from_serialized(buffer.serialize(), lineage=None)
    assert_checkpoint_equal(restored.serialize(), buffer.serialize())


@pytest.mark.parametrize(("sequence", "retention"), SHAPES)
def test_a_rule_that_moves_nothing_leaves_every_later_draw_alone(sequence: str, retention: str) -> None:
    """Late windows keep starting at the current maximum, as they do without practice."""
    traces = []
    for changed in (False, True):
        buffer, trace = _buffer(sequence, retention, capacity=17), []
        for step in range(8):
            add_rows("sequential", buffer, 6 * step, 6, collected_stage=0)
            if changed:
                buffer.remap_priorities(lambda priority, stage, maximum: priority, active_stage=1)
            if step > 1:
                batch = _draw(buffer, length=3 - step % 2)
                _learn(buffer, batch, 0.5 * step)
                trace.append((batch.unit_ids.tolist(), batch.sampling.weights.tolist()))
        traces.append((trace, buffer.serialize()))
    assert traces[0][0] == traces[1][0] and len({str(record) for record in traces[0][0]}) > 1
    assert_checkpoint_equal(traces[0][1], traces[1][1])
    assert _held(buffer, 2) and max(_held(buffer, 2).values()) == buffer._priority.max_priority > 1.0


def test_uniform_rows_taken_over_by_prioritized_replay_start_at_one() -> None:
    uniform = new_buffer("sequential_uniform_prefix", capacity=24)
    add_rows("sequential", uniform, 0, 5, collected_stage=0)
    anchor = AnchorTransitionPriority(type="anchor_transition")
    buffer = _buffer("adaptive_prefix", "transition_tail", capacity=24, objective=anchor)
    buffer.initialize_from_uniform_replay(uniform, lineage=None)
    buffer.remap_priorities(_demote(1), active_stage=1)
    _draw(buffer)
    assert set(_held(buffer, 3).values()) == {0.25} and buffer._priority.max_priority == 1.0


def test_a_change_refuses_priorities_too_far_apart_to_draw() -> None:
    buffer = _buffer("adaptive_prefix", "whole_episode", capacity=24)
    add_rows("sequential", buffer, 0, 5, collected_stage=0)
    before = buffer.serialize()
    with pytest.raises(ValueError, match="scaled priority/support"):
        buffer.remap_priorities(lambda p, s, m: p * torch.tensor([1e-300, 1e300], dtype=torch.float64)[s], active_stage=1)
    assert_checkpoint_equal(buffer.serialize(), before)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("start_priorities", torch.tensor([0.25], dtype=torch.float64), "shape"),
        ("start_priorities", torch.tensor([0.25, float("nan")], dtype=torch.float64), "start_priorities"),
        ("start_priorities", torch.tensor([0.25, 0.0], dtype=torch.float64), "start_priorities"),
        ("start_priorities", torch.tensor([0.25, 1.0]), "dtype|float64"),
        ("remapped", 1, "remapped"),
        ("remapped", False, "remapped"),
    ],
)
def test_restore_refuses_malformed_starts(field: str, value: Any, message: str) -> None:
    source, target = (_buffer("adaptive_prefix", "whole_episode", capacity=24) for _ in range(2))
    add_rows("sequential", source, 0, 5, collected_stage=0)
    source.remap_priorities(lambda p, s, m: p * 0.25, active_stage=1)
    add_rows("sequential", source, 5, 4, collected_stage=1)
    state, before = source.serialize(), target.serialize()
    target.validate_serialized(state, expected_obs_dim=None)
    state["priority_state"][field] = value
    with pytest.raises(ValueError, match=message):
        target.load_from_serialized(state, lineage=None)
    assert_checkpoint_equal(target.serialize(), before)


def test_restore_refuses_a_start_above_the_maximum_that_no_rule_moved() -> None:
    source, target = (_buffer("adaptive_prefix", "whole_episode", capacity=24) for _ in range(2))
    add_rows("sequential", source, 0, 5, collected_stage=0)
    state = source.serialize()
    target.validate_serialized(state, expected_obs_dim=None)
    state["priority_state"]["start_priorities"][0] = 2.0
    with pytest.raises(ValueError, match="start_priorities"):
        target.load_from_serialized(state, lineage=None)
