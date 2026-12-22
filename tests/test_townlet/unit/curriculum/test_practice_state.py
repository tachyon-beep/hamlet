"""One learner's place in its practice plan, on numbers alone."""

from __future__ import annotations

import math

import pytest

from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, compile_pack, copy_counters, edit
from townlet.curriculum.practice_state import PracticeState

PRACTICE = f"{LEVEL_FILES}/practice.yaml"
NEAR, FAR = 0, 1
EIGHT, THREE = [1.0] * 8 + [0.0] * 2, [1.0] * 3 + [0.0] * 7


@pytest.fixture
def pack(tmp_path):
    return copy_counters(tmp_path)


def _program(pack):
    return compile_pack(pack).get_level(LEVEL).practice_program


def _run(program, batches):
    state, decisions = PracticeState.initial(program), []
    for index, samples in enumerate(batches):
        state, decision = state.accept(program, batch_episode=index, samples=samples)
        decisions.append(decision)
    return state, decisions


def test_advance_hold_on_a_cut_and_retreat(pack):
    state, (first, cut, second) = _run(_program(pack), [EIGHT, [None] * 10, THREE])
    assert (first.stage, first.next_stage, first.window_count, first.window_sum) == (NEAR, FAR, 10, 8.0)
    assert first.transition.when == "window_count == 10 and window_sum >= 8.0" and "practice.yaml" in first.transition.location
    assert (cut.stage, cut.next_stage, cut.samples_added, cut.window_count, cut.changed) == (FAR, FAR, 0, 0, False)
    assert (second.stage, second.next_stage, second.window_sum) == (FAR, NEAR, 3.0)
    assert state == PracticeState(completed_batches=3, stage=NEAR, window=(), batches_at_stage=0, samples_at_stage=0, changes=2)


def test_only_eligible_worlds_of_a_mixed_batch_add_samples(pack):
    state, (decision,) = _run(_program(pack), [[None, 1.0, None, 0.5]])
    assert state.window == (1.0, 0.5) and decision.samples_added == state.samples_at_stage == 2
    assert not decision.changed


def test_samples_gather_across_batches_and_the_oldest_leave_first(pack):
    state, decisions = _run(_program(pack), [[0.0] * 5, [1.0] * 5, [1.0] * 5])
    assert [decision.next_stage for decision in decisions] == [NEAR, NEAR, FAR]
    assert decisions[1].window_sum == 5.0 and decisions[2].window_sum == 10.0 and state.window == ()


def test_a_rule_that_holds_without_evidence_waits_for_a_sample(pack):
    edit(pack, PRACTICE, "window_count == 10 and window_sum >= 8.0", "true")
    _, (empty, sampled) = _run(_program(pack), [[None, None], [0.0, None]])
    assert not empty.changed and sampled.changed


def test_a_batch_without_samples_never_moves_on_older_evidence(pack):
    edit(pack, PRACTICE, "window_count == 10 and window_sum >= 8.0", "batches_at_stage >= 2")
    state, (first, empty, sampled) = _run(_program(pack), [[0.0], [None], [0.0]])
    assert first.window_count == empty.window_count == 1 and empty.batches_at_stage == 2
    assert not empty.changed and sampled.changed and state.stage == FAR


def test_a_kept_window_moves_with_the_learner(pack):
    edit(pack, PRACTICE, "on_change: clear", "on_change: keep")
    state, _ = _run(_program(pack), [EIGHT])
    assert state.stage == FAR and state.window == tuple(EIGHT) and state.samples_at_stage == 0


def test_a_batch_cannot_be_accepted_twice_or_out_of_order(pack):
    program = _program(pack)
    state, _ = _run(program, [EIGHT])
    for batch in (0, 2):
        with pytest.raises(ValueError, match="expects batch 1 next"):
            state.accept(program, batch_episode=batch, samples=EIGHT)


@pytest.mark.parametrize("sample", [math.nan, math.inf, 1])
def test_a_sample_must_be_a_finite_float(pack, sample):
    with pytest.raises(ValueError, match="finite float"):
        _run(_program(pack), [[sample]])


@pytest.mark.parametrize("on_change", ["clear", "keep"])
def test_every_saved_state_restores_and_continues_the_same(pack, on_change):
    edit(pack, PRACTICE, "on_change: clear", f"on_change: {on_change}")
    program = _program(pack)
    batches = [EIGHT[:4], EIGHT, [None], THREE, THREE, EIGHT, [0.5], EIGHT]
    state = PracticeState.initial(program)
    for index, samples in enumerate(batches):
        restored = PracticeState.from_state(program, state.to_state(), completed_batches=index)
        assert restored == state
        assert restored.accept(program, batch_episode=index, samples=samples) == state.accept(program, batch_episode=index, samples=samples)
        state, _ = state.accept(program, batch_episode=index, samples=samples)
    assert state.changes > 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"extra": 1}, "requires exactly"),
        ({"stage": 2}, "Practice stage"),
        ({"stage": True}, "Practice stage"),
        ({"window": (1.0,)}, "must be a list"),
        ({"window": [math.nan]}, "finite float"),
        ({"window": [1.0] * 11}, "more than its declared window"),
        ({"window": []}, "contradict"),
        ({"changes": -1}, "nonnegative integer"),
        ({"changes": 0}, "contradict"),
        ({"batches_at_stage": 2}, "contradict"),
        ({"batches_at_stage": 0}, "contradict"),
        ({"completed_batches": 3}, "follows 3 accepted batches"),
    ],
)
def test_a_saved_state_the_plan_cannot_reach_is_refused(pack, change, message):
    program = _program(pack)
    state, _ = _run(program, [EIGHT, [1.0, 0.0]])
    with pytest.raises(ValueError, match=message):
        PracticeState.from_state(program, {**state.to_state(), **change}, completed_batches=2)
