"""Which model a run keeps for its results, on numbers alone."""

from __future__ import annotations

import math

import pytest
import torch

from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, compile_pack, copy_counters, edit
from townlet.training.candidate import CandidateState

CANDIDATE = f"{LEVEL_FILES}/candidate.yaml"
NEAR, FAR = 0, 1


@pytest.fixture
def pack(tmp_path):
    return copy_counters(tmp_path)


def _program(pack):
    return compile_pack(pack).get_level(LEVEL).candidate_program


def _run(program, scores, state=None):
    """Judge (stage, score, samples) per batch. The weights at batch n hold n."""
    state = CandidateState.initial("rule-1") if state is None else state
    outcomes, copies = [], []
    for index, (stage, score, samples) in enumerate(scores):

        def capture(index=index):
            copies.append(index)
            return {"w": torch.tensor([float(index)])}

        state, decision = state.accept(
            program, batch_episode=index, stage=stage, score=score, samples=samples, optimizer_updates=10 * index, capture=capture
        )
        outcomes.append(decision.outcome)
    return state, outcomes, copies


def test_the_first_best_is_kept_through_a_tie_a_gap_and_a_worse_result(pack):
    state, outcomes, copies = _run(_program(pack), [(NEAR, 0.8, 10), (FAR, 0.8, 10), (FAR, None, 0), (FAR, 0.3, 10)])
    assert outcomes == ["selected", "kept", "no_score", "kept"]
    (held,) = state.held
    assert (held.batch_episode, held.stage, held.score, held.samples, held.optimizer_updates) == (0, NEAR, 0.8, 10, 0)
    assert (held.reason, held.replaced_batch, held.measure) == ("first_score", None, "goal_rate")
    assert held.weights["w"].item() == 0.0 and copies == [0], "weights are copied only for a selection"


def test_a_better_score_replaces_the_model_and_records_which(pack):
    state, outcomes, _ = _run(_program(pack), [(NEAR, 0.2, 10), (FAR, 0.9, 10)])
    (held,) = state.held
    assert outcomes == ["selected", "selected"]
    assert (held.batch_episode, held.stage, held.reason, held.replaced_batch) == (1, FAR, "rule", 0)
    assert held.weights["w"].item() == 1.0


def test_the_author_decides_ties_and_direction(pack):
    edit(pack, CANDIDATE, "score > best_score", "score <= best_score")
    state, outcomes, _ = _run(_program(pack), [(NEAR, 0.5, 1), (NEAR, 0.5, 1), (NEAR, 0.7, 1), (NEAR, 0.1, 1)])
    assert outcomes == ["selected", "selected", "kept", "selected"]
    assert state.held[0].batch_episode == 3


def test_a_rule_without_a_value_keeps_the_model_and_says_why(pack):
    edit(pack, CANDIDATE, "score > best_score", "score / best_score > 1.05")
    program = _program(pack)
    state, outcomes, copies = _run(program, [(NEAR, 0.0, 10), (NEAR, 0.5, 10)])
    assert outcomes == ["selected", "rule_failed"] and copies == [0]
    assert [held.batch_episode for held in state.held] == [0]
    work = dict(batch_episode=2, stage=NEAR, score=0.5, samples=10, optimizer_updates=20, capture=dict)
    assert "candidate.yaml:6 (replace)" in state.accept(program, **work)[1].failure


def test_comparing_within_a_stage_keeps_one_model_for_each(pack):
    edit(pack, CANDIDATE, "compare_within: run", "compare_within: stage")
    state, outcomes, _ = _run(_program(pack), [(NEAR, 0.9, 10), (FAR, 0.2, 10), (FAR, 0.4, 10), (NEAR, 0.5, 10)])
    assert outcomes == ["selected", "selected", "selected", "kept"]
    assert {entry.stage: (entry.batch_episode, entry.score) for entry in state.held} == {NEAR: (0, 0.9), FAR: (2, 0.4)}


def test_cadence_and_the_sample_floor_leave_the_candidate_alone(pack):
    edit(pack, CANDIDATE, "every: 1", "every: 2")
    edit(pack, CANDIDATE, "min_samples: 1", "min_samples: 3")
    _, outcomes, copies = _run(_program(pack), [(NEAR, 0.9, 9), (NEAR, 0.9, 2), (NEAR, 0.9, 9), (NEAR, 0.4, 3)])
    assert outcomes == ["not_due", "no_score", "not_due", "selected"] and copies == [3]


def test_a_changed_rule_starts_again_and_keeps_the_old_model_as_history(pack):
    program = _program(pack)
    before, _, _ = _run(program, [(NEAR, 0.9, 10)])
    assert before.continued_under("rule-1") is before
    changed = before.continued_under("rule-2")
    assert changed.held == () and changed.closed == before.held
    after, outcomes, _ = _run(program, [(NEAR, 0.1, 10)], state=changed)
    assert outcomes == ["selected"] and after.held[0].reason == "first_score" and after.held[0].rule_hash == "rule-2"
    dropped = after.continued_under(None)
    assert dropped.held == () and [entry.score for entry in dropped.closed] == [0.9, 0.1]


def _saved(pack):
    state, _, _ = _run(_program(pack), [(NEAR, 0.2, 10), (FAR, 0.9, 10)])
    return state


def test_a_saved_selection_restores_exactly(pack):
    state = _saved(pack).continued_under("rule-2")
    state, _, _ = _run(_program(pack), [(NEAR, 0.5, 4)], state=state)
    assert CandidateState.from_state(state.to_state(), completed_batches=2, optimizer_updates=10).to_state() == state.to_state()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"batch_episode": 2}, "outside the work"),
        ({"optimizer_updates": 11}, "outside the work"),
        ({"stage": -1}, "outside the work"),
        ({"samples": True}, "outside the work"),
        ({"score": math.nan}, "finite score"),
        ({"replaced_batch": 1}, "earlier batch"),
        ({"replaced_batch": None}, "disagrees"),
        ({"reason": "luck"}, "disagrees"),
        ({"measure": ""}, "measure and rule"),
        ({"rule_hash": "rule-9"}, "follow the recorded rule"),
        ({"weights": {}}, "model weights"),
        ({"weights": {"w": 1.0}}, "model weights"),
        ({"extra": 1}, "requires exactly"),
    ],
)
def test_a_model_the_save_cannot_account_for_is_refused(pack, change, message):
    state = _saved(pack).to_state()
    state["held"][0].update(change)
    with pytest.raises(ValueError, match=message):
        CandidateState.from_state(state, completed_batches=2, optimizer_updates=10)


def test_two_models_for_one_stage_are_refused(pack):
    state = _saved(pack).to_state()
    state["held"].append(dict(state["held"][0]))
    with pytest.raises(ValueError, match="at most one per stage"):
        CandidateState.from_state(state, completed_batches=2, optimizer_updates=10)
