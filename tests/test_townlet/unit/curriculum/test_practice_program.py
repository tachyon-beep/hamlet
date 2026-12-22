"""The compiled practice and candidate decisions, on numbers alone."""

from __future__ import annotations

import math

import pytest
import torch

from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, compile_pack, copy_counters, edit

PRACTICE = f"{LEVEL_FILES}/practice.yaml"
CANDIDATE = f"{LEVEL_FILES}/candidate.yaml"
UP = "window_count == 10 and window_sum >= 8.0"


@pytest.fixture
def pack(tmp_path):
    return copy_counters(tmp_path)


def _program(pack):
    return compile_pack(pack).get_level(LEVEL).practice_program


def _next(program, stage, window, *, batches=1, samples=1):
    found = program.next_stage(stage, window=window, batches_at_stage=batches, samples_at_stage=samples)
    return None if found is None else (found.source, found.target, found.order)


def test_the_window_is_summed_and_compared_in_double_precision(pack):
    program = _program(pack)
    assert _next(program, 0, [0.8] * 10) == (0, 1, 1)
    assert _next(program, 0, [0.8] * 9 + [math.nextafter(0.8, 0.0) - 1e-12]) is None
    # A literal is a double too: 0.7 as a float32 is below the double 0.7.
    edit(pack, PRACTICE, UP, "window_sum <= 0.7")
    assert _next(_program(pack), 0, [0.7]) == (0, 1, 1)


def test_division_is_done_in_double_precision(pack):
    edit(pack, PRACTICE, UP, "window_sum / window_count == 0.1")
    assert _next(_program(pack), 0, [0.1, 0.1, 0.1, 0.1]) == (0, 1, 1)


def test_a_vector_divided_by_a_number_is_a_vector_in_double_precision(pack):
    edit(pack, PRACTICE, UP, "gather(vector(window_sum, 1.0) / window_count, 0) == 1.0 / 3.0")
    program = _program(pack)
    assert _next(program, 0, [1.0, 0.0, 0.0]) == (0, 1, 1)
    assert _next(program, 0, [0.0, 0.0, 0.0]) is None


def test_no_evidence_changes_nothing(pack):
    edit(pack, PRACTICE, UP, "window_count < 10")
    program = _program(pack)
    assert _next(program, 0, []) is None
    assert _next(program, 0, [0.0]) == (0, 1, 1)


def test_the_lowest_order_that_holds_wins_whatever_the_file_order(pack):
    edit(
        pack,
        PRACTICE,
        f'    - {{from: near, to: far, order: 1, when: "{UP}"}}',
        '    - {from: near, to: far, order: 7, when: "true"}\n    - {from: near, to: far, order: -2, when: "batches_at_stage >= 3"}',
    )
    program = _program(pack)
    assert _next(program, 0, [0.0], batches=2) == (0, 1, 7)
    assert _next(program, 0, [0.0], batches=3) == (0, 1, -2)


def test_counts_and_stage_reach_the_condition(pack):
    edit(pack, PRACTICE, UP, "stage == 0 and samples_at_stage == 5 and batches_at_stage == 2")
    program = _program(pack)
    assert _next(program, 0, [0.0], batches=2, samples=5) == (0, 1, 1)
    assert _next(program, 0, [0.0], batches=2, samples=6) is None


@pytest.mark.parametrize("window", [[1.0] * 11, [math.nan], [1]])
def test_a_malformed_window_is_refused(pack, window):
    with pytest.raises(ValueError):
        _next(_program(pack), 0, window)


@pytest.mark.parametrize("stage", [-1, 2, True])
def test_an_unknown_stage_is_refused(pack, stage):
    with pytest.raises(ValueError, match="Practice stage"):
        _next(_program(pack), stage, [1.0])


def _with_priority(pack, rule):
    edit(pack, PRACTICE, "priority: null", f'priority: "{rule}"')
    edit(
        pack,
        f"{LEVEL_FILES}/learner.yaml",
        "type: uniform",
        "type: prioritized\n    priority_alpha: 0.6\n    priority_beta: 0.4\n    priority_beta_annealing: false\n"
        "    sampling_mode: independent_with_replacement",
    )
    return _program(pack)


def test_keeping_a_priority_changes_no_bit(pack):
    program = _with_priority(pack, "priority")
    values = torch.tensor([0.1, 1e-300, 1.0 / 3.0, 7.0, 0.0], dtype=torch.float64)
    kept = program.remap_priorities(values, torch.tensor([0, 1, 0, 1, 0]), max_priority=7.0, active_stage=1)
    assert kept.dtype == torch.float64 and torch.equal(kept, values)
    kept[0] = 9.0
    assert values[0] == 0.1


def test_a_priority_rule_reads_the_stages_and_the_maximum(pack):
    program = _with_priority(pack, "where(collected_stage == active_stage, max_priority, priority * 0.5)")
    values = torch.tensor([[0.2, 4.0]], dtype=torch.float64)
    mapped = program.remap_priorities(values, torch.tensor([[0, 1]]), max_priority=4.5, active_stage=1)
    assert mapped.tolist() == [[0.1, 4.5]]
    nothing = torch.zeros(0, dtype=torch.float64)
    empty = program.remap_priorities(nothing, nothing.long(), max_priority=1.0, active_stage=0)
    assert empty.shape == (0,) and empty.dtype == torch.float64


def test_a_rule_the_learner_cannot_use_is_absent(pack):
    program = _program(pack)
    with pytest.raises(ValueError, match="no priority rule"):
        program.remap_priorities(torch.ones(1), torch.zeros(1, dtype=torch.int64), max_priority=1.0, active_stage=0)
    with pytest.raises(ValueError, match="no reward scale rule"):
        program.keeps_reward_scale(0, 1)


def _replaces(pack, score, best, **facts):
    rule = compile_pack(pack).get_level(LEVEL).candidate_program
    given = dict(samples=5, stage=0, best_samples=5, best_stage=0) | facts
    return rule.replaces(score=score, best_score=best, **given)


def test_a_tie_follows_the_authored_comparison(pack):
    assert _replaces(pack, 0.6, 0.5) and not _replaces(pack, 0.5, 0.5) and not _replaces(pack, 0.4, 0.5)
    assert _replaces(pack, math.nextafter(0.5, 1.0), 0.5)
    edit(pack, CANDIDATE, "score > best_score", "score >= best_score")
    assert _replaces(pack, 0.5, 0.5)


def test_a_candidate_rule_reads_samples_and_stages(pack):
    edit(pack, CANDIDATE, "score > best_score", "stage > best_stage or samples > best_samples")
    assert _replaces(pack, 0.0, 1.0, stage=1) and _replaces(pack, 0.0, 1.0, samples=6)
    assert not _replaces(pack, 1.0, 0.0)
