"""Owned completion metrics, lane clocks and the current static protocol."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from itertools import product
from time import perf_counter

import pytest
import torch

from townlet.curriculum.completion import CURRICULUM_STATE_VERSION
from townlet.curriculum.static import StaticCurriculum
from townlet.training.episode import EpisodeCompletion, LaneOutcome, freeze_lane_outcome, lane_outcome_state


def curriculum(*, lanes=1):
    manager = StaticCurriculum()
    manager.initialize_population(lanes)
    return manager


def outcome(*, lane=0, batch=1, steps=10, horizon=10, entropy=0.1, reason="cap", extrinsic=6.0, intrinsic=3.0, shaping=1.0):
    return LaneOutcome(
        outcome=EpisodeCompletion(
            agent_idx=lane,
            terminal="test_terminal" if reason == "authored_terminal" else None,
            terminal_outcome="failure" if reason == "authored_terminal" else None,
            reason=reason,
            survival_time=steps,
            final_observation=torch.tensor([0.25, 0.75]),
            final_state=torch.tensor([80.0, 70.0, 60.0, 50.0, 40.0, 30.0]),
        ),
        progress_measure="episode_length",
        progress_better="higher",
        progress_value=None if reason in ("budget", "checkpoint", "shutdown") else float(steps),
        batch_episode=batch,
        planned_horizon=horizon,
        reward_total=extrinsic + intrinsic + shaping,
        reward_extrinsic=extrinsic,
        reward_intrinsic=intrinsic,
        reward_shaping=shaping,
        reward_composition=0.0,
        policy_entropy=entropy,
        world_id=f"town-world-{lane}",
        world_episode_seq=batch,
    )


def commit(manager, *events):
    consumer = getattr(manager, "commit_episode_outcomes", None)
    assert callable(consumer), "Curriculum must consume owned LaneOutcome completions"
    consumer(events)


def lane_values(manager, key):
    return [manager.get_stage_info(index)[key] for index in range(manager.num_agents)]


def test_empty_clock_has_no_observed_measure():
    before = curriculum().get_stage_info(0)
    assert before["measure_value"] is None and before["measure_name"] is None
    assert before["measure_total"] == 0.0 and before["episodes_at_stage"] == 0


def test_declining_signed_cost_advances_progress_across_cut_and_resume():
    manager = curriculum()
    cost = replace(outcome(steps=2), progress_measure="cost", progress_better="lower", progress_value=-1.25)
    commit(manager, cost)
    assert manager.get_stage_info(0)["learning_progress"] == 0.0
    cut = replace(outcome(batch=2, reason="budget"), progress_measure="cost", progress_better="lower")
    commit(manager, cut)
    saved = manager.checkpoint_state()
    resumed = curriculum()
    resumed.load_state(saved)
    for owner in (manager, resumed):
        assert owner.get_stage_info(0)["measure_value"] == -1.25
        cheaper = replace(cost, batch_episode=3, world_episode_seq=3, progress_value=-2.5)
        commit(owner, cheaper)
        info = owner.get_stage_info(0)
        assert info["learning_progress"] == 1.25
        assert info["measure_total"] == -3.75 and info["episodes_at_stage"] == 2
        assert info["measure_name"] == "cost" and info["measure_better"] == "lower"
    assert_same(snapshot(manager), snapshot(resumed))


def test_unselected_measure_records_terminal_without_clock_progress():
    manager = curriculum()
    event = replace(outcome(reason="authored_terminal"), progress_measure=None, progress_better=None, progress_value=None)
    commit(manager, event)
    info = manager.get_stage_info(0)
    assert info["terminal_outcome"] == "failure" and info["success"] == 0.0
    assert info["measure_value"] is None and info["measure_name"] is None
    assert info["measure_total"] == 0.0 and info["episodes_at_stage"] == 0
    manager.validate_checkpoint_state(manager.checkpoint_state())


@pytest.mark.parametrize("change", [{"progress_measure": "different"}, {"progress_better": "lower"}])
def test_clock_refuses_mixed_measure_histories_in_preflight(change):
    manager = curriculum(lanes=2)
    original = outcome()
    other = replace(outcome(lane=1), **change)
    before = snapshot(manager, 2)
    with pytest.raises(ValueError, match="measure"):
        prepare(manager, original, other)
    assert_same(snapshot(manager, 2), before)
    commit(manager, original)
    before = snapshot(manager, 2)
    with pytest.raises(ValueError, match="measure"):
        prepare(manager, other)
    assert_same(snapshot(manager, 2), before)


def test_success_score_distinguishes_equal_durations_and_survives_restore():
    manager = curriculum(lanes=2)
    lost = outcome(lane=1, steps=4, reason="authored_terminal")
    won = outcome(lane=0, steps=4, reason="authored_terminal")
    won = replace(won, outcome=replace(won.outcome, terminal="goal", terminal_outcome="success"))
    won = replace(won, progress_measure="wins", progress_value=1.0)
    lost = replace(lost, progress_measure="wins", progress_value=0.0)
    commit(manager, won, lost)
    assert lane_values(manager, "survival_time") == [4, 4]
    assert lane_values(manager, "measure_value") == [1.0, 0.0]
    assert lane_values(manager, "measure_total") == [1.0, 0.0]
    assert lane_values(manager, "terminal_id") == ["goal", "test_terminal"]
    assert lane_values(manager, "terminal_outcome") == ["success", "failure"]
    assert lane_values(manager, "success") == [1.0, 0.0]
    restored = curriculum(lanes=2)
    restored.load_state(manager.checkpoint_state())
    assert [restored.get_stage_info(i) for i in range(2)] == [manager.get_stage_info(i) for i in range(2)]


@pytest.mark.parametrize("cut", ["budget", "shutdown", "checkpoint"])
def test_success_includes_caps_and_excludes_external_cuts(cut):
    manager = curriculum()
    assert manager.get_stage_info(0)["success"] is None
    commit(manager, replace(outcome(), progress_measure="wins", progress_value=0.0))
    capped = manager.get_stage_info(0)
    assert capped["success"] == 0.0 and capped["terminal_id"] is capped["terminal_outcome"] is None
    commit(manager, replace(outcome(batch=2, steps=3, reason=cut), progress_measure="wins"))
    info = manager.get_stage_info(0)
    assert info["completion_reason"] == cut and info["survival_time"] == 3
    assert info["terminal_id"] is info["terminal_outcome"] is info["success"] is None
    assert info["measure_value"] == capped["measure_value"] == 0.0
    assert info["episodes_at_stage"] == capped["episodes_at_stage"] == 1
    assert info["measure_total"] == capped["measure_total"]


def test_last_measure_survives_reset():
    manager = curriculum()
    commit(manager, outcome())
    # A read for the next episode must retain the owned completed snapshot.
    manager.get_stage_info(0)
    manager.get_stage_info(0)
    assert manager.get_stage_info(0)["measure_value"] == pytest.approx(10.0)
    assert manager.get_stage_info(0)["completion_reason"] == "cap"


def test_declared_duration_measure_counts_ten_transitions():
    manager = curriculum()
    commit(manager, outcome())
    assert lane_values(manager, "measure_total") == [10.0]
    assert lane_values(manager, "episodes_at_stage") == [1]


def test_duplicate_completion_does_not_mutate_metrics_total_or_stage():
    manager = curriculum()
    event = outcome()
    commit(manager, event)
    before = deepcopy(manager.get_stage_info(0))
    transitions = deepcopy(manager.transition_events)
    dwell = lane_values(manager, "measure_total")
    commit(manager, event, event)
    assert manager.get_stage_info(0) == before
    assert manager.transition_events == transitions
    assert lane_values(manager, "measure_total") == dwell
    assert lane_values(manager, "current_stage") == [0]


def test_distinct_lanes_and_reordered_duplicates_are_independent():
    manager = curriculum(lanes=2)
    first = outcome(lane=0, steps=10)
    second = outcome(lane=1, steps=4, reason="authored_terminal")
    commit(manager, second, first)
    commit(manager, first, second)
    assert lane_values(manager, "measure_total") == [10.0, 4.0]
    assert lane_values(manager, "episodes_at_stage") == [1, 1]
    assert manager.get_stage_info(0)["measure_value"] == pytest.approx(10.0)
    assert manager.get_stage_info(1)["measure_value"] == pytest.approx(4.0)
    assert manager.get_stage_info(1)["completion_reason"] == "authored_terminal"
    commit(manager, outcome(lane=1, batch=2, steps=3, reason="authored_terminal"))
    assert lane_values(manager, "measure_total") == [10.0, 7.0]
    assert manager.get_stage_info(0)["completion_reason"] == "cap"
    assert manager.get_stage_info(1)["completion_reason"] == "authored_terminal"
    # A budget cut owns its identity and reason but feeds no lane clock or measured sample.
    commit(manager, outcome(lane=1, batch=3, steps=1, reason="budget"))
    assert lane_values(manager, "measure_total") == [10.0, 7.0]
    assert lane_values(manager, "episodes_at_stage") == [1, 2]
    assert manager.get_stage_info(1)["measure_value"] == pytest.approx(3.0)
    assert manager.get_stage_info(1)["completion_reason"] == "budget"


def test_learning_progress_compares_completed_samples_independent_of_horizon_and_reward():
    manager = curriculum()
    commit(manager, outcome(steps=4, horizon=10, extrinsic=1000.0))
    assert manager.get_stage_info(0)["learning_progress"] == 0.0
    assert manager.get_stage_info(0)["measure_value"] == 4.0
    commit(manager, outcome(batch=2, steps=12, horizon=20, extrinsic=-1000.0))
    info = manager.get_stage_info(0)
    assert info["measure_value"] == 12.0
    assert info["learning_progress"] == 8.0
    assert info["measure_total"] == 16.0
    assert info["reward_total"] == pytest.approx(-996.0)
    assert info["reward_extrinsic"] == pytest.approx(-1000.0)
    assert info["reward_intrinsic"] == pytest.approx(3.0)
    assert info["reward_shaping"] == pytest.approx(1.0)
    assert info["policy_entropy"] == pytest.approx(0.1)


def test_checkpoint_resume_preserves_completion_identity_and_completed_metrics():
    manager = curriculum()
    event = outcome()
    commit(manager, event)
    restored = curriculum()
    restored.load_state(deepcopy(manager.checkpoint_state()))
    commit(restored, event)
    assert restored.get_stage_info(0) == manager.get_stage_info(0)
    assert lane_values(restored, "measure_total") == [10.0]
    assert lane_values(restored, "episodes_at_stage") == [1]


def test_telemetry_reads_do_not_commit_clocks():
    manager = curriculum()
    commit(manager, outcome())
    before = deepcopy(manager.get_stage_info(0))
    dwell = lane_values(manager, "measure_total")
    for _ in range(3):
        manager.get_stage_info(0)
    assert manager.get_stage_info(0) == before
    assert lane_values(manager, "measure_total") == dwell
    assert manager.transition_events == []


def assert_same(actual, expected):
    """Compare owned complete snapshots, including tensor dtype and contents."""
    assert type(actual) is type(expected)
    if isinstance(actual, torch.Tensor):
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert torch.equal(actual, expected)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_same(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_same(left, right)
    else:
        assert actual == expected


def snapshot(manager, lanes=1):
    return deepcopy(
        {
            "state": manager.checkpoint_state(),
            "events": manager.transition_events,
            "info": [manager.get_stage_info(i) for i in range(lanes)],
            "rng": torch.random.get_rng_state(),
        }
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("measure_baseline", 0.0),
        ("learning_progress", 2.0),
        ("learning_progress", -2.0),
        ("learning_progress", 1e300),
    ],
)
def test_checkpoint_contradiction_or_impossible_progress_refuses_atomically(field, value):
    # Root captured this exact R1 corruption cause before migrating initialization.
    # Redundant score/progress fields are forbidden in the canonical metric row.
    manager = curriculum()
    commit(manager, outcome())
    damaged = deepcopy(manager.checkpoint_state())
    damaged["completion"]["metrics"][0][field] = value
    before = snapshot(manager)
    with pytest.raises(ValueError):
        manager.load_state(damaged)
    assert_same(snapshot(manager), before)


def test_native_restore_preserves_equal_measure_across_horizon_change():
    manager = curriculum()
    commit(manager, outcome(steps=8))
    manager.transition_events.clear()  # Model the boundary telemetry drain before save.
    restored = curriculum()
    restored.load_state(deepcopy(manager.checkpoint_state()))
    assert restored.get_stage_info(0)["measure_value"] == pytest.approx(8.0)
    for target in (manager, restored):
        commit(target, outcome(batch=2, steps=8, horizon=20))
        assert target.get_stage_info(0)["learning_progress"] == pytest.approx(0.0)
        assert lane_values(target, "current_stage") == [0]
    assert_same(snapshot(restored), snapshot(manager))


@pytest.mark.parametrize("change", ["lane", "zero", "excess", "reason"])
def test_malformed_later_completion_refuses_whole_batch(change):
    manager = curriculum(lanes=2)
    invalid = outcome(lane=1)
    alteration = {
        "lane": {"agent_idx": 2},
        "zero": {"survival_time": 0},
        "excess": {"survival_time": 11},
    }
    if change == "reason":
        with pytest.raises(ValueError, match="Unknown completion reason"):
            replace(invalid.outcome, reason="undeclared")
        # Model a corrupted envelope so the batch consumer also sees the invalid reason.
        object.__setattr__(invalid.outcome, "reason", "undeclared")
    else:
        invalid = replace(invalid, outcome=replace(invalid.outcome, **alteration[change]))
    before = snapshot(manager, 2)
    with pytest.raises(ValueError):
        commit(manager, outcome(), invalid)
    assert_same(snapshot(manager, 2), before)


@pytest.mark.parametrize(
    "change",
    [
        "reward_total",
        "reward_extrinsic",
        "reward_intrinsic",
        "reward_shaping",
        "policy_entropy",
        "progress_value",
        "world_id",
        "world_episode_seq",
        "planned_horizon",
        "survival_time",
        "reason",
        "final_observation",
        "final_state",
        "observation_dtype",
        "observation_shape",
    ],
)
def test_changed_content_duplicate_refuses_without_any_effect(change):
    manager = curriculum()
    event = outcome()
    commit(manager, event)
    if change in ("survival_time", "reason", "final_observation", "final_state", "observation_dtype", "observation_shape"):
        value = {
            "survival_time": 9,
            "reason": "budget",
            "final_observation": torch.tensor([0.5, 0.5]),
            "final_state": torch.tensor([70.0, 70.0, 60.0, 50.0, 40.0, 30.0]),
            "observation_dtype": torch.tensor([0.25, 0.75], dtype=torch.float64),
            "observation_shape": torch.tensor([[0.25, 0.75]]),
        }[change]
        field = "final_observation" if change.startswith("observation_") else change
        changed = replace(
            event,
            outcome=replace(event.outcome, **{field: value}),
            progress_value=None if change == "reason" else event.progress_value,
        )
    elif change == "reward_total":
        changed = replace(event, reward_total=0.5, reward_composition=event.reward_composition + 0.5 - event.reward_total)
    elif change in ("reward_extrinsic", "reward_intrinsic", "reward_shaping"):
        changed = replace(event, reward_composition=event.reward_composition + getattr(event, change) - 0.5, **{change: 0.5})
    else:
        value = {"world_id": "other-declared-town", "world_episode_seq": 2, "planned_horizon": 20}.get(change, 0.5)
        changed = replace(event, **{change: value})
    before = snapshot(manager)
    with pytest.raises(ValueError):
        commit(manager, changed)
    assert_same(snapshot(manager), before)


def test_equal_content_duplicate_uses_owned_content_not_object_identity():
    manager = curriculum()
    commit(manager, outcome())
    before = snapshot(manager)
    commit(manager, outcome(), deepcopy(outcome()))
    assert_same(snapshot(manager), before)


def prepare(manager, *events):
    method = getattr(manager, "prepare_episode_outcomes", None)
    assert callable(method), "Curriculum needs pure whole-batch preparation"
    return method(events)


def accept(manager, receipt):
    method = getattr(manager, "commit_prepared_episode_outcomes", None)
    assert callable(method), "Curriculum needs pinned prepared-batch commit"
    return method(receipt)


def test_prepare_is_pure_and_prepared_retry_commits_once():
    manager = curriculum()
    before = snapshot(manager)
    receipt = prepare(manager, outcome())
    assert_same(snapshot(manager), before)
    with pytest.raises((AttributeError, TypeError)):
        receipt.generation = 99
    accept(manager, receipt)
    once = snapshot(manager)
    accept(manager, receipt)
    assert_same(snapshot(manager), once)
    assert lane_values(manager, "current_stage") == [0]


def test_prepare_rejects_later_invalid_lane_without_mutation():
    manager = curriculum(lanes=2)
    before = snapshot(manager, 2)
    method = getattr(manager, "prepare_episode_outcomes", None)
    assert callable(method), "Pure preparation must exist before sink mutation"
    with pytest.raises(ValueError):
        method((outcome(), outcome(lane=2)))
    assert_same(snapshot(manager, 2), before)


def test_prepared_receipt_owns_content_and_refuses_stale_generation():
    manager = curriculum()
    original = outcome()
    first = prepare(manager, original)
    second = prepare(manager, outcome(batch=2))
    original.outcome.final_observation.fill_(999)
    accept(manager, first)
    # Accepted content must be the immutable prepared snapshot, not this mutation.
    commit(manager, outcome())
    before = snapshot(manager)
    with pytest.raises(ValueError):
        accept(manager, second)
    assert_same(snapshot(manager), before)
    commit(manager, outcome(batch=2))
    assert lane_values(manager, "measure_total") == [20.0]


def test_prepared_receipt_from_other_owner_refuses_atomically():
    manager = curriculum()
    other = curriculum()
    foreign = prepare(other, outcome())
    before = snapshot(manager)
    with pytest.raises(ValueError):
        accept(manager, foreign)
    assert_same(snapshot(manager), before)


def test_changed_duplicate_inside_single_preflight_refuses_atomically():
    manager = curriculum()
    event = outcome()
    before = snapshot(manager)
    method = getattr(manager, "prepare_episode_outcomes", None)
    assert callable(method), "Preflight must compare duplicate content within a batch"
    changed = outcome(extrinsic=7.0)
    with pytest.raises(ValueError):
        method((event, changed))
    assert_same(snapshot(manager), before)


def test_current_schema_has_one_canonical_completed_state_and_no_tracker_protocol():
    manager = curriculum()
    commit(manager, outcome())
    state = manager.checkpoint_state()
    assert set(state) == {"version", "completion"}
    assert state["version"] == CURRICULUM_STATE_VERSION
    assert set(state["completion"]) == {"generation", "lanes", "last_commit", "metrics"}
    assert not hasattr(manager, "tracker"), "Remove obsolete reward-as-step tracker protocol"
    assert not hasattr(manager, "get_batch_decisions")
    assert not hasattr(manager, "configure_from_training")
    assert manager.get_stage_info(0)["measure_value"] == pytest.approx(10.0)


@pytest.mark.parametrize("change", ["version", "missing", "unknown", "strategy", "obsolete"])
def test_current_checkpoint_schema_refuses_obsolete_or_malformed_state(change):
    manager = curriculum()
    commit(manager, outcome())
    damaged = deepcopy(manager.checkpoint_state())
    if change == "version":
        damaged["version"] = -1
    elif change == "missing":
        damaged.pop("completion")
    elif change == "unknown":
        damaged["unknown"] = 1
    elif change == "strategy":
        damaged["strategy"] = "undeclared"
    else:
        damaged = {"version": 1, "completion": damaged["completion"]}
    before = snapshot(manager)
    with pytest.raises(ValueError):
        manager.load_state(damaged)
    assert_same(snapshot(manager), before)


def test_resume_matches_uninterrupted_future_and_duplicate_retry():
    manager = curriculum()
    commit(manager, outcome())
    manager.transition_events.clear()  # Compare newly emitted future telemetry only.
    restored = curriculum()
    restored.load_state(deepcopy(manager.checkpoint_state()))
    commit(restored, outcome())
    assert lane_values(restored, "current_stage") == [0]
    for event in (outcome(batch=2, steps=10, horizon=20), outcome(batch=3, steps=10), outcome(batch=4, steps=10)):
        commit(manager, event)
        commit(restored, deepcopy(event))
        assert_same(snapshot(restored), snapshot(manager))
    assert lane_values(restored, "current_stage") == [0]


def test_checkpoint_snapshot_and_loaded_input_do_not_alias_live_state():
    manager = curriculum()
    commit(manager, outcome())
    state = deepcopy(manager.checkpoint_state())
    restored = curriculum()
    restored.load_state(state)
    expected = snapshot(restored)
    state["completion"]["metrics"][0].clear()
    assert_same(snapshot(restored), expected)
    saved = manager.checkpoint_state()
    before = snapshot(manager)
    saved["completion"]["metrics"][0].clear()
    assert_same(snapshot(manager), before)


def current_state(manager):
    state = deepcopy(manager.checkpoint_state())
    assert set(state) == {"version", "completion"}, "Current native state is required"
    assert state["version"] == CURRICULUM_STATE_VERSION
    return state


@pytest.mark.parametrize(
    "change",
    [
        "config",
        "missing_nested",
        "unknown_nested",
        "stage_low",
        "stage_high",
        "nonfinite_total",
        "negative_episodes",
        "foreign_lane_event",
        "bad_identity",
        "missing_metrics",
        "prior_low",
        "prior_high",
        "prior_infinite",
        "event_content",
        "event_fingerprint",
        "negative_generation",
    ],
)
def test_current_nested_corruption_refuses_before_installation(change):
    manager = curriculum()
    commit(manager, outcome())
    damaged = current_state(manager)
    body = damaged["completion"]
    if change == "config":
        body["config"] = {"commit_mode": "completion"}
    elif change == "missing_nested":
        body.pop("last_commit")
    elif change == "unknown_nested":
        body["unknown"] = []
    elif change in ("stage_low", "stage_high"):
        body["lanes"][0]["stage"] = -1 if change == "stage_low" else 5
    elif change == "nonfinite_total":
        body["lanes"][0]["measure_total"] = float("-inf")
    elif change == "negative_episodes":
        body["lanes"][0]["episodes_at_stage"] = -1
    elif change == "foreign_lane_event":
        body["metrics"][0]["event"]["outcome"]["agent_idx"] = 1
    elif change == "bad_identity":
        body["last_commit"][0]["identity"] = (1, 9)
    elif change == "missing_metrics":
        body["metrics"][0] = None
    elif change in ("prior_low", "prior_high", "prior_infinite"):
        body["metrics"][0]["previous_value"] = {
            "prior_low": -0.1,
            "prior_high": 1.1,
            "prior_infinite": float("inf"),
        }[change]
    elif change == "event_content":
        body["metrics"][0]["event"]["reward_total"] = 123.0
        body["metrics"][0]["event"]["reward_extrinsic"] = 119.0
    elif change == "event_fingerprint":
        body["last_commit"][0]["fingerprint"] = "0" * 64
    else:
        body["generation"] = -1
    before = snapshot(manager)
    with pytest.raises(ValueError):
        manager.load_state(damaged)
    assert_same(snapshot(manager), before)


def test_current_valid_restore_installs_one_authoritative_sample_and_progress():
    manager = curriculum()
    commit(manager, outcome(steps=8))
    state = current_state(manager)
    assert set(state["completion"]["metrics"][0]) == {"event", "measure_value", "previous_value"}
    assert state["completion"]["metrics"][0]["measure_value"] == pytest.approx(8.0)
    restored = curriculum()
    restored.load_state(state)
    assert restored.get_stage_info(0)["measure_value"] == pytest.approx(8.0)
    assert restored.get_stage_info(0)["learning_progress"] == pytest.approx(0.0)
    commit(restored, outcome(batch=2, steps=8))
    assert restored.get_stage_info(0)["measure_value"] == pytest.approx(8.0)
    assert restored.get_stage_info(0)["learning_progress"] == pytest.approx(0.0)


def test_static_preparation_is_pure_and_changed_duplicate_is_still_refused():
    manager = curriculum()
    before = snapshot(manager)
    receipt = prepare(manager, outcome())
    assert_same(snapshot(manager), before)
    accept(manager, receipt)
    once = snapshot(manager)
    accept(manager, receipt)
    assert_same(snapshot(manager), once)
    with pytest.raises(ValueError):
        commit(manager, outcome(extrinsic=7.0))
    assert_same(snapshot(manager), once)


def test_current_event_tensor_snapshots_are_owned_on_save_and_load():
    manager = curriculum()
    commit(manager, outcome())
    state = current_state(manager)
    restored = curriculum()
    restored.load_state(state)
    expected = snapshot(restored)
    state["completion"]["metrics"][0]["event"]["outcome"]["final_observation"].zero_()
    assert_same(snapshot(restored), expected)
    saved = manager.checkpoint_state()
    before = snapshot(manager)
    saved["completion"]["metrics"][0]["event"]["outcome"]["final_state"].zero_()
    assert_same(snapshot(manager), before)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ],
)
@pytest.mark.parametrize("shape", [(0,), (2, 0), (0, 3), (2,)])
def test_shared_fingerprint_preserves_empty_shapes_dtype_contents_and_ownership(dtype, shape):
    event = replace(
        outcome(),
        outcome=replace(outcome().outcome, final_observation=torch.zeros(shape, dtype=dtype), final_state=torch.zeros(shape, dtype=dtype)),
    )
    expected = lane_outcome_state(event)
    frozen = freeze_lane_outcome(event)
    assert frozen.fingerprint == freeze_lane_outcome(event).fingerprint
    event.outcome.final_observation.fill_(1)
    assert_same(lane_outcome_state(frozen.to_outcome()), expected)
    if event.outcome.final_observation.numel():
        assert frozen.fingerprint != freeze_lane_outcome(event).fingerprint


@pytest.mark.parametrize("change", ["world", "sequence", "batch"])
def test_preflight_refuses_new_event_with_wrong_established_lane_cursor(change):
    manager = curriculum()
    commit(manager, outcome())
    event = outcome(batch=2)
    event = replace(
        event,
        **{
            "world": {"world_id": "other-declared-town"},
            "sequence": {"world_episode_seq": 1},
            "batch": {"batch_episode": 0},
        }[change],
    )
    before = snapshot(manager)
    with pytest.raises(ValueError):
        prepare(manager, event)
    assert_same(snapshot(manager), before)


def test_current_load_invalidates_prepared_owner_even_at_equal_generation():
    manager = curriculum()
    commit(manager, outcome())
    pending = prepare(manager, outcome(batch=2))
    manager.load_state(manager.checkpoint_state())
    before = snapshot(manager)
    with pytest.raises(ValueError):
        accept(manager, pending)
    assert_same(snapshot(manager), before)


def test_out_of_range_native_stage_refuses_without_invalidating_prepared_owner():
    manager, control = curriculum(), curriculum()
    history = (outcome(steps=4), outcome(batch=2, steps=8))
    commit(manager, *history)
    commit(control, *history)
    future = outcome(batch=3, steps=8)
    pending = prepare(manager, future)
    damaged = current_state(manager)
    damaged["completion"]["lanes"][0]["stage"] = 5
    before = snapshot(manager)
    with pytest.raises(ValueError, match="Invalid curriculum lane"):
        manager.load_state(damaged)
    assert_same(snapshot(manager), before)
    accept(manager, pending)
    commit(control, future)
    assert_same(snapshot(manager), snapshot(control))


def test_multi_completion_restores_exact_measure_total():
    manager, control = (curriculum(lanes=2) for _ in range(2))
    events = (outcome(steps=10), outcome(batch=2, steps=1, horizon=10))
    for owner in (manager, control):
        commit(owner, *events)
    future = outcome(batch=3, steps=1, horizon=10)
    pending = prepare(manager, future)
    genuine = current_state(manager)
    assert genuine["completion"]["lanes"][0]["measure_total"] == 11
    assert genuine["completion"]["lanes"][0]["episodes_at_stage"] == 2
    assert genuine["completion"]["lanes"][1]["measure_total"] == 0
    assert genuine["completion"]["metrics"][1] is None
    restored = curriculum(lanes=2)
    restored.load_state(genuine)
    accept(manager, pending)
    for owner in (restored, control):
        commit(owner, future)
        assert_same(current_state(manager), current_state(owner))
    assert lane_values(manager, "current_stage") == [0, 0]
    assert lane_values(manager, "measure_total") == [12, 0]


def test_genuine_short_histories_restore_and_retry():
    readings = ((1, 0.1), (16, 0.1), (18, 0.9), (20, 0.1))
    histories = list(product(readings, repeat=3))
    histories.append(((15, 0.1), (16, 0.1), (18, 0.1), (20, 0.1), (20, 0.1), (1, 0.1)))
    for history in histories:
        manager = curriculum(lanes=2)
        restored = curriculum(lanes=2)
        events = tuple(outcome(batch=batch, steps=steps, horizon=20, entropy=entropy) for batch, (steps, entropy) in enumerate(history, 1))
        commit(manager, *events, outcome(lane=1, steps=5))
        saved = current_state(manager)
        restored.load_state(saved)
        commit(restored, *reversed(events))
        assert_same(current_state(restored), saved)


@pytest.mark.parametrize("change", ("fingerprint", "payload", "reuse_world", "emptied", "identity", "v3"))
def test_latest_commit_group_tampering_refuses_before_installation(change):
    manager = curriculum(lanes=2)
    first, second = outcome(), outcome(batch=2, steps=1)
    other = outcome(lane=1)
    commit(manager, first, second)
    commit(manager, other, second)
    before = current_state(manager)
    damaged = deepcopy(before)
    body = damaged["completion"]
    rows = body["last_commit"]
    # Only the newest commit group is retained; the equal retry of `second` added nothing.
    assert [row["identity"] for row in rows] == [(1, 1)]
    assert body["generation"] == 2
    if change == "fingerprint":
        rows[-1]["fingerprint"] = "0" * 64
    elif change == "payload":
        rows[-1]["payload"] += b" "
    elif change == "reuse_world":
        reading = freeze_lane_outcome(replace(other, world_id=first.world_id))
        rows[-1].update(payload=reading.payload, fingerprint=reading.fingerprint)
    elif change == "emptied":
        rows.clear()
    elif change == "identity":
        rows[-1]["identity"] = [1, 1]
    else:
        damaged["version"] = 3
        body["events"] = body.pop("last_commit")
    future = prepare(manager, outcome(batch=3, steps=9, horizon=18))
    with pytest.raises(ValueError):
        manager.load_state(damaged)
    assert_same(current_state(manager), before)
    accept(manager, future)
    assert lane_values(manager, "measure_total") == [20, 10]


def test_latest_completion_acknowledges_owner_and_exact_published_group():
    manager = curriculum(lanes=2)
    events = (outcome(), outcome(lane=1))
    readings = tuple(map(freeze_lane_outcome, events))
    receipt = prepare(manager, *events)
    identity = ((1, 0), (1, 1))
    with pytest.raises(RuntimeError):
        manager.validate_committed_episode_outcomes(prepared=receipt, identities=identity, outcomes=readings)
    accept(manager, receipt)
    accept(manager, receipt)
    manager.validate_committed_episode_outcomes(prepared=receipt, identities=identity, outcomes=readings)
    with pytest.raises(RuntimeError):
        manager.validate_committed_episode_outcomes(prepared=receipt, identities=tuple(reversed(identity)), outcomes=readings)
    with pytest.raises(RuntimeError):
        manager.validate_committed_episode_outcomes(prepared=receipt, identities=identity, outcomes=tuple(reversed(readings)))
    with pytest.raises(RuntimeError):
        curriculum(lanes=2).validate_committed_episode_outcomes(prepared=receipt, identities=identity, outcomes=readings)
    commit(manager, outcome(batch=2), outcome(lane=1, batch=2))
    with pytest.raises(RuntimeError):
        manager.validate_committed_episode_outcomes(prepared=receipt, identities=identity, outcomes=readings)


def measure_completion_acknowledgement(use_latest_ack):
    manager = curriculum(lanes=2)
    start = perf_counter()
    for batch in range(1, 129):
        events = (outcome(batch=batch), outcome(batch=batch, lane=1))
        prepared = prepare(manager, *events)
        accept(manager, prepared)
        if use_latest_ack:
            manager.validate_committed_episode_outcomes(
                prepared=prepared, identities=((batch, 0), (batch, 1)), outcomes=tuple(map(freeze_lane_outcome, events))
            )
        else:
            saved = manager.checkpoint_state()
            manager.validate_checkpoint_state(saved)
            committed = {row["identity"]: row["fingerprint"] for row in saved["completion"]["last_commit"]}
            assert len(committed) == 2
            assert all(committed[(batch, lane)] == freeze_lane_outcome(event).fingerprint for lane, event in enumerate(events))
    live_seconds = perf_counter() - start
    saved = manager.checkpoint_state()
    restored = curriculum(lanes=2)
    start = perf_counter()
    restored.load_state(saved)
    restore_seconds = perf_counter() - start
    assert_same(restored.checkpoint_state(), saved)
    print(f"batches=128 events=256 latest_ack={use_latest_ack} live_seconds={live_seconds:.6f} restore_seconds={restore_seconds:.6f}")


def test_completion_validation_growth_sample():
    measure_completion_acknowledgement(use_latest_ack=False)


def test_latest_completion_ack_growth_sample():
    measure_completion_acknowledgement(use_latest_ack=True)


def test_static_multi_event_resume_keeps_exact_clocks_and_old_equal_retry():
    manager = curriculum()
    commit(manager, outcome(steps=4), outcome(batch=2, steps=8))
    restored = curriculum()
    restored.load_state(manager.checkpoint_state())
    commit(restored, outcome(steps=4))
    assert lane_values(restored, "measure_total") == [12]
    assert lane_values(restored, "episodes_at_stage") == [2]
    for target in (manager, restored):
        commit(target, outcome(batch=3, steps=3, reason="authored_terminal"))
        assert lane_values(target, "measure_total") == [15]
        assert lane_values(target, "episodes_at_stage") == [3]
    assert_same(snapshot(restored), snapshot(manager))


def test_future_generation_equal_receipt_refuses_and_older_group_is_refused_by_the_lane_cursor():
    manager = curriculum()
    original = prepare(manager, outcome())
    accept(manager, original)
    accept(manager, original)
    commit(manager, outcome(batch=2))
    before = snapshot(manager)
    with pytest.raises(ValueError):
        accept(manager, replace(original, generation=99))
    assert_same(snapshot(manager), before)
    # Only the latest commit group is an equal retry; anything older is behind the cursor.
    with pytest.raises(ValueError, match="does not follow this lane's world cursor"):
        accept(manager, original)
    assert_same(snapshot(manager), before)


@pytest.mark.parametrize(
    "reading",
    [
        torch.tensor(3.25, dtype=torch.float64),
        torch.tensor(1 + 2j, dtype=torch.complex64),
        torch.tensor([[1 + 2j, 3 - 4j], [5 + 6j, 7 - 8j]], dtype=torch.complex128).t(),
        torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).t(),
    ],
)
def test_codec_preserves_nonzero_complex_scalar_and_noncontiguous_logical_readings(reading):
    event = replace(outcome(), outcome=replace(outcome().outcome, final_observation=reading, final_state=reading))
    expected = lane_outcome_state(event)
    frozen = freeze_lane_outcome(event)
    assert_same(lane_outcome_state(frozen.to_outcome()), expected)
    contiguous = replace(event, outcome=replace(event.outcome, final_observation=reading.contiguous(), final_state=reading.contiguous()))
    assert freeze_lane_outcome(contiguous).fingerprint == frozen.fingerprint
    event.outcome.final_observation.zero_()
    assert_same(lane_outcome_state(frozen.to_outcome()), expected)


@pytest.mark.parametrize(
    "change",
    ["fingerprint", "dtype", "negative_shape", "boolean_shape", "wrong_shape", "bad_hex", "byte_length", "unknown_field", "nonfinite"],
)
def test_codec_malformed_metadata_bytes_and_content_refuse(change):
    frozen = freeze_lane_outcome(outcome())
    data = json.loads(frozen.payload)
    reading = data["outcome"]["final_observation"]
    if change == "fingerprint":
        damaged = replace(frozen, fingerprint="0" * 64)
    else:
        if change == "dtype":
            reading["dtype"] = "undeclared"
        elif change in ("negative_shape", "boolean_shape", "wrong_shape"):
            reading["shape"] = {"negative_shape": [-1], "boolean_shape": [True], "wrong_shape": [3]}[change]
        elif change in ("bad_hex", "byte_length"):
            reading["data"] = "zz" if change == "bad_hex" else "00"
        elif change == "unknown_field":
            data["unknown"] = 1
        else:
            reading["data"] = torch.tensor([float("inf"), 0.75]).numpy().tobytes().hex()
        payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        damaged = replace(frozen, payload=payload, fingerprint=hashlib.sha256(payload).hexdigest())
    with pytest.raises(ValueError):
        damaged.to_outcome()


@pytest.mark.parametrize("mutation", ["total", "measure", "previous"])
def test_two_sample_checkpoint_must_agree_with_its_retained_group(mutation):
    manager = curriculum()
    first = outcome(steps=2)
    commit(manager, first, outcome(batch=2, steps=4))
    before = snapshot(manager)
    damaged = manager.checkpoint_state()
    body = damaged["completion"]
    if mutation == "total":
        body["lanes"][0]["measure_total"] = 42.0
    elif mutation == "measure":
        stale = freeze_lane_outcome(replace(first, progress_measure="other"))
        body["last_commit"][0].update(payload=stale.payload, fingerprint=stale.fingerprint)
    else:
        body["metrics"][0]["previous_value"] = -2.0
    with pytest.raises(ValueError):
        manager.load_state(damaged)
    assert_same(snapshot(manager), before)


@pytest.mark.parametrize("second", [1.0e308, -1.0e308])
def test_nonfinite_total_or_progress_is_refused_during_preflight(second):
    manager = curriculum()
    first = replace(outcome(), progress_value=1.0e308)
    later = replace(outcome(batch=2), progress_value=second)
    before = snapshot(manager)
    with pytest.raises(ValueError, match="finite"):
        prepare(manager, first, later)
    assert_same(snapshot(manager), before)
    commit(manager, first)
    before = snapshot(manager)
    with pytest.raises(ValueError, match="finite"):
        prepare(manager, later)
    assert_same(snapshot(manager), before)


def test_an_initial_checkpoint_cannot_invent_a_completed_measurement():
    manager = curriculum()
    commit(manager, outcome())
    damaged = manager.checkpoint_state()
    damaged["completion"].update(generation=0, last_commit=[])
    with pytest.raises(ValueError):
        manager.load_state(damaged)
