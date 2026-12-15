"""Current curriculum consumer contracts, using owned completed-lane outcomes.

Historical test identities remain to document the replacement of tracker/Q-value
ownership by the completion protocol. Reward windows are supplied by the episode
owner. The selected measure in this fixture counts live transitions.
"""

import pickle
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from townlet.curriculum.static import StaticCurriculum
from townlet.training.episode import EpisodeCompletion, LaneOutcome, lane_outcome_state


def fixed(population):
    curriculum = StaticCurriculum()
    curriculum.initialize_population(population)
    return curriculum


def completion(lane, batch, steps, horizon, entropy, reward, reason="cap"):
    """Declare a genuine consumer event; world labels are test identities only."""
    return LaneOutcome(
        outcome=EpisodeCompletion(
            agent_idx=lane,
            terminal="test_terminal" if reason == "authored_terminal" else None,
            terminal_outcome="failure" if reason == "authored_terminal" else None,
            reason=reason,
            survival_time=steps,
            final_observation=torch.tensor([float(lane), float(batch)], dtype=torch.float64),
            final_state=torch.tensor([float(steps), float(horizon)], dtype=torch.float32),
        ),
        progress_measure="episode_length",
        progress_better="higher",
        progress_value=None if reason in ("budget", "shutdown", "checkpoint") else float(steps),
        batch_episode=batch,
        planned_horizon=horizon,
        reward_total=reward,
        reward_extrinsic=reward - 3.0,
        reward_intrinsic=1.0,
        reward_shaping=2.0,
        reward_composition=0.0,
        policy_entropy=entropy,
        world_id=f"world-{lane}",
        world_episode_seq=batch,
    )


def assert_owned_equal(actual, expected):
    """Compare complete native snapshots, including genuine tensor readings."""
    assert type(actual) is type(expected)
    if isinstance(actual, torch.Tensor):
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert torch.equal(actual, expected)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_owned_equal(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_owned_equal(left, right)
    else:
        assert actual == expected


class TestPerformanceTracker:
    """Historical tracker identities now exercise actual completion consumers."""

    def test_update_step_accumulates_rewards_and_steps(self):
        """Consume real completed reward windows and count eligible transitions."""
        curriculum = fixed(2)
        curriculum.commit_episode_outcomes([completion(0, 1, 2, 10, 0.2, 2.5), completion(1, 1, 3, 10, 0.8, 4.5)])
        for lane, steps, reward in [(0, 2, 2.5), (1, 3, 4.5)]:
            info = curriculum.get_stage_info(lane)
            assert info["measure_total"] == steps
            assert info["episodes_at_stage"] == 1
            assert info["reward_total"] == reward
            assert info["reward_extrinsic"] == reward - 3.0
            assert info["reward_intrinsic"] == 1.0
            assert info["reward_shaping"] == 2.0

    def test_update_step_resets_on_done(self):
        """A new completed window replaces metrics without resetting other lanes."""
        curriculum = fixed(2)
        curriculum.commit_episode_outcomes([completion(0, 1, 3, 10, 0.2, 10.0), completion(1, 1, 3, 10, 0.8, 23.0)])
        other = curriculum.get_stage_info(1)
        event = completion(0, 2, 2, 10, 0.4, 5.0)
        curriculum.commit_episode_outcomes([event])
        assert curriculum.get_stage_info(0)["reward_total"] == 5.0
        assert curriculum.get_stage_info(0)["measure_total"] == 5
        assert curriculum.get_stage_info(0)["episodes_at_stage"] == 2
        assert curriculum.get_stage_info(1) == other
        before = curriculum.checkpoint_state()
        curriculum.commit_episode_outcomes([event])
        assert_owned_equal(curriculum.checkpoint_state(), before)

    def test_get_measure_value_calculation(self):
        curriculum = fixed(3)
        curriculum.commit_episode_outcomes([completion(lane, 1, steps, 500, 0.4, 0.0) for lane, steps in enumerate([50, 100, 250])])
        assert [curriculum.get_stage_info(lane)["measure_value"] for lane in range(3)] == [50.0, 100.0, 250.0]

    def test_get_learning_progress_positive(self):
        curriculum = fixed(1)
        curriculum.commit_episode_outcomes([completion(0, 1, 2, 10, 0.4, 100.0), completion(0, 2, 5, 10, 0.4, -100.0)])
        assert curriculum.get_stage_info(0)["learning_progress"] == pytest.approx(3.0)
        assert curriculum.get_stage_info(0)["measure_value"] == 5.0

    def test_get_learning_progress_negative(self):
        curriculum = fixed(1)
        curriculum.commit_episode_outcomes([completion(0, 1, 5, 10, 0.4, -100.0), completion(0, 2, 2, 10, 0.4, 100.0)])
        assert curriculum.get_stage_info(0)["learning_progress"] == pytest.approx(-3.0)

    def test_initial_sample_establishes_baseline(self):
        """Progress compares actual samples only after the first eligible completion."""
        curriculum = fixed(1)
        curriculum.commit_episode_outcomes([completion(0, 1, 3, 10, 0.4, 15.0)])
        info = curriculum.get_stage_info(0)
        assert info["measure_value"] == 3.0
        assert info["learning_progress"] == 0.0
        curriculum.commit_episode_outcomes([completion(0, 2, 6, 10, 0.4, 0.0)])
        assert curriculum.get_stage_info(0)["measure_value"] == 6.0
        assert curriculum.get_stage_info(0)["learning_progress"] == 3.0


class TestCurriculumCheckpointValidators:
    def test_static_validator_requires_exact_typed_schema_without_mutation(self):
        curriculum = fixed(1)
        before = curriculum.checkpoint_state()
        unknown = deepcopy(before)
        unknown["removed_field"] = True
        with pytest.raises(ValueError, match="exact current curriculum schema"):
            curriculum.validate_checkpoint_state(unknown)
        malformed = deepcopy(before)
        malformed["completion"]["config"] = {"depletion_multiplier": 1.0}
        with pytest.raises(ValueError, match="Invalid current completion schema"):
            curriculum.validate_checkpoint_state(malformed)
        malformed = deepcopy(before)
        malformed["completion"]["lanes"][0]["measure_total"] = True
        with pytest.raises(ValueError, match="Invalid curriculum lane"):
            curriculum.validate_checkpoint_state(malformed)
        assert_owned_equal(curriculum.checkpoint_state(), before)


class TestCurrentCompletionControls:
    def test_prepare_is_pure_and_commits_owned_content_once(self):
        curriculum = fixed(1)
        event = completion(0, 1, 450, 500, 0.0, 10.0)
        expected = lane_outcome_state(event)
        before = curriculum.checkpoint_state()
        prepared = curriculum.prepare_episode_outcomes([event])
        assert_owned_equal(curriculum.checkpoint_state(), before)
        assert curriculum.transition_events == []
        event.outcome.final_observation.add_(99)
        event.outcome.final_state.add_(99)
        curriculum.commit_prepared_episode_outcomes(prepared)
        after = curriculum.checkpoint_state()
        assert_owned_equal(after["completion"]["metrics"][0]["event"], expected)
        curriculum.commit_prepared_episode_outcomes(prepared)
        assert_owned_equal(curriculum.checkpoint_state(), after)
        with pytest.raises(ValueError, match="changed content"):
            curriculum.commit_episode_outcomes([replace(event, reward_total=11.0, reward_extrinsic=8.0)])
        assert_owned_equal(curriculum.checkpoint_state(), after)

    def test_later_invalid_lane_refuses_entire_batch(self):
        curriculum = fixed(1)
        before = curriculum.checkpoint_state()
        with pytest.raises(ValueError, match="outside initialized population"):
            curriculum.commit_episode_outcomes([completion(0, 1, 450, 500, 0.0, 10.0), completion(1, 1, 450, 500, 0.0, 10.0)])
        assert_owned_equal(curriculum.checkpoint_state(), before)
        assert curriculum.transition_events == []

    def test_clock_counts_ten_transitions_and_retains_completed_measure(self):
        curriculum = fixed(1)
        event = completion(0, 1, 10, 10, 1.0, 1000.0)
        curriculum.commit_episode_outcomes([event])
        for _ in range(3):
            curriculum.get_stage_info(0)
        info = curriculum.get_stage_info(0)
        assert info["measure_total"] == 10
        assert info["episodes_at_stage"] == 1
        assert info["measure_value"] == 10.0
        assert info["completion_reason"] == event.outcome.reason

    def test_reward_components_cannot_contaminate_stage_or_progress(self):
        pure = fixed(1)
        augmented = fixed(1)
        first = completion(0, 1, 400, 500, 0.1, 0.0)
        second = completion(0, 2, 450, 500, 0.1, -1000.0)
        for event in [first, second]:
            pure.commit_episode_outcomes([event])
            augmented.commit_episode_outcomes(
                [replace(event, reward_total=99999.0, reward_extrinsic=-1.0, reward_intrinsic=100000.0, reward_shaping=0.0)]
            )
        for key in ["current_stage", "measure_total", "episodes_at_stage", "measure_value", "learning_progress"]:
            assert pure.get_stage_info(0)[key] == augmented.get_stage_info(0)[key]
        assert pure.get_stage_info(0)["current_stage"] == 0
        assert pure.get_stage_info(0)["learning_progress"] == pytest.approx(50.0)


class TestBoundedCompletionState:
    """State and per-commit cost are bounded by the population, never by episodes run."""

    def test_state_size_does_not_grow_with_episode_count(self):
        lanes = 4
        curriculum, fresh = fixed(lanes), fixed(lanes)

        def run_until(target, start):
            for batch in range(start, target + 1):
                curriculum.commit_episode_outcomes([completion(lane, batch, 5, 10, 0.4, 1.0) for lane in range(lanes)])
            return curriculum.checkpoint_state()

        early = run_until(50, 1)
        late = run_until(500, 51)
        assert len(late["completion"]["last_commit"]) == lanes
        assert [row["identity"] for row in late["completion"]["last_commit"]] == [(500, lane) for lane in range(lanes)]
        # Only integer clocks widen; an episode journal would add kilobytes per episode.
        assert len(pickle.dumps(late)) <= len(pickle.dumps(early)) + 64 * lanes
        assert late["completion"]["generation"] == 500
        assert [lane["measure_total"] for lane in late["completion"]["lanes"]] == [2500] * lanes
        curriculum.validate_checkpoint_state(late)
        fresh.load_state(late)
        assert_owned_equal(fresh.checkpoint_state(), late)
        # The restored owner continues from the lane cursor alone.
        follow = [completion(lane, 501, 5, 10, 0.4, 1.0) for lane in range(lanes)]
        fresh.commit_episode_outcomes(follow)
        curriculum.commit_episode_outcomes(follow)
        assert_owned_equal(fresh.checkpoint_state(), curriculum.checkpoint_state())

    def test_identity_older_than_latest_group_is_refused_by_the_lane_cursor(self):
        curriculum = fixed(1)
        first, second = completion(0, 1, 5, 10, 0.4, 1.0), completion(0, 2, 5, 10, 0.4, 1.0)
        curriculum.commit_episode_outcomes([first])
        curriculum.commit_episode_outcomes([second])
        before = curriculum.checkpoint_state()
        curriculum.commit_episode_outcomes([second])
        assert_owned_equal(curriculum.checkpoint_state(), before)
        with pytest.raises(ValueError, match="does not follow this lane's world cursor"):
            curriculum.commit_episode_outcomes([first])
        assert_owned_equal(curriculum.checkpoint_state(), before)


class TestExternallyTruncatedOutcomes:
    @pytest.mark.parametrize("reason", ["shutdown", "budget", "checkpoint"])
    def test_truncated_outcome_moves_only_the_cursor(self, reason):
        curriculum = fixed(1)
        curriculum.commit_episode_outcomes([completion(0, 1, 375, 500, 0.1, 1.0)])
        curriculum.transition_events.clear()
        before = curriculum.get_stage_info(0)
        lane_before = deepcopy(curriculum.checkpoint_state()["completion"]["lanes"])
        truncated = completion(0, 3, 12, 500, 0.0, 7.0, reason=reason)
        curriculum.commit_episode_outcomes([truncated])
        after = curriculum.get_stage_info(0)
        for key in ["current_stage", "measure_total", "episodes_at_stage", "measure_value", "learning_progress"]:
            assert after[key] == before[key], key
        assert after["completion_reason"] == reason
        assert after["reward_total"] == 7.0
        assert curriculum.transition_events == []
        state = curriculum.checkpoint_state()
        assert state["completion"]["lanes"] == lane_before
        assert [row["identity"] for row in state["completion"]["last_commit"]] == [(3, 0)]
        curriculum.validate_checkpoint_state(state)
        # The cut still owns its identity: an equal retry is a no-op, an older batch is refused.
        curriculum.commit_episode_outcomes([truncated])
        assert_owned_equal(curriculum.checkpoint_state(), state)
        with pytest.raises(ValueError, match="does not follow this lane's world cursor"):
            curriculum.commit_episode_outcomes([completion(0, 2, 500, 500, 0.0, 0.0)])
        # The next real outcome is judged against the last counted one.
        curriculum.commit_episode_outcomes([completion(0, 4, 400, 500, 0.1, 0.0)])
        final = curriculum.get_stage_info(0)
        assert final["measure_value"] == 400.0
        assert final["learning_progress"] == pytest.approx(400.0 - before["measure_value"])
        assert final["measure_total"] == before["measure_total"] + 400
        assert final["episodes_at_stage"] == before["episodes_at_stage"] + 1

    def test_truncated_first_outcome_leaves_lane_untouched(self):
        curriculum = fixed(1)
        curriculum.commit_episode_outcomes([completion(0, 1, 12, 500, 0.0, 0.0, reason="shutdown")])
        info = curriculum.get_stage_info(0)
        assert (info["current_stage"], info["measure_total"], info["episodes_at_stage"]) == (0, 0, 0)
        assert (info["measure_value"], info["learning_progress"], info["completion_reason"]) == (None, 0.0, "shutdown")
        state = curriculum.checkpoint_state()
        curriculum.validate_checkpoint_state(state)
        restored = fixed(1)
        restored.load_state(state)
        assert_owned_equal(restored.checkpoint_state(), state)

    def test_shutdown_does_not_advance_lane_clock_and_cap_counts(self):
        curriculum = fixed(1)
        curriculum.commit_episode_outcomes([completion(0, 1, 100, 100, 0.0, 0.0, reason="cap")])
        assert curriculum.get_stage_info(0)["measure_total"] == 100
        curriculum.commit_episode_outcomes([completion(0, 2, 12, 100, 0.0, 0.0, reason="shutdown")])
        assert curriculum.get_stage_info(0)["measure_total"] == 100
        assert curriculum.transition_events == []
        curriculum.commit_episode_outcomes([completion(0, 3, 100, 100, 0.0, 0.0, reason="cap")])
        assert curriculum.get_stage_info(0)["measure_total"] == 200
