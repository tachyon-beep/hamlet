"""Unit tests for SequentialReplayBuffer edge cases.

CRIT-07: Updated to use single 'rewards' field (DAC-composed totals).
"""

from __future__ import annotations

import copy
import random
from dataclasses import asdict

import numpy as np
import pytest
import torch

from townlet.training.replay_contract import (
    AnchorTransitionPriority,
    SequentialPrioritizedReplayPolicy,
    SequentialReplayRequest,
    SequentialUniformReplayPolicy,
)
from townlet.training.sequential_replay_buffer import (
    SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION,
    SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION,
    SequentialReplayBuffer,
)


def qualified_buffer(capacity: int) -> SequentialReplayBuffer:
    # Newly authored synthetic rows explicitly declare an unconstrained vocabulary.
    return SequentialReplayBuffer.for_replay(
        capacity,
        torch.device("cpu"),
        options=SequentialUniformReplayPolicy(
            type="sequential_uniform",
            sequence_mode="fixed_full",
            retention_mode="whole_episode",
            sequence_objective="window_mean",
        ),
        action_dim=8,
        legality_mode="unconstrained",
    )


def assert_exact_state(expected, actual):
    assert type(actual) is type(expected)
    if isinstance(expected, torch.Tensor):
        assert expected.dtype == actual.dtype and expected.shape == actual.shape and expected.device == actual.device
        assert torch.equal(expected, actual)
    elif isinstance(expected, np.ndarray):
        assert expected.dtype == actual.dtype and np.array_equal(expected, actual)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            assert_exact_state(expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        assert len(expected) == len(actual)
        for left, right in zip(expected, actual, strict=True):
            assert_exact_state(left, right)
    else:
        assert expected == actual


def make_episode(length: int, *, reward_value: float = 1.0) -> dict[str, torch.Tensor]:
    """Create test episode with single rewards field (CRIT-07).

    Args:
        length: Number of timesteps in episode
        reward_value: Value for all rewards (default 1.0)

    Returns:
        Episode dict with observations, actions, rewards (DAC-composed), dones,
        and next_observations (required successor observations)
    """
    obs = torch.arange(length * 2, dtype=torch.float32).view(length, 2)
    actions = torch.arange(length, dtype=torch.long)
    dones = torch.zeros(length, dtype=torch.bool)
    dones[-1] = True

    episode: dict[str, torch.Tensor] = {
        "observations": obs,
        "actions": actions,
        "rewards": torch.full((length,), reward_value),  # CRIT-07: Single rewards field
        "dones": dones,
        "next_observations": obs + 2.0,  # successor of obs[t] is obs[t+1] in this layout
    }

    return episode


class TestSequentialReplayBuffer:
    def test_store_episode_eviction(self):
        buffer = SequentialReplayBuffer(capacity=5, device=torch.device("cpu"))

        buffer.store_episode(make_episode(3))
        buffer.store_episode(make_episode(4))

        # Capacity 5 → first episode evicted (3 transitions) when second (4) inserted
        assert len(buffer) == 1
        assert buffer.num_transitions == 4

    def test_sample_sequences_masks_post_terminal(self, monkeypatch):
        """CRIT-07: Test masking with DAC-composed rewards."""
        buffer = SequentialReplayBuffer(capacity=20, device=torch.device("cpu"))
        episode = make_episode(6, reward_value=2.0)
        episode["dones"] = torch.tensor([False, False, False, True, False, False])
        buffer.store_episode(episode)  # CRIT-07: Pre-composed reward

        # Force deterministic choice
        monkeypatch.setattr("random.choices", lambda population, weights, k: [population[0]])
        monkeypatch.setattr("random.randint", lambda a, b: 0)

        # MED-13: intrinsic_weight parameter removed
        batch = buffer.sample_sequences(batch_size=1, seq_len=4, lineage=None)
        mask = batch["mask"][0]

        # Terminal at final timestep (index 3) → mask all True
        assert mask[-1]
        assert torch.equal(mask, torch.ones_like(mask))

        rewards = batch["rewards"][0]
        # CRIT-07/MED-13: Rewards are DAC-composed totals stored directly in buffer
        assert torch.allclose(rewards, torch.full((4,), 2.0))

        full_batch = buffer.sample_sequences(batch_size=1, seq_len=6, lineage=None)
        assert torch.equal(full_batch["mask"], torch.tensor([[True, True, True, True, False, False]]))
        assert torch.allclose(full_batch["rewards"][0], torch.full((6,), 2.0))

    def test_sample_sequences_requires_long_enough_episode(self):
        buffer = SequentialReplayBuffer(capacity=20, device=torch.device("cpu"))
        buffer.store_episode(make_episode(3))

        with pytest.raises(ValueError):  # type: ignore[name-defined]
            buffer.sample_sequences(batch_size=1, seq_len=5, lineage=None)

    def test_serialize_and_restore(self):
        """Current qualified replay retains active rows and single rewards."""
        buffer = qualified_buffer(10)
        buffer.store_episode(make_episode(4))

        state = buffer.serialize()

        restored = qualified_buffer(10)
        restored.load_from_serialized(state, lineage=None)

        assert state["format_version"] == SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION
        assert_exact_state(state, restored.serialize())
        assert len(restored) == 1
        batch = restored.sample_sequences(batch_size=1, seq_len=2, lineage=None)
        assert batch["observations"].shape == (1, 2, 2)


@pytest.mark.parametrize("prioritized", [False, True], ids=["uniform", "prioritized"])
@pytest.mark.parametrize("pushes", [8, 20, 26], ids=["partial", "aligned", "evicted"])
def test_restore_preserves_future_samples_and_episode_evictions(pushes, prioritized):
    def make_buffer(seed):
        if not prioritized:
            return qualified_buffer(10)
        return SequentialReplayBuffer.for_prioritized_replay(
            10,
            torch.device("cpu"),
            options=SequentialPrioritizedReplayPolicy(
                type="sequential_prioritized",
                sampling_mode="successive_without_replacement",
                sequence_mode="adaptive_prefix",
                retention_mode="transition_tail",
                sequence_objective=AnchorTransitionPriority(type="anchor_transition"),
            ),
            action_dim=8,
            legality_mode="unconstrained",
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            beta_episode_horizon=20,
            completed_episodes=0,
            rng=np.random.default_rng(seed),
            origin="test",
        )

    live, reopened = make_buffer(7), make_buffer(23)
    request = SequentialReplayRequest(3, 0, 2, live.replay_options)
    for i in range(0, pushes, 2):
        live.store_episode(make_episode(2, reward_value=float(i)))
    assert live.num_transitions == min(pushes, live.capacity)
    reopened.load_from_serialized(live.serialize(), lineage=None)
    assert_exact_state(live.serialize(), reopened.serialize())

    rng = random.getstate()
    try:
        for i in range(pushes, pushes + 14, 2):
            before = random.getstate()
            expected = live.sample_batch(request, lineage=None)
            random.setstate(before)
            actual = reopened.sample_batch(request, lineage=None)
            assert_exact_state(asdict(expected), asdict(actual))
            for buffer in (live, reopened):
                buffer.store_episode(make_episode(2, reward_value=float(i)))
            assert_exact_state(live.serialize(), reopened.serialize())
    finally:
        random.setstate(rng)


class TestSequentialReplayBufferClearAPI:
    """Test clear() method for sequential buffer."""

    def test_clear_resets_episodes(self):
        """clear() should remove all episodes."""
        buffer = SequentialReplayBuffer(capacity=100, device=torch.device("cpu"))

        buffer.store_episode(make_episode(5))  # CRIT-07: Use single rewards field
        buffer.store_episode(make_episode(7))

        assert len(buffer) == 2
        assert buffer.num_transitions == 12

        buffer.clear()

        assert len(buffer) == 0
        assert buffer.num_transitions == 0
        assert len(buffer.episodes) == 0

    def test_clear_idempotence(self):
        """Calling clear() multiple times should be safe."""
        buffer = SequentialReplayBuffer(capacity=100, device=torch.device("cpu"))

        # Clear empty buffer
        buffer.clear()
        assert len(buffer) == 0

        # Add episodes and clear
        buffer.store_episode(make_episode(5))  # CRIT-07: Use single rewards field
        buffer.clear()

        # Clear again
        buffer.clear()
        assert len(buffer) == 0
        assert buffer.num_transitions == 0

    def test_buffer_works_after_clear(self):
        """Buffer should work normally after clear()."""
        buffer = SequentialReplayBuffer(capacity=100, device=torch.device("cpu"))

        # Fill buffer
        buffer.store_episode(make_episode(10))  # CRIT-07: Use single rewards field
        buffer.clear()

        # Should be able to store episodes again
        buffer.store_episode(make_episode(5))  # CRIT-07: Use single rewards field
        assert len(buffer) == 1
        assert buffer.num_transitions == 5

        # Should be able to sample
        batch = buffer.sample_sequences(batch_size=1, seq_len=3, lineage=None)
        assert batch["observations"].shape == (1, 3, 2)


class TestCompactSequentialReplayCheckpointABI:
    def test_l1_episode_observations_use_compact_width_and_float32(self):
        buffer = SequentialReplayBuffer(capacity=10, device=torch.device("cpu"))
        episode = make_episode(3)
        episode["observations"] = torch.zeros((3, 115), dtype=torch.float32)
        episode["next_observations"] = torch.ones((3, 115), dtype=torch.float32)

        buffer.store_episode(episode)

        assert buffer.episodes[0]["observations"].shape == (3, 115)
        assert buffer.episodes[0]["next_observations"].shape == (3, 115)
        assert buffer.episodes[0]["observations"].dtype is torch.float32
        assert buffer.episodes[0]["next_observations"].dtype is torch.float32

    def test_serialized_legacy_transport_has_exact_version_kind_and_keys(self):
        state = SequentialReplayBuffer(capacity=10, device=torch.device("cpu")).serialize()

        assert state["format_version"] == 6
        assert state["replay_kind"] == "sequential"
        assert set(state) == {"replay_kind", "format_version", "capacity", "num_transitions", "episodes"}

    def test_serialized_current_state_has_exact_version_kind_and_keys(self):
        state = qualified_buffer(10).serialize()
        assert state["format_version"] == SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION
        assert state["replay_kind"] == "sequential"
        assert set(state) == {
            "replay_kind",
            "format_version",
            "capacity",
            "num_transitions",
            "episodes",
            "action_dim",
            "legality_mode",
            "reward_layout",
            "replay_options",
            "next_episode_id",
            "next_transition_id",
        }
        assert state["action_dim"] == 8 and state["legality_mode"] == "unconstrained"
        assert state["num_transitions"] == state["next_episode_id"] == state["next_transition_id"] == 0

    @pytest.mark.parametrize("invalid_version", (5.0, 6.0, 7.0, 10.0, 11.0, True))
    def test_format_version_requires_an_exact_integer(self, invalid_version: object):
        buffer = SequentialReplayBuffer(capacity=10, device=torch.device("cpu"))
        state = buffer.serialize()
        state["format_version"] = invalid_version

        with pytest.raises(
            ValueError,
            match=(
                f"current format_version {SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION} or "
                f"{SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}"
            ),
        ):
            buffer.load_from_serialized(state, lineage=None)

    def test_structural_validation_does_not_materialize_episode_tensors(self, monkeypatch):
        buffer = SequentialReplayBuffer(capacity=10, device=torch.device("cpu"))
        buffer.store_episode(make_episode(3))
        state = buffer.serialize()
        prepare_calls = 0
        original_prepare = buffer._prepare_serialized

        def counted_prepare(*args, **kwargs):
            nonlocal prepare_calls
            prepare_calls += 1
            return original_prepare(*args, **kwargs)

        monkeypatch.setattr(buffer, "_prepare_serialized", counted_prepare)
        with pytest.raises(ValueError, match="format_version"):
            buffer.validate_serialized(state, expected_obs_dim=2)

        assert prepare_calls == 0

    def test_loader_refuses_non_mapping_payload(self):
        replay = SequentialReplayBuffer(capacity=4, device=torch.device("cpu"))

        with pytest.raises(ValueError, match="payload must be a mapping"):
            replay.load_from_serialized(None, lineage=None)

    def test_unsupported_version4_refuses_without_mutation(self):
        buffer = SequentialReplayBuffer(capacity=10, device=torch.device("cpu"))
        buffer.store_episode(make_episode(3))
        before = buffer.serialize()
        previous = dict(before)
        previous["format_version"] = 4

        previous_input = copy.deepcopy(previous)
        with pytest.raises(
            ValueError,
            match=(
                f"current format_version {SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION} or "
                f"{SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}; got 4"
            ),
        ):
            buffer.load_from_serialized(previous, lineage=None)

        assert_exact_state(previous_input, previous)
        after = buffer.serialize()
        assert before.keys() == after.keys()
        assert before["num_transitions"] == after["num_transitions"]
        assert len(before["episodes"]) == len(after["episodes"])
        for field in before["episodes"][0]:
            expected = before["episodes"][0][field]
            actual = after["episodes"][0][field]
            if expected is None:
                assert actual is None
            else:
                assert torch.equal(expected, actual)

    @pytest.mark.parametrize(
        ("mutation", "message"),
        (
            pytest.param(lambda state: state.__setitem__("replay_kind", "standard"), "replay_kind", id="wrong-kind"),
            pytest.param(lambda state: state.__setitem__("unknown", 1), "key set", id="unknown-key"),
            pytest.param(lambda state: state.pop("episodes"), "key set", id="missing-key"),
            pytest.param(lambda state: state.__setitem__("capacity", 11), "capacity", id="capacity"),
            pytest.param(
                lambda state: state["replay_options"].update(sampling_mode="successive_without_replacement"),
                "extra_forbidden",
                id="uniform-with-per-sampling",
            ),
            pytest.param(
                lambda state: state["replay_options"].update(priority_reduction="max_abs"),
                "extra_forbidden",
                id="uniform-with-per-reduction",
            ),
            pytest.param(
                lambda state: state.__setitem__("format_version", SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION),
                "key set",
                id="mixed-prioritized12",
            ),
        ),
    )
    def test_current_state_refuses_wrong_kind_keys_or_capacity(self, mutation, message):
        target = qualified_buffer(10)
        target.store_episode(make_episode(3))
        before = target.serialize()
        state = copy.deepcopy(before)
        mutation(state)
        input_before = copy.deepcopy(state)
        with pytest.raises(ValueError, match=message):
            target.load_from_serialized(state, lineage=None)
        assert_exact_state(input_before, state)
        assert_exact_state(before, target.serialize())

    @pytest.mark.parametrize(
        ("field", "replacement", "message"),
        (
            pytest.param("observations", lambda tensor: tensor.to(torch.float64), "observations.*dtype", id="observation-dtype"),
            pytest.param("actions", lambda tensor: tensor.to(torch.int32), "actions.*dtype", id="action-dtype"),
            pytest.param("dones", lambda tensor: tensor.to(torch.float32), "dones.*dtype", id="done-dtype"),
            pytest.param("next_observations", lambda tensor: tensor[:, :-1], "next_observations.*shape", id="next-shape"),
        ),
    )
    def test_current_state_refuses_invalid_episode_tensor_contract(self, field, replacement, message):
        source = qualified_buffer(10)
        source.store_episode(make_episode(3))
        before = source.serialize()
        state = source.serialize()
        state["episodes"][0][field] = replacement(state["episodes"][0][field])
        input_before = copy.deepcopy(state)
        with pytest.raises(ValueError, match=message):
            source.load_from_serialized(state, lineage=None)
        assert_exact_state(input_before, state)
        assert_exact_state(before, source.serialize())


class TestSequentialReplayBufferStatsAPI:
    """Test stats() method for sequential buffer."""

    def test_stats_empty_buffer(self):
        """stats() should work on empty buffer."""
        buffer = SequentialReplayBuffer(capacity=100, device=torch.device("cpu"))

        stats = buffer.stats()

        assert stats["size"] == 0  # num_transitions
        assert stats["capacity"] == 100
        assert stats["occupancy_ratio"] == 0.0
        assert stats["memory_bytes"] == 0
        assert stats["device"] == "cpu"
        assert stats["num_episodes"] == 0
        assert stats["num_transitions"] == 0

    def test_stats_with_episodes(self):
        """stats() should report episode and transition counts."""
        buffer = SequentialReplayBuffer(capacity=100, device=torch.device("cpu"))

        buffer.store_episode(make_episode(5))  # CRIT-07: Use single rewards field
        buffer.store_episode(make_episode(7))
        buffer.store_episode(make_episode(3))

        stats = buffer.stats()

        assert stats["size"] == 15  # total transitions
        assert stats["capacity"] == 100
        assert stats["occupancy_ratio"] == 0.15
        assert stats["num_episodes"] == 3
        assert stats["num_transitions"] == 15
        assert stats["memory_bytes"] > 0

    def test_stats_memory_calculation(self):
        """stats() should calculate memory across all episodes."""
        buffer = SequentialReplayBuffer(capacity=100, device=torch.device("cpu"))

        # Empty buffer
        assert buffer.stats()["memory_bytes"] == 0

        # Add one episode (length 5, obs_dim=2)
        buffer.store_episode(make_episode(5))  # CRIT-07: Use single rewards field

        stats = buffer.stats()

        # CRIT-07: Each episode has: observations [5,2], actions [5], rewards [5], dones [5]
        # (single rewards field instead of split extrinsic/intrinsic)
        # plus next_observations [5,2]
        expected_bytes = (
            5 * 2 * 4  # observations (float32)
            + 5 * 8  # actions (int64)
            + 5 * 4  # rewards (float32) - CRIT-07: Single field
            + 5 * 1  # dones (bool)
            + 5 * 2 * 4  # next_observations (float32)
        )

        assert stats["memory_bytes"] == expected_bytes

    def test_stats_after_clear(self):
        """stats() should show empty buffer after clear()."""
        buffer = SequentialReplayBuffer(capacity=100, device=torch.device("cpu"))

        buffer.store_episode(make_episode(10))  # CRIT-07: Use single rewards field
        buffer.clear()

        stats = buffer.stats()

        assert stats["size"] == 0
        assert stats["num_episodes"] == 0
        assert stats["num_transitions"] == 0
        assert stats["occupancy_ratio"] == 0.0
        assert stats["memory_bytes"] == 0


def test_fixed_full_warmup_counts_only_sampleable_transitions():
    """Episodes shorter than the window are retained but never sampled; they must not satisfy warmup."""
    from townlet.training.replay_contract import SequentialReplayRequest

    buffer = qualified_buffer(64)
    request = SequentialReplayRequest(1, 6, 4, buffer.replay_options)
    for _ in range(5):
        buffer.store_episode(make_episode(2))
    reading = buffer.readiness(request)
    assert (reading.ready, reading.reason, reading.retained_transitions, reading.sampleable_units) == (False, "window_unavailable", 10, 0)
    buffer.store_episode(make_episode(4))
    reading = buffer.readiness(request)
    assert (reading.ready, reading.reason, reading.retained_transitions, reading.sampleable_units) == (False, "warmup", 14, 1)
    buffer.store_episode(make_episode(4))
    assert buffer.readiness(request).ready
