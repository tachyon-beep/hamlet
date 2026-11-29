"""Consolidated tests for replay buffer implementations.

This file consolidates tests from:
- test_replay_buffer.py (standard replay buffer for DQN)
- test_sequential_replay_buffer.py (sequential buffer for LSTM)
- test_sequential_replay_buffer_masking.py (post-terminal masking)

Coverage:
- ReplayBuffer: Circular buffer, random sampling, DAC-composed rewards
- SequentialReplayBuffer: Episode storage, sequence sampling, temporal continuity
- Post-terminal masking: Validity masks for recurrent training

CRIT-07: Updated to use RewardTensor DTO for explicit reward composition semantics.
"""

import re

import pytest
import torch

from townlet.training.replay_buffer import ReplayBuffer
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer
from townlet.training.state import RewardTensor

CPU = torch.device("cpu")


def _make_reward_tensor(rewards: torch.Tensor) -> RewardTensor:
    """Helper to create RewardTensor from reward values (DAC-composed totals)."""
    return RewardTensor.from_dac(total=rewards)


# =============================================================================
# STANDARD REPLAY BUFFER (Feed-forward DQN)
# =============================================================================


class TestReplayBufferInitialization:
    """Test replay buffer initialization and lazy storage allocation."""

    def test_initialization(self):
        """Buffer should initialize with correct capacity and empty storage."""
        buffer = ReplayBuffer(capacity=1000, device=CPU)

        assert buffer.capacity == 1000
        assert buffer.position == 0
        assert buffer.size == 0
        assert len(buffer) == 0

        # Storage should be None until first push (lazy initialization)
        assert buffer.observations is None
        assert buffer.actions is None
        assert buffer.rewards is None  # CRIT-07: Single rewards field
        assert buffer.next_observations is None
        assert buffer.dones is None

    def test_custom_capacity(self):
        """Buffer should accept custom capacity."""
        buffer = ReplayBuffer(capacity=500, device=CPU)
        assert buffer.capacity == 500

    def test_device_specification(self):
        """Buffer should accept device specification."""
        cpu_buffer = ReplayBuffer(capacity=100, device=CPU)
        assert cpu_buffer.device == CPU

        # CUDA buffer (only test if CUDA available)
        if torch.cuda.is_available():
            cuda_buffer = ReplayBuffer(capacity=100, device=torch.device("cuda"))
            assert cuda_buffer.device.type == "cuda"


class TestReplayBufferStorage:
    """Test storing transitions in the replay buffer."""

    @pytest.fixture
    def buffer(self):
        """Create small buffer for testing."""
        return ReplayBuffer(capacity=10, device=CPU)

    def test_single_transition_push(self, buffer):
        """Buffer should store single transition correctly."""
        obs = torch.randn(1, 5)  # batch=1, obs_dim=5
        actions = torch.tensor([2])
        rewards = _make_reward_tensor(torch.tensor([1.0]))  # CRIT-07: RewardTensor
        next_obs = torch.randn(1, 5)
        dones = torch.tensor([False])

        buffer.push(obs, actions, rewards, next_obs, dones)

        assert len(buffer) == 1
        assert buffer.position == 1
        assert buffer.size == 1

        # Storage should now be initialized
        assert buffer.observations is not None
        assert buffer.observations.shape == (10, 5)  # capacity × obs_dim

    def test_batch_push(self, buffer):
        """Buffer should store batch of transitions correctly."""
        batch_size = 4
        obs = torch.randn(batch_size, 5)
        actions = torch.randint(0, 6, (batch_size,))
        rewards = _make_reward_tensor(torch.randn(batch_size))  # CRIT-07: RewardTensor
        next_obs = torch.randn(batch_size, 5)
        dones = torch.rand(batch_size) > 0.5

        buffer.push(obs, actions, rewards, next_obs, dones)

        assert len(buffer) == 4
        assert buffer.position == 4
        assert buffer.size == 4

    def test_lazy_storage_initialization(self, buffer):
        """Storage tensors should be initialized on first push, not construction."""
        # Before first push
        assert buffer.observations is None

        obs = torch.randn(2, 8)  # batch=2, obs_dim=8
        actions = torch.tensor([0, 1])
        rewards = _make_reward_tensor(torch.tensor([1.0, 2.0]))  # CRIT-07: RewardTensor
        next_obs = torch.randn(2, 8)
        dones = torch.tensor([False, True])

        buffer.push(obs, actions, rewards, next_obs, dones)

        # After first push
        assert buffer.observations is not None
        assert buffer.observations.shape == (10, 8)  # capacity × obs_dim (inferred)
        assert buffer.actions.shape == (10,)
        assert buffer.rewards.shape == (10,)  # CRIT-07: Single rewards field
        assert buffer.next_observations.shape == (10, 8)
        assert buffer.dones.shape == (10,)

    def test_stored_data_integrity(self, buffer):
        """Stored data should match input data."""
        obs = torch.tensor([[1.0, 2.0, 3.0]])
        actions = torch.tensor([2])
        reward_value = torch.tensor([10.0])
        rewards = _make_reward_tensor(reward_value)  # CRIT-07: RewardTensor
        next_obs = torch.tensor([[4.0, 5.0, 6.0]])
        dones = torch.tensor([True])

        buffer.push(obs, actions, rewards, next_obs, dones)

        # Verify stored data
        assert torch.allclose(buffer.observations[0], obs[0])
        assert buffer.actions[0] == actions[0]
        assert buffer.rewards[0] == reward_value[0]  # CRIT-07: Single rewards field
        assert torch.allclose(buffer.next_observations[0], next_obs[0])
        assert buffer.dones[0] == dones[0]


class TestReplayBufferCircularLogic:
    """Test circular buffer (FIFO) behavior when buffer fills up."""

    @pytest.fixture
    def small_buffer(self):
        """Create tiny buffer to test wraparound quickly."""
        return ReplayBuffer(capacity=5, device=CPU)

    def test_fill_to_capacity(self, small_buffer):
        """Buffer should accept transitions up to capacity."""
        for i in range(5):
            obs = torch.tensor([[float(i)]])
            actions = torch.tensor([i])
            rewards = _make_reward_tensor(torch.tensor([float(i)]))  # CRIT-07: RewardTensor
            next_obs = torch.tensor([[float(i + 1)]])
            dones = torch.tensor([False])

            small_buffer.push(obs, actions, rewards, next_obs, dones)

        assert len(small_buffer) == 5
        # HIGH-04: Position now uses modulo to prevent unbounded growth
        assert small_buffer.position == 0  # Wraps back to 0 after 5 pushes (capacity=5)
        assert small_buffer.size == 5

    def test_fifo_eviction_when_full(self, small_buffer):
        """Old transitions should be evicted (FIFO) when buffer is full."""
        # Fill buffer with 5 transitions (values 0-4)
        for i in range(5):
            obs = torch.tensor([[float(i)]])
            actions = torch.tensor([i])
            rewards = _make_reward_tensor(torch.tensor([float(i)]))  # CRIT-07: RewardTensor
            next_obs = torch.tensor([[float(i + 1)]])
            dones = torch.tensor([False])
            small_buffer.push(obs, actions, rewards, next_obs, dones)

        # Verify first transition (value 0) is at position 0
        assert small_buffer.observations[0, 0] == 0.0
        assert small_buffer.actions[0] == 0

        # Add one more transition (value 5) - should overwrite position 0
        obs = torch.tensor([[5.0]])
        actions = torch.tensor([5])
        rewards = _make_reward_tensor(torch.tensor([5.0]))  # CRIT-07: RewardTensor
        next_obs = torch.tensor([[6.0]])
        dones = torch.tensor([True])
        small_buffer.push(obs, actions, rewards, next_obs, dones)

        # Size should stay at capacity
        assert len(small_buffer) == 5
        # HIGH-04: Position now uses modulo (0-4 cycle), so after 6 pushes: position = 6 % 5 = 1
        assert small_buffer.position == 1
        assert small_buffer.size == 5

        # Position 0 should now have value 5 (overwritten)
        assert small_buffer.observations[0, 0] == 5.0
        assert small_buffer.actions[0] == 5
        assert small_buffer.dones[0]

    def test_wraparound_multiple_times(self, small_buffer):
        """Buffer should handle multiple wraparounds correctly."""
        # Add 15 transitions (3× capacity)
        for i in range(15):
            obs = torch.tensor([[float(i)]])
            actions = torch.tensor([i % 6])  # Actions wrap
            rewards = _make_reward_tensor(torch.tensor([float(i)]))  # CRIT-07: RewardTensor
            next_obs = torch.tensor([[float(i + 1)]])
            dones = torch.tensor([i % 7 == 0])  # Some dones
            small_buffer.push(obs, actions, rewards, next_obs, dones)

        # Size should be capped at capacity
        assert len(small_buffer) == 5
        assert small_buffer.size == 5

        # HIGH-04: Position uses modulo, so after 15 pushes: 15 % 5 = 0
        assert small_buffer.position == 0

        # Buffer should contain last 5 transitions (10-14)
        expected_values = [10.0, 11.0, 12.0, 13.0, 14.0]
        for i, expected in enumerate(expected_values):
            assert small_buffer.observations[i, 0] == expected


class TestReplayBufferSampling:
    """Test random sampling from replay buffer."""

    @pytest.fixture
    def filled_buffer(self):
        """Create buffer with 20 transitions."""
        buffer = ReplayBuffer(capacity=100, device=CPU)

        for i in range(20):
            obs = torch.tensor([[float(i), float(i * 2)]])
            actions = torch.tensor([i % 6])
            # CRIT-07: Store pre-composed total reward (simulating DAC output)
            rewards = _make_reward_tensor(torch.tensor([float(i)]))
            next_obs = torch.tensor([[float(i + 1), float((i + 1) * 2)]])
            dones = torch.tensor([i == 19])  # Last one is done
            buffer.push(obs, actions, rewards, next_obs, dones)

        return buffer

    def test_sample_basic(self, filled_buffer):
        """Should sample correct batch size with correct shapes."""
        batch = filled_buffer.sample(batch_size=8, lineage=None)

        assert "observations" in batch
        assert "actions" in batch
        assert "rewards" in batch
        assert "next_observations" in batch
        assert "dones" in batch
        assert "mask" in batch

        assert batch["observations"].shape == (8, 2)  # batch × obs_dim
        assert batch["actions"].shape == (8,)
        assert batch["rewards"].shape == (8,)
        assert batch["next_observations"].shape == (8, 2)
        assert batch["dones"].shape == (8,)
        assert batch["mask"].shape == (8,)
        assert batch["mask"].dtype == torch.bool
        assert torch.all(batch["mask"]), "Feed-forward mask should be all True"

    def test_sample_insufficient_data_raises_error(self):
        """Should raise error if buffer has fewer transitions than batch_size."""
        buffer = ReplayBuffer(capacity=100, device=CPU)

        # Add only 3 transitions
        for i in range(3):
            obs = torch.tensor([[float(i)]])
            actions = torch.tensor([i])
            rewards = _make_reward_tensor(torch.tensor([1.0]))  # CRIT-07: RewardTensor
            next_obs = torch.tensor([[float(i + 1)]])
            dones = torch.tensor([False])
            buffer.push(obs, actions, rewards, next_obs, dones)

        # Try to sample batch of 5
        with pytest.raises(ValueError, match="Buffer size.*<.*batch_size"):
            buffer.sample(batch_size=5, lineage=None)

    def test_rewards_returned_as_stored(self, filled_buffer):
        """CRIT-07/MED-13: Rewards should be returned as stored (DAC-composed totals).

        Rewards are pre-composed by DAC before storage.
        """
        batch = filled_buffer.sample(batch_size=5, lineage=None)

        # Rewards should be in stored range (0-19 from fixture)
        for reward in batch["rewards"]:
            assert 0.0 <= reward <= 19.0

    def test_rewards_precomposed_by_dac(self, filled_buffer):
        """CRIT-07/MED-13: Rewards are pre-composed by DAC before storage."""
        # Sample multiple times - rewards should always be in stored range
        batch_0 = filled_buffer.sample(batch_size=10, lineage=None)
        batch_1 = filled_buffer.sample(batch_size=10, lineage=None)

        # Both should be in same range (0-19 from fixture)
        # Since rewards are pre-composed by DAC
        assert batch_0["rewards"].min() >= 0.0
        assert batch_0["rewards"].max() <= 19.0
        assert batch_1["rewards"].min() >= 0.0
        assert batch_1["rewards"].max() <= 19.0

    def test_sample_returns_different_batches(self, filled_buffer):
        """Multiple samples should return different batches (randomness)."""
        batch1 = filled_buffer.sample(batch_size=5, lineage=None)
        batch2 = filled_buffer.sample(batch_size=5, lineage=None)

        # With 20 transitions sampling 5, unlikely to get identical batches
        assert not torch.equal(batch1["observations"], batch2["observations"])
        assert torch.all(batch1["mask"])
        assert torch.all(batch2["mask"])

    def test_sample_full_buffer(self, filled_buffer):
        """Should be able to sample entire buffer (uses permutation)."""
        batch = filled_buffer.sample(batch_size=20, lineage=None)

        assert batch["observations"].shape == (20, 2)
        assert batch["actions"].shape == (20,)
        assert batch["mask"].shape == (20,)
        assert torch.all(batch["mask"])

        # When sampling full buffer, should get permutation (no duplicates)
        obs_first_column = batch["observations"][:, 0].sort()[0]
        expected = torch.arange(20, dtype=torch.float32)
        assert torch.allclose(obs_first_column, expected)


class TestReplayBufferDeviceHandling:
    """Test device placement for CPU/CUDA."""

    def test_cpu_buffer_storage(self):
        """CPU buffer should store tensors on CPU."""
        buffer = ReplayBuffer(capacity=10, device=torch.device("cpu"))

        obs = torch.randn(2, 3)
        actions = torch.tensor([0, 1])
        rewards = _make_reward_tensor(torch.tensor([1.0, 2.0]))  # CRIT-07: RewardTensor
        next_obs = torch.randn(2, 3)
        dones = torch.tensor([False, True])

        buffer.push(obs, actions, rewards, next_obs, dones)

        assert buffer.observations.device.type == "cpu"
        assert buffer.actions.device.type == "cpu"

    def test_moves_tensors_to_device(self):
        """Buffer should move input tensors to its device."""
        buffer = ReplayBuffer(capacity=10, device=torch.device("cpu"))

        # Create tensors on CPU
        obs = torch.randn(1, 3)
        actions = torch.tensor([0])
        rewards = _make_reward_tensor(torch.tensor([1.0]))  # CRIT-07: RewardTensor
        next_obs = torch.randn(1, 3)
        dones = torch.tensor([False])

        buffer.push(obs, actions, rewards, next_obs, dones)

        # Verify stored on correct device
        assert buffer.observations.device == buffer.device

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_buffer_storage(self):
        """CUDA buffer should store tensors on GPU."""
        buffer = ReplayBuffer(capacity=10, device=torch.device("cuda"))

        obs = torch.randn(2, 3)
        actions = torch.tensor([0, 1])
        rewards = _make_reward_tensor(torch.tensor([1.0, 2.0]))  # CRIT-07: RewardTensor
        next_obs = torch.randn(2, 3)
        dones = torch.tensor([False, True])

        buffer.push(obs, actions, rewards, next_obs, dones)

        assert buffer.observations.device.type == "cuda"
        assert buffer.actions.device.type == "cuda"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_sampling(self):
        """Sampling from CUDA buffer should return CUDA tensors."""
        buffer = ReplayBuffer(capacity=10, device=torch.device("cuda"))

        # Add transitions
        for i in range(5):
            obs = torch.tensor([[float(i)]])
            actions = torch.tensor([i])
            rewards = _make_reward_tensor(torch.tensor([float(i)]))  # CRIT-07: RewardTensor
            next_obs = torch.tensor([[float(i + 1)]])
            dones = torch.tensor([False])
            buffer.push(obs, actions, rewards, next_obs, dones)

        batch = buffer.sample(batch_size=3, lineage=None)

        assert batch["observations"].device.type == "cuda"
        assert batch["actions"].device.type == "cuda"
        assert batch["rewards"].device.type == "cuda"


class TestReplayBufferClearAPI:
    """Test clear() method for resetting buffer state."""

    def test_clear_resets_counters(self):
        """clear() should reset size and position to zero."""
        buffer = ReplayBuffer(capacity=10, device=CPU)

        # Add some transitions
        for i in range(5):
            obs = torch.tensor([[float(i)]])
            rewards = _make_reward_tensor(torch.tensor([1.0]))  # CRIT-07: RewardTensor
            buffer.push(obs, torch.tensor([i]), rewards, torch.tensor([[float(i + 1)]]), torch.tensor([False]))

        assert buffer.size == 5
        # HIGH-04: Position uses modulo (capacity=10), so after 5 pushes: 5 % 10 = 5
        assert buffer.position == 5

        buffer.clear()

        assert buffer.size == 0
        assert buffer.position == 0
        assert len(buffer) == 0

    def test_clear_deallocates_storage(self):
        """clear() should set storage tensors to None to free memory."""
        buffer = ReplayBuffer(capacity=10, device=CPU)

        # Initialize storage
        obs = torch.randn(2, 5)
        rewards = _make_reward_tensor(torch.tensor([1.0, 2.0]))  # CRIT-07: RewardTensor
        buffer.push(obs, torch.tensor([0, 1]), rewards, torch.randn(2, 5), torch.tensor([False, True]))

        assert buffer.observations is not None
        assert buffer.actions is not None

        buffer.clear()

        assert buffer.observations is None
        assert buffer.actions is None
        assert buffer.rewards is None  # CRIT-07: Single rewards field
        assert buffer.next_observations is None
        assert buffer.dones is None

    def test_clear_idempotence(self):
        """Calling clear() multiple times should be safe."""
        buffer = ReplayBuffer(capacity=10, device=CPU)

        # Clear empty buffer
        buffer.clear()
        assert buffer.size == 0

        # Add data and clear
        obs = torch.randn(3, 5)
        rewards = _make_reward_tensor(torch.tensor([1.0, 2.0, 3.0]))  # CRIT-07: RewardTensor
        buffer.push(obs, torch.tensor([0, 1, 2]), rewards, torch.randn(3, 5), torch.tensor([False, False, True]))
        buffer.clear()

        # Clear again (should be safe)
        buffer.clear()
        assert buffer.size == 0
        assert buffer.observations is None

    def test_buffer_works_after_clear(self):
        """Buffer should work normally after clear()."""
        buffer = ReplayBuffer(capacity=10, device=CPU)

        # Fill buffer
        for i in range(5):
            obs = torch.tensor([[float(i)]])
            rewards = _make_reward_tensor(torch.tensor([1.0]))  # CRIT-07: RewardTensor
            buffer.push(obs, torch.tensor([i]), rewards, torch.tensor([[float(i + 1)]]), torch.tensor([False]))

        buffer.clear()

        # Should be able to push again
        obs = torch.randn(2, 3)
        rewards = _make_reward_tensor(torch.tensor([1.0, 2.0]))  # CRIT-07: RewardTensor
        buffer.push(obs, torch.tensor([0, 1]), rewards, torch.randn(2, 3), torch.tensor([False, True]))

        assert buffer.size == 2
        assert buffer.observations is not None
        assert buffer.observations.shape == (10, 3)  # New obs_dim


class TestReplayBufferStatsAPI:
    """Test stats() method for buffer introspection."""

    def test_stats_empty_buffer(self):
        """stats() should work on empty buffer with unallocated storage."""
        buffer = ReplayBuffer(capacity=100, device=torch.device("cpu"))

        stats = buffer.stats()

        assert stats["size"] == 0
        assert stats["capacity"] == 100
        assert stats["occupancy_ratio"] == 0.0
        assert stats["memory_bytes"] == 0
        assert stats["device"] == "cpu"

    def test_stats_partially_filled(self):
        """stats() should report correct values for partially filled buffer."""
        buffer = ReplayBuffer(capacity=100, device=torch.device("cpu"))

        # Add 10 transitions with obs_dim=5
        obs = torch.randn(10, 5)
        rewards = _make_reward_tensor(torch.randn(10))  # CRIT-07: RewardTensor
        buffer.push(obs, torch.randint(0, 6, (10,)), rewards, torch.randn(10, 5), torch.rand(10) > 0.5)

        stats = buffer.stats()

        assert stats["size"] == 10
        assert stats["capacity"] == 100
        assert stats["occupancy_ratio"] == 0.1
        assert stats["memory_bytes"] > 0  # Should have allocated memory
        assert stats["device"] == "cpu"

    def test_stats_full_buffer(self):
        """stats() should show full occupancy when buffer is full."""
        buffer = ReplayBuffer(capacity=10, device=torch.device("cpu"))

        # Fill to capacity
        obs = torch.randn(10, 5)
        rewards = _make_reward_tensor(torch.randn(10))  # CRIT-07: RewardTensor
        buffer.push(obs, torch.randint(0, 6, (10,)), rewards, torch.randn(10, 5), torch.rand(10) > 0.5)

        stats = buffer.stats()

        assert stats["size"] == 10
        assert stats["capacity"] == 10
        assert stats["occupancy_ratio"] == 1.0

    def test_stats_memory_calculation(self):
        """stats() should calculate approximate memory usage."""
        buffer = ReplayBuffer(capacity=10, device=torch.device("cpu"))

        # Empty buffer should report 0 bytes
        assert buffer.stats()["memory_bytes"] == 0

        # Add data (obs_dim=5)
        obs = torch.randn(5, 5)
        rewards = _make_reward_tensor(torch.randn(5))  # CRIT-07: RewardTensor
        buffer.push(obs, torch.randint(0, 6, (5,)), rewards, torch.randn(5, 5), torch.rand(5) > 0.5)

        stats = buffer.stats()

        # Calculate expected memory (all tensors preallocated to capacity)
        # observations: 10*5 floats, actions: 10 longs, etc.
        # Current storage includes total rewards, optional components and explicit presence/legality flags.
        expected_bytes = (
            10 * 5 * 4  # observations (float32)
            + 10 * 8  # actions (int64)
            + 10 * 4  # rewards (float32)
            + 10 * 4  # rewards_extrinsic (float32)
            + 10 * 4  # rewards_intrinsic (float32)
            + 10 * 4  # rewards_shaping (float32)
            + 10 * 5 * 4  # next_observations (float32)
            + 10 * 1  # dones (bool)
            + 10 * 1  # legality_recorded (bool)
            + 10 * 3 * 1  # component presence (bool)
        )

        assert stats["memory_bytes"] == expected_bytes

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_stats_cuda_device(self):
        """stats() should report correct device string for CUDA buffers."""
        buffer = ReplayBuffer(capacity=10, device=torch.device("cuda"))

        obs = torch.randn(5, 3)
        rewards = _make_reward_tensor(torch.randn(5))  # CRIT-07: RewardTensor
        buffer.push(obs, torch.randint(0, 6, (5,)), rewards, torch.randn(5, 3), torch.rand(5) > 0.5)

        stats = buffer.stats()

        assert "cuda" in stats["device"]

    def test_stats_after_clear(self):
        """stats() should show empty buffer after clear()."""
        buffer = ReplayBuffer(capacity=10, device=torch.device("cpu"))

        # Fill buffer
        obs = torch.randn(5, 3)
        rewards = _make_reward_tensor(torch.randn(5))  # CRIT-07: RewardTensor
        buffer.push(obs, torch.randint(0, 6, (5,)), rewards, torch.randn(5, 3), torch.rand(5) > 0.5)

        buffer.clear()
        stats = buffer.stats()

        assert stats["size"] == 0
        assert stats["occupancy_ratio"] == 0.0
        assert stats["memory_bytes"] == 0


class TestReplayBufferValidation:
    """Test input validation for replay buffer (CRIT-01)."""

    def test_batch_size_exceeds_capacity_raises_error(self):
        """CRIT-01: batch_size > capacity should raise ValueError to prevent corruption."""
        buffer = ReplayBuffer(capacity=5, device=CPU)

        # Try to push batch larger than capacity
        batch_size = 7
        obs = torch.randn(batch_size, 3)
        actions = torch.randint(0, 4, (batch_size,))
        rewards = _make_reward_tensor(torch.randn(batch_size))  # CRIT-07: RewardTensor
        next_obs = torch.randn(batch_size, 3)
        dones = torch.rand(batch_size) > 0.5

        with pytest.raises(ValueError, match="batch_size.*exceeds buffer capacity"):
            buffer.push(obs, actions, rewards, next_obs, dones)

    def test_batch_size_equals_capacity_is_allowed(self):
        """Batch size equal to capacity should work (fills buffer exactly)."""
        buffer = ReplayBuffer(capacity=5, device=CPU)

        batch_size = 5
        obs = torch.randn(batch_size, 3)
        actions = torch.randint(0, 4, (batch_size,))
        rewards = _make_reward_tensor(torch.randn(batch_size))  # CRIT-07: RewardTensor
        next_obs = torch.randn(batch_size, 3)
        dones = torch.rand(batch_size) > 0.5

        # Should not raise
        buffer.push(obs, actions, rewards, next_obs, dones)

        assert len(buffer) == 5
        assert buffer.size == 5


class TestReplayBufferSerialization:
    """Test serialization and deserialization (CRIT-02)."""

    def test_serialize_without_wraparound(self):
        """Serialization should work correctly when buffer hasn't wrapped."""
        buffer = ReplayBuffer(capacity=10, device=CPU)

        # Add 5 transitions (no wraparound)
        for i in range(5):
            obs = torch.tensor([[float(i)]])
            rewards = _make_reward_tensor(torch.tensor([float(i)]))  # CRIT-07: RewardTensor
            buffer.push(obs, torch.tensor([i]), rewards, torch.tensor([[float(i + 1)]]), torch.tensor([i == 4]))

        state = buffer.serialize()

        assert state["size"] == 5
        assert state["position"] == 5
        assert state["capacity"] == 10
        assert state["format_version"] == 5
        assert state["observations"].shape == (5, 1)
        assert state["action_dim"] is None
        assert state["legality_mode"] == "unconstrained"
        assert state["historical_archives"] == []
        assert state["next_action_masks"] is None
        assert torch.equal(state["legality_recorded"], torch.zeros(5, dtype=torch.bool))
        for component in ("rewards_extrinsic", "rewards_intrinsic", "rewards_shaping"):
            assert state[component] is None
            assert torch.equal(state[f"{component}_present"], torch.zeros(5, dtype=torch.bool))

        # Check temporal order (should be 0, 1, 2, 3, 4)
        for i in range(5):
            assert state["observations"][i, 0] == float(i)

    def test_serialize_after_wraparound_preserves_temporal_order(self):
        """CRIT-02: Serialization after wraparound should maintain temporal order."""
        buffer = ReplayBuffer(capacity=5, device=CPU)

        # Fill buffer and wrap around (add 8 transitions to capacity-5 buffer)
        # This means buffer will have: [5, 6, 7, 3, 4] at indices [0,1,2,3,4]
        # Temporal order should be: 3, 4, 5, 6, 7 (oldest to newest)
        for i in range(8):
            obs = torch.tensor([[float(i)]])
            rewards = _make_reward_tensor(torch.tensor([float(i)]))  # CRIT-07: RewardTensor
            buffer.push(obs, torch.tensor([i % 4]), rewards, torch.tensor([[float(i + 1)]]), torch.tensor([False]))

        # HIGH-04: Position uses modulo, so after 8 pushes: 8 % 5 = 3
        assert buffer.position == 3
        assert buffer.size == 5

        state = buffer.serialize()

        # After serialization, data should be in temporal order (oldest first)
        assert state["size"] == 5
        assert state["position"] == 0  # Canonical full-buffer cursor is in range.

        # Expected temporal order: 3, 4, 5, 6, 7
        expected = [3.0, 4.0, 5.0, 6.0, 7.0]
        for i, expected_val in enumerate(expected):
            assert state["observations"][i, 0] == expected_val, f"Index {i}: expected {expected_val}, got {state['observations'][i, 0]}"

    def test_serialize_deserialize_roundtrip_with_wraparound(self):
        """Serialization and deserialization should preserve data after wraparound."""
        buffer1 = ReplayBuffer(capacity=5, device=CPU)

        # Fill and wrap
        for i in range(8):
            obs = torch.tensor([[float(i), float(i * 2)]])
            rewards = _make_reward_tensor(torch.tensor([float(i)]))  # CRIT-07: RewardTensor
            buffer1.push(obs, torch.tensor([i % 4]), rewards, torch.tensor([[float(i + 1), float((i + 1) * 2)]]), torch.tensor([i == 7]))

        state = buffer1.serialize()

        # Create new buffer and restore
        buffer2 = ReplayBuffer(capacity=5, device=CPU)
        buffer2.load_from_serialized(state, lineage=None)

        assert buffer2.size == 5
        assert buffer2.position == 0

        # Sample from restored buffer should work
        batch = buffer2.sample(batch_size=3, lineage=None)
        assert batch["observations"].shape == (3, 2)

    def test_serialize_empty_buffer(self):
        """Serialization should handle empty buffer."""
        buffer = ReplayBuffer(capacity=10, device=CPU)

        state = buffer.serialize()

        assert state["size"] == 0
        assert state["position"] == 0
        assert state["format_version"] == 5
        assert state["observations"] is None
        assert state["action_dim"] is None
        assert state["legality_mode"] == "unconstrained"
        assert state["historical_archives"] == []
        assert state["next_action_masks"] is None
        assert state["legality_recorded"] is None
        for component in ("rewards_extrinsic", "rewards_intrinsic", "rewards_shaping"):
            assert state[f"{component}_present"] is None

    def test_load_from_serialized_empty(self):
        """Loading empty serialized state should work."""
        buffer = ReplayBuffer(capacity=10, device=CPU)

        # Add some data first
        obs = torch.randn(3, 4)
        rewards = _make_reward_tensor(torch.randn(3))  # CRIT-07: RewardTensor
        buffer.push(obs, torch.randint(0, 4, (3,)), rewards, torch.randn(3, 4), torch.rand(3) > 0.5)

        empty_state = ReplayBuffer(capacity=10, device=CPU).serialize()

        buffer.load_from_serialized(empty_state, lineage=None)

        assert buffer.size == 0
        assert buffer.position == 0

    def test_load_format_version_3_rejected(self):
        """load_from_serialized rejects the unsupported format-3 artifact."""
        buffer = ReplayBuffer(capacity=10, device=CPU)

        previous_state = {
            "size": 5,
            "position": 5,
            "capacity": 10,
            "format_version": 3,
            "observations": torch.randn(5, 3),
            "actions": torch.randint(0, 4, (5,)),
            "rewards_extrinsic": torch.randn(5),
            "rewards_intrinsic": torch.randn(5),
            "next_observations": torch.randn(5, 3),
            "dones": torch.rand(5) > 0.5,
        }

        with pytest.raises(ValueError, match=r"^Cannot load replay buffer checkpoint with format_version 3$"):
            buffer.load_from_serialized(previous_state, lineage=None)


class TestCompactReplayCheckpointABI:
    """The compact observation cut is an exact, one-way replay artifact ABI."""

    def test_l1_observation_pair_uses_exact_float32_shape_and_bytes(self):
        buffer = ReplayBuffer(capacity=100_000, device=CPU)
        observations = torch.zeros((1, 115), dtype=torch.float32)
        buffer.push(
            observations,
            torch.zeros(1, dtype=torch.long),
            _make_reward_tensor(torch.zeros(1, dtype=torch.float32)),
            observations.clone(),
            torch.zeros(1, dtype=torch.bool),
        )

        assert buffer.observations is not None
        assert buffer.next_observations is not None
        assert buffer.observations.dtype is torch.float32
        assert buffer.next_observations.dtype is torch.float32
        assert buffer.observations.shape == (100_000, 115)
        assert buffer.next_observations.shape == (100_000, 115)
        pair = (buffer.observations, buffer.next_observations)
        assert sum(tensor.numel() * tensor.element_size() for tensor in pair) == 92_000_000
        assert sum(tensor.untyped_storage().nbytes() for tensor in pair) == 92_000_000

    def test_serialized_state_has_exact_current_version_kind_and_keys(self):
        state = ReplayBuffer(capacity=10, device=CPU).serialize()

        assert state["format_version"] == 5
        assert state["replay_kind"] == "standard"
        assert set(state) == {
            "replay_kind",
            "format_version",
            "capacity",
            "size",
            "position",
            "observations",
            "actions",
            "rewards",
            "rewards_extrinsic",
            "rewards_intrinsic",
            "rewards_shaping",
            "next_observations",
            "dones",
            "action_dim",
            "legality_mode",
            "historical_archives",
            "next_action_masks",
            "legality_recorded",
            "rewards_extrinsic_present",
            "rewards_intrinsic_present",
            "rewards_shaping_present",
        }

    @pytest.mark.parametrize("invalid_version", (5.0, True))
    def test_format_version_requires_an_exact_integer(self, invalid_version: object):
        buffer = ReplayBuffer(capacity=10, device=CPU)
        state = buffer.serialize()
        state["format_version"] = invalid_version

        message = re.escape(f"Cannot load replay buffer checkpoint with format_version {invalid_version!r}")
        with pytest.raises(ValueError, match=f"^{message}$"):
            buffer.load_from_serialized(state, lineage=None)

    def test_structural_validation_does_not_materialize_restore_storage(self, monkeypatch):
        buffer = ReplayBuffer(capacity=10, device=CPU)
        observations = torch.zeros((1, 3), dtype=torch.float32)
        buffer.push(
            observations,
            torch.zeros(1, dtype=torch.long),
            _make_reward_tensor(torch.zeros(1, dtype=torch.float32)),
            observations.clone(),
            torch.zeros(1, dtype=torch.bool),
        )
        state = buffer.serialize()
        prepare_calls = 0
        original_prepare = buffer._prepare_serialized

        def counted_prepare(*args, **kwargs):
            nonlocal prepare_calls
            prepare_calls += 1
            return original_prepare(*args, **kwargs)

        monkeypatch.setattr(buffer, "_prepare_serialized", counted_prepare)
        buffer.validate_serialized(state, expected_obs_dim=3)

        assert prepare_calls == 0

    def test_loader_refuses_non_mapping_payload(self):
        replay = ReplayBuffer(capacity=4, device=CPU)

        with pytest.raises(ValueError, match="payload must be a mapping"):
            replay.load_from_serialized(None, lineage=None)

    def test_unsupported_format_version_3_refuses_without_mutation(self):
        buffer = ReplayBuffer(capacity=10, device=CPU)
        observations = torch.ones((1, 3), dtype=torch.float32)
        buffer.push(
            observations,
            torch.zeros(1, dtype=torch.long),
            _make_reward_tensor(torch.ones(1, dtype=torch.float32)),
            observations + 1,
            torch.zeros(1, dtype=torch.bool),
        )
        before = buffer.serialize()
        previous = dict(before)
        previous["format_version"] = 3

        with pytest.raises(ValueError, match=r"^Cannot load replay buffer checkpoint with format_version 3$"):
            buffer.load_from_serialized(previous, lineage=None)

        after = buffer.serialize()
        assert before.keys() == after.keys()
        for key in before:
            if isinstance(before[key], torch.Tensor):
                assert torch.equal(before[key], after[key])
            else:
                assert before[key] == after[key]

    @pytest.mark.parametrize(
        ("mutation", "message"),
        (
            pytest.param(lambda state: state.__setitem__("replay_kind", "prioritized"), "replay_kind", id="wrong-kind"),
            pytest.param(lambda state: state.__setitem__("unknown", 1), "key set", id="unknown-key"),
            pytest.param(lambda state: state.pop("actions"), "key set", id="missing-key"),
        ),
    )
    def test_current_state_refuses_wrong_kind_or_key_set(self, mutation, message):
        state = ReplayBuffer(capacity=10, device=CPU).serialize()
        mutation(state)

        with pytest.raises(ValueError, match=message):
            ReplayBuffer(capacity=10, device=CPU).load_from_serialized(state, lineage=None)

    @pytest.mark.parametrize(
        ("field", "replacement", "message"),
        (
            pytest.param("observations", lambda tensor: tensor.to(torch.float64), "observations.*dtype", id="observation-dtype"),
            pytest.param("actions", lambda tensor: tensor.to(torch.int32), "actions.*dtype", id="action-dtype"),
            pytest.param("dones", lambda tensor: tensor.to(torch.float32), "dones.*dtype", id="done-dtype"),
            pytest.param("next_observations", lambda tensor: tensor[:, :-1], "next_observations.*shape", id="next-shape"),
        ),
    )
    def test_current_state_refuses_invalid_tensor_contract(self, field, replacement, message):
        source = ReplayBuffer(capacity=10, device=CPU)
        observations = torch.ones((2, 3), dtype=torch.float32)
        source.push(
            observations,
            torch.zeros(2, dtype=torch.long),
            _make_reward_tensor(torch.ones(2, dtype=torch.float32)),
            observations + 1,
            torch.zeros(2, dtype=torch.bool),
        )
        state = source.serialize()
        state[field] = replacement(state[field])

        with pytest.raises(ValueError, match=message):
            ReplayBuffer(capacity=10, device=CPU).load_from_serialized(state, lineage=None)


class TestReplayBufferEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_capacity_buffer(self):
        """Buffer with capacity=1 should work correctly."""
        buffer = ReplayBuffer(capacity=1, device=CPU)

        # Add first transition
        obs1 = torch.tensor([[1.0]])
        rewards1 = _make_reward_tensor(torch.tensor([1.0]))  # CRIT-07: RewardTensor
        buffer.push(obs1, torch.tensor([0]), rewards1, torch.tensor([[2.0]]), torch.tensor([False]))

        assert len(buffer) == 1

        # Add second transition (should overwrite first)
        obs2 = torch.tensor([[3.0]])
        rewards2 = _make_reward_tensor(torch.tensor([2.0]))  # CRIT-07: RewardTensor
        buffer.push(obs2, torch.tensor([1]), rewards2, torch.tensor([[4.0]]), torch.tensor([True]))

        assert len(buffer) == 1
        assert buffer.observations[0, 0] == 3.0

    def test_empty_buffer_length(self):
        """Empty buffer should have length 0."""
        buffer = ReplayBuffer(capacity=10, device=CPU)
        assert len(buffer) == 0

    def test_large_batch_push(self):
        """Buffer should handle large batches correctly."""
        buffer = ReplayBuffer(capacity=1000, device=CPU)

        batch_size = 256
        obs = torch.randn(batch_size, 10)
        actions = torch.randint(0, 6, (batch_size,))
        rewards = _make_reward_tensor(torch.randn(batch_size))  # CRIT-07: RewardTensor
        next_obs = torch.randn(batch_size, 10)
        dones = torch.rand(batch_size) > 0.9

        buffer.push(obs, actions, rewards, next_obs, dones)

        assert len(buffer) == 256
        # HIGH-04: Position uses modulo (capacity=1000), so 256 % 1000 = 256 (no wraparound yet)
        assert buffer.position == 256

    def test_different_observation_dimensions(self):
        """Buffer should infer observation dimension from first push."""
        buffer = ReplayBuffer(capacity=10, device=CPU)

        # First push with obs_dim=7
        obs = torch.randn(2, 7)
        actions = torch.tensor([0, 1])
        rewards = _make_reward_tensor(torch.tensor([1.0, 2.0]))  # CRIT-07: RewardTensor
        next_obs = torch.randn(2, 7)
        dones = torch.tensor([False, True])

        buffer.push(obs, actions, rewards, next_obs, dones)

        assert buffer.observations.shape == (10, 7)
        assert buffer.next_observations.shape == (10, 7)


# =============================================================================
# SEQUENTIAL REPLAY BUFFER (LSTM training)
# =============================================================================


class TestSequentialReplayBufferInitialization:
    """Test sequential buffer initialization and configuration."""

    def test_initialization(self):
        """Buffer should initialize with correct capacity and device."""
        buffer = SequentialReplayBuffer(capacity=1000, device=torch.device("cpu"))

        assert buffer.capacity == 1000
        assert buffer.device.type == "cpu"
        assert len(buffer) == 0

    def test_custom_capacity(self):
        """Buffer should support custom capacity."""
        buffer = SequentialReplayBuffer(capacity=500, device=torch.device("cpu"))
        assert buffer.capacity == 500

    def test_device_specification(self):
        """Buffer should support both CPU and CUDA devices."""
        cpu_buffer = SequentialReplayBuffer(capacity=100, device=torch.device("cpu"))
        assert cpu_buffer.device.type == "cpu"

        if torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
            cuda_buffer = SequentialReplayBuffer(capacity=100, device=device)
            assert cuda_buffer.device == device


class TestEpisodeStorage:
    """Test storing complete episodes."""

    def test_store_single_episode(self):
        """Buffer should store a complete episode."""
        buffer = SequentialReplayBuffer(capacity=1000, device=torch.device("cpu"))

        # Create a short episode (5 steps)
        episode = {
            "observations": torch.randn(5, 10),  # [seq_len, obs_dim]
            "next_observations": torch.randn(5, 10),
            "actions": torch.randint(0, 4, (5,)),  # [seq_len]
            "rewards": torch.randn(5),  # [seq_len]
            "dones": torch.tensor([False, False, False, False, True]),  # [seq_len]
        }

        buffer.store_episode(episode)

        assert len(buffer) == 1  # One episode stored
        assert buffer.num_transitions == 5  # 5 transitions total

    def test_store_multiple_episodes(self):
        """Buffer should store multiple episodes."""
        buffer = SequentialReplayBuffer(capacity=1000, device=torch.device("cpu"))

        # Store 3 episodes of different lengths
        for length in [5, 10, 7]:
            episode = {
                "observations": torch.randn(length, 10),
                "next_observations": torch.randn(length, 10),
                "actions": torch.randint(0, 4, (length,)),
                "rewards": torch.randn(length),
                "dones": torch.zeros(length, dtype=torch.bool),
            }
            episode["dones"][-1] = True  # Mark last as done
            buffer.store_episode(episode)

        assert len(buffer) == 3
        assert buffer.num_transitions == 5 + 10 + 7

    def test_episode_validation(self):
        """Buffer should validate episode structure."""
        buffer = SequentialReplayBuffer(capacity=1000, device=torch.device("cpu"))

        # Missing required keys should raise error
        with pytest.raises(ValueError, match="Missing required keys"):
            buffer.store_episode({"observations": torch.randn(5, 10)})

        # Mismatched lengths should raise error
        with pytest.raises(ValueError, match="length mismatch"):
            buffer.store_episode(
                {
                    "observations": torch.randn(5, 10),
                    "next_observations": torch.randn(5, 10),
                    "actions": torch.randint(0, 4, (3,)),  # Wrong length
                    "rewards": torch.randn(5),
                    "dones": torch.zeros(5, dtype=torch.bool),
                }
            )


class TestSequentialCircularBufferLogic:
    """Test FIFO eviction when sequential buffer is full."""

    def test_capacity_enforcement(self):
        """Buffer should not exceed capacity."""
        buffer = SequentialReplayBuffer(capacity=100, device=torch.device("cpu"))

        # Store episodes until we exceed capacity
        for _ in range(30):  # 30 episodes * 5 transitions = 150 transitions
            episode = {
                "observations": torch.randn(5, 10),
                "next_observations": torch.randn(5, 10),
                "actions": torch.randint(0, 4, (5,)),
                "rewards": torch.randn(5),
                "dones": torch.zeros(5, dtype=torch.bool),
            }
            episode["dones"][-1] = True
            buffer.store_episode(episode)

        # Buffer should evict oldest episodes to stay at capacity
        assert buffer.num_transitions <= 100

    def test_fifo_eviction(self):
        """Oldest episodes should be evicted first."""
        buffer = SequentialReplayBuffer(capacity=20, device=torch.device("cpu"))

        # Store episodes with unique reward values to track them
        for reward_val in [1.0, 2.0, 3.0, 4.0, 5.0]:
            episode = {
                "observations": torch.randn(5, 10),
                "next_observations": torch.randn(5, 10),
                "actions": torch.randint(0, 4, (5,)),
                "rewards": torch.full((5,), reward_val),  # Unique marker
                "dones": torch.zeros(5, dtype=torch.bool),
            }
            episode["dones"][-1] = True
            buffer.store_episode(episode)

        # Buffer capacity is 20, stored 25 (5 episodes * 5 steps)
        # First episode (reward=1.0) should be evicted
        assert len(buffer) == 4  # Only 4 episodes remain
        assert buffer.num_transitions == 20


class TestSequenceSampling:
    """Test sampling sequences for LSTM training."""

    def test_sample_single_sequence(self):
        """Buffer should return a single sequence of specified length."""
        buffer = SequentialReplayBuffer(capacity=1000, device=torch.device("cpu"))

        # Store one long episode
        episode = {
            "observations": torch.randn(20, 10),
            "next_observations": torch.randn(20, 10),
            "actions": torch.randint(0, 4, (20,)),
            "rewards": torch.randn(20),
            "dones": torch.zeros(20, dtype=torch.bool),
        }
        episode["dones"][-1] = True
        buffer.store_episode(episode)

        # Sample a sequence of length 5
        batch = buffer.sample_sequences(batch_size=1, seq_len=5, lineage=None)

        assert "observations" in batch
        assert batch["observations"].shape == (1, 5, 10)  # [batch, seq_len, obs_dim]
        assert batch["actions"].shape == (1, 5)  # [batch, seq_len]
        assert batch["rewards"].shape == (1, 5)  # [batch, seq_len]
        assert batch["dones"].shape == (1, 5)  # [batch, seq_len]

    def test_sample_batch_of_sequences(self):
        """Buffer should return multiple sequences."""
        buffer = SequentialReplayBuffer(capacity=1000, device=torch.device("cpu"))

        # Store multiple episodes
        for _ in range(5):
            episode = {
                "observations": torch.randn(20, 10),
                "next_observations": torch.randn(20, 10),
                "actions": torch.randint(0, 4, (20,)),
                "rewards": torch.randn(20),
                "dones": torch.zeros(20, dtype=torch.bool),
            }
            episode["dones"][-1] = True
            buffer.store_episode(episode)

        # Sample batch of 4 sequences, each length 8
        batch = buffer.sample_sequences(batch_size=4, seq_len=8, lineage=None)

        assert batch["observations"].shape == (4, 8, 10)
        assert batch["actions"].shape == (4, 8)
        assert batch["rewards"].shape == (4, 8)
        assert batch["dones"].shape == (4, 8)

    def test_temporal_continuity(self):
        """Sampled sequences should be temporally continuous."""
        buffer = SequentialReplayBuffer(capacity=1000, device=torch.device("cpu"))

        # Store episode with sequential observations
        obs_seq = torch.arange(20).unsqueeze(-1).float()  # [20, 1] with values 0-19
        episode = {
            "observations": obs_seq,
            "next_observations": obs_seq,
            "actions": torch.zeros(20, dtype=torch.long),
            "rewards": torch.zeros(20),
            "dones": torch.zeros(20, dtype=torch.bool),
        }
        episode["dones"][-1] = True
        buffer.store_episode(episode)

        # Sample a sequence
        torch.manual_seed(42)  # For reproducibility
        batch = buffer.sample_sequences(batch_size=1, seq_len=5, lineage=None)

        # Observations should be consecutive (e.g., [3, 4, 5, 6, 7])
        obs_values = batch["observations"][0, :, 0]  # Get the sequence
        for i in range(len(obs_values) - 1):
            assert obs_values[i + 1] == obs_values[i] + 1, "Sequence not continuous!"

    def test_insufficient_data_raises_error(self):
        """Sampling should fail if not enough data."""
        buffer = SequentialReplayBuffer(capacity=1000, device=torch.device("cpu"))

        # Try to sample before storing any episodes
        with pytest.raises(ValueError, match="Cannot sample"):
            buffer.sample_sequences(batch_size=1, seq_len=5, lineage=None)

        # Store short episode
        episode = {
            "observations": torch.randn(3, 10),
            "next_observations": torch.randn(3, 10),
            "actions": torch.randint(0, 4, (3,)),
            "rewards": torch.randn(3),
            "dones": torch.zeros(3, dtype=torch.bool),
        }
        episode["dones"][-1] = True
        buffer.store_episode(episode)

        # Try to sample longer sequence than available
        with pytest.raises(ValueError, match="Cannot sample"):
            buffer.sample_sequences(batch_size=1, seq_len=5, lineage=None)


class TestEpisodeBoundaryHandling:
    """Test that sequences don't cross episode boundaries."""

    def test_sequences_dont_cross_episodes(self):
        """Sampled sequences should not span multiple episodes."""
        buffer = SequentialReplayBuffer(capacity=1000, device=torch.device("cpu"))

        # Store two episodes with distinct patterns
        episode1 = {
            "observations": torch.ones(10, 10),  # All ones
            "next_observations": torch.ones(10, 10),
            "actions": torch.zeros(10, dtype=torch.long),
            "rewards": torch.zeros(10),
            "dones": torch.zeros(10, dtype=torch.bool),
        }
        episode1["dones"][-1] = True

        episode2 = {
            "observations": torch.full((10, 10), 2.0),  # All twos
            "next_observations": torch.full((10, 10), 2.0),
            "actions": torch.zeros(10, dtype=torch.long),
            "rewards": torch.zeros(10),
            "dones": torch.zeros(10, dtype=torch.bool),
        }
        episode2["dones"][-1] = True

        buffer.store_episode(episode1)
        buffer.store_episode(episode2)

        # Sample many sequences to test boundary handling
        for _ in range(20):
            batch = buffer.sample_sequences(batch_size=1, seq_len=5, lineage=None)
            obs = batch["observations"][0, :, 0]  # [seq_len]

            # All observations should be same value (all 1s or all 2s, never mixed)
            unique_values = obs.unique()
            assert len(unique_values) == 1, f"Sequence crossed episode boundary! Values: {obs}"


class TestSequentialDeviceHandling:
    """Test device management for stored tensors."""

    def test_cpu_storage(self):
        """Buffer should store and return CPU tensors."""
        buffer = SequentialReplayBuffer(capacity=100, device=torch.device("cpu"))

        episode = {
            "observations": torch.randn(5, 10),
            "next_observations": torch.randn(5, 10),
            "actions": torch.randint(0, 4, (5,)),
            "rewards": torch.randn(5),
            "dones": torch.zeros(5, dtype=torch.bool),
        }
        episode["dones"][-1] = True
        buffer.store_episode(episode)

        batch = buffer.sample_sequences(batch_size=1, seq_len=3, lineage=None)
        assert batch["observations"].device.type == "cpu"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_storage(self):
        """Buffer should support CUDA tensors."""
        device = torch.device("cuda", torch.cuda.current_device())
        buffer = SequentialReplayBuffer(capacity=100, device=device)

        episode = {
            "observations": torch.randn(5, 10, device=device),
            "next_observations": torch.randn(5, 10, device=device),
            "actions": torch.randint(0, 4, (5,), device=device),
            "rewards": torch.randn(5, device=device),
            "dones": torch.zeros(5, dtype=torch.bool, device=device),
        }
        episode["dones"][-1] = True
        buffer.store_episode(episode)

        batch = buffer.sample_sequences(batch_size=1, seq_len=3, lineage=None)
        assert batch["observations"].device == device


class TestSequentialRewardSupport:
    """CRIT-07: Test support for DAC-composed rewards (single rewards field)."""

    def test_store_rewards(self):
        """Buffer should store episodes with single rewards field."""
        buffer = SequentialReplayBuffer(capacity=1000, device=torch.device("cpu"))

        episode = {
            "observations": torch.randn(5, 10),
            "next_observations": torch.randn(5, 10),
            "actions": torch.randint(0, 4, (5,)),
            "rewards": torch.randn(5),  # CRIT-07: Single rewards field (DAC-composed)
            "dones": torch.zeros(5, dtype=torch.bool),
        }
        episode["dones"][-1] = True
        buffer.store_episode(episode)

        assert len(buffer) == 1

    def test_sample_returns_stored_rewards(self):
        """CRIT-07: Buffer should return rewards as stored (DAC-composed totals)."""
        buffer = SequentialReplayBuffer(capacity=1000, device=torch.device("cpu"))

        # Store episode with known rewards
        reward_values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        episode = {
            "observations": torch.randn(10, 10),
            "next_observations": torch.randn(10, 10),
            "actions": torch.randint(0, 4, (10,)),
            "rewards": reward_values,  # CRIT-07: Single rewards field
            "dones": torch.zeros(10, dtype=torch.bool),
        }
        episode["dones"][-1] = True
        buffer.store_episode(episode)

        # MED-13: Sample without intrinsic_weight (parameter removed)
        batch = buffer.sample_sequences(batch_size=1, seq_len=5, lineage=None)

        # Rewards should be in stored range
        assert "rewards" in batch
        assert batch["rewards"].min() >= 1.0
        assert batch["rewards"].max() <= 10.0

    def test_rewards_precomposed_by_dac_sequential(self):
        """CRIT-07/MED-13: Sequential buffer stores DAC-composed rewards."""
        buffer = SequentialReplayBuffer(capacity=1000, device=torch.device("cpu"))

        reward_values = torch.full((10,), 5.0)  # All 5.0
        episode = {
            "observations": torch.randn(10, 10),
            "next_observations": torch.randn(10, 10),
            "actions": torch.randint(0, 4, (10,)),
            "rewards": reward_values,  # CRIT-07: DAC-composed totals
            "dones": torch.zeros(10, dtype=torch.bool),
        }
        episode["dones"][-1] = True
        buffer.store_episode(episode)

        # Sample with different weights - should return same rewards
        batch_0 = buffer.sample_sequences(batch_size=1, seq_len=5, lineage=None)
        batch_1 = buffer.sample_sequences(batch_size=1, seq_len=5, lineage=None)

        # Both should have rewards = 5.0 (weights ignored)
        assert torch.allclose(batch_0["rewards"], torch.full((1, 5), 5.0))
        assert torch.allclose(batch_1["rewards"], torch.full((1, 5), 5.0))


# =============================================================================
# POST-TERMINAL MASKING (Recurrent networks)
# =============================================================================


class TestPostTerminalMasking:
    """Test that sampled sequences include validity masks."""

    @pytest.fixture
    def buffer(self, cpu_device):
        """Empty sequential replay buffer on CPU for deterministic tests."""
        return SequentialReplayBuffer(capacity=10000, device=cpu_device)

    def test_sample_returns_mask(self, buffer, cpu_device, basic_env):
        """Sample should return a mask field."""
        # Store episode with terminal in middle
        episode = {
            "observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
            "next_observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
            "actions": torch.randint(0, 6, (10,), device=cpu_device),
            "rewards": torch.randn(10, device=cpu_device),  # CRIT-07: Single rewards field
            "dones": torch.tensor([False] * 5 + [True] + [False] * 4, device=cpu_device),
        }
        buffer.store_episode(episode)

        batch = buffer.sample_sequences(batch_size=2, seq_len=5, lineage=None)

        assert "mask" in batch, "Sample should return mask field"
        assert batch["mask"].shape == (2, 5), f"Mask shape should be [batch, seq_len], got {batch['mask'].shape}"
        assert batch["mask"].dtype == torch.bool, f"Mask should be bool, got {batch['mask'].dtype}"

    def test_mask_all_true_when_no_terminal(self, buffer, cpu_device, basic_env):
        """Mask should be all True when sequence has no terminal."""
        # Episode with no terminal
        episode = {
            "observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
            "next_observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
            "actions": torch.randint(0, 6, (10,), device=cpu_device),
            "rewards": torch.randn(10, device=cpu_device),  # CRIT-07: Single rewards field
            "dones": torch.zeros(10, dtype=torch.bool, device=cpu_device),
        }
        buffer.store_episode(episode)

        batch = buffer.sample_sequences(batch_size=4, seq_len=5, lineage=None)

        # All masks should be True (no terminals)
        assert torch.all(batch["mask"]), "Mask should be all True when no terminal in sequence"

    def test_mask_false_after_terminal(self, buffer, cpu_device, basic_env):
        """Mask should be False after terminal state."""
        # Episode: terminal at index 3
        episode = {
            "observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
            "next_observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
            "actions": torch.randint(0, 6, (10,), device=cpu_device),
            "rewards": torch.randn(10, device=cpu_device),  # CRIT-07: Single rewards field
            "dones": torch.tensor([False, False, False, True, False, False, False, False, False, False], device=cpu_device),
        }
        buffer.store_episode(episode)

        # Sample sequence starting at index 0 (length 7)
        # Should have terminal at index 3
        batch = buffer.sample_sequences(batch_size=1, seq_len=7, lineage=None)

        mask = batch["mask"][0]  # First (only) sequence
        dones = batch["dones"][0]

        # Find terminal in sampled sequence
        if torch.any(dones):
            terminal_idx = torch.where(dones)[0][0].item()

            # Mask should be True up to and including terminal
            assert torch.all(mask[: terminal_idx + 1]), f"Mask should be True before terminal at {terminal_idx}"

            # Mask should be False after terminal
            if terminal_idx < len(mask) - 1:
                assert torch.all(~mask[terminal_idx + 1 :]), f"Mask should be False after terminal at {terminal_idx}"

    def test_mask_includes_terminal_timestep(self, buffer, cpu_device, basic_env):
        """Mask should include the terminal timestep itself (True at terminal)."""
        # Episode with terminal at index 2
        episode = {
            "observations": torch.randn(5, basic_env.observation_dim, device=cpu_device),
            "next_observations": torch.randn(5, basic_env.observation_dim, device=cpu_device),
            "actions": torch.randint(0, 6, (5,), device=cpu_device),
            "rewards": torch.randn(5, device=cpu_device),  # CRIT-07: Single rewards field
            "dones": torch.tensor([False, False, True, False, False], device=cpu_device),
        }
        buffer.store_episode(episode)

        # Sample full episode
        batch = buffer.sample_sequences(batch_size=1, seq_len=5, lineage=None)

        mask = batch["mask"][0]
        dones = batch["dones"][0]

        terminal_idx = torch.where(dones)[0][0].item()

        # Terminal timestep itself should be valid (True)
        assert mask[terminal_idx], f"Mask should be True at terminal timestep {terminal_idx}"

        # Only timesteps AFTER terminal should be False
        assert torch.all(~mask[terminal_idx + 1 :]), "Only timesteps after terminal should be False"

    def test_mask_with_multiple_sequences(self, buffer, cpu_device, basic_env):
        """Each sequence in batch should have its own mask based on its terminal."""
        # Store multiple episodes with different terminal positions
        # CRIT-07: Use single rewards field instead of split extrinsic/intrinsic
        episodes = [
            {  # Terminal at index 2
                "observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
                "next_observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
                "actions": torch.randint(0, 6, (10,), device=cpu_device),
                "rewards": torch.randn(10, device=cpu_device),
                "dones": torch.tensor([False, False, True] + [False] * 7, device=cpu_device),
            },
            {  # Terminal at index 5
                "observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
                "next_observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
                "actions": torch.randint(0, 6, (10,), device=cpu_device),
                "rewards": torch.randn(10, device=cpu_device),
                "dones": torch.tensor([False] * 5 + [True] + [False] * 4, device=cpu_device),
            },
            {  # No terminal
                "observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
                "next_observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
                "actions": torch.randint(0, 6, (10,), device=cpu_device),
                "rewards": torch.randn(10, device=cpu_device),
                "dones": torch.zeros(10, dtype=torch.bool, device=cpu_device),
            },
        ]

        for ep in episodes:
            buffer.store_episode(ep)

        # Sample batch
        batch = buffer.sample_sequences(batch_size=8, seq_len=6, lineage=None)

        # Check each sequence has valid mask
        for i in range(8):
            mask = batch["mask"][i]
            dones = batch["dones"][i]

            if torch.any(dones):
                terminal_idx = torch.where(dones)[0][0].item()
                # Should be True up to terminal, False after
                assert torch.all(mask[: terminal_idx + 1]), f"Sequence {i}: mask wrong before terminal"
                if terminal_idx < len(mask) - 1:
                    assert torch.all(~mask[terminal_idx + 1 :]), f"Sequence {i}: mask wrong after terminal"
            else:
                # No terminal -> all True
                assert torch.all(mask), f"Sequence {i}: should be all True (no terminal)"

    def test_mask_shape_matches_batch(self, buffer, cpu_device, basic_env):
        """Mask shape should match [batch_size, seq_len]."""
        episode = {
            "observations": torch.randn(20, basic_env.observation_dim, device=cpu_device),
            "next_observations": torch.randn(20, basic_env.observation_dim, device=cpu_device),
            "actions": torch.randint(0, 6, (20,), device=cpu_device),
            "rewards": torch.randn(20, device=cpu_device),  # CRIT-07: Single rewards field
            "dones": torch.zeros(20, dtype=torch.bool, device=cpu_device),
        }
        buffer.store_episode(episode)

        batch = buffer.sample_sequences(batch_size=16, seq_len=10, lineage=None)

        assert batch["mask"].shape == (16, 10), f"Mask shape should be [16, 10], got {batch['mask'].shape}"

    def test_mask_works_with_dac_composed_rewards(self, buffer, cpu_device, basic_env):
        """CRIT-07: Mask should work with DAC-composed rewards (single rewards field)."""
        episode = {
            "observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
            "next_observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
            "actions": torch.randint(0, 6, (10,), device=cpu_device),
            "rewards": torch.randn(10, device=cpu_device),  # CRIT-07: DAC-composed total
            "dones": torch.tensor([False] * 4 + [True] + [False] * 5, device=cpu_device),
        }
        buffer.store_episode(episode)

        batch = buffer.sample_sequences(batch_size=2, seq_len=8, lineage=None)

        assert "mask" in batch, "Should have mask with DAC-composed rewards"
        assert batch["mask"].dtype == torch.bool, "Mask should be bool"


class TestMaskIntegrationWithLoss:
    """Test that mask can be used correctly in loss computation."""

    @pytest.fixture
    def buffer(self, cpu_device):
        """Empty sequential replay buffer on CPU for deterministic tests."""
        return SequentialReplayBuffer(capacity=10000, device=cpu_device)

    def test_mask_sum_counts_valid_timesteps(self, buffer, cpu_device, basic_env):
        """Mask sum should equal number of valid timesteps."""
        # Episode with terminal at index 3 (4 valid timesteps: 0,1,2,3)
        episode = {
            "observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
            "next_observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
            "actions": torch.randint(0, 6, (10,), device=cpu_device),
            "rewards": torch.randn(10, device=cpu_device),  # CRIT-07: Single rewards field
            "dones": torch.tensor([False, False, False, True] + [False] * 6, device=cpu_device),
        }
        buffer.store_episode(episode)

        # Sample sequence of length 10 starting at 0
        batch = buffer.sample_sequences(batch_size=1, seq_len=10, lineage=None)

        mask = batch["mask"][0]
        valid_count = mask.sum().item()

        # Should have 4 valid timesteps (0,1,2,3 - including terminal)
        assert valid_count == 4, f"Expected 4 valid timesteps, got {valid_count}"

    def test_masked_loss_example(self, buffer, cpu_device, basic_env):
        """Demonstrate masked loss computation pattern."""
        episode = {
            "observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
            "next_observations": torch.randn(10, basic_env.observation_dim, device=cpu_device),
            "actions": torch.randint(0, 6, (10,), device=cpu_device),
            "rewards": torch.randn(10, device=cpu_device),  # CRIT-07: Single rewards field
            "dones": torch.tensor([False] * 5 + [True] + [False] * 4, device=cpu_device),
        }
        buffer.store_episode(episode)

        batch = buffer.sample_sequences(batch_size=2, seq_len=8, lineage=None)

        # Simulate loss computation
        fake_losses = torch.randn(2, 8, device=cpu_device)  # [batch, seq_len]
        mask = batch["mask"]

        # Apply mask
        masked_losses = fake_losses * mask.float()
        total_loss = masked_losses.sum() / mask.sum().clamp_min(1)

        # Should be finite
        assert torch.isfinite(total_loss), "Masked loss should be finite"

        # Denominator should equal number of valid timesteps
        assert mask.sum() > 0, "Should have at least some valid timesteps"
