"""Tests for prioritized experience replay buffer."""

import copy
from dataclasses import asdict

import numpy as np
import pytest
import torch

from townlet.training.prioritized_replay_buffer import PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION, PrioritizedReplayBuffer
from townlet.training.replay_contract import FlatReplayRequest, PrioritizedReplayPolicy


def _assert_state_equal(left, right):
    """Compare complete restore state, including owned embedded archives."""
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert left.dtype == right.dtype and np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_state_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for one, two in zip(left, right, strict=True):
            _assert_state_equal(one, two)
    else:
        assert left == right


def _exact_per4_state():
    """Historical wire fixture, independent of the current serializer/key set."""
    return {
        "replay_kind": "prioritized",
        "format_version": 4,
        "capacity": 10,
        "alpha": 0.6,
        "beta": 1.0,
        "beta_initial": 0.4,
        "beta_annealing": True,
        "observations": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        "actions": torch.tensor([0, 1], dtype=torch.int64),
        "rewards": torch.tensor([1.0, 2.0]),
        "next_observations": torch.tensor([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]]),
        "dones": torch.tensor([False, True]),
        "priorities": np.array([2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "max_priority": 3.0,
        "position": 2,
        "size_current": 2,
    }


def test_prioritized_replay_buffer_push():
    """PrioritizedReplayBuffer accepts transitions."""
    buffer = PrioritizedReplayBuffer(
        capacity=100,
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    # Push batch of 1 transition
    obs = torch.randn(1, 10)  # [batch=1, obs_dim=10]
    action = torch.tensor([2])  # [batch=1]
    rewards = torch.tensor([1.0])  # [batch=1]
    next_obs = torch.randn(1, 10)  # [batch=1, obs_dim=10]
    done = torch.tensor([False])  # [batch=1]

    buffer.push(obs, action, rewards, next_obs, done)

    assert buffer.size() == 1


def test_prioritized_replay_buffer_sample():
    """PrioritizedReplayBuffer samples with priorities."""
    buffer = PrioritizedReplayBuffer(
        capacity=100,
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    # Add 50 transitions (batch of 50)
    obs = torch.randn(50, 10)  # [batch=50, obs_dim=10]
    actions = torch.tensor([i % 5 for i in range(50)])  # [batch=50]
    rewards = torch.tensor([float(i) for i in range(50)])  # [batch=50]
    next_obs = torch.randn(50, 10)  # [batch=50, obs_dim=10]
    dones = torch.tensor([i == 49 for i in range(50)])  # [batch=50]
    buffer.push(obs, actions, rewards, next_obs, dones)

    # Sample batch
    batch = buffer.sample(batch_size=16, lineage=None)

    assert batch["observations"].shape == (16, 10)
    assert batch["actions"].shape == (16,)
    assert batch["rewards"].shape == (16,)
    assert batch["next_observations"].shape == (16, 10)
    assert batch["dones"].shape == (16,)
    assert "weights" in batch  # Importance sampling weights
    assert "indices" in batch  # For priority updates


def test_prioritized_replay_buffer_update_priorities():
    """PrioritizedReplayBuffer updates priorities from TD errors."""
    buffer = PrioritizedReplayBuffer(
        capacity=100,
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    # Add transitions (batch of 20)
    obs = torch.randn(20, 10)  # [batch=20, obs_dim=10]
    actions = torch.zeros(20, dtype=torch.long)  # [batch=20]
    rewards = torch.zeros(20)  # [batch=20]
    next_obs = torch.randn(20, 10)  # [batch=20, obs_dim=10]
    dones = torch.zeros(20, dtype=torch.bool)  # [batch=20]
    buffer.push(obs, actions, rewards, next_obs, dones)

    # Sample batch
    batch = buffer.sample(batch_size=10, lineage=None)

    # Update priorities with TD errors
    td_errors = torch.randn(10).abs()  # Absolute TD errors
    buffer.update_priorities(batch["indices"], td_errors)

    # Priorities should be updated (no exception raised)
    assert buffer.size() == 20


def test_prioritized_replay_buffer_beta_annealing():
    """PrioritizedReplayBuffer anneals beta toward 1.0."""
    buffer = PrioritizedReplayBuffer(
        capacity=100,
        alpha=0.6,
        beta=0.4,
        beta_annealing=True,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    initial_beta = buffer.beta
    assert initial_beta == 0.4

    # Anneal beta (would be called during training)
    buffer.anneal_beta(total_steps=10000, current_step=5000)

    # Beta should increase toward 1.0
    assert buffer.beta > initial_beta
    assert buffer.beta <= 1.0


def test_prioritized_replay_buffer_anneal_beta_zero_total_steps():
    """CRIT-03: anneal_beta should not crash when total_steps=0."""
    buffer = PrioritizedReplayBuffer(
        capacity=100,
        alpha=0.6,
        beta=0.5,
        beta_annealing=True,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    initial_beta = buffer.beta

    # Should not raise ZeroDivisionError
    buffer.anneal_beta(total_steps=0, current_step=0)

    # Beta should remain unchanged
    assert buffer.beta == initial_beta


def test_prioritized_replay_buffer_anneal_beta_respects_initial_value():
    """CRIT-04: anneal_beta should use user-provided initial beta, not hardcoded 0.4."""
    # Use non-default initial beta
    buffer = PrioritizedReplayBuffer(
        capacity=100,
        alpha=0.6,
        beta=0.6,  # Custom initial beta (not the default 0.4)
        beta_annealing=True,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    assert buffer.beta_initial == 0.6

    # At step 0, beta should be initial value
    buffer.anneal_beta(total_steps=1000, current_step=0)
    assert buffer.beta == 0.6

    # At halfway, beta should be between initial and 1.0
    buffer.anneal_beta(total_steps=1000, current_step=500)
    expected_beta = 0.6 + (1.0 - 0.6) * 0.5  # 0.8
    assert abs(buffer.beta - expected_beta) < 0.001

    # At end, beta should be 1.0
    buffer.anneal_beta(total_steps=1000, current_step=1000)
    assert buffer.beta == 1.0


def test_prioritized_replay_buffer_anneal_beta_disabled():
    """Beta annealing should not change beta when beta_annealing=False."""
    buffer = PrioritizedReplayBuffer(
        capacity=100,
        alpha=0.6,
        beta=0.5,
        beta_annealing=False,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    initial_beta = buffer.beta

    buffer.anneal_beta(total_steps=1000, current_step=500)

    # Beta should remain unchanged when annealing is disabled
    assert buffer.beta == initial_beta


def test_prioritized_replay_buffer_len():
    """PrioritizedReplayBuffer implements __len__."""
    buffer = PrioritizedReplayBuffer(
        capacity=100,
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    assert len(buffer) == 0

    # Add transitions
    obs = torch.randn(10, 5)
    actions = torch.zeros(10, dtype=torch.long)
    rewards = torch.zeros(10)
    next_obs = torch.randn(10, 5)
    dones = torch.zeros(10, dtype=torch.bool)
    buffer.push(obs, actions, rewards, next_obs, dones)

    assert len(buffer) == 10


def test_prioritized_replay_buffer_serialize():
    """PrioritizedReplayBuffer can be serialized and restored."""
    buffer = PrioritizedReplayBuffer(
        capacity=50,
        alpha=0.7,
        beta=0.5,
        beta_annealing=False,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    # Add transitions
    obs = torch.randn(10, 5)
    actions = torch.tensor([i % 3 for i in range(10)])
    rewards = torch.tensor([float(i) for i in range(10)])
    next_obs = torch.randn(10, 5)
    dones = torch.zeros(10, dtype=torch.bool)
    buffer.push_recorded(obs, actions, rewards, next_obs, dones, torch.ones((10, 3), dtype=torch.bool), collected_stage=0)

    # Serialize a current captured artifact, independently of historical PER4.
    state = buffer.serialize()

    # Verify beta_initial is in serialized state
    assert "beta_initial" in state
    assert state["beta_initial"] == 0.5
    assert state["format_version"] == PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION

    # Create new buffer and restore
    new_buffer = PrioritizedReplayBuffer(
        capacity=50,
        alpha=0.7,
        beta=0.5,
        beta_annealing=False,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )
    new_buffer.load_from_serialized(state, lineage=None)

    # Verify state restored
    assert len(new_buffer) == 10
    assert new_buffer.alpha == 0.7
    assert new_buffer.beta == 0.5
    assert new_buffer.beta_initial == 0.5
    assert new_buffer.capacity == 50
    assert new_buffer.position == buffer.position
    assert new_buffer.max_priority == buffer.max_priority
    _assert_state_equal(new_buffer.serialize(), state)


@pytest.mark.parametrize("pushes", [4, 10, 13], ids=["partial", "aligned", "rotated"])
def test_restore_preserves_future_samples_and_pushes(pushes):
    cpu = torch.device("cpu")
    live = PrioritizedReplayBuffer(
        capacity=5,
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        device=cpu,
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )
    reopened = PrioritizedReplayBuffer(
        capacity=5,
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        device=cpu,
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )
    mode = "successive_without_replacement"
    live.configure_sampling(sampling_mode=mode, rng=np.random.default_rng(7), origin="authored")
    request = FlatReplayRequest(3, 0, PrioritizedReplayPolicy(type="prioritized", sampling_mode=mode))

    def push(buffer, i):
        obs = torch.tensor([[float(i)]])
        buffer.push_recorded(
            obs, torch.tensor([0]), obs[:, 0], obs + 1, torch.tensor([False]), torch.ones((1, 1), dtype=torch.bool), collected_stage=0
        )
        buffer.update_unit_priorities(np.array([i], dtype=np.int64), torch.tensor([float(i + 1)]))

    for i in range(pushes):
        push(live, i)
    reopened.load_from_serialized(live.serialize(), lineage=None)
    assert reopened.position == live.position == pushes % live.capacity
    _assert_state_equal(reopened.serialize(), live.serialize())

    for i in range(pushes, pushes + 7):
        expected = live.sample_batch(request, lineage=None)
        actual = reopened.sample_batch(request, lineage=None)
        _assert_state_equal(asdict(actual), asdict(expected))
        push(live, i)
        push(reopened, i)
        _assert_state_equal(reopened.serialize(), live.serialize())


def test_prioritized_replay_buffer_device_placement():
    """PrioritizedReplayBuffer stores tensors on target device (BUG-06 fix verification)."""
    device = torch.device("cpu")
    buffer = PrioritizedReplayBuffer(
        capacity=100,
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        device=device,
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    # Push transitions
    obs = torch.randn(10, 5)
    actions = torch.zeros(10, dtype=torch.long)
    rewards = torch.ones(10)
    next_obs = torch.randn(10, 5)
    dones = torch.zeros(10, dtype=torch.bool)
    buffer.push(obs, actions, rewards, next_obs, dones)

    # Verify storage tensors are on target device (not lists of CPU tensors)
    assert isinstance(buffer.observations, torch.Tensor), "observations should be tensor, not list"
    assert isinstance(buffer.actions, torch.Tensor), "actions should be tensor, not list"
    assert isinstance(buffer.rewards, torch.Tensor), "rewards should be tensor, not list"
    assert isinstance(buffer.next_observations, torch.Tensor), "next_observations should be tensor, not list"
    assert isinstance(buffer.dones, torch.Tensor), "dones should be tensor, not list"

    assert buffer.observations.device == device
    assert buffer.actions.device == device
    assert buffer.rewards.device == device
    assert buffer.next_observations.device == device
    assert buffer.dones.device == device

    # Verify storage is preallocated with full capacity (contiguous memory)
    assert buffer.observations.shape == (100, 5)
    assert buffer.actions.shape == (100,)
    assert buffer.rewards.shape == (100,)
    assert buffer.next_observations.shape == (100, 5)
    assert buffer.dones.shape == (100,)

    # Verify sampling returns tensors on target device (no device churn)
    batch = buffer.sample(batch_size=5, lineage=None)
    assert batch["observations"].device == device
    assert batch["actions"].device == device
    assert batch["rewards"].device == device
    assert batch["next_observations"].device == device
    assert batch["dones"].device == device


def test_prioritized_replay_buffer_wraparound_indexing():
    """PrioritizedReplayBuffer handles buffer wraparound without IndexError (Issue 1 fix verification)."""
    # Small capacity to trigger wraparound quickly
    buffer = PrioritizedReplayBuffer(
        capacity=10,
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    # Push exactly capacity transitions (fills buffer to position=10, size=10)
    obs = torch.randn(10, 5)
    actions = torch.zeros(10, dtype=torch.long)
    rewards = torch.ones(10)
    next_obs = torch.randn(10, 5)
    dones = torch.zeros(10, dtype=torch.bool)
    buffer.push(obs, actions, rewards, next_obs, dones)

    assert buffer.size() == 10
    assert buffer.position == 0  # Wrapped to 0

    # Push one more batch (triggers wraparound - was IndexError before fix)
    obs2 = torch.randn(5, 5)
    actions2 = torch.zeros(5, dtype=torch.long)
    rewards2 = torch.ones(5)
    next_obs2 = torch.randn(5, 5)
    dones2 = torch.zeros(5, dtype=torch.bool)

    # This should NOT raise IndexError (was bug when position >= capacity)
    buffer.push(obs2, actions2, rewards2, next_obs2, dones2)

    assert buffer.size() == 10  # Still at capacity
    assert buffer.position == 5  # Wrapped: (0 + 5) % 10


def test_prioritized_replay_buffer_sample_size_guard():
    """PrioritizedReplayBuffer raises clear error when batch_size > buffer size (Issue 2 fix verification)."""
    buffer = PrioritizedReplayBuffer(
        capacity=100,
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    # Add only 5 transitions
    obs = torch.randn(5, 10)
    actions = torch.zeros(5, dtype=torch.long)
    rewards = torch.ones(5)
    next_obs = torch.randn(5, 10)
    dones = torch.zeros(5, dtype=torch.bool)
    buffer.push(obs, actions, rewards, next_obs, dones)

    # Try to sample more than available (batch_size=10 > size=5)
    with pytest.raises(ValueError, match=r"Buffer size \(5\) < batch_size \(10\)"):
        buffer.sample(batch_size=10, lineage=None)

    # Should work when batch_size <= size
    batch = buffer.sample(batch_size=5, lineage=None)
    assert batch["observations"].shape == (5, 10)


def test_prioritized_replay_buffer_unsupported_format3_rejected():
    """Unsupported format3 stays refused alongside approved format4 archives."""
    buffer = PrioritizedReplayBuffer(
        capacity=50,
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    previous_state = {
        "format_version": 3,
        "capacity": 50,
        "alpha": 0.6,
        "beta": 0.4,
        "beta_initial": 0.4,
        "beta_annealing": False,
        "observations": None,
        "actions": None,
        "rewards": None,
        "next_observations": None,
        "dones": None,
        "priorities": np.zeros(50, dtype=np.float32),
        "max_priority": 1.0,
        "position": 0,
        "size_current": 0,
    }

    with pytest.raises(ValueError, match=f"current format_version {PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}"):
        buffer.load_from_serialized(previous_state, lineage=None)


def test_prioritized_replay_buffer_future_format_rejected():
    buffer = PrioritizedReplayBuffer(
        capacity=50,
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        device=torch.device("cpu"),
        sampling_mode="successive_without_replacement",
        rng=np.random.default_rng(10),
    )

    with pytest.raises(
        ValueError,
        match=f"current format_version {PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}; got {PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION + 1}",
    ):
        buffer.load_from_serialized({"format_version": PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION + 1}, lineage=None)


class TestCompactPrioritizedReplayCheckpointABI:
    def _buffer(self, *, capacity: int = 10) -> PrioritizedReplayBuffer:
        return PrioritizedReplayBuffer(
            capacity=capacity,
            alpha=0.6,
            beta=0.4,
            beta_annealing=True,
            device=torch.device("cpu"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )

    def test_l1_observation_pair_uses_exact_float32_shape_and_bytes(self):
        buffer = self._buffer(capacity=100_000)
        observations = torch.zeros((1, 115), dtype=torch.float32)
        buffer.push(
            observations,
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.float32),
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

    @pytest.mark.parametrize(
        ("batch_sizes", "expected_ids", "expected_next_id"),
        (
            pytest.param((), [-1] * 10, 0, id="empty"),
            pytest.param((3,), [0, 1, 2] + [-1] * 7, 3, id="partial"),
            pytest.param((3, 9), [10, 11, 2, 3, 4, 5, 6, 7, 8, 9], 12, id="wrapped"),
        ),
    )
    def test_serialized_state_has_exact_current_version_kind_and_keys(self, batch_sizes, expected_ids, expected_next_id):
        buffer = self._buffer()
        for batch_size in batch_sizes:
            observations = torch.zeros((batch_size, 3), dtype=torch.float32)
            buffer.push(
                observations,
                torch.zeros(batch_size, dtype=torch.int64),
                torch.zeros(batch_size, dtype=torch.float32),
                observations.clone(),
                torch.zeros(batch_size, dtype=torch.bool),
            )
        state = buffer.serialize()

        assert type(state["format_version"]) is int and state["format_version"] == PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
        assert state["replay_kind"] == "prioritized"
        assert set(state) == {
            "replay_kind",
            "format_version",
            "capacity",
            "alpha",
            "beta",
            "beta_initial",
            "beta_annealing",
            "observations",
            "actions",
            "rewards",
            "next_observations",
            "dones",
            "priorities",
            "max_priority",
            "position",
            "size_current",
            "action_dim",
            "legality_mode",
            "reward_layout",
            "reward_evidence",
            "next_action_masks",
            "legality_recorded",
            "collected_stage",
            "unit_ids",
            "next_unit_id",
            "sampling_mode",
            "sampling_origin",
            "sampling_objective_unit",
            "sampling_weight_rule",
            "sampling_rng",
        }
        for name, expected in (
            ("sampling_mode", "successive_without_replacement"),
            ("sampling_origin", "authored"),
            ("sampling_objective_unit", "transition"),
            ("sampling_weight_rule", "successive_conditional_residual_v1"),
        ):
            assert type(state[name]) is str and state[name] == expected
        assert type(state["sampling_rng"]) is dict
        assert state["sampling_rng"] == {
            "ownership": "owned_numpy_generator",
            "bit_generator": "PCG64",
            "state": np.random.default_rng(10).bit_generator.state,
        }
        unit_ids = state["unit_ids"]
        assert type(unit_ids) is torch.Tensor and type(state["priorities"]) is torch.Tensor
        assert unit_ids.dtype == torch.int64 and unit_ids.shape == (10,)
        assert unit_ids.tolist() == expected_ids
        assert type(state["next_unit_id"]) is int and state["next_unit_id"] == expected_next_id
        live_ids = unit_ids[: state["size_current"]]
        assert bool((live_ids >= 0).all()) and bool((live_ids < state["next_unit_id"]).all())
        assert len(np.unique(live_ids)) == state["size_current"]
        assert bool((unit_ids[state["size_current"] :] == -1).all())

    @pytest.mark.parametrize("invalid_version", (5.0, 6.0, 7.0, float(PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION), True))
    def test_format_version_requires_an_exact_integer(self, invalid_version: object):
        buffer = self._buffer(capacity=10)
        state = buffer.serialize()
        state["format_version"] = invalid_version
        before = buffer.serialize()
        frozen = copy.deepcopy(state)

        with pytest.raises(ValueError, match=f"current format_version {PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}"):
            buffer.load_from_serialized(state, lineage=None)

        _assert_state_equal(buffer.serialize(), before)
        _assert_state_equal(state, frozen)

    def test_structural_validation_does_not_materialize_restore_storage(self, monkeypatch):
        buffer = self._buffer(capacity=10)
        observations = torch.zeros((1, 3), dtype=torch.float32)
        buffer.push(
            observations,
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.float32),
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

    def test_exact_old4_validation_is_pure_with_genuinely_annealed_beta(self, monkeypatch):
        buffer = self._buffer()
        buffer.anneal_beta(total_steps=10, current_step=10)
        assert buffer.beta_initial == 0.4 and buffer.beta == 1.0
        state = _exact_per4_state()
        frozen = copy.deepcopy(state)
        before = buffer.serialize()
        torch_rng = torch.get_rng_state().clone()
        numpy_rng = np.random.get_state()

        def forbid_materialization(*args, **kwargs):
            raise AssertionError("pure historical validation must not prepare restore storage")

        monkeypatch.setattr(buffer, "_prepare_serialized", forbid_materialization)
        monkeypatch.setattr(buffer, "_materialize_serialized", forbid_materialization)
        with pytest.raises(ValueError, match="format_version"):
            buffer.validate_serialized(state, expected_obs_dim=3)

        _assert_state_equal(buffer.serialize(), before)
        _assert_state_equal(state, frozen)
        assert torch.equal(torch.get_rng_state(), torch_rng)
        _assert_state_equal(np.random.get_state(), numpy_rng)

    @pytest.mark.parametrize("invalid_version", (4.0, True))
    def test_exact_old4_version_requires_an_integer_without_mutation(self, invalid_version):
        buffer = self._buffer()
        state = _exact_per4_state()
        state["format_version"] = invalid_version
        before = buffer.serialize()
        frozen = copy.deepcopy(state)

        with pytest.raises(ValueError, match=f"current format_version {PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}"):
            buffer.validate_serialized(state, expected_obs_dim=3)

        _assert_state_equal(buffer.serialize(), before)
        _assert_state_equal(state, frozen)

    def test_current_captured_roundtrip_keeps_initial_and_annealed_beta(self):
        source = self._buffer()
        observations = torch.tensor([[1.0, 2.0, 3.0]])
        source.push_recorded(
            observations,
            torch.tensor([0]),
            torch.tensor([1.0]),
            observations + 1,
            torch.tensor([False]),
            torch.tensor([[False, True, False]]),
            collected_stage=0,
        )
        source.anneal_beta(total_steps=10, current_step=10)
        state = source.serialize()
        assert state["beta_initial"] == 0.4 and state["beta"] == 1.0
        restored = self._buffer()
        restored.load_from_serialized(state, lineage=None)

        assert restored.beta_initial == 0.4 and restored.beta == 1.0
        assert len(restored) == 1
        _assert_state_equal(restored.serialize(), state)

    def test_loader_refuses_non_mapping_payload(self):
        replay = self._buffer(capacity=4)

        with pytest.raises(ValueError, match="payload must be a mapping"):
            replay.load_from_serialized(None, lineage=None)

    def test_unsupported_format3_refuses_without_mutation(self):
        buffer = self._buffer()
        observations = torch.ones((1, 3), dtype=torch.float32)
        buffer.push(
            observations,
            torch.zeros(1, dtype=torch.long),
            torch.ones(1, dtype=torch.float32),
            observations + 1,
            torch.zeros(1, dtype=torch.bool),
        )
        before = buffer.serialize()
        previous = dict(before)
        previous["format_version"] = 3

        with pytest.raises(ValueError, match=f"current format_version {PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}; got 3"):
            buffer.load_from_serialized(previous, lineage=None)

        _assert_state_equal(before, buffer.serialize())

    @pytest.mark.parametrize(
        ("mutation", "message"),
        (
            pytest.param(lambda state: state.__setitem__("replay_kind", "standard"), "replay_kind", id="wrong-kind"),
            pytest.param(lambda state: state.__setitem__("unknown", 1), "key set", id="unknown-key"),
            pytest.param(lambda state: state.pop("priorities"), "key set", id="missing-key"),
            pytest.param(lambda state: state.__setitem__("capacity", 11), "capacity", id="capacity"),
            pytest.param(lambda state: state.__setitem__("alpha", 0.7), "alpha", id="alpha"),
            pytest.param(lambda state: state.__setitem__("beta_initial", 0.3), "beta_initial", id="beta-initial"),
        ),
    )
    def test_current_state_refuses_wrong_kind_keys_or_configuration(self, mutation, message):
        state = self._buffer().serialize()
        mutation(state)

        with pytest.raises(ValueError, match=message):
            self._buffer().load_from_serialized(state, lineage=None)

    @pytest.mark.parametrize(
        ("field", "replacement", "message"),
        (
            pytest.param("observations", lambda tensor: tensor.to(torch.float64), "observations.*dtype", id="observation-dtype"),
            pytest.param("priorities", lambda tensor: tensor.double(), "priorities.*dtype", id="priority-dtype"),
            pytest.param("priorities", lambda tensor: tensor.numpy(), "priorities must be a tensor", id="priority-array"),
            pytest.param("priorities", lambda tensor: torch.full_like(tensor, float("nan")), "priorities.*finite", id="priority-finite"),
            pytest.param("max_priority", lambda value: float("inf"), "max_priority.*finite", id="max-priority-finite"),
        ),
    )
    def test_current_state_refuses_invalid_tensor_or_priority_contract(self, field, replacement, message):
        source = self._buffer()
        observations = torch.ones((2, 3), dtype=torch.float32)
        source.push(
            observations,
            torch.zeros(2, dtype=torch.long),
            torch.ones(2, dtype=torch.float32),
            observations + 1,
            torch.zeros(2, dtype=torch.bool),
        )
        state = source.serialize()
        state[field] = replacement(state[field])

        with pytest.raises(ValueError, match=message):
            self._buffer().load_from_serialized(state, lineage=None)


class TestPrioritizedReplayBufferClearAPI:
    """Test clear() method for prioritized buffer."""

    def test_clear_resets_counters(self):
        """clear() should reset size and position to zero."""
        buffer = PrioritizedReplayBuffer(
            capacity=50,
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            device=torch.device("cpu"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )

        # Add transitions
        obs = torch.randn(10, 5)
        actions = torch.zeros(10, dtype=torch.long)
        rewards = torch.ones(10)
        next_obs = torch.randn(10, 5)
        dones = torch.zeros(10, dtype=torch.bool)
        buffer.push(obs, actions, rewards, next_obs, dones)

        assert buffer.size_current == 10
        assert buffer.position == 10

        buffer.clear()

        assert buffer.size_current == 0
        assert buffer.position == 0
        assert len(buffer) == 0

    def test_clear_deallocates_storage(self):
        """clear() should set storage tensors to None to free memory."""
        buffer = PrioritizedReplayBuffer(
            capacity=50,
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            device=torch.device("cpu"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )

        # Initialize storage
        obs = torch.randn(5, 3)
        actions = torch.zeros(5, dtype=torch.long)
        rewards = torch.ones(5)
        next_obs = torch.randn(5, 3)
        dones = torch.zeros(5, dtype=torch.bool)
        buffer.push(obs, actions, rewards, next_obs, dones)

        assert buffer.observations is not None
        assert buffer.actions is not None

        buffer.clear()

        assert buffer.observations is None
        assert buffer.actions is None
        assert buffer.rewards is None
        assert buffer.next_observations is None
        assert buffer.dones is None

    def test_clear_resets_priorities(self):
        """clear() should reset priorities array and max_priority."""
        buffer = PrioritizedReplayBuffer(
            capacity=50,
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            device=torch.device("cpu"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )

        # Add transitions and update priorities
        obs = torch.randn(10, 5)
        actions = torch.zeros(10, dtype=torch.long)
        rewards = torch.ones(10)
        next_obs = torch.randn(10, 5)
        dones = torch.zeros(10, dtype=torch.bool)
        buffer.push(obs, actions, rewards, next_obs, dones)

        # Sample and update priorities to change max_priority
        batch = buffer.sample(batch_size=5, lineage=None)
        buffer.update_priorities(batch["indices"], torch.tensor([10.0, 5.0, 8.0, 3.0, 12.0]))

        assert buffer.max_priority > 1.0  # Should have increased

        buffer.clear()

        # Priorities should be reset
        assert buffer.max_priority == 1.0
        # All priorities should be zero
        assert np.allclose(buffer.priorities, np.zeros(50))

    def test_clear_idempotence(self):
        """Calling clear() multiple times should be safe."""
        buffer = PrioritizedReplayBuffer(
            capacity=50,
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            device=torch.device("cpu"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )

        # Clear empty buffer
        buffer.clear()
        assert len(buffer) == 0

        # Add data and clear
        obs = torch.randn(5, 3)
        actions = torch.zeros(5, dtype=torch.long)
        rewards = torch.ones(5)
        next_obs = torch.randn(5, 3)
        dones = torch.zeros(5, dtype=torch.bool)
        buffer.push(obs, actions, rewards, next_obs, dones)
        buffer.clear()

        # Clear again
        buffer.clear()
        assert len(buffer) == 0
        assert buffer.observations is None

    def test_buffer_works_after_clear(self):
        """Buffer should work normally after clear()."""
        buffer = PrioritizedReplayBuffer(
            capacity=50,
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            device=torch.device("cpu"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )

        # Fill buffer
        obs = torch.randn(20, 5)
        actions = torch.zeros(20, dtype=torch.long)
        rewards = torch.ones(20)
        next_obs = torch.randn(20, 5)
        dones = torch.zeros(20, dtype=torch.bool)
        buffer.push(obs, actions, rewards, next_obs, dones)

        buffer.clear()

        # Should be able to push again
        obs = torch.randn(5, 3)
        actions = torch.zeros(5, dtype=torch.long)
        rewards = torch.ones(5)
        next_obs = torch.randn(5, 3)
        dones = torch.zeros(5, dtype=torch.bool)
        buffer.push(obs, actions, rewards, next_obs, dones)

        assert len(buffer) == 5
        assert buffer.observations is not None
        assert buffer.observations.shape == (50, 3)  # New obs_dim


class TestPrioritizedReplayBufferStatsAPI:
    """Test stats() method for prioritized buffer."""

    def test_stats_empty_buffer(self):
        """stats() should work on empty buffer with unallocated storage."""
        buffer = PrioritizedReplayBuffer(
            capacity=100,
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            device=torch.device("cpu"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )

        stats = buffer.stats()

        assert stats["size"] == 0
        assert stats["capacity"] == 100
        assert stats["occupancy_ratio"] == 0.0
        assert stats["memory_bytes"] == 0  # No tensors allocated
        assert stats["device"] == "cpu"

    def test_stats_partially_filled(self):
        """stats() should report correct values for partially filled buffer."""
        buffer = PrioritizedReplayBuffer(
            capacity=100,
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            device=torch.device("cpu"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )

        # Add 10 transitions with obs_dim=5
        obs = torch.randn(10, 5)
        actions = torch.zeros(10, dtype=torch.long)
        rewards = torch.ones(10)
        next_obs = torch.randn(10, 5)
        dones = torch.zeros(10, dtype=torch.bool)
        buffer.push(obs, actions, rewards, next_obs, dones)

        stats = buffer.stats()

        assert stats["size"] == 10
        assert stats["capacity"] == 100
        assert stats["occupancy_ratio"] == 0.1
        assert stats["memory_bytes"] > 0  # Should have allocated memory
        assert stats["device"] == "cpu"

    def test_stats_full_buffer(self):
        """stats() should show full occupancy when buffer is full."""
        buffer = PrioritizedReplayBuffer(
            capacity=10,
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            device=torch.device("cpu"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )

        # Fill to capacity
        obs = torch.randn(10, 5)
        actions = torch.zeros(10, dtype=torch.long)
        rewards = torch.ones(10)
        next_obs = torch.randn(10, 5)
        dones = torch.zeros(10, dtype=torch.bool)
        buffer.push(obs, actions, rewards, next_obs, dones)

        stats = buffer.stats()

        assert stats["size"] == 10
        assert stats["capacity"] == 10
        assert stats["occupancy_ratio"] == 1.0

    def test_stats_memory_calculation(self):
        """stats() should calculate approximate memory usage including priorities."""
        buffer = PrioritizedReplayBuffer(
            capacity=10,
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            device=torch.device("cpu"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )

        # Empty buffer should report 0 bytes (tensors not allocated)
        assert buffer.stats()["memory_bytes"] == 0

        # Add data (obs_dim=5)
        obs = torch.randn(5, 5)
        actions = torch.zeros(5, dtype=torch.long)
        rewards = torch.ones(5)
        next_obs = torch.randn(5, 5)
        dones = torch.zeros(5, dtype=torch.bool)
        buffer.push_recorded(obs, actions, rewards, next_obs, dones, torch.ones((5, 6), dtype=torch.bool), collected_stage=0)

        stats = buffer.stats()

        # Independently account for capacity10, obs_dim5, declared action_dim6.
        # observations: 10*5 floats, actions: 10 longs, rewards: 10 floats (total),
        # next_observations: 10*5 floats, dones: 10 bools, priorities: 10 float32
        expected_bytes = (
            10 * 5 * 4  # observations (float32)
            + 10 * 8  # actions (int64)
            + 10 * 4  # rewards (float32, total)
            + 10 * 5 * 4  # next_observations (float32)
            + 10 * 1  # dones (bool)
            + 10 * 4  # priorities (numpy float32)
            + 10 * 6 * 1  # successor action masks (bool)
            + 10 * 1  # recorded legality (bool)
            + 10 * 4  # collected stage (int32)
        )

        assert stats["memory_bytes"] == expected_bytes

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_stats_cuda_device(self):
        """stats() should report correct device string for CUDA buffers."""
        buffer = PrioritizedReplayBuffer(
            capacity=10,
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            device=torch.device("cuda"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )

        obs = torch.randn(5, 3)
        actions = torch.zeros(5, dtype=torch.long)
        rewards = torch.ones(5)
        next_obs = torch.randn(5, 3)
        dones = torch.zeros(5, dtype=torch.bool)
        buffer.push(obs, actions, rewards, next_obs, dones)

        stats = buffer.stats()

        assert "cuda" in stats["device"]

    def test_stats_after_clear(self):
        """stats() should show empty buffer after clear()."""
        buffer = PrioritizedReplayBuffer(
            capacity=50,
            alpha=0.6,
            beta=0.4,
            beta_annealing=False,
            device=torch.device("cpu"),
            sampling_mode="successive_without_replacement",
            rng=np.random.default_rng(10),
        )

        # Fill buffer
        obs = torch.randn(20, 3)
        actions = torch.zeros(20, dtype=torch.long)
        rewards = torch.ones(20)
        next_obs = torch.randn(20, 3)
        dones = torch.zeros(20, dtype=torch.bool)
        buffer.push(obs, actions, rewards, next_obs, dones)

        buffer.clear()
        stats = buffer.stats()

        assert stats["size"] == 0
        assert stats["occupancy_ratio"] == 0.0
        assert stats["memory_bytes"] == 0
