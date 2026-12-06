"""PER storage: actual row identity, refusal of obsolete formats and owned legality."""

import copy

import numpy as np
import pytest
import torch

from townlet.training.prioritized_replay_buffer import PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION, PrioritizedReplayBuffer
from townlet.training.replay_contract import (
    FlatReplayRequest,
    PrioritizedReplayPolicy,
    SequentialReplayRequest,
    SequentialUniformReplayPolicy,
)


def buffer():
    return PrioritizedReplayBuffer(3, 0.6, 0.4, True, torch.device("cpu"))


def request(batch, minimum):
    return FlatReplayRequest(batch, minimum, PrioritizedReplayPolicy(type="prioritized", sampling_mode="successive_without_replacement"))


def api(owner, name):
    method = getattr(owner, name, None)
    assert callable(method), f"T11 missing qualified PER API: {name}"
    return method


def rows(numbers):
    values = torch.tensor(numbers, dtype=torch.float32)
    observations = torch.stack((values, values + 100), dim=1)
    rewards = values.clone()
    actions = torch.tensor([int(number) % 3 for number in numbers], dtype=torch.int64)
    dones = torch.tensor([int(number) % 3 == 2 for number in numbers], dtype=torch.bool)
    masks = torch.zeros((len(numbers), 3), dtype=torch.bool)
    for index, number in enumerate(numbers):
        if not dones[index]:
            masks[index, (int(number) + 1) % 3] = True
    return observations, actions, rewards, observations + 1000, dones, masks


def push(owner, numbers):
    api(owner, "push_recorded")(*rows(numbers))


def equal(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray) and left.dtype == right.dtype and np.array_equal(left, right)
    elif isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for one, two in zip(left, right, strict=True):
            equal(one, two)
    else:
        assert left == right


def old_state():
    """Exact native PER4 wire schema, independent of the current serializer."""
    obs, actions, rewards, successor, dones, _ = rows([3, 1, 2])
    return {
        "replay_kind": "prioritized",
        "format_version": 4,
        "capacity": 3,
        "alpha": 0.6,
        "beta": 1.0,
        "beta_initial": 0.4,
        "beta_annealing": True,
        "observations": obs,
        "actions": actions,
        "rewards": rewards,
        "rewards_extrinsic": rewards.clone(),
        "rewards_intrinsic": torch.zeros(3),
        "rewards_shaping": torch.zeros(3),
        "next_observations": successor,
        "dones": dones,
        "priorities": np.array([7.0, 11.0, 13.0], dtype=np.float32),
        "max_priority": 13.0,
        "position": 1,
        "size_current": 3,
    }


def assert_batch(batch, expected):
    assert batch.legality_recorded.all() and batch.loss_mask.all()
    assert batch.lengths.tolist() == [1] * len(expected)
    for index, number in enumerate(expected):
        obs, action, reward, successor, done, mask = rows([number])
        equal(batch.observations[index], obs[0])
        equal(batch.next_observations[index], successor[0])
        equal(batch.actions[index], action[0])
        equal(batch.rewards[index], reward[0])
        equal(batch.dones[index], done[0])
        equal(batch.next_action_masks[index], mask[0])
    equal(batch.weights.cpu().numpy(), batch.sampling.weights)


def test_per_old_strict_validator_beta_and_legacy_sample_positive(monkeypatch):
    owner = buffer()
    before = owner.serialize()
    rng = torch.get_rng_state().clone()
    source = old_state()
    with pytest.raises(ValueError, match="format_version"):
        owner.validate_serialized(source, expected_obs_dim=2)
    equal(owner.serialize(), before)
    equal(torch.get_rng_state(), rng)
    assert owner.beta_initial == 0.4 and source["beta"] == 1.0
    args = rows([0, 1, 2])
    owner.push(*args[:5])
    monkeypatch.setattr(np.random, "choice", lambda *args, **kwargs: np.array([2, 0], dtype=np.int64))
    sample = owner.sample(2, lineage=None)
    assert {"observations", "actions", "rewards", "next_observations", "dones", "indices", "weights"} <= set(sample)
    assert sample["indices"].tolist() == [2, 0]
    assert sample["observations"][:, 0].tolist() == [2.0, 0.0]
    assert sample["weights"].dtype == torch.float32
    owner.anneal_beta(10, 10)
    assert owner.beta == 1.0 and owner.beta_initial == 0.4


def test_per_mask_priority_alignment_and_restore(monkeypatch):
    owner = buffer()
    with pytest.raises(ValueError, match="format_version"):
        owner.validate_serialized(old_state(), expected_obs_dim=2)
    push(owner, [0, 1, 2])
    owner.update_priorities(np.array([0, 1, 2]), torch.tensor([2.0, 4.0, 8.0]))
    push(owner, [3, 4])
    state = owner.serialize()
    assert state["format_version"] == PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION and state["position"] == 2
    assert state["observations"][:, 0].tolist() == [3.0, 4.0, 2.0]
    restored = buffer()
    restored.load_from_serialized(state, lineage=None)
    equal(restored.serialize(), state)
    monkeypatch.setattr(np.random, "choice", lambda *args, **kwargs: np.array([2, 0, 1], dtype=np.int64))
    for current in (owner, restored):
        batch = api(current, "sample_batch")(request(3, 3), lineage=None)
        assert batch.sampling.indices.tolist() == [2, 0, 1]
        assert batch.unit_ids.tolist() == [2, 3, 4]
        assert_batch(batch, [2, 3, 4])
    batch.next_action_masks.fill_(True)
    equal(restored.serialize(), state)
    state["observations"].fill_(-10)
    assert restored.serialize()["observations"][:, 0].tolist() == [3.0, 4.0, 2.0]


@pytest.mark.parametrize(
    "defect", ["mask_dtype", "mask_width", "mask_count", "empty_live", "action", "recorded", "unknown", "nonfinite_reward"]
)
def test_per_current_restore_refuses_atomically(defect):
    owner = buffer()
    push(owner, [0, 1, 2])
    owner.anneal_beta(10, 10)
    before = owner.serialize()
    damaged = copy.deepcopy(before)
    if defect == "mask_dtype":
        damaged["next_action_masks"] = damaged["next_action_masks"].float()
    elif defect == "mask_width":
        damaged["action_dim"] = 4
    elif defect == "mask_count":
        damaged["next_action_masks"] = damaged["next_action_masks"][:-1]
    elif defect == "empty_live":
        damaged["next_action_masks"][0].fill_(False)
    elif defect == "action":
        damaged["actions"][0] = 3
    elif defect == "recorded":
        damaged["legality_recorded"][0] = False
    elif defect == "nonfinite_reward":
        damaged["rewards"][0] = float("inf")
    else:
        damaged["unknown"] = True
    frozen = copy.deepcopy(damaged)
    with pytest.raises(ValueError):
        owner.load_from_serialized(damaged, lineage=None)
    equal(owner.serialize(), before)
    equal(damaged, frozen)


def test_per_overwrite_and_readiness():
    owner = buffer()
    push(owner, [0, 1, 2])
    push(owner, [3])
    batch = api(owner, "sample_batch")(request(3, 0), lineage=None)
    indices = batch.sampling.indices.tolist()
    assert_batch(batch, [[3, 1, 2][index] for index in indices])
    assert owner.retained_transitions == 3
    ready = api(owner, "readiness")(request(2, 1000))
    assert not ready.ready and ready.reason == "warmup" and ready.retained_transitions == 3
    assert api(owner, "readiness")(request(3, 3)).ready
    with pytest.raises(ValueError):
        api(owner, "readiness")(
            SequentialReplayRequest(
                1,
                0,
                2,
                SequentialUniformReplayPolicy(
                    type="sequential_uniform", sequence_mode="fixed_full", retention_mode="whole_episode", sequence_objective="window_mean"
                ),
            )
        )


def test_per_obsolete_load_leaves_populated_target_unchanged():
    owner = buffer()
    push(owner, [0, 1])
    before = owner.serialize()
    with pytest.raises(ValueError, match="format_version"):
        owner.load_from_serialized(old_state(), lineage=None)
    equal(owner.serialize(), before)


def test_per_unconstrained_adapter_requires_declared_geometry_before_qualified_sampling():
    owner = buffer()
    owner.push(*rows([0])[:5])
    assert owner.sample(1, lineage=None)["actions"].tolist() == [0]
    ready = api(owner, "readiness")(request(1, 0))
    assert not ready.ready and ready.sampleable_units == 0
    push(owner, [1])
    batch = api(owner, "sample_batch")(request(2, 0), lineage=None)
    zero = batch.observations[:, 0].tolist().index(0.0)
    assert batch.next_action_masks[zero].tolist() == [True, True, True]
    assert batch.legality_recorded.all()
    before = owner.serialize()
    arguments = list(rows([0]))
    arguments[-1] = torch.ones((1, 4), dtype=torch.bool)
    with pytest.raises(ValueError):
        api(owner, "push_recorded")(*arguments)
    equal(owner.serialize(), before)
