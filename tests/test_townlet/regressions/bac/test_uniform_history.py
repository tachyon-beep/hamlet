"""Uniform replay keeps recorded successor legality."""

import copy
import math
from collections.abc import Mapping

import numpy as np
import pytest
import torch

from townlet.training.replay_buffer import REPLAY_BUFFER_FORMAT_VERSION, ReplayBuffer
from townlet.training.replay_contract import FlatReplayRequest, UniformReplayPolicy


def _equal(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(actual, torch.Tensor):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape and actual.device == expected.device
        assert torch.equal(actual.contiguous().reshape(-1).view(torch.uint8), expected.contiguous().reshape(-1).view(torch.uint8))
    elif isinstance(actual, np.ndarray):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape and actual.tobytes() == expected.tobytes()
    elif isinstance(actual, Mapping):
        assert list(actual) == list(expected)
        for key in actual:
            _equal(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _equal(left, right)
    else:
        assert actual == expected


def _request(batch_size, minimum):
    return FlatReplayRequest(batch_size, minimum, UniformReplayPolicy(type="uniform"))


def _rows():
    ids = torch.arange(6, dtype=torch.float32)
    return {
        "observations": torch.stack((ids, ids + 0.25), dim=1),
        "actions": torch.arange(6, dtype=torch.int64) % 4,
        "rewards": ids + 10,
        "next_observations": torch.stack((ids + 100, ids + 100.25), dim=1),
        "dones": torch.tensor([False, False, False, False, False, True]),
        "next_action_masks": torch.tensor(
            [
                [True, False, False, False],
                [False, True, False, False],
                [False, False, True, False],
                [False, False, False, True],
                [True, False, True, False],
                [False, False, False, False],
            ]
        ),
    }


def _push_recorded(buffer, rows, selection):
    rewards = rows["rewards"][selection]
    buffer.push_recorded(
        rows["observations"][selection],
        rows["actions"][selection],
        rewards,
        rows["next_observations"][selection],
        rows["dones"][selection],
        rows["next_action_masks"][selection],
        collected_stage=0,
    )


def _check_batch(buffer, rows):
    batch = buffer.sample_batch(_request(4, 4), lineage=None)
    ids = batch.observations[:, 0].to(torch.int64)
    assert sorted(ids.tolist()) == [2, 3, 4, 5]
    for key in (
        "observations",
        "actions",
        "rewards",
        "next_observations",
        "dones",
        "next_action_masks",
    ):
        _equal(getattr(batch, key), rows[key][ids])
    assert batch.legality_recorded.all() and batch.loss_mask.all() and batch.lengths.tolist() == [1] * 4
    receipt = batch.sampling
    assert receipt.population_size == 4 and len(set(receipt.indices.tolist())) == 4
    np.testing.assert_array_equal(receipt.weights, np.ones(4, dtype=np.float64))
    np.testing.assert_array_equal(receipt.conditional_draw_probabilities, np.array([1 / 4, 1 / 3, 1 / 2, 1], dtype=np.float64))
    _equal(batch.observations, buffer.observations[torch.from_numpy(receipt.indices.copy())])
    assert batch.unit_ids.tolist() == receipt.indices.tolist()
    _equal(batch.weights, torch.ones(4, dtype=torch.float64))
    return batch


def test_uniform_mask_wrap_sample_restore_atomic():
    rows = _rows()
    expected = copy.deepcopy(rows)
    buffer = ReplayBuffer(4, torch.device("cpu"))
    empty = buffer.readiness(_request(1, 1))
    assert not empty.ready and empty.retained_transitions == empty.sampleable_units == 0 and empty.reason == "warmup"
    _push_recorded(buffer, rows, slice(0, 3))
    warmup = buffer.readiness(_request(2, 4))
    assert not warmup.ready and warmup.retained_transitions == warmup.sampleable_units == 3 and warmup.reason == "warmup"
    _push_recorded(buffer, rows, slice(3, 6))
    assert len(buffer) == buffer.retained_transitions == buffer.stats()["size"] == 4
    assert buffer.readiness(_request(4, 4)).ready
    unavailable = buffer.readiness(_request(5, 0))
    assert not unavailable.ready and unavailable.reason == "batch_unavailable" and unavailable.sampleable_units == 4
    for value in buffer.stats().values():
        if isinstance(value, (int, float)):
            assert math.isfinite(value)
    for tensor in rows.values():
        tensor.zero_()
    batch = _check_batch(buffer, expected)
    state = buffer.serialize()
    assert state["format_version"] == REPLAY_BUFFER_FORMAT_VERSION and state["next_action_masks"].shape == (4, 4)
    assert state["position"] == 2
    for key in ("observations", "next_observations", "rewards", "next_action_masks"):
        _equal(state[key], expected[key][[4, 5, 2, 3]])
    assert state["legality_recorded"].all()
    assert buffer.stats()["memory_bytes"] == sum(
        value.numel() * value.element_size() for value in state.values() if isinstance(value, torch.Tensor)
    )
    restored = ReplayBuffer(4, torch.device("cpu"))
    prepared = restored.prepare_serialized(state, expected_obs_dim=2, lineage=None)
    restored.load_prepared(prepared, lineage=None)
    frozen = copy.deepcopy(restored.serialize())
    for value in state.values():
        if isinstance(value, torch.Tensor):
            value.zero_()
    _check_batch(restored, expected)
    batch.next_action_masks.zero_()
    batch.observations.zero_()
    _equal(restored.serialize(), frozen)
    _equal(buffer.serialize(), frozen)
    restored.clear()
    assert len(restored) == restored.retained_transitions == restored.stats()["size"] == restored.stats()["memory_bytes"] == 0
    assert restored.stats()["occupancy_ratio"] == 0.0
    assert restored.readiness(_request(1, 0)).reason == "batch_unavailable"
    with pytest.raises(ValueError):
        restored.sample_batch(_request(1, 0), lineage=None)


def test_uniform_current_bad_masks_and_deep_restore_refuse_atomically():
    buffer, rows = ReplayBuffer(4, torch.device("cpu")), _rows()
    _push_recorded(buffer, rows, slice(0, 3))
    _push_recorded(buffer, rows, slice(3, 6))
    before = copy.deepcopy(buffer.serialize())
    for defect in ("missing", "unknown", "version", "width", "empty_live", "unrecorded", "deep"):
        bad = copy.deepcopy(before)
        if defect == "missing":
            del bad["next_action_masks"]
        elif defect == "unknown":
            bad["unknown"] = True
        elif defect == "version":
            bad["format_version"] = True
        elif defect == "width":
            bad["next_action_masks"] = bad["next_action_masks"][:, :-1]
        elif defect == "empty_live":
            bad["next_action_masks"][0].zero_()
        elif defect == "unrecorded":
            bad["legality_recorded"][0] = False
        else:
            bad["rewards"][-1] = float("nan")
        with pytest.raises(ValueError):
            buffer.load_from_serialized(bad, lineage=None)
        _equal(buffer.serialize(), before)
    for masks in (torch.zeros((1, 4), dtype=torch.bool), torch.ones((1, 3), dtype=torch.bool)):
        bad_rows = _rows()
        bad_rows["next_action_masks"] = masks
        with pytest.raises(ValueError):
            _push_recorded(buffer, bad_rows, slice(0, 1))
        _equal(buffer.serialize(), before)


def test_uniform_unconstrained_public_push_sample_adapter():
    buffer, rows = ReplayBuffer(4, torch.device("cpu")), _rows()
    rewards = rows["rewards"][:3]
    buffer.push(rows["observations"][:3], rows["actions"][:3], rewards, rows["next_observations"][:3], rows["dones"][:3])
    sampled = buffer.sample(3, lineage=None)
    ids = sampled["observations"][:, 0].to(torch.int64)
    assert sorted(ids.tolist()) == [0, 1, 2] and sampled["mask"].all()
    _equal(sampled["rewards"], rows["rewards"][ids])
    declared = copy.deepcopy(rows)
    declared["next_action_masks"] = torch.ones((6, 4), dtype=torch.bool)
    qualified = ReplayBuffer(4, torch.device("cpu"))
    _push_recorded(qualified, declared, slice(0, 3))
    assert qualified.sample_batch(_request(3, 0), lineage=None).next_action_masks.all()


def test_uniform_reward_survives_overwrite_restore_and_aliasing():
    buffer, rows = ReplayBuffer(4, torch.device("cpu")), _rows()
    _push_recorded(buffer, rows, slice(0, 3))
    rewards = rows["rewards"][3:]
    buffer.push_recorded(
        rows["observations"][3:],
        rows["actions"][3:],
        rewards,
        rows["next_observations"][3:],
        rows["dones"][3:],
        rows["next_action_masks"][3:],
        collected_stage=0,
    )
    rows["rewards"].fill_(777)
    snapshot = copy.deepcopy(buffer.serialize())
    restored = ReplayBuffer(4, torch.device("cpu"))
    restored.load_from_serialized(snapshot, lineage=None)
    for candidate in (buffer, restored):
        batch = candidate.sample_batch(_request(4, 0), lineage=None)
        ids = batch.observations[:, 0]
        _equal(batch.rewards, ids + 10)
        batch.rewards.fill_(555)
        _equal(candidate.serialize(), snapshot)


def test_uniform_sample_insufficient_size_keeps_original_diagnostic():
    buffer, rows = ReplayBuffer(4, torch.device("cpu")), _rows()
    _push_recorded(buffer, rows, slice(0, 3))
    with pytest.raises(ValueError, match=r"Buffer size.*<.*batch_size"):
        buffer.sample(4, lineage=None)
