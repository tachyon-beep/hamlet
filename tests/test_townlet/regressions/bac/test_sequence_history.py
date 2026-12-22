"""Sequence storage: real windows and owned legality."""

import copy
import random

import numpy as np
import pytest
import torch

from townlet.training.replay_contract import (
    AnchorTransitionPriority,
    HistoricalLegalityUnavailable,
    SequentialPrioritizedReplayPolicy,
    SequentialReplayRequest,
    SequentialUniformReplayPolicy,
)
from townlet.training.sequential_replay_buffer import SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION, SequentialReplayBuffer

DEVICE = torch.device("cpu")
OLD_KEYS = {"replay_kind", "format_version", "capacity", "num_transitions", "episodes"}
CURRENT_KEYS = OLD_KEYS | {"reward_layout", "action_dim", "legality_mode", "replay_options", "next_episode_id", "next_transition_id"}


def api(owner, name):
    method = getattr(owner, name, None)
    assert callable(method), f"T12 missing qualified sequence API: {name}"
    return method


def options(window, retention, objective):
    return SequentialUniformReplayPolicy(
        type="sequential_uniform",
        sequence_mode=window,
        retention_mode=retention,
        sequence_objective=objective,
    )


def qualified(capacity, policy, legality):
    return api(SequentialReplayBuffer, "for_replay")(capacity, DEVICE, options=policy, action_dim=3, legality_mode=legality)


def request(policy, batch, length, minimum):
    return SequentialReplayRequest(batch, minimum, length, policy)


def episode(numbers, components, terminal):
    values = torch.tensor(numbers, dtype=torch.float32)
    obs = torch.stack((values, values + 100), dim=1)
    done = torch.zeros(len(numbers), dtype=torch.bool)
    done[-1] = terminal
    result = {
        "observations": obs,
        "actions": values.to(torch.int64) % 3,
        "rewards": values + 0.25,
        "next_observations": obs + 1000,
        "dones": done,
    }
    masks = torch.zeros((len(numbers), 3), dtype=torch.bool)
    for index, number in enumerate(numbers):
        if not done[index]:
            masks[index, (number + 1) % 3] = True
    return result, masks


def store(owner, numbers, components, terminal):
    data, masks = episode(numbers, components, terminal)
    api(owner, "store_captured_episode")(
        data, next_action_masks=masks, legality_recorded=torch.ones(len(numbers), dtype=torch.bool), collected_stage=0
    )
    return data, masks


def equal(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray) and left.dtype == right.dtype and np.array_equal(left, right)
    elif isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for one, two in zip(left, right, strict=True):
            equal(one, two)
    else:
        assert left == right


def catalog(*inputs):
    result = {}
    for data, masks in inputs:
        for index, number in enumerate(data["observations"][:, 0].tolist()):
            result[int(number)] = ({key: value[index].clone() for key, value in data.items()}, masks[index].clone())
    return result


def check_batch(batch, allowed, rows, objective):
    for index, length in enumerate(batch.lengths.tolist()):
        codes = tuple(int(value) for value in batch.observations[index, :length, 0].tolist())
        assert codes in allowed
        expected_loss = [True] * length if objective == "window_mean" else [False] * (length - 1) + [True]
        assert batch.loss_mask[index].tolist() == expected_loss + [False] * (batch.loss_mask.shape[1] - length)
        assert batch.legality_recorded[index, :length].all()
        for step, code in enumerate(codes):
            data, masks = rows[code]
            for name in ("observations", "actions", "rewards", "next_observations", "dones"):
                equal(getattr(batch, name)[index, step], data[name])
            equal(batch.next_action_masks[index, step], masks)
    assert batch.weights.dtype == torch.float64
    equal(batch.weights.cpu().numpy(), batch.sampling.weights)
    equal(batch.unit_ids.cpu().numpy(), batch.sampling.indices)


def old_state(interior):
    owner = SequentialReplayBuffer(10, DEVICE)
    data, _ = episode([30, 31, 32], True, False)
    if interior:
        data["dones"][1] = True
    owner.store_episode(data)
    state = owner.serialize()
    assert state["format_version"] == 6 and state["replay_kind"] == "sequential" and set(state) == OLD_KEYS
    assert set(state["episodes"][0]) == {"observations", "actions", "rewards", "next_observations", "dones"}
    return owner, state


def test_legacy_postterminal_sampling_remains_callable_and_its_transport_has_no_restore(monkeypatch):
    owner, state = old_state(True)
    before = copy.deepcopy(state)
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    with pytest.raises(ValueError, match="format_version"):
        owner.validate_serialized(state, expected_obs_dim=2)
    equal(state, before)
    equal((random.getstate(), np.random.get_state(), torch.get_rng_state()), rng)
    monkeypatch.setattr(random, "choices", lambda population, weights, k: [population[0]])
    monkeypatch.setattr(random, "randint", lambda lower, upper: 0)
    batch = owner.sample_sequences(4, 3, lineage=None)
    assert batch["mask"].tolist() == [[True, True, False]] * 4
    assert batch["observations"][:, :, 0].tolist() == [[30, 31, 32]] * 4
    equal(batch["next_observations"][0], before["episodes"][0]["next_observations"])
    equal(owner.serialize(), before)
    assert len(owner) == 1 and owner.num_transitions == 3


def test_legacy_input_and_serialized_tensors_are_owned(monkeypatch):
    owner = SequentialReplayBuffer(10, DEVICE)
    data, _ = episode([0, 1], True, False)
    owner.store_episode(data)
    expected = copy.deepcopy(owner.serialize())
    for value in data.values():
        value.fill_(0)
    equal(owner.serialize(), expected)
    output = owner.serialize()
    output["episodes"][0]["next_observations"].fill_(-99)
    equal(owner.serialize(), expected)
    monkeypatch.setattr(random, "choices", lambda population, weights, k: [population[0]])
    monkeypatch.setattr(random, "randint", lambda lower, upper: 0)
    assert owner.sample_sequences(1, 2, lineage=None)["observations"][0, :, 0].tolist() == [0, 1]


def test_sixteen_short_episodes_do_not_crash():
    for mode in ("fixed_full", "adaptive_prefix"):
        policy = options(mode, "whole_episode", "window_mean")
        owner = qualified(40, policy, "captured")
        inputs = [store(owner, [10 * number, 10 * number + 1], True, False) for number in range(16)]
        asked = request(policy, 16, 3, 32)
        ready = api(owner, "readiness")(asked)
        assert ready.retained_transitions == owner.retained_transitions == 32
        if mode == "fixed_full":
            assert not ready.ready and ready.sampleable_units == 0 and ready.reason == "window_unavailable"
            with pytest.raises(ValueError):
                api(owner, "sample_batch")(asked, lineage=None)
        else:
            assert ready.ready and ready.sampleable_units == 32
            allowed = {(10 * number,) for number in range(16)} | {(10 * number, 10 * number + 1) for number in range(16)}
            batch = api(owner, "sample_batch")(asked, lineage=None)
            assert batch.observations.shape == (16, 3, 2)
            check_batch(batch, allowed, catalog(*inputs), "window_mean")


def test_capacity15_has_viable_two_step_windows():
    policy = options("fixed_full", "whole_episode", "window_mean")
    owner = qualified(15, policy, "captured")
    inputs = [store(owner, [10 * number, 10 * number + 1], False, False) for number in range(16)]
    asked = request(policy, 16, 2, 14)
    ready = api(owner, "readiness")(asked)
    assert ready.ready and ready.retained_transitions == 14 and ready.sampleable_units == 7
    allowed = {(10 * number, 10 * number + 1) for number in range(9, 16)}
    batch = api(owner, "sample_batch")(asked, lineage=None)
    check_batch(batch, allowed, catalog(*inputs), "window_mean")
    assert len(set(batch.unit_ids.tolist())) < 16  # B>M necessarily repeats actual units.
    assert batch.sampling.population_size == 7


def test_capacity1_adaptive_retains_one_real_row():
    policy = options("adaptive_prefix", "transition_tail", "anchor_transition")
    owner = qualified(1, policy, "captured")
    source = store(owner, [0, 1, 2], True, True)
    asked = request(policy, 4, 8, 1)
    ready = api(owner, "readiness")(asked)
    assert ready.ready and ready.retained_transitions == ready.sampleable_units == 1
    batch = api(owner, "sample_batch")(asked, lineage=None)
    assert batch.observations.shape == (4, 8, 2)
    check_batch(batch, {(2,)}, catalog(source), "anchor_transition")
    state = owner.serialize()
    assert state["episodes"][0]["start_offset"] == 2 and state["episodes"][0]["original_length"] == 3
    fixed = options("fixed_full", "transition_tail", "window_mean")
    target = qualified(1, fixed, "captured")
    store(target, [3], False, False)
    impossible = api(target, "readiness")(request(fixed, 1, 8, 1000))
    assert not impossible.ready and impossible.reason == "warmup" and impossible.retained_transitions == 1
    whole = options("adaptive_prefix", "whole_episode", "window_mean")
    complete = qualified(1, whole, "captured")
    store(complete, [4, 5], False, False)
    assert complete.retained_transitions == 0  # Complete-episode selection remains available.


@pytest.mark.parametrize("objective", ["window_mean", "anchor_transition"])
def test_fragment_masks_stable_ids_and_current6_resume(objective):
    policy = options("adaptive_prefix", "transition_tail", objective)
    owner = qualified(4, policy, "captured")
    first = store(owner, [0, 1, 2], True, False)
    original_ids = owner.serialize()["episodes"][0]["transition_ids"].clone()
    second = store(owner, [10, 11, 12], False, True)
    state = owner.serialize()
    assert set(state) == CURRENT_KEYS and state["format_version"] == SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION
    assert state["num_transitions"] == 4 and state["action_dim"] == 3 and state["legality_mode"] == "captured"
    fragment = state["episodes"][0]
    assert fragment["start_offset"] == 2 and fragment["original_length"] == 3
    equal(fragment["transition_ids"], original_ids[-1:])
    assert state["episodes"][1]["episode_id"] > fragment["episode_id"]
    assert state["episodes"][1]["transition_ids"].min() > original_ids.max()
    before = copy.deepcopy(state)
    for data, masks in (first, second):
        for value in data.values():
            value.fill_(0)
        masks.fill_(True)
    equal(owner.serialize(), before)
    target = qualified(4, policy, "captured")
    store(target, [99], True, False)
    target.load_from_serialized(state, lineage=None)
    equal(target.serialize(), before)
    state["episodes"][0]["next_action_masks"].fill_(False)
    equal(target.serialize(), before)
    allowed = {(2,), (10,), (10, 11), (10, 11, 12)}
    expected = catalog(episode([0, 1, 2], True, False), episode([10, 11, 12], False, True))
    batch = api(target, "sample_batch")(request(policy, 32, 3, 4), lineage=None)
    check_batch(batch, allowed, expected, objective)
    endpoints = {
        int(code): int(unit) for ep in before["episodes"] for code, unit in zip(ep["observations"][:, 0], ep["transition_ids"], strict=True)
    }
    for index, length in enumerate(batch.lengths.tolist()):
        assert batch.unit_ids[index].item() == endpoints[int(batch.observations[index, length - 1, 0])]
    batch.next_action_masks.fill_(False)
    equal(target.serialize(), before)
    store(target, [20], True, False)
    after = target.serialize()
    assert after["next_transition_id"] > before["next_transition_id"]
    assert after["episodes"][-1]["transition_ids"].min() >= before["next_transition_id"]


@pytest.mark.parametrize("mode", ["fixed_full", "adaptive_prefix"])
def test_actual_sequence_proposals_and_receipt_weights(mode):
    policy = options(mode, "whole_episode", "window_mean")
    owner = qualified(10, policy, "captured")
    store(owner, [0, 1, 2], True, False)
    store(owner, [10, 11, 12, 13, 14], False, False)
    previous_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    random.seed(20261101)
    np.random.seed(20261101)
    torch.manual_seed(20261101)
    try:
        batch = api(owner, "sample_batch")(request(policy, 4096, 3, 8), lineage=None)
    finally:
        random.setstate(previous_rng[0])
        np.random.set_state(previous_rng[1])
        torch.set_rng_state(previous_rng[2])
    endpoints = batch.observations[torch.arange(4096), batch.lengths - 1, 0].to(torch.int64).numpy()
    assert batch.observations.shape == (4096, 3, 2)
    windows = {0: (0,), 1: (0, 1), 2: (0, 1, 2), 10: (10,), 11: (10, 11), 12: (10, 11, 12), 13: (11, 12, 13), 14: (12, 13, 14)}
    for index, length in enumerate(batch.lengths.tolist()):
        assert tuple(batch.observations[index, :length, 0].tolist()) == windows[int(endpoints[index])]
    if mode == "fixed_full":
        assert set(endpoints.tolist()) == {2, 12, 13, 14}
        expected_p = np.full(4096, 0.25, dtype=np.float64)
        population = 4
    else:
        assert set(endpoints.tolist()) == {0, 1, 2, 10, 11, 12, 13, 14}
        expected_p = np.full(4096, 1 / 8, dtype=np.float64)
        population = 8
    np.testing.assert_allclose(batch.sampling.conditional_draw_probabilities, expected_p, rtol=0, atol=1e-12)
    np.testing.assert_allclose(batch.sampling.weights, 1 / (population * expected_p), rtol=0, atol=1e-12)
    for endpoint in set(endpoints.tolist()):
        frequency = float(np.mean(endpoints == endpoint))
        proposal = float(expected_p[np.flatnonzero(endpoints == endpoint)[0]])
        assert abs(frequency - proposal) < 0.04
    assert not hasattr(batch.sampling, "mode") and batch.sampling.objective_unit == "window"
    assert batch.sampling.population_size == population
    assert batch.sampling.weight_rule == "uniform"
    equal(batch.weights.cpu().numpy(), batch.sampling.weights)
    assert len(set(batch.unit_ids.tolist())) == population


def test_reward_sampling_and_unconstrained_adapter(monkeypatch):
    policy = options("fixed_full", "whole_episode", "anchor_transition")
    owner = qualified(10, policy, "captured")
    first = store(owner, [0, 1], True, False)
    second = store(owner, [10, 11], False, False)
    choices = iter([0, 1, 0, 1])
    monkeypatch.setattr(random, "choice", lambda windows: windows[next(choices)])
    batch = api(owner, "sample_batch")(request(policy, 4, 2, 4), lineage=None)
    check_batch(batch, {(0, 1), (10, 11)}, catalog(first, second), "anchor_transition")
    assert batch.rewards.tolist() == [[0.25, 1.25], [10.25, 11.25]] * 2
    assert batch.sampling.objective_unit == "anchor_transition"
    unconstrained = qualified(10, policy, "unconstrained")
    unconstrained.store_episode(episode([20, 21], False, False)[0])
    choices = iter([0])
    assert api(unconstrained, "sample_batch")(request(policy, 1, 2, 0), lineage=None).next_action_masks.all()
    with pytest.raises(HistoricalLegalityUnavailable):
        owner.store_episode(episode([30], False, False)[0])
    legacy = SequentialReplayBuffer(10, DEVICE)
    legacy.store_episode(episode([40], False, False)[0])
    with pytest.raises(ValueError):
        api(legacy, "readiness")(request(policy, 1, 1, 0))
    assert legacy.retained_transitions == 0 and legacy.num_transitions == 1


@pytest.mark.parametrize(
    "defect", ["mask_dtype", "mask_width", "mask_count", "unrecorded", "empty_live", "negative_action", "action", "interior", "nan"]
)
def test_captured_admission_refuses_atomically(defect):
    policy = options("adaptive_prefix", "transition_tail", "anchor_transition")
    owner = qualified(10, policy, "captured")
    store(owner, [20, 21], True, False)
    before = owner.serialize()
    data, masks = episode([0, 1, 2], True, True)
    recorded = torch.ones(3, dtype=torch.bool)
    if defect == "mask_dtype":
        masks = masks.float()
    elif defect == "mask_width":
        masks = torch.ones((3, 4), dtype=torch.bool)
    elif defect == "mask_count":
        masks = masks[:-1]
    elif defect == "unrecorded":
        recorded[0] = False
    elif defect == "empty_live":
        masks[0].fill_(False)
    elif defect == "negative_action":
        data["actions"][0] = -1
    elif defect == "action":
        data["actions"][0] = 3
    elif defect == "interior":
        data["dones"][0] = True
    else:
        data["rewards"][0] = float("nan")
    source = copy.deepcopy((data, masks, recorded))
    with pytest.raises(ValueError):
        api(owner, "store_captured_episode")(data, next_action_masks=masks, legality_recorded=recorded, collected_stage=0)
    equal(owner.serialize(), before)
    if defect != "nan":
        equal((data, masks, recorded), source)
    else:
        for name, value in data.items():
            torch.testing.assert_close(value, source[0][name], rtol=0, atol=0, equal_nan=True)
        equal(masks, source[1])
        equal(recorded, source[2])


@pytest.mark.parametrize("defect", ["unknown", "short", "width", "mask", "recorded", "id", "counter", "fragment", "reward", "options"])
def test_current6_restore_refuses_atomically(defect):
    policy = options("adaptive_prefix", "transition_tail", "window_mean")
    owner = qualified(10, policy, "captured")
    store(owner, [0, 1], True, False)
    before = owner.serialize()
    damaged = copy.deepcopy(before)
    row = damaged["episodes"][0]
    if defect == "unknown":
        damaged["extra"] = True
    elif defect == "short":
        row["observations"] = row["observations"][:-1]
    elif defect == "width":
        damaged["action_dim"] = 4
    elif defect == "mask":
        row["next_action_masks"] = row["next_action_masks"].float()
    elif defect == "recorded":
        row["legality_recorded"][0] = False
    elif defect == "id":
        row["transition_ids"][1] = row["transition_ids"][0]
    elif defect == "counter":
        damaged["next_transition_id"] = int(row["transition_ids"].max())
    elif defect == "fragment":
        row["start_offset"] = row["original_length"]
    elif defect == "reward":
        row["rewards"] = row["rewards"][:-1]
    else:
        damaged["replay_options"] = {**policy.model_dump(), "sequence_mode": None}
    frozen = copy.deepcopy(damaged)
    with pytest.raises(ValueError):
        owner.load_from_serialized(damaged, lineage=None)
    equal(owner.serialize(), before)
    equal(damaged, frozen)


def test_empty_current6_and_conflicting_requests_preserve_configured_identity():
    policy = options("adaptive_prefix", "transition_tail", "anchor_transition")
    owner = qualified(10, policy, "captured")
    empty = owner.serialize()
    assert set(empty) == CURRENT_KEYS and empty["format_version"] == SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION
    assert empty["action_dim"] == 3 and empty["legality_mode"] == "captured"
    assert empty["num_transitions"] == 0 and empty["episodes"] == []
    store(owner, [0], False, False)
    owner.load_from_serialized(empty, lineage=None)
    equal(owner.serialize(), empty)
    ready = api(owner, "readiness")(request(policy, 1, 3, 0))
    assert not ready.ready and ready.reason == "window_unavailable" and ready.sampleable_units == 0
    for conflict in (
        request(
            SequentialPrioritizedReplayPolicy(
                type="sequential_prioritized",
                sampling_mode="independent_with_replacement",
                sequence_mode="adaptive_prefix",
                retention_mode=policy.retention_mode,
                sequence_objective=AnchorTransitionPriority(type="anchor_transition"),
            ),
            1,
            3,
            0,
        ),
        request(policy.model_copy(update={"sequence_mode": "fixed_full"}), 1, 3, 0),
        request(policy.model_copy(update={"sequence_objective": "window_mean"}), 1, 3, 0),
    ):
        with pytest.raises(ValueError):
            api(owner, "readiness")(conflict)
    with pytest.raises(ValueError):
        api(SequentialReplayBuffer, "for_replay")(10, DEVICE, options={}, action_dim=3, legality_mode="captured")
    equal(owner.serialize(), empty)


def test_captured_outputs_detach_autograd_inputs():
    policy = options("fixed_full", "whole_episode", "window_mean")
    owner = qualified(10, policy, "captured")
    data, masks = episode([0, 1], True, False)
    for name in ("observations", "next_observations", "rewards"):
        data[name].requires_grad_()
    api(owner, "store_captured_episode")(
        data, next_action_masks=masks, legality_recorded=torch.ones(2, dtype=torch.bool), collected_stage=0
    )
    batch = api(owner, "sample_batch")(request(policy, 1, 2, 0), lineage=None)
    for name in ("observations", "next_observations", "rewards"):
        assert not getattr(batch, name).requires_grad
        assert not owner.serialize()["episodes"][0][name].requires_grad
        assert data[name].requires_grad
