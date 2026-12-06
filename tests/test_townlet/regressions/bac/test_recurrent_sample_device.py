"""Sampling admission covers eligible rows and the resolved allocation target."""

import random
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_replay_rng_custody import _sequence_qualified, _sequence_request


@pytest.mark.parametrize("route", ["sample_sequences", "sample_batch"])
@pytest.mark.parametrize("prioritized", [False, True])
def test_public_sample_selects_target_only_when_ready(route, prioritized):
    owner = _sequence_qualified(prioritized=prioritized)
    request = _sequence_request(prioritized=prioritized)
    target = torch.device("cuda:1")
    owner.device = target
    args = (1, 2) if route == "sample_sequences" else (request,)
    refused = (1, 4) if route == "sample_sequences" else (replace(request, min_transitions=4),)
    assert owner._device_plan(route, args, {"lineage": None}, admitted=True) == (target, ())
    assert owner._device_plan(route, refused, {"lineage": None}, admitted=True) == (None, ())
    assert owner._device_plan(route, args, {"lineage": None, "extra": True}, admitted=True) == (None, ())
    with pytest.raises(ValueError):
        getattr(owner, route)(*refused, lineage=None)
    owner.device = torch.device("cpu")
    sample = getattr(owner, route)(*args, lineage=None)
    obs = sample["observations"] if route == "sample_sequences" else sample.observations
    assert obs.flatten().tolist() in ([1.0, 2.0], [2.0, 3.0])


def test_sequence_planner_rejects_opaque_request_fields_before_callbacks():
    class Mode(str):
        def strip(self):
            raise AssertionError("foreign string callback")

    owner = _sequence_qualified(prioritized=False)
    request = _sequence_request(prioritized=False)
    object.__setattr__(request.policy, "sequence_mode", Mode(request.policy.sequence_mode))
    assert owner._device_plan("sample_batch", (request,), {"lineage": None}, admitted=True) == (None, ())
    with pytest.raises(ValueError, match="plain built-in"):
        owner.sample_batch(request, lineage=None)


def test_restored_priority_identity_exhaustion_refuses_before_allocating_output():
    owner = _sequence_qualified(prioritized=True)
    state = owner.serialize()
    state["priority_state"]["next_unit_id"] = (1 << 63) - 1
    owner.load_from_serialized(state, lineage=None)
    owner.device = torch.device("cuda:1")
    request = _sequence_request(prioritized=True)
    assert owner._device_plan("sample_batch", (request,), {"lineage": None}, admitted=True) == (None, ())
    with pytest.raises(ValueError, match="stable unit identity range exhausted"):
        owner.sample_batch(request, lineage=None)


@pytest.mark.parametrize("argument", ["batch_size", "seq_len", "request"])
@pytest.mark.parametrize("boundary", ["planner", "public"])
def test_refused_sample_arguments_never_compare_caller_metaclasses(argument, boundary):
    comparisons = []

    class CallerMeta(type):
        def __eq__(cls, other):
            comparisons.append(other)
            random.random()
            return False

    class CallerValue(metaclass=CallerMeta):
        pass

    value = CallerValue()
    owner = _sequence_qualified(prioritized=False)
    route = "sample_batch" if argument == "request" else "sample_sequences"
    args = {"request": (value,), "batch_size": (value, 1), "seq_len": (1, value)}[argument]
    before = random.getstate()
    try:
        if boundary == "planner":
            assert owner._device_plan(route, args, {"lineage": None}, admitted=True) == (None, ())
        else:
            with pytest.raises(ValueError, match="concrete integers|requires SequentialReplayRequest"):
                getattr(owner, route)(*args, lineage=None)
        after = random.getstate()
    finally:
        random.setstate(before)
    assert (len(comparisons), after == before) == (0, True)


@pytest.mark.parametrize("field", ["batch_size", "seq_len"])
@pytest.mark.parametrize(
    "scalar_type",
    sorted({scalar for scalar in np.sctypeDict.values() if np.dtype(scalar).kind in "iu"}, key=lambda scalar: scalar.__name__),
    ids=lambda scalar: scalar.__name__,
)
def test_sample_counts_accept_native_integer_aliases(field, scalar_type):
    owner = _sequence_qualified(prioritized=False)
    counts = {"batch_size": 1, "seq_len": 2}
    counts[field] = scalar_type(counts[field])
    sample = owner.sample_sequences(**counts, lineage=None)
    assert sample["observations"].flatten().tolist() in ([1.0, 2.0], [2.0, 3.0])
