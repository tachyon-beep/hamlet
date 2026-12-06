"""Ordinary preparation plans reached sources and allocates only active restore rows."""

from types import MappingProxyType

import pytest
import torch
from test_replay_rng_custody import _sequence_qualified


@pytest.mark.parametrize("prioritized", [False, True])
@pytest.mark.parametrize("route", ["prepare_serialized", "materialize_validated"])
def test_nonempty_retained_restore_is_the_only_destination_allocation(prioritized, route):
    owner = _sequence_qualified(prioritized=prioritized)
    owner.clear()
    owner.device = torch.device("cuda")
    empty = owner.serialize()

    def plan(state):
        if route == "materialize_validated":
            return owner._device_plan(route, (owner.validate_serialized(state, expected_obs_dim=1),), {"lineage": None}, admitted=True)
        kwargs = {"lineage": None, "expected_obs_dim": 1}
        return owner._device_plan(route, (MappingProxyType(state),), kwargs, admitted=True)

    assert plan(empty) == (None, ())
    src = _sequence_qualified(prioritized=prioritized)
    assert plan(src.serialize()) == (torch.device("cuda"), ())


@pytest.mark.parametrize("argument", ["width", "dto"])
def test_preparation_rejects_foreign_values_before_python_hooks(argument):
    owner = _sequence_qualified(prioritized=False)
    empty = owner.serialize()
    calls = []

    class Meta(type):
        def __eq__(cls, other):
            calls.append("metaclass equality")
            return False

    class Foreign(metaclass=Meta):
        def __repr__(self):
            calls.append("repr")
            return "<foreign>"

        def __eq__(self, other):
            calls.append("argument equality")
            return False

    value = Foreign()
    with pytest.raises(ValueError):
        if argument == "width":
            owner.prepare_serialized(empty, expected_obs_dim=value, lineage=None)
        else:
            owner.materialize_validated(value, lineage=None)
    assert calls == []
