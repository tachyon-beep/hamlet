"""Local recurrent checkpoint validation takes source-only custody while producing owned data."""

from contextlib import contextmanager
from types import MappingProxyType

import pytest
import torch
from test_replay_rng_custody import _sequence_qualified


@pytest.mark.parametrize("prioritized", [False, True])
def test_validation_uses_source_only_local_custody_and_returns_independent_rows(monkeypatch, prioritized):
    source = _sequence_qualified(prioritized=prioritized)
    owner = _sequence_qualified(prioritized=prioritized)
    raw = source.serialize()
    owner.device = torch.device("cuda")
    raw_view = MappingProxyType(raw)
    entered = []
    guard = owner._local_operation

    @contextmanager
    def observe(route, args, kwargs, *, mutation):
        with guard(route, args, kwargs, mutation=mutation):
            entered.append((route, mutation, owner._replay_scope[1]))
            yield

    monkeypatch.setattr(owner, "_local_operation", observe)
    dto = owner.validate_serialized(raw_view, expected_obs_dim=1)
    assert entered == [("validate_serialized", False, None)]
    observations = dto.episodes[0]["observations"]
    assert torch.equal(observations, raw["episodes"][0]["observations"])
    assert observations.data_ptr() != raw["episodes"][0]["observations"].data_ptr()
    assert owner._replay_scope is None


def test_width_refusal_local_validation_does_not_activate_the_configured_target():
    owner = _sequence_qualified(prioritized=False)
    raw = owner.serialize()
    owner.device = torch.device("cuda")
    assert owner._device_plan("validate_serialized", (raw,), {"expected_obs_dim": 8}, admitted=False) == (None, ())
    with pytest.raises(ValueError, match="width"):
        owner.validate_serialized(raw, expected_obs_dim=8)
