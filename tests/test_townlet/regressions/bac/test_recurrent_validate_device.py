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


def test_local_cpu_action_refusal_does_not_reach_later_archive(monkeypatch):
    from test_replay_rng_custody import _episode

    from townlet.training import historical_checkpoint as history
    from townlet.training.sequential_replay_buffer import SequentialReplayBuffer

    owner = _sequence_qualified(prioritized=False)
    wire = owner.serialize()
    legacy = SequentialReplayBuffer(8, torch.device("cpu"))
    legacy.store_episode(_episode())
    wire["historical_archives"] = [history._record(history.archive_standalone_replay(legacy.serialize()))]
    wire["episodes"][0]["actions"][0] = -1
    reached = []
    original = owner._plan_archive_record

    def observe(*args):
        reached.append(True)
        return original(*args)

    monkeypatch.setattr(owner, "_plan_archive_record", observe)
    with pytest.raises(ValueError, match="action vocabulary"):
        owner.validate_serialized(wire, expected_obs_dim=1)
    assert not reached


def test_local_inspection_returns_the_first_retained_width_error_before_reaching_the_next_archive():
    from test_recurrent_prepare_prefix import _legacy_wire

    from townlet.training.sequential_replay_buffer import SequentialReplayBuffer

    owner = SequentialReplayBuffer(8, torch.device("cpu"))
    for offset in (10, 20):
        owner.load_from_serialized(_legacy_wire(2, offset), lineage=None)
    inspection = {
        "inspection_kind": "sequential_replay_inspection",
        "inspection_version": 1,
        "legacy_transport": _legacy_wire(1, 0),
        "historical_archives": [],
    }
    device, reached = owner._replay_inventory("validate_serialized", (inspection,), {"expected_obs_dim": 1})
    assert device is None and any(item is owner._historical_archives[0] for item in reached)
    assert not any(item is owner._historical_archives[1] for item in reached)
    with pytest.raises(ValueError, match="obs_dim"):
        owner.validate_serialized(inspection, expected_obs_dim=1)
