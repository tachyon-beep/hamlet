"""A proven CPU refusal terminates the restore prefix before a later archive."""

import pytest
import torch
from test_replay_rng_custody import _episode, _sequence_qualified

from townlet.training import historical_checkpoint as history
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer


@pytest.mark.parametrize("fault", ["action", "finite", "mask", "flag", "id", "id_bound"])
@pytest.mark.parametrize("route", ["prepare_serialized", "prepare_for_mode"])
def test_cpu_row_refusal_precedes_later_archive_inventory(fault, route, monkeypatch):
    owner = _sequence_qualified(prioritized=False)
    state = owner.serialize()
    legacy = SequentialReplayBuffer(8, torch.device("cpu"))
    legacy.store_episode(_episode())
    state["historical_archives"] = [history._record(history.archive_standalone_replay(legacy.serialize()))]
    row = state["episodes"][0]
    if fault == "action":
        row["actions"][0] = -1
    elif fault == "finite":
        row["observations"][0, 0] = float("nan")
    elif fault == "mask":
        row["next_action_masks"][0].zero_()
    elif fault == "flag":
        row["legality_recorded"][0] = False
    elif fault == "id":
        row["transition_ids"][0] = -1
    else:
        state["next_transition_id"] = int(row["transition_ids"][-1])
    reached = []
    original = owner._plan_archive_record

    def observe(*args):
        reached.append(True)
        return original(*args)

    monkeypatch.setattr(owner, "_plan_archive_record", observe)
    owner.device = torch.device("cuda")
    kwargs = {"expected_obs_dim": 1, "lineage": None}
    if route == "prepare_for_mode":
        kwargs["requested_mode"] = "auto"
    assert owner._device_plan(route, (state,), kwargs, admitted=True) == (None, ())
    assert not reached
    with pytest.raises(ValueError):
        getattr(owner, route)(state, **kwargs)
    assert not reached


def test_cpu_archive_width_refusal_precedes_next_archive_in_import_inventory():
    target = _sequence_qualified(prioritized=False)
    target.clear()
    archives = []
    for width in (2, 1):
        legacy = SequentialReplayBuffer(8, torch.device("cpu"))
        episode = _episode()
        for name in ("observations", "next_observations"):
            episode[name] = episode[name].repeat(1, width)
        legacy.store_episode(episode)
        archives.append(history.archive_standalone_replay(legacy.serialize()))
    device, reached = target._replay_inventory("prepare_archived_import", (tuple(archives),), {"expected_obs_dim": 1, "lineage": None})
    assert device is None and len(reached) == 1 and reached[0] is archives[0]
    with pytest.raises(ValueError, match="obs_dim"):
        target.prepare_archived_import(tuple(archives), expected_obs_dim=1, lineage=None)


def _legacy_wire(width, offset):
    old = SequentialReplayBuffer(8, torch.device("cpu"))
    rows = _episode()
    for key in ("observations", "next_observations"):
        rows[key] = rows[key].repeat(1, width) + offset
    old.store_episode(rows)
    return old.serialize()


@pytest.mark.parametrize("route", ["prepare_serialized", "prepare_for_mode"])
def test_inspection_stops_at_the_first_incompatible_retained_archive_before_allocation(route):
    owner = SequentialReplayBuffer(8, torch.device("cpu"))
    for offset in (10, 20):
        owner.load_from_serialized(_legacy_wire(2, offset), lineage=None)
    assert not owner.episodes and len(owner.historical_archives) == 2
    owner.device = torch.device("cuda")
    state = {
        "inspection_kind": "sequential_replay_inspection",
        "inspection_version": 1,
        "legacy_transport": _legacy_wire(1, 0),
        "historical_archives": [],
    }
    kwargs = {"expected_obs_dim": 1, "lineage": None}
    if route == "prepare_for_mode":
        kwargs["requested_mode"] = "auto"
    device, sources = owner._replay_inventory(route, (state,), kwargs)
    assert device is None
    assert any(item is owner._historical_archives[0] for item in sources)
    assert not any(item is owner._historical_archives[1] for item in sources)
    with pytest.raises(ValueError, match="obs_dim"):
        getattr(owner, route)(state, **kwargs)


@pytest.mark.parametrize("fault", ["width", "version", "count", "digest", "policy"])
def test_embedded_archive_known_metadata_refusal_precedes_next_source(fault):
    owner = _sequence_qualified(prioritized=False)
    state = owner.serialize()
    first = history._record(history.archive_standalone_replay(_legacy_wire(2 if fault == "width" else 1, 0)))
    second = history._record(history.archive_standalone_replay(_legacy_wire(1, 1)))
    for key, value in first["original_state"]["episodes"][0].items():
        if type(value) is torch.Tensor:
            first["original_state"]["episodes"][0][key] = value.to("meta")
    if fault == "version":
        first["source_formats"]["replay"] = 1
    if fault == "count":
        first["archived_row_count"] += 1
    if fault == "digest":
        first["source_digest"] = "corrupt"
    if fault == "policy":
        first["approval_reference"] = torch.tensor(0)
    state["historical_archives"] = [first, second]
    device, sources = owner._replay_inventory("prepare_serialized", (state,), {"expected_obs_dim": 1, "lineage": None})
    assert device is None
    assert not any(value is second["original_state"] for value in sources)


@pytest.mark.parametrize("negative", [True, False])
def test_mixed_standalone_archive_checks_cpu_actions_before_reaching_retained_archive(negative):
    owner = SequentialReplayBuffer(8, torch.device("cpu"))
    owner.load_from_serialized(_legacy_wire(1, 20), lineage=None)
    state = _legacy_wire(1, 2)
    first = state["episodes"][0]
    for key, value in first.items():
        if type(value) is torch.Tensor:
            first[key] = value.to("meta")
    second = _legacy_wire(1, 4)["episodes"][0]
    if negative:
        second["actions"][1] = -1
    state["episodes"].append(second)
    state["num_transitions"] += len(second["actions"])
    _, sources = owner._replay_inventory("prepare_serialized", (state,), {"expected_obs_dim": 1, "lineage": None})
    assert any(value is state for value in sources)
    assert any(value is owner._historical_archives[0] for value in sources) is (not negative)
