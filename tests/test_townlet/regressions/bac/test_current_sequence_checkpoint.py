"""Sequence admission checks both the generation and the configured priority policy."""

import copy

import pytest

from tests.test_townlet.regressions.bac.test_recurrent_per import DEVICE, _per, _request, _same, _store, _uniform_options
from tests.test_townlet.regressions.bac.test_sequence_history import old_state
from townlet.population.vectorized import POPULATION_CHECKPOINT_FORMAT_VERSION, POPULATION_CHECKPOINT_KEYS
from townlet.training.checkpoint_utils import _validate_native_replay_header
from townlet.training.sequential_replay_buffer import (
    SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION,
    SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION,
    SequentialReplayBuffer,
)


@pytest.mark.parametrize("prioritized", [False, True])
def test_current_sequence_rejects_obsolete_versions_before_replacing_rows(prioritized):
    owner = (
        _per()
        if prioritized
        else SequentialReplayBuffer.for_replay(32, DEVICE, options=_uniform_options(), action_dim=3, legality_mode="captured")
    )
    _store(owner, 3)
    state = owner.serialize()
    assert state["format_version"] == (
        SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION if prioritized else SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION
    )
    assert ("priority_state" in state) == prioritized
    mixed = copy.deepcopy(state)
    if prioritized:
        mixed.pop("priority_state")
    else:
        mixed["priority_state"] = {}
    with pytest.raises(ValueError, match="key set"):
        owner.load_from_serialized(mixed, lineage=None)
    _same(owner.serialize(), state)
    obsolete = set(range(5, SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION)) - {SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION}
    for version in (*sorted(obsolete), True, 10.0):
        damaged = copy.deepcopy(state)
        damaged["format_version"] = version
        with pytest.raises(ValueError, match="format_version"):
            owner.load_from_serialized(damaged, lineage=None)
        _same(owner.serialize(), state)


def test_uniform_cannot_initialize_priorities_on_configured_target():
    uniform = SequentialReplayBuffer.for_replay(32, DEVICE, options=_uniform_options(), action_dim=3, legality_mode="captured")
    _store(uniform, 3)
    target = _per()
    before = target.serialize()
    with pytest.raises(ValueError, match="replay_options"):
        target.load_from_serialized(uniform.serialize(), lineage=None)
    _same(target.serialize(), before)


def test_checkpoint_admission_rejects_a_replay_tag_that_disagrees_with_the_wire_version():
    uniform = SequentialReplayBuffer.for_replay(32, DEVICE, options=_uniform_options(), action_dim=3, legality_mode="captured")
    replay = uniform.serialize()
    population = dict.fromkeys(POPULATION_CHECKPOINT_KEYS) | {
        "version": POPULATION_CHECKPOINT_FORMAT_VERSION,
        "replay_buffer": replay,
    }
    _validate_native_replay_header(population)
    replay["replay_options"] = _per().serialize()["replay_options"]
    with pytest.raises(ValueError, match="replay_options tag disagrees with its format_version"):
        _validate_native_replay_header(population)


def test_vector_tick_priority_checkpoint_refuses_at_version_gate():
    owner = _per()
    _store(owner, 3)
    before = owner.serialize()
    previous = copy.deepcopy(before)
    previous["format_version"] = 11
    priority = previous["priority_state"]
    priority["beta_vector_tick_horizon"] = priority.pop("beta_episode_horizon")
    priority["current_vector_tick"] = priority.pop("completed_episodes")

    with pytest.raises(
        ValueError,
        match=(
            f"current format_version {SEQUENTIAL_REPLAY_BUFFER_FORMAT_VERSION} or "
            f"{SEQUENTIAL_PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION}; got 11"
        ),
    ):
        owner.load_from_serialized(previous, lineage=None)
    _same(owner.serialize(), before)


def test_live_uniform_owner_bootstraps_priority_without_importing_wire():
    uniform = SequentialReplayBuffer.for_replay(32, DEVICE, options=_uniform_options(), action_dim=3, legality_mode="captured")
    _store(uniform, 4, terminal=True)
    source = uniform.serialize()
    target = _per(tick=17)
    _store(target, 3, start=100)
    target.sample_batch(_request(target, 2), lineage=None)
    before = target.serialize()["priority_state"]
    assert before["next_unit_id"] > 0
    target.initialize_from_uniform_replay(uniform, lineage=None)
    adopted = target.serialize()
    for field in source.keys() - {"format_version", "replay_options"}:
        _same(adopted[field], source[field])
    assert adopted["replay_options"] == target.replay_options.model_dump()
    assert adopted["replay_options"]["type"] == "sequential_prioritized"
    priority = adopted["priority_state"]
    assert priority["initialization"] == {"kind": "current_uniform_owner"}
    assert priority["domains"] == [] and priority["max_priority"] == 1.0
    for field in ("origin", "rng", "completed_episodes", "beta", "next_unit_id"):
        _same(priority[field], before[field])
    _same(uniform.serialize(), source)
    peer = _per(tick=17)
    peer.load_from_serialized(adopted, lineage=None)
    _same(peer.serialize(), adopted)
    sample = peer.sample_batch(_request(peer, 2), lineage=None)
    assert min(sample.unit_ids.tolist()) >= before["next_unit_id"] and sample.legality_recorded.any()
    for wrong in (source, target, SequentialReplayBuffer(32, DEVICE)):
        with pytest.raises(ValueError, match="uniform"):
            target.initialize_from_uniform_replay(wrong, lineage=None)
        _same(target.serialize(), adopted)


@pytest.mark.parametrize("route", ["validate", "prepare", "load"])
@pytest.mark.parametrize("version", [5, 6, 7, 8, 9])
def test_obsolete_sequence_preserves_previous_genuine_handle(route, version):
    target = _per()
    _store(target, 3)
    before = target.serialize()
    if version == 5:
        _, original = old_state(True)
    else:
        original = {**copy.deepcopy(before), "format_version": version}
    prepared = target.prepare_serialized(before, expected_obs_dim=2, lineage=None)
    with pytest.raises(ValueError, match="format_version"):
        if route == "validate":
            target.validate_serialized(original, expected_obs_dim=2)
        elif route == "prepare":
            target.prepare_serialized(original, expected_obs_dim=2, lineage=None)
        else:
            target.load_from_serialized(original, lineage=None)
    target.load_prepared(prepared, lineage=None)
    _same(target.serialize(), before)
