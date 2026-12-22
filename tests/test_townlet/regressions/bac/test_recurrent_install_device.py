"""Ordinary installation reads the selected, already materialized replay handle."""

from dataclasses import replace

import pytest
import torch
from test_replay_rng_custody import _episode, _uniform_options

from townlet.training.sequential_replay_buffer import SequentialReplayBuffer


def test_install_uses_materialized_storage_without_resolving_a_new_destination(monkeypatch):
    owner = SequentialReplayBuffer.for_replay(8, torch.device("cpu"), options=_uniform_options(), action_dim=2, legality_mode="captured")
    owner.store_captured_episode(
        _episode(),
        next_action_masks=torch.ones(3, 2, dtype=torch.bool),
        legality_recorded=torch.ones(3, dtype=torch.bool),
        collected_stage=0,
    )
    state = owner.serialize()
    handle = owner.prepare_serialized(state, expected_obs_dim=1, lineage=None)
    material = owner._prepared_payload(handle)
    expected = material.episodes[0]["observations"].clone()
    # Model an unindexed selector without admitting a physical allocation in this CPU control.
    selector = torch.device("cuda")
    owner.device = selector
    revision, token, original = owner._replay_prepared[handle]
    owner._replay_prepared[handle] = (revision, token, replace(original, device=selector))
    own = owner._own_fragment

    def clone(episode, *, device):
        assert device == episode["observations"].device
        return own(episode, device=device)

    monkeypatch.setattr(owner, "_own_fragment", clone)
    owner.load_prepared(handle, lineage=None)
    assert torch.equal(owner.episodes[0]["observations"], expected)
    assert owner.episodes[0]["observations"].data_ptr() != material.episodes[0]["observations"].data_ptr()
    with pytest.raises(ValueError, match="consumed"):
        owner.load_prepared(handle, lineage=None)


def test_foreign_install_refuses_before_caller_metaclass_or_handle_callbacks():
    calls = []

    class Meta(type):
        def __eq__(cls, other):
            calls.append("type equality")
            return False

    class Foreign(metaclass=Meta):
        def __hash__(self):
            calls.append("hash")
            return 42

        def __getattribute__(self, name):
            calls.append(name)
            return super().__getattribute__(name)

    owner = SequentialReplayBuffer.for_replay(8, torch.device("cpu"), options=_uniform_options(), action_dim=2, legality_mode="captured")
    with pytest.raises(ValueError, match="foreign"):
        owner.load_prepared(Foreign(), lineage=None)
    assert not calls


def test_stale_handle_refuses_before_planning_its_tensor_copies():
    owner = SequentialReplayBuffer.for_replay(8, torch.device("cpu"), options=_uniform_options(), action_dim=2, legality_mode="captured")
    owner.store_captured_episode(
        _episode(),
        next_action_masks=torch.ones(3, 2, dtype=torch.bool),
        legality_recorded=torch.ones(3, dtype=torch.bool),
        collected_stage=0,
    )
    handle = owner.prepare_serialized(owner.serialize(), expected_obs_dim=1, lineage=None)
    owner.clear()
    assert owner._replay_inventory("load_prepared", (handle,), {}) == (None, ())
    with pytest.raises(ValueError, match="destination changed"):
        owner.load_prepared(handle, lineage=None)
    assert not owner.episodes


@pytest.mark.parametrize("nested", [False, True])
def test_domain_stale_install_plans_no_copies_but_still_runs_refusing_operation(nested, monkeypatch):
    from contextlib import nullcontext

    from test_replay_rng_custody import _sequence_qualified

    from townlet.exploration.rng_custody import process_rng_domain

    owner = _sequence_qualified(prioritized=False)
    competitor = _sequence_qualified(prioritized=False)
    wire = owner.serialize()
    domain = process_rng_domain()
    parent = domain.operation(participant=owner.rng_participant, operation_kind="prepare", lineage=None) if nested else nullcontext(None)
    with domain.hold_restore_membership(lineage=None), parent as lineage:
        handle = owner.prepare_serialized(wire, expected_obs_dim=1, lineage=lineage)
        with domain.operation(participant=competitor.rng_participant, operation_kind="sample", lineage=lineage):
            pass
        revision, currency = domain._revision, domain._currency
        owner_revision = owner._replay_revision

        def unexpected(*args, **kwargs):
            pytest.fail("already stale installation attempted to inventory or copy storage")

        with monkeypatch.context() as patch:
            patch.setattr(owner, "_replay_inventory", unexpected)
            patch.setattr(owner, "_own_fragment", unexpected)
            with pytest.raises(ValueError, match="stale after"):
                owner.load_prepared(handle, lineage=lineage)
        assert owner._replay_revision == owner_revision and handle in owner._replay_prepared
        assert (domain._revision, domain._currency) == (revision + int(not nested), currency + 1)
        fresh = owner.prepare_serialized(wire, expected_obs_dim=1, lineage=lineage)
        owner.load_prepared(fresh, lineage=lineage)
        assert fresh not in owner._replay_prepared


def test_stale_token_planning_authenticates_participant_and_gate():
    from test_replay_rng_custody import _sequence_qualified

    from townlet.exploration.rng_custody import process_rng_domain

    owner = _sequence_qualified(prioritized=False)
    competitor = _sequence_qualified(prioritized=False)
    domain = process_rng_domain()
    handle = owner.prepare_serialized(owner.serialize(), expected_obs_dim=1, lineage=None)
    token = owner._replay_prepared[handle][1]
    with domain.admission(lineage=None) as gate:
        with pytest.raises(ValueError, match="participant"):
            domain._install_token_stale(gate=gate, participant=competitor.rng_participant, token=token)
        assert not domain._install_token_stale(gate=gate, participant=owner.rng_participant, token=token)
    with pytest.raises(ValueError, match="expired"):
        domain._install_token_stale(gate=gate, participant=owner.rng_participant, token=token)
