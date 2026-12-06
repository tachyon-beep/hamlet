"""Already invalid flat installs still enter the refusing operation without touching storage."""

from contextlib import nullcontext

import pytest
import torch
from test_replay_rng_custody import _flat, _per

from townlet.exploration.rng_custody import process_rng_domain


@pytest.mark.parametrize("prioritized", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("stale", ["owner", "domain"])
def test_refusal_precedes_storage_inventory_and_copies(prioritized, nested, stale, monkeypatch):
    owner = _per(local=False) if prioritized else _flat()
    competitor = _flat()
    wire = owner.serialize()
    domain = process_rng_domain()
    parent = domain.operation(participant=owner.rng_participant, operation_kind="prepare", lineage=None) if nested else nullcontext(None)
    with parent as lineage:
        handle = owner.prepare_serialized(wire, expected_obs_dim=1, lineage=lineage)
        if stale == "owner":
            owner.clear()
            message = "destination changed"
        else:
            with domain.operation(participant=competitor.rng_participant, operation_kind="sample", lineage=lineage):
                pass
            message = "stale after"
        before = owner._replay_revision, domain._revision, domain._currency
        storage = owner.observations

        def unexpected(*args, **kwargs):
            pytest.fail("stale install attempted storage planning or copies")

        with monkeypatch.context() as patch:
            patch.setattr(owner, "_device_plan", unexpected)
            patch.setattr(torch.Tensor, "clone", unexpected)
            with pytest.raises(ValueError, match=message):
                owner.load_prepared(handle, lineage=lineage)
        assert owner.observations is storage and handle in owner._replay_prepared
        assert (owner._replay_revision, domain._revision, domain._currency) == (before[0], before[1] + int(not nested), before[2] + 1)
        fresh = owner.prepare_serialized(wire, expected_obs_dim=1, lineage=lineage)
        owner.load_prepared(fresh, lineage=lineage)
        assert torch.equal(owner.observations[:3], wire["observations"])
        assert fresh not in owner._replay_prepared
