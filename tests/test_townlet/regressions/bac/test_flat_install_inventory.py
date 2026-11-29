"""Flat replay installation inventories one issued payload and the archives it merges."""

import pytest
from test_replay_rng_custody import _flat, _per

from townlet.training.replay_contract import PreparedReplay


@pytest.mark.parametrize("priority", [False, True])
def test_install_inventory_excludes_unselected_staging_and_replaced_rows(priority, monkeypatch):
    owner = _per(local=False) if priority else _flat()
    wire = owner.serialize()
    unused = owner.prepare_serialized(wire, expected_obs_dim=1, lineage=None)
    selected = owner.prepare_serialized(wire, expected_obs_dim=1, lineage=None)
    material = owner._prepared_payload(selected)

    def inspect(values):
        assert len(values) == 2
        assert values[0] is material and values[1] is owner._historical_archives
        return ()

    monkeypatch.setattr(owner, "_replay_cuda_devices", inspect)
    assert owner._device_plan("load_prepared", (selected,), {}, admitted=True) == (None, ())
    assert unused in owner._replay_prepared


@pytest.mark.parametrize("priority", [False, True])
def test_invalid_handle_has_no_install_inventory(priority, monkeypatch):
    owner = _per(local=False) if priority else _flat()

    def inspect(values):
        assert values == ()
        return ()

    monkeypatch.setattr(owner, "_replay_cuda_devices", inspect)
    assert owner._device_plan("load_prepared", (object.__new__(PreparedReplay),), {}, admitted=True) == (None, ())
