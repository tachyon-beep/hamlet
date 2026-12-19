"""Current PER wire admission must precede every restore effect."""

import copy

import numpy as np
import pytest
import torch

from townlet.training.prioritized_replay_buffer import PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION, PrioritizedReplayBuffer


def buffer():
    return PrioritizedReplayBuffer(
        3, 0.6, 0.4, True, torch.device("cpu"), sampling_mode="successive_without_replacement", rng=np.random.default_rng(10)
    )


@pytest.mark.parametrize("version", [4, 5, 6, 8, True])
def test_per_current_version_required_before_install(version):
    owner = buffer()
    owner.configure_sampling(sampling_mode="independent_with_replacement", rng=np.random.default_rng(824), origin="authored")
    data = owner.serialize()
    assert data["format_version"] == PRIORITIZED_REPLAY_BUFFER_FORMAT_VERSION
    handle = owner.prepare_serialized(data, expected_obs_dim=None, lineage=None)
    damaged = copy.deepcopy(data)
    damaged["format_version"] = version
    with pytest.raises(ValueError, match="format_version"):
        owner.load_from_serialized(damaged, lineage=None)
    with pytest.raises(ValueError, match="format_version"):
        owner.prepare_serialized(damaged, expected_obs_dim=None, lineage=None)
    owner.load_prepared(handle, lineage=None)
    after = owner.serialize()
    np.testing.assert_array_equal(after["unit_ids"], data["unit_ids"])
    assert after["sampling_rng"] == data["sampling_rng"]


def test_per_has_no_mode_dispatch():
    assert not hasattr(buffer(), "load_for_mode")


def test_obsolete_sampler_origin_refuses_without_mutating_owner():
    owner = buffer()
    generator = np.random.default_rng(824)
    owner.configure_sampling(sampling_mode="independent_with_replacement", rng=generator, origin="authored")
    before = owner.serialize()
    with pytest.raises(ValueError, match="sampling_origin"):
        owner.configure_sampling(sampling_mode="independent_with_replacement", rng=generator, origin="bac-options-v1")

    damaged = copy.deepcopy(before)
    damaged["sampling_origin"] = "bac-options-v1"
    with pytest.raises(ValueError, match="sampling_origin"):
        owner.load_from_serialized(damaged, lineage=None)
    after = owner.serialize()
    assert after["sampling_origin"] == before["sampling_origin"]
    assert after["sampling_rng"] == before["sampling_rng"]
