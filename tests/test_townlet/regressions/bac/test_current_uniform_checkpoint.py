"""Only the current uniform replay format may install active transitions."""

import pytest
import torch

from tests.test_townlet.regressions.bac.test_uniform_history import _equal
from townlet.training.replay_buffer import ReplayBuffer


def populated() -> ReplayBuffer:
    buffer = ReplayBuffer(8, torch.device("cpu"))
    observations = torch.tensor([[2.0, 3.0]])
    buffer.push_recorded(
        observations,
        torch.tensor([0]),
        torch.tensor([0.75]),
        observations + 1,
        torch.tensor([False]),
        torch.tensor([[False, True]]),
        collected_stage=0,
    )
    return buffer


@pytest.mark.parametrize("previous_version", [4, 5])
def test_obsolete_live_uniform_refused_before_mutation(previous_version):
    buffer = populated()
    before = buffer.serialize()
    previous = {**before, "format_version": previous_version}
    handle = buffer.prepare_serialized(before, expected_obs_dim=2, lineage=None)
    for operation in (
        lambda: buffer.load_from_serialized(previous, lineage=None),
        lambda: buffer.validate_serialized(previous, expected_obs_dim=2),
        lambda: buffer.prepare_serialized(previous, expected_obs_dim=2, lineage=None),
    ):
        with pytest.raises(ValueError, match="format_version"):
            operation()
        _equal(buffer.serialize(), before)
    buffer.load_prepared(handle, lineage=None)
    _equal(buffer.serialize(), before)
