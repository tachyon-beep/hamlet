"""Real CUDA post-poison supplier controls. Each family gets its own process."""

from __future__ import annotations

import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from townlet.exploration.rng_custody import process_rng_domain
from townlet.training.prioritized_replay_buffer import PrioritizedReplayBuffer
from townlet.training.replay_buffer import ReplayBuffer
from townlet.training.replay_contract import _cpu_archive_data, _ordinary_serializer_cpu_only
from townlet.training.state import RewardTensor


def _exercise(family: str) -> None:
    device = torch.device("cuda:0")

    def owner() -> ReplayBuffer | PrioritizedReplayBuffer:
        return ReplayBuffer(2, device) if family == "flat" else PrioritizedReplayBuffer(2, 1.0, 0.0, False, device)

    origin, healthy = owner(), owner()
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    scores = torch.tensor([1.0, 2.0])
    reward = RewardTensor(scores, extrinsic=scores, intrinsic=None, shaping=None, is_composed=False)
    for buffer in (origin, healthy):
        buffer.push_recorded(
            values, torch.tensor([0, 1]), reward, values + 1, torch.tensor([False, True]), torch.ones(2, 2, dtype=torch.bool)
        )
    domain = process_rng_domain()
    real_sync = torch.cuda.synchronize
    injected = RuntimeError("injected after real synchronization")

    def fail_after_sync(index: int) -> None:
        real_sync(index)
        raise injected

    with patch.object(torch.cuda, "synchronize", fail_after_sync), pytest.raises(RuntimeError) as fault:
        origin.serialize()
    assert fault.value is injected and domain.status()[2]
    with pytest.raises(RuntimeError, match="quarantined"):
        origin.clear()
    before_cpu, before_gpu = torch.get_rng_state(), torch.cuda.get_rng_state(0)
    revision = healthy._replay_revision
    with patch.object(torch.cuda, "synchronize", wraps=real_sync) as completed:
        saved = healthy.serialize()
    completed.assert_called_once_with(0)
    assert saved["observations"].device.type == "cpu" and torch.equal(saved["observations"], values)
    saved["observations"].zero_()
    assert healthy.observations is not None and torch.equal(healthy.observations.cpu(), values)
    assert healthy._replay_revision == revision and domain.status()[2]
    assert torch.equal(torch.get_rng_state(), before_cpu) and torch.equal(torch.cuda.get_rng_state(0), before_gpu)

    if isinstance(healthy, PrioritizedReplayBuffer):
        for key in ("priorities", "unit_ids"):
            values_before = getattr(healthy, key)
            marked = values_before.view(np.dtype(values_before.dtype, metadata={"diagnostic": []}))
            setattr(healthy, key, marked)
            try:
                with pytest.raises(RuntimeError, match="ordinary owned data"):
                    healthy.serialize()
            finally:
                setattr(healthy, key, values_before)

    class ForeignTensor(torch.Tensor):
        @classmethod
        def __torch_function__(cls, *args, **kwargs):
            raise AssertionError("foreign tensor dispatch")

    healthy.observations = healthy.observations.as_subclass(ForeignTensor)
    with pytest.raises(RuntimeError, match="ordinary owned data"):
        healthy.serialize()


def test_cpu_archive_requires_attribute_free_ordered_dictionary() -> None:
    plain = OrderedDict([("value", torch.tensor(1))])
    assert _cpu_archive_data({"nested": plain}, set())
    setattr(plain, "diagnostic", "inert marker")
    assert not _cpu_archive_data({"nested": plain}, set())


@pytest.mark.parametrize("key", ("priorities", "unit_ids"))
def test_per_metadata_requires_unannotated_dtype(key: str) -> None:
    owner = PrioritizedReplayBuffer(2, 1.0, 0.0, False, torch.device("cpu"))
    assert _ordinary_serializer_cpu_only(owner) is True
    array = getattr(owner, key)
    setattr(owner, key, array.view(np.dtype(array.dtype, metadata={"diagnostic": []})))
    assert _ordinary_serializer_cpu_only(owner) is None


@pytest.mark.gpu
@pytest.mark.parametrize("family", ("flat", "per"))
def test_post_poison_serialization_on_ready_device(family: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires a physical CUDA device")
    subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), family], check=True, timeout=60)


if __name__ == "__main__":
    _exercise(sys.argv[1])
