"""Physical post-poison serialization of ordinary flat and prioritized replay suppliers."""

import hashlib
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from townlet.exploration.rng_custody import process_rng_domain
from townlet.training.prioritized_replay_buffer import PrioritizedReplayBuffer
from townlet.training.replay_buffer import ReplayBuffer
from townlet.training.state import RewardTensor


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archive(value):
    if type(value) is torch.Tensor:
        assert value.device.type == "cpu"
        return ["tensor", str(value.dtype), list(value.shape), sha(value.contiguous().numpy().tobytes())]
    if type(value) is np.ndarray:
        assert value.dtype.hasobject is False
        return ["ndarray", value.dtype.str, list(value.shape), sha(value.tobytes())]
    if isinstance(value, dict):
        return {key: archive(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [archive(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    assert value is None or type(value) in (str, int, float, bool), type(value)
    return value


def rng():
    def state(value):
        return sha(value.cpu().numpy().tobytes())
    return {
        "python": sha(pickle.dumps(random.getstate())),
        "numpy": sha(pickle.dumps(np.random.get_state())),
        "cpu": state(torch.get_rng_state()),
        "cuda": [state(torch.cuda.get_rng_state(i)) for i in range(2)],
    }


def measured(operation, target):
    events = []
    def profile(frame, event, arg):
        if event != "c_return":
            return
        if arg is torch._C._cuda_synchronize:
            events.append([time.monotonic_ns(), "sync", [torch._C._cuda_getDevice()]])
        elif getattr(arg, "__name__", None) == "cpu":
            tensor = getattr(arg, "__self__", None)
            if type(tensor) is torch.Tensor and tensor.is_cuda:
                events.append([time.monotonic_ns(), "tensor.cpu", [tensor.device.index]])
    start = time.monotonic_ns()
    sys.setprofile(profile)
    try:
        result = operation()
    finally:
        sys.setprofile(None)
    end = time.monotonic_ns()
    assert events and events[-1][1:] == ["sync", [target]]
    assert len(events) >= 2 and all(e[1] == "tensor.cpu" and e[2] == [target] for e in events[:-1])
    return result, dict(start_ns=start, end_ns=end, events=events)


def test_post_poison_ready_suppliers(record_property):
    assert torch.cuda.device_count() == 2
    start = time.monotonic_ns()
    physical = ["GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-") for i in range(2)]
    domain = process_rng_domain()
    assert not domain.status()[2]
    origin = ReplayBuffer(2, torch.device("cuda:0"))
    flat = ReplayBuffer(2, torch.device("cuda:0"))
    per = PrioritizedReplayBuffer(2, 1.0, 0.0, False, torch.device("cuda:1"))
    suppliers = {"flat": (flat, 0), "per": (per, 1)}
    expected = {}
    baselines = {}
    revisions = {}
    for i, owner in enumerate((origin, flat, per)):
        values = torch.tensor([[1.0, 2.0], [3.0, 4.0]]) + 10 * i
        scores = torch.tensor([1.0, 2.0])
        reward = RewardTensor(scores, extrinsic=scores, intrinsic=None, shaping=None, is_composed=False)
        owner.push_recorded(
            values, torch.tensor([0, 1]), reward, values + 1, torch.tensor([False, True]), torch.ones(2, 2, dtype=torch.bool)
        )
        expected[id(owner)] = values
    for family, (owner, target) in suppliers.items():
        assert owner.observations.device == torch.device("cuda", target)
        baselines[family] = archive(owner.serialize())
        revisions[family] = owner._replay_revision

    random.seed(8101)
    np.random.seed(8102)
    torch.random.default_generator.manual_seed(8103)
    for index in range(2):
        torch.cuda.default_generators[index].manual_seed(8104 + index)
    before = rng()
    real_sync = torch.cuda.synchronize
    injected = RuntimeError("BAC B6 fault after successful native completion")
    def poison(target):
        real_sync(target)
        raise injected
    def fail():
        with patch.object(torch.cuda, "synchronize", poison), pytest.raises(RuntimeError) as exc:
            origin.serialize()
        assert exc.value is injected
    _, fault = measured(fail, 0)
    assert domain._poison is injected
    with pytest.raises(RuntimeError, match="quarantined") as refused:
        origin.clear()
    assert rng() == before
    rows = {}
    for family, (owner, target) in suppliers.items():
        saved, interval = measured(owner.serialize, target)
        settled = archive(saved)
        assert settled == baselines[family] and torch.equal(saved["observations"], expected[id(owner)])
        saved["observations"].zero_()
        retained = owner.observations.cpu()
        assert torch.equal(retained, expected[id(owner)])
        assert owner._replay_revision == revisions[family] and domain._poison is injected
        assert rng() == before
        rows[family] = dict(interval=interval, target=target, before=baselines[family], after=settled,
                            revision=[revisions[family], owner._replay_revision], retained=retained.tolist(),
                            mutated=saved["observations"].tolist())
    refusals = {}
    class ForeignTensor(torch.Tensor):
        @classmethod
        def __torch_function__(cls, *args, **kwargs):
            raise AssertionError("foreign dispatch executed")
    for family, (owner, target) in suppliers.items():
        original = owner.observations
        try:
            owner.observations = original.as_subclass(ForeignTensor)
            with pytest.raises(RuntimeError, match="ordinary owned data") as denied:
                owner.serialize()
            refusals[family] = str(denied.value)
        finally:
            owner.observations = original
    for key in ("unit_ids", "priorities"):
        original = getattr(per, key)
        try:
            setattr(per, key, original.view(np.dtype(original.dtype, metadata={"diagnostic": []})))
            with pytest.raises(RuntimeError, match="ordinary owned data") as denied:
                per.serialize()
            refusals[key] = str(denied.value)
        finally:
            setattr(per, key, original)
    after = rng()
    assert before == after and domain._poison is injected
    record_property("bac_post_poison_b6_v1", json.dumps(dict(
        schema="bac-post-poison-b6-v1", pid=os.getpid(), start_identity=Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
        owner_sha256=sha(Path(__file__).read_bytes()), physical_uuids=physical, start_ns=start, end_ns=time.monotonic_ns(), fault=fault,
        cause=str(injected), refusal=str(refused.value), before=before, after=after, suppliers=rows, refusals=refusals,
    ), sort_keys=True))
