import hashlib
import json
import os
import sys
import time
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

import numpy as np
import pytest
import torch
from owner_cuda_cross_device import make
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from townlet.exploration.rng_custody import process_rng_domain
from townlet.training.replay_contract import ReplayCustody, ReplayRequest
from townlet.training.state import RewardTensor


def canonical(value):
    if isinstance(value, torch.Tensor):
        return dict(dtype=str(value.dtype), shape=list(value.shape), rows=value.cpu().tolist())
    if isinstance(value, np.ndarray):
        return dict(dtype=str(value.dtype), shape=list(value.shape), rows=value.tolist())
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def replay_probe(family, route, dual):
    source = torch.device("cuda:0")
    recurrent = family.startswith("sequence")
    owner = make(family, source)
    expected_rows = [[float(i), float(i + 1)] for i in range(0, 8, 2)]
    values = torch.tensor(expected_rows)
    flat = torch.arange(4, dtype=torch.float32)
    masks = torch.ones(4, 2, dtype=torch.bool)
    if recurrent:
        episode = dict(
            observations=values,
            actions=flat.long() % 2,
            rewards=flat,
            next_observations=values + 1,
            rewards_extrinsic=None,
            rewards_intrinsic=None,
            rewards_shaping=None,
            dones=torch.tensor([False, False, False, True]),
        )
        owner.store_captured_episode(episode, next_action_masks=masks, legality_recorded=torch.ones(4, dtype=torch.bool))
    else:
        rewards = RewardTensor(flat, extrinsic=flat, intrinsic=None, shaping=None, is_composed=False)
        owner.push_recorded(values, flat.long() % 2, rewards, values + 1, flat.bool(), masks)
    request = (
        ReplayRequest(1, 2, 1, "successive_without_replacement", "fixed_full", "window_mean")
        if recurrent
        else ReplayRequest(
            2, 1, 0, "uniform_without_replacement" if family == "flat" else "successive_without_replacement", "feedforward", "transition"
        )
    )
    devices = (source, torch.device("cuda:1")) if dual else (source,)
    saved = owner.serialize()
    cuda = torch.cuda
    original = cuda.synchronize
    streams = [cuda.Stream(device=i) for i in (0, 1)]
    assert cuda.device_count() == 2
    if dual:
        owner.device = torch.device("cuda:1")
    attempt, go = Event(), Event()
    errors = []
    events = []
    calls = []
    markers = []
    operations = []
    last = {}
    latest_dispatch = {}
    intervals = {}
    phase = "outside"
    in_observation = False

    def record(label):
        events.append([label, time.monotonic_ns()])

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if in_observation:
                return result
            for x in tree_leaves((args, kwargs, result)):
                if isinstance(x, torch.Tensor) and x.is_cuda and x.numel():
                    last[x.device.index] = x
                    index = x.device.index
                    stream = cuda.current_stream(index)
                    dispatched = cuda.Event()
                    dispatched.record(stream)
                    operations.append([str(func), index, time.monotonic_ns()])
                    latest_dispatch[index] = (len(operations) - 1, dispatched, stream.cuda_stream)
            return result

    def observe_clear(frame, event, arg):
        if (
            not attempt.is_set()
            and event == "call"
            and frame.f_code is ReplayCustody._owner_operation.__wrapped__.__code__
            and frame.f_locals.get("self") is owner
        ):
            record("clear_at_lock")
            attempt.set()
        if event == "call" and frame.f_code is type(owner).clear.__wrapped__.__code__:
            record("clear_body")
            assert markers and all(marker.query() for marker in markers)

    def clear():
        try:
            assert go.wait(20)
            sys.setprofile(observe_clear)
            owner.clear()
            record("cleared")
        except BaseException as e:
            errors.append(repr(e))
        finally:
            sys.setprofile(None)

    def complete(device):
        nonlocal in_observation
        in_observation = True
        i = int(device) if isinstance(device, int) else torch.device(device).index
        assert i in (0, 1)
        stream = streams[i]
        witness_input = last.get(i)
        if witness_input is None:
            # A parent may complete an enrolled device with no new output.
            witness_input = torch.ones(1, device=i)
        # Connect a timed event to work produced by the replay operation on its real stream.
        native = latest_dispatch.get(i)
        if native is not None:
            stream.wait_event(native[1])
        stream.wait_stream(cuda.current_stream(i))
        with cuda.stream(stream):
            witness = witness_input.flatten()[:1].float().add(7)
            marker = cuda.Event()
            cuda._sleep(180_000_000)
            marker.record()
            pending = not marker.query()
            enqueued = time.monotonic_ns()
        markers.append(marker)
        go.set()
        assert attempt.wait(10)
        record("before_sync")
        before = time.monotonic_ns()
        pending_at_sync = not marker.query()
        original(i)
        after = time.monotonic_ns()
        record("after_sync")
        calls.append(
            dict(
                index=i,
                phase=phase,
                covered_dispatch=None if native is None else native[0],
                dispatch_event_complete=None if native is None else native[1].query(),
                producer_stream=None if native is None else native[2],
                marker_stream=stream.cuda_stream,
                enqueued=enqueued,
                before=before,
                after=after,
                pending_at_sync=pending_at_sync,
                pending=pending,
                complete=marker.query(),
                had_replay_tensor=i in last,
                value=witness.cpu().tolist(),
            )
        )
        in_observation = False

    thread = Thread(target=clear, daemon=True)
    thread.start()
    with Observe(), patch.object(cuda, "synchronize", complete):

        def leaf():
            nonlocal phase
            phase = "leaf"
            entered = time.monotonic_ns()
            if route.endswith("sample"):
                owner.sample_batch(request, lineage=parent)
            elif route.endswith("prepare"):
                owner.prepare_serialized(saved, expected_obs_dim=2, lineage=parent)
            else:
                assert route == "serialize"
                owner.serialize()
            intervals["leaf"] = [entered, time.monotonic_ns()]
            phase = "outer"

        parent = None
        if route.startswith("nested"):
            phase = "outer"
            entered = time.monotonic_ns()
            with owner.cuda_preflight(anticipated_devices=devices):
                with process_rng_domain().operation(
                    participant=owner.rng_participant, operation_kind=route.split("-")[1], lineage=None
                ) as parent:
                    leaf()
            intervals["outer"] = [entered, time.monotonic_ns()]
        else:
            leaf()
        phase = "outside"
    thread.join(10)
    assert not errors and not thread.is_alive(), errors
    for target, (last_ordinal, event, _) in latest_dispatch.items():
        relevant = [call for call in calls if call["phase"] == "leaf" and call["index"] == target]
        assert len(relevant) == 1, ("missing leaf completion", target)
        covered = relevant[0]
        assert (
            covered["covered_dispatch"] == last_ordinal
            and operations[last_ordinal][2] < covered["enqueued"]
            and covered["dispatch_event_complete"] is True
            and event.query()
        ), ("uncovered target dispatch", target, last_ordinal, covered)
    return dict(
        intervals=intervals,
        events=events,
        operations=operations,
        completions=calls,
        remaining=len(owner),
        serialized=canonical(owner.serialize()),
        storage_cleared=(not owner.episodes if recurrent else owner.observations is None),
    )


def union_probe(parent_scope, parent_index):
    cuda = torch.cuda
    child_index = 1 - parent_index

    class Owner:
        pass

    owners = [Owner(), Owner()]
    d = process_rng_domain()

    def register(o, indices):
        return d.register(owner=o, cuda_devices=indices, entrypoints=frozenset({"parent", "prepare"}))

    p = register(owners[0], (0, 1))
    c = register(owners[1], (0, 1) if parent_scope == "full" else (child_index,))
    streams = [cuda.Stream(device=i) for i in range(2)]
    values = []
    for i in range(2):
        with cuda.stream(streams[i]):
            values.append(torch.zeros(8, device=i))
        streams[i].synchronize()
    pending = {}
    queues = []
    calls = []
    sync = cuda.synchronize

    def enqueue(i, tag, cycles):
        with cuda.stream(streams[i]):
            values[i].add_(1)
            ev = cuda.Event()
            cuda._sleep(cycles)
            ev.record()
            assert not ev.query()
        pending[i] = ev
        queues.append(dict(index=i, tag=tag, at=time.monotonic_ns(), pending=True))

    def complete(i):
        e = pending[i]
        before = e.query()
        start = time.monotonic_ns()
        sync(i)
        calls.append(dict(index=i, phase=phase, start=start, end=time.monotonic_ns(), already_completed=before, done=e.query()))
        assert e.query()

    args = dict(participant=p, operation_kind="parent", lineage=None)
    outer = d.operation(**args) if parent_scope == "full" else d.device_operation(**args, cuda_devices=(parent_index,))
    with patch.object(cuda, "synchronize", complete):
        with outer as parent:
            enqueue(parent_index, "parent", 700_000_000)
            phase = "nested"
            args = dict(participant=c, operation_kind="prepare", lineage=parent)
            inner = d.device_operation(**args, cuda_devices=(child_index,)) if parent_scope == "full" else d.operation(**args)
            with inner as child:
                assert child is parent
                enqueue(child_index, "child", 70_000_000)
            assert [r["index"] for r in calls] == [child_index]
            unrelated_still_pending = not pending[parent_index].query()
            assert unrelated_still_pending
            phase = "outer"
        assert [r["index"] for r in calls] == [child_index, 0, 1]
    assert all(v.cpu().tolist() == [1.0] * 8 for v in values)
    for member in (c, p):
        d.unregister(participant=member)
    return dict(queues=queues, calls=calls, unrelated_pending=unrelated_still_pending, values=[v.cpu().tolist() for v in values])


REPLAY_CASES = [
    (family, route, "single")
    for family in ("flat", "per", "sequence", "sequence-per")
    for route in ("sample", "prepare", "serialize", "nested-sample")
] + [(family, route, "dual") for family in ("flat", "per") for route in ("prepare", "sample", "nested-prepare", "nested-sample")]


def observe(record_property, case, fn):
    assert torch.cuda.device_count() == 2
    physical = ["GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-") for i in range(2)]
    assert physical == os.environ["CUDA_VISIBLE_DEVICES"].split(",") and len(set(physical)) == 2
    start = time.monotonic_ns()
    details = fn()
    end = time.monotonic_ns()
    record_property(
        "bac_cuda_async_v1",
        json.dumps(
            dict(
                schema="bac-async-owner-v1",
                case=case,
                physical=physical,
                pid=os.getpid(),
                birth=Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
                start_ns=start,
                end_ns=end,
                details=details,
                owner=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            )
        ),
    )


@pytest.mark.parametrize("family,route,scope", REPLAY_CASES)
def test_replay_completion(family, route, scope, record_property):
    observe(record_property, [family, route, scope], lambda: replay_probe(family, route, scope == "dual"))


@pytest.mark.parametrize("scope,index", [(scope, i) for scope in ("full", "subset") for i in (0, 1)])
def test_union_completion(scope, index, record_property):
    observe(record_property, [scope, index], lambda: union_probe(scope, index))


def test_empty_cpu_completion(record_property):
    def probe():
        accesses = []

        class ForbiddenCUDA:
            def __getattr__(self, name):
                accesses.append(name)
                raise AssertionError(name)

        class Owner:
            pass

        owner = Owner()
        domain = process_rng_domain()
        registered = domain.register(owner=owner, cuda_devices=(), entrypoints=frozenset({"prepare"}))
        cpu_replay = make("flat", torch.device("cpu"))
        with patch.object(torch, "cuda", ForbiddenCUDA()):
            with domain.device_operation(participant=registered, operation_kind="prepare", lineage=None, cuda_devices=()):
                pass
            state = cpu_replay.serialize()
            cpu_replay.clear()
        domain.unregister(participant=registered)
        return dict(accesses=accesses, remaining=len(cpu_replay), serialized=canonical(state))

    observe(record_property, ["cpu-empty"], probe)
