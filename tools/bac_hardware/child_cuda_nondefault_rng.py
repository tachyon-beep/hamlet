"""Explicit indexed CUDA placement and independent RNG-continuation observations."""

import hashlib
import json
import os
import random
import sys
import time

import bac_hardware_identity_v1 as identity
import numpy as np
import torch
from child_cuda_fresh_init import all_states, build, phase, store
from owner_cuda_nondefault_rng import CASES, NODE
from replay_cuda_observations import hardware_event, retained, sample_record
from test_replay_cuda_producer import _request, _rows
from test_replay_rng_custody import _episode, _sequence_request
from test_rng_cuda_admission import Owner, prepare_token, register, validate_token
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from townlet.exploration.rng_custody import process_rng_domain


class GPUDispatch(TorchDispatchMode):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        indices = sorted({t.device.index for t in tree_leaves((args, kwargs, result)) if isinstance(t, torch.Tensor) and t.is_cuda})
        if indices:
            assert len(self.events) < 257 and len(str(func)) <= 128, "indexed CUDA dispatch bound"
            self.events.append([time.monotonic_ns(), str(func), indices])
        return result


def physical_uuids():
    return ["GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-") for i in range(torch.cuda.device_count())]


def warm_runtime(seed):
    torch.cuda.init()
    torch.cuda.set_device(0)
    assert len(seed["cuda"]) == torch.cuda.device_count()
    for index, value in enumerate(seed["cuda"]):
        torch.cuda.default_generators[index].manual_seed(value)
        torch.rand(index + 3, device=torch.device("cuda", index))


def owned_rng(owner, family):
    if family != "sequence-per":
        return None
    generator = owner._priority.rng
    state = generator.bit_generator.state
    clone = np.random.default_rng(0)
    assert type(clone.bit_generator) is type(generator.bit_generator) is np.random.PCG64
    clone.bit_generator.state = state
    return {"state": hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest(), "next": clone.random(6).tolist()}


def snapshot(owner, family):
    states, nexts = all_states(True)
    return {"states": states, "next": nexts, "owned": owned_rng(owner, family)}


def check_change(before, after, family, name, index):
    expected = set()
    if name == "sample":
        expected = {"flat": {f"cuda:{index}"}, "per": {"numpy"}, "sequence": {"python"}, "sequence-per": set()}[family]
    for key in ("states", "next"):
        changed = {stream for stream in before[key] if before[key][stream] != after[key][stream]}
        assert changed == expected, (name, key, changed, expected)
    if family == "sequence-per":
        for key in ("state", "next"):
            assert (before["owned"][key] != after["owned"][key]) == (name == "sample")
    else:
        assert before["owned"] is after["owned"] is None


def measure(owner, family, name, index, steps, operation):
    before = snapshot(owner, family)
    if steps:
        previous = next(reversed(steps.values()))
        assert previous["after"] == before
    completed = []
    resolutions = []

    events = []

    def capture(frame, event, arg):
        count = len(completed)
        hardware_event(frame, event, arg, completed, resolutions)
        if len(completed) != count:
            assert len(events) < 257, "indexed CUDA event bound"
            events.append([time.monotonic_ns(), "torch._C._cuda_synchronize", [completed[-1]]])

    observer = GPUDispatch(events)
    selected_before = torch.cuda.current_device()
    start = time.monotonic_ns()
    with observer:
        sys.setprofile(capture)
        try:
            result = operation()
        finally:
            sys.setprofile(None)
    end = time.monotonic_ns()
    selected_after = torch.cuda.current_device()
    after = snapshot(owner, family)
    assert selected_before == selected_after == 0
    assert completed == [index], (name, completed, [index])
    assert 2 <= len(events) <= 257, (name, "indexed CUDA event bound")
    previous_ns = start
    for returned_ns, source, devices in events:
        assert previous_ns < returned_ns < end and devices == [index], (name, source, devices)
        previous_ns = returned_ns
    assert events[-1][1] == "torch._C._cuda_synchronize", (name, "uncovered CUDA dispatch")
    assert all(source.startswith("aten.") for _, source, _ in events[:-1]), (name, "unexpected dispatch source")
    expected_resolver = dict(
        selector=f"cuda:{index}", result=index, initialized=True, count=sum(k.startswith("cuda:") for k in before["states"])
    )
    assert resolutions == [expected_resolver] * (2 if name == "sample" else 1), (name, resolutions)
    check_change(before, after, family, name, index)
    steps[name] = dict(
        before=before,
        after=after,
        events=events,
        resolutions=resolutions,
        selected_before=selected_before,
        selected_after=selected_after,
        start_ns=start,
        end_ns=end,
    )
    return result


def raw_draws(initialized):
    real = {"python": random.random(), "numpy": np.random.rand(), "cpu": torch.rand(6).tolist()}
    if initialized:
        for index in range(torch.cuda.device_count()):
            real[f"cuda:{index}"] = torch.rand(6, device=torch.device("cuda", index)).cpu().tolist()
    return real


def core_case(index, workload, seed):
    phases = {}
    domain = process_rng_domain()
    peer = Owner()
    participant = register(domain, peer, ())
    warm = workload == "already-initialized"
    if warm:
        with phase("warm-setup", phases):
            warm_runtime(seed)
    token = prepare_token(domain, participant)
    before, nexts = all_states(warm)
    accounting = []
    for position, stage in enumerate(("first-resolution", "ready-resolution")):
        if position:
            token = prepare_token(domain, participant)
        entry = [domain._currency, domain.status()[1]]
        with phase(stage, phases):
            with domain.admission(lineage=None) as gate:
                resolved = gate.resolve_cuda(torch.device("cuda", index))
        expected_resolution = dict(selector=f"cuda:{index}", result=index, initialized=True, count=len(seed["cuda"]))
        assert phases[stage]["resolutions"] == [expected_resolution], (stage, phases[stage]["resolutions"])
        exit_state = [domain._currency, domain.status()[1]]
        assert resolved == index and exit_state == [entry[0] + int(not warm and position == 0), entry[1]]
        try:
            validate_token(domain, participant, token)
        except ValueError as exc:
            assert position == 0 and not warm and "stale" in str(exc)
            outcome = "stale"
        else:
            assert position or warm
            outcome = "valid"
        accounting.append(
            dict(stage=stage, entry=entry, exit=exit_state, token=outcome, resolved=resolved, actual_current=torch.cuda.current_device())
        )
    after, cloned_nexts = all_states(warm)
    actual = raw_draws(warm)
    assert before == after and nexts == cloned_nexts == actual and torch.cuda.current_device() == 0
    return dict(
        phases=phases, accounting=accounting, before=before, after=after, predicted=nexts, actual=actual, existing_cuda_state_at_entry=warm
    )


def replay_case(index, family, seed):
    phases = {}
    target = torch.device("cuda", index)
    with phase("empty-owner", phases):
        owner = build(family, target)
    assert not torch.cuda.is_initialized() and not phases["empty-owner"]["cuda_calls"]
    with phase("warm-setup", phases):
        warm_runtime(seed)
    initial_devices = list(process_rng_domain()._members[owner.rng_participant].cuda_devices)
    assert initial_devices == [] and owner.device is target
    steps = {}
    measure(owner, family, "store", index, steps, lambda: store(family, owner))
    recurrent = family in ("sequence", "sequence-per")
    source = _episode() if recurrent else _rows()
    request = _sequence_request() if recurrent else _request(family)

    stored = retained(family, owner, target)
    wire = measure(owner, family, "serialize", index, steps, owner.serialize)
    width = source["observations"].shape[-1]
    handle = measure(owner, family, "prepare", index, steps, lambda: owner.prepare_serialized(wire, expected_obs_dim=width, lineage=None))
    measure(owner, family, "install", index, steps, lambda: owner.load_prepared(handle, lineage=None))
    installed = retained(family, owner, target)
    sample = measure(owner, family, "sample", index, steps, lambda: owner.sample_batch(request, lineage=None))
    sample_data = sample_record(family, sample, target)
    actual_next = raw_draws(True)
    assert steps["sample"]["after"]["next"] == actual_next
    owned_next = None
    if recurrent and family == "sequence-per":
        owned_next = owner._priority.rng.random(6).tolist()
        assert steps["sample"]["after"]["owned"]["next"] == owned_next
    final_devices = list(process_rng_domain()._members[owner.rng_participant].cuda_devices)
    assert final_devices == [index] and owner.device is target
    return dict(
        phases=phases,
        work=steps,
        stored=stored,
        installed=installed,
        sample=sample_data,
        member_before=initial_devices,
        member_after=final_devices,
        selector=str(owner.device),
        actual_next=actual_next,
        owned_next=owned_next,
    )


def observe(tag, seed):
    layout, workload = CASES[tag]
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    count = 1 if layout == "single" else 2
    assert len(visible) == len(set(visible)) == len(seed["cuda"]) == count and not torch.cuda.is_initialized()
    selected = count - 1
    random.seed(seed["python"])
    np.random.seed(seed["numpy"])
    torch.random.default_generator.manual_seed(seed["torch"])
    start = time.monotonic_ns()
    if workload in ("fresh", "already-initialized"):
        details = core_case(selected, workload, seed)
    else:
        details = replay_case(selected, workload, seed)
    physical = physical_uuids()
    current = torch.cuda.current_device()
    assert physical == visible and current == 0
    return dict(
        tag=tag,
        layout=layout,
        workload=workload,
        target=selected,
        current=current,
        physical=physical,
        target_uuid=physical[selected],
        seed=seed,
        start_ns=start,
        end_ns=time.monotonic_ns(),
        details=details,
    )


def main(tag):
    context = json.load(sys.stdin)
    (launch,) = context["lifecycle"]
    authority = identity._load(launch)
    assert authority["case_id"] == f"{NODE}[{tag}]" and authority["instance_id"] == tag and authority["child_role_id"] == "rng-child"
    spec = identity._load(context["spec"], "spec")
    (job,) = (entry for entry in spec["jobs"] if entry["id"] == context["job_id"])
    (role,) = (entry for entry in job["roles"] if entry["id"] == context["role_id"])
    torch.set_num_interop_threads(role["inter_op"])
    assert not torch.cuda.is_initialized()
    child_start = identity.record_process(context, "start")
    try:
        measured = observe(tag, job["seed"])
        observation = identity._write(
            job["output"],
            f"indexed-{tag}-observation.json",
            dict(
                schema="bac-hardware-cuda-indexed-rng-observation-v1",
                launch=launch,
                child_start=child_start,
                identity=identity._identity(),
                torch_version=str(torch.__version__),
                visible=os.environ["CUDA_VISIBLE_DEVICES"],
                **measured,
            ),
        )
    finally:
        child_end = identity.record_process(context, "end")
    print(json.dumps(dict(child_start=child_start, child_end=child_end, observation=observation)))


if __name__ == "__main__":
    main(sys.argv[1])
