"""Physical producer for explicit reassignment and unindexed CUDA selection."""
import dis
import hashlib
import json
import os
import pickle
import random
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from townlet.config.bac_options import ReplayOptions
from townlet.exploration.rng_custody import process_rng_domain
from townlet.training.prioritized_replay_buffer import PrioritizedReplayBuffer
from townlet.training.replay_buffer import ReplayBuffer
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer
from townlet.training.state import RewardTensor


def make(family, device):
    if family == "flat":
        return ReplayBuffer(4, device)
    if family == "per":
        return PrioritizedReplayBuffer(4, 1., 0., False, device)
    options = ReplayOptions(
        sampling_mode="successive_without_replacement", uniform_sequence_adapter="legacy_episode_length_with_replacement",
        sequence_mode="fixed_full", retention_mode="whole_episode", sequence_objective="window_mean", priority_reduction="max_abs",
    )
    kwargs = dict(options=options, action_dim=2, legality_mode="captured")
    if family == "sequence":
        return SequentialReplayBuffer.for_replay(4, device, **kwargs)
    assert family == "sequence-per"
    return SequentialReplayBuffer.for_prioritized_replay(
        4, device, **kwargs, alpha=.6, beta=.4, beta_annealing=False, beta_vector_tick_horizon=100,
        current_vector_tick=0, rng=np.random.default_rng(911), origin="authored",
    )


def storage(obj, recurrent):
    if recurrent:
        return obj.episodes[0]["observations"] if obj.episodes else None
    return obj.observations


def snapshot(tensor):
    return None if tensor is None else dict(device=str(tensor.device), rows=tensor.cpu().tolist())


def ambient_rng():
    def digest(data):
        return hashlib.sha256(data).hexdigest()

    return {
        "python": digest(pickle.dumps(random.getstate(), protocol=5)),
        "numpy": digest(pickle.dumps(np.random.get_state(), protocol=5)),
        "torch_cpu": digest(torch.get_rng_state().numpy().tobytes()),
        "torch_cuda": [digest(state.numpy().tobytes()) for state in torch.cuda.get_rng_state_all()],
    }


def boundary(domain, owner):
    return dict(rng=ambient_rng(), generation=domain._generation, participant=id(owner.rng_participant),
                members=sorted([[id(participant), list(member.cuda_devices)] for participant, member in domain._members.items()]))


@contextmanager
def observe_call(trace, domain, refusal, record):
    """Observe Python call activity across interpreter threads and refusal RNG APIs."""
    monitor = sys.monitoring
    tid = threading.get_native_id()
    record["call_history"] = history = dict(thread=tid, start_ns=time.monotonic_ns(), calls=0, refusal_calls=0, violations=[])
    violations = history["violations"]
    seen_threads = set()
    pending = {}
    instructions = {}

    owned = []
    for member in domain._members.values():
        owner = member.owner()
        for field in ("_priority", "_sampler"):
            rng = getattr(getattr(owner, field, None), "rng", None)
            if isinstance(rng, np.random.Generator):
                owned.append(rng)

    def owned_states():
        return tuple(pickle.dumps(rng.bit_generator.state, protocol=5) for rng in owned)

    def membership():
        return (domain._generation, tuple((id(key), id(value), value.cuda_devices) for key, value in domain._members.items()))

    def foreign():
        other = threading.get_native_id()
        if other != tid and other not in seen_threads:
            seen_threads.add(other)
            violations.append(["worker", trace.phase, other])
        return other != tid

    def call(code, offset, target, first):
        if foreign():
            receiver = getattr(target, "__self__", None)
            module = getattr(target, "__module__", "") or ""
            if module == "torch" or module.startswith("torch.") or isinstance(first, torch.Tensor) or isinstance(receiver, torch.Tensor):
                violations.append(
                    ["worker-torch-call", trace.phase, threading.get_native_id(), getattr(target, "__name__", type(target).__name__)]
                )
            return
        history["calls"] += 1
        if not refusal or trace.phase != "prepare":
            return
        history["refusal_calls"] += 1
        name = getattr(target, "__name__", "")
        receiver = getattr(target, "__self__", None)
        if receiver is None:
            receiver = first
        if isinstance(receiver, (random.Random, np.random.RandomState, np.random.Generator, np.random.BitGenerator, torch.Generator)):
            if (getattr(target, "__self__", None) is receiver or getattr(type(receiver), name, None) is target) and name not in (
                "getstate",
                "get_state",
                "initial_seed",
            ):
                violations.append(["rng-method", type(receiver).__name__, name])
        if target is setattr and any(first is rng.bit_generator for rng in owned):
            pending["owned"] = owned_states()
        if target is torch.set_rng_state or target is torch.cuda.set_rng_state or target is torch.cuda.set_rng_state_all:
            violations.append(["rng-restore", name])

    def instruction(code, offset):
        if foreign() or not refusal or trace.phase != "prepare":
            return
        if "owned" in pending and pending.pop("owned") != owned_states():
            violations.append(["owned-state-write", code.co_name])
        if "members" in pending:
            before = pending.pop("members")
            if before != membership():
                violations.append(["membership-write", code.co_name])
        op = code.co_code[offset]
        if op in write_ops:
            pending["members"] = membership()
        if op == store_attr:
            if code not in instructions:
                instructions[code] = {i.offset: i.argval for i in dis.get_instructions(code)}
            if instructions[code].get(offset) == "state":
                pending["owned"] = owned_states()

    store_attr = dis.opmap["STORE_ATTR"]
    write_ops = {dis.opmap[n] for n in ("STORE_SUBSCR", "DELETE_SUBSCR", "STORE_ATTR", "CALL", "CALL_KW")}
    tool = next(i for i in range(6) if monitor.get_tool(i) is None)
    monitor.use_tool_id(tool, "bac serial CUDA history")
    try:
        monitor.register_callback(tool, monitor.events.CALL, call)
        monitor.register_callback(tool, monitor.events.INSTRUCTION, instruction)
        monitor.set_events(tool, monitor.events.CALL | monitor.events.INSTRUCTION)
        yield
    finally:
        history["end_ns"] = time.monotonic_ns()
        monitor.set_events(tool, 0)
        monitor.register_callback(tool, monitor.events.INSTRUCTION, None)
        monitor.register_callback(tool, monitor.events.CALL, None)
        monitor.free_tool_id(tool)


class DispatchTrace(TorchDispatchMode):
    """Observe tensor arguments, factory destinations, and returned tensors in call order."""
    def __init__(self, events):
        super().__init__()
        self.phase = None
        self.events = events

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.phase is None:
            return func(*args, **(kwargs or {}))
        leaves = tree_leaves((args, kwargs))
        inputs = sorted({v.device.index for v in leaves if isinstance(v, torch.Tensor) and v.is_cuda})
        requested = sorted({torch.cuda.current_device() if v.index is None else v.index for v in leaves
                            if isinstance(v, torch.device) and v.type == "cuda"})
        outputs = []
        try:
            result = func(*args, **(kwargs or {}))
            outputs = sorted({v.device.index for v in tree_leaves(result) if isinstance(v, torch.Tensor) and v.is_cuda})
            return result
        finally:
            if self.refusal and self.phase == "prepare" and torch.Tag.nondeterministic_seeded in func.tags:
                self.history["violations"].append(["torch-rng", str(func)])
            if inputs or requested or outputs:
                self.events.append([self.phase, "dispatch", str(func), inputs, requested, outputs])


@pytest.mark.parametrize("family", ("flat", "per", "sequence", "sequence-per"))
@pytest.mark.parametrize("selector_mode", ("explicit", "unindexed"))
@pytest.mark.parametrize("operation", ("install", "stale", "undeclared"))
def test_cross_device_prepared_parent(family, selector_mode, operation, record_property):
    assert torch.cuda.device_count() == 2
    source, target = torch.device("cuda:0"), torch.device("cuda:1")
    recurrent = family.startswith("sequence")
    expected_rows = [[float(i), float(i + 1)] for i in range(0, 8, 2)]
    supplier = make(family, source)
    values = torch.tensor(expected_rows)
    flat = torch.arange(4, dtype=torch.float32)
    masks = torch.ones(4, 2, dtype=torch.bool)
    if recurrent:
        episode = dict(observations=values, actions=flat.long() % 2, rewards=flat, next_observations=values + 1,
                       dones=torch.tensor([False, False, False, True]))
        supplier.store_captured_episode(episode, next_action_masks=masks, legality_recorded=torch.ones(4, dtype=torch.bool))
    else:
        rewards = RewardTensor(flat, extrinsic=flat, intrinsic=None, shaping=None, is_composed=False)
        supplier.push_recorded(values, flat.long() % 2, rewards, values + 1, flat.bool(), masks)
    live_source = snapshot(storage(supplier, recurrent))
    assert live_source == dict(device=str(source), rows=expected_rows)
    wire = supplier.serialize()
    active = wire["episodes"][0] if recurrent else wire
    for field, value in active.items():
        if type(value) is torch.Tensor:
            active[field] = value.to(source)
    assert snapshot(active["observations"]) == live_source
    domain = process_rng_domain()
    physical = ["GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-") for i in (0, 1)]
    assert physical[0] != physical[1]
    record = dict(
        schema="bac-hardware-cross-device-owner-v4",
        family=family,
        selector_mode=selector_mode,
        operation=operation,
        physical_uuids=physical,
        pid=os.getpid(),
        start_identity=Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
        owner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        active_source=live_source,
        wire_source=snapshot(active["observations"]),
        start_ns=time.monotonic_ns(),
        completions=[],
    )
    sync = torch.cuda.synchronize
    record["events"] = []
    record["boundaries"] = {}
    trace = DispatchTrace(record["events"])

    trace.refusal = operation == "undeclared"

    def complete(index):
        sync(index)
        assert trace.phase is not None
        record["events"].append([trace.phase, "sync", index])
        record["completions"].append([trace.phase, index])

    with torch.cuda.device(target):
        owner = make(family, target)
        if selector_mode == "unindexed":
            owner.device = torch.device("cuda")
        record.update(prepare_current=torch.cuda.current_device(), prepare_selector=str(owner.device))
        # Keep all pre-existing participants alive until the final snapshot. Unrelated
        # weakref retirements from earlier pytest cases would otherwise move generation.
        peers = [member.owner() for member in domain._members.values()]
        domain.status()
        states = record["boundaries"]
        states["entry"] = boundary(domain, owner)
        record["enrolled_at_entry"] = list(domain._members[owner.rng_participant].cuda_devices)
        if operation == "undeclared":
            with observe_call(trace, domain, True, record), trace, patch.object(torch.cuda, "synchronize", complete):
                trace.history = record["call_history"]
                trace.phase = "parent"
                with domain.operation(participant=owner.rng_participant, operation_kind="prepare", lineage=None) as parent:
                    trace.phase = None
                    states["admitted"] = boundary(domain, owner)
                    trace.phase = "prepare"
                    with pytest.raises(RuntimeError, match="idle preflight") as refusal:
                        owner.prepare_serialized(wire, expected_obs_dim=2, lineage=parent)
                    trace.phase = None
                    states["prepared"] = boundary(domain, owner)
                    record["refusal"] = str(refusal.value)
                    assert record["completions"] == []
                    trace.phase = "parent"
            assert record["completions"] == [["parent", index] for index in record["enrolled_at_entry"]], record
            assert not owner._replay_prepared and storage(owner, recurrent) is None
            states["exited"] = boundary(domain, owner)
        else:
            with observe_call(trace, domain, False, record), trace, patch.object(torch.cuda, "synchronize", complete):
                trace.phase = "preflight"
                with owner.cuda_preflight(anticipated_devices=(source, target)):
                    trace.phase = "parent"
                    with domain.operation(participant=owner.rng_participant, operation_kind="prepare", lineage=None) as parent:
                        trace.phase = None
                        states["admitted"] = boundary(domain, owner)
                        trace.phase = "prepare"
                        handle = owner.prepare_serialized(wire, expected_obs_dim=2, lineage=parent)
                        trace.phase = None
                        states["prepared"] = boundary(domain, owner)
                        revision, token, material = owner._replay_prepared[handle]
                        staged = storage(material, recurrent)
                        record.update(staged=snapshot(staged), issued_revision=revision, live_before=snapshot(storage(owner, recurrent)))
                        assert record["live_before"] is None and record["staged"] == dict(device=str(target), rows=expected_rows)
                        assert record["completions"] == [["prepare", 0], ["prepare", 1]]
                        if selector_mode == "explicit":
                            owner.device = source
                        else:
                            torch.cuda.set_device(source)
                        record.update(install_current=torch.cuda.current_device(), install_selector=str(owner.device))
                        trace.phase = "mutation"
                        if operation == "stale":
                            owner.clear()
                        trace.phase = "validate"
                        domain.validate_current(token=token, operation=parent)
                        trace.phase = None
                        record.update(original_token_current=True, validated_revision=owner._replay_revision)
                        assert (revision != owner._replay_revision) == (operation == "stale")
                        states["before_install"] = boundary(domain, owner)
                        trace.phase = "install"
                        if operation == "stale" or (recurrent and selector_mode == "explicit"):
                            message = "destination changed" if operation == "stale" else "compatible prepared replay candidate"
                            with pytest.raises(ValueError, match=message) as refusal:
                                owner.load_prepared(handle, lineage=parent)
                            record["refusal"] = str(refusal.value)
                            assert storage(owner, recurrent) is None
                        else:
                            owner.load_prepared(handle, lineage=parent)
                            trace.phase = None
                            assert snapshot(storage(owner, recurrent)) == record["staged"]
                        trace.phase = None
                        states["installed"] = boundary(domain, owner)
                        record["installed"] = snapshot(storage(owner, recurrent))
                        record["install_completions"] = [i for label, i in record["completions"] if label == "install"]
                        trace.phase = "parent"
                    trace.phase = "preflight"
            states["exited"] = boundary(domain, owner)
    assert any(peer is owner for peer in peers)
    record["end_ns"] = time.monotonic_ns()
    record_property("bac_cuda_cross_device_v4", json.dumps(record, sort_keys=True))
    assert record["call_history"]["thread"] == record["pid"]
    assert not record["call_history"]["violations"], record["call_history"]
    # Check the nested boundary separately from the enclosing parent's completion.
    assert states["entry"]["rng"] == states["admitted"]["rng"]
    assert all(value == states["admitted"] for key, value in states.items() if key != "entry")
    outstanding = set()
    for event in record["events"]:
        label, kind = event[:2]
        if kind == "dispatch":
            touched = set().union(*event[3:])
            allowed = set()
            if label == "prepare" and operation != "undeclared":
                allowed = {0, 1}
            elif label == "install" and operation == "install" and not (recurrent and selector_mode == "explicit"):
                allowed = {1}
            assert touched <= allowed, (label, touched, allowed)
            outstanding.update((label, index) for index in touched)
        else:
            outstanding.discard((label, event[2]))
    assert not outstanding
    if operation != "undeclared":
        assert [i for label, i in record["completions"] if label == "parent"] == [0, 1]
        if operation == "stale" or (recurrent and selector_mode == "explicit"):
            assert record["install_completions"] == [], record["install_completions"]
        else:
            assert record["install_completions"] == [1]
