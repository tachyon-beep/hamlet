"""Fresh child measurements for the BAC hardware initialization owner."""

import hashlib
import json
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import bac_hardware_identity_v1 as identity
import numpy as np
import torch
from owner_cuda_fresh_init import CASES, NODE
from replay_cuda_observations import hardware_event, retained, sample_record

from townlet.exploration.rng_custody import process_rng_domain
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer

# Reuse the frozen public replay/RNG test fixtures whose actual origins the ledger records.
sys.path.insert(0, str(Path.cwd() / "tests/test_townlet/regressions/bac"))
from test_replay_cuda_producer import _owner, _push, _request, _rows
from test_replay_rng_custody import _episode, _options, _sequence_request
from test_rng_cuda_admission import Owner, prepare_token, register, validate_token


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tdigest(value):
    return digest(value.cpu().numpy().tobytes())


@contextmanager
def phase(name, phases):
    calls = {}
    total = 0
    completions = []
    resolutions = []

    def observe(frame, event, arg):
        nonlocal total
        hardware_event(frame, event, arg, completions, resolutions)
        module = frame.f_globals.get("__name__", "")
        if event == "call" and (module == "torch.cuda" or module.startswith("torch.cuda.")):
            name = module + "." + frame.f_code.co_name
        elif event == "c_call" and str(getattr(arg, "__name__", "")).startswith("_cuda_"):
            name = "native." + arg.__name__
        else:
            return
        total += 1
        previous = calls.get(name,0)
        assert total <= 256 and previous < 32 and len(name) <= 128, "CUDA call trace exceeded the measured profile bound"
        calls[name] = previous + 1

    start_ns = time.monotonic_ns()
    entry = torch.cuda.is_initialized()
    sys.setprofile(observe)
    try:
        yield
    finally:
        sys.setprofile(None)
        phases[name] = dict(
            start_ns=start_ns,
            end_ns=time.monotonic_ns(),
            initialized_before=entry,
            initialized_after=torch.cuda.is_initialized(),
            completed=completions,
            resolutions=resolutions,
            cuda_calls=calls,
        )


def build(family, device):
    if family in ("flat", "per"):
        return _owner(family, device)
    opts = _options()
    if family == "sequence":
        return SequentialReplayBuffer.for_replay(8, device, options=opts, action_dim=2, legality_mode="captured")
    assert family == "sequence-per"
    return SequentialReplayBuffer.for_prioritized_replay(
        8,
        device,
        options=opts,
        action_dim=2,
        legality_mode="captured",
        alpha=0.6,
        beta=0.4,
        beta_annealing=False,
        beta_vector_tick_horizon=100,
        current_vector_tick=0,
        rng=np.random.default_rng(911),
        origin="authored",
    )


def store(family, owner):
    if family in ("flat", "per"):
        _push(owner, _rows(), recorded=True)
    else:
        owner.store_captured_episode(
            {**_episode(), "rewards_extrinsic": None, "rewards_intrinsic": None, "rewards_shaping": None},
            next_action_masks=torch.ones((3, 2), dtype=torch.bool),
            legality_recorded=torch.ones(3, dtype=torch.bool),
        )


def h1(family, selector, direction):
    r = {"phases": {}}
    assert not torch.cuda.is_initialized()
    width = 2 if family in ("flat", "per") else 1
    target = torch.device("cuda:0" if selector == "cuda" else selector)
    if direction == "prepare":
        with phase("cpu-source", r["phases"]):
            src = build(family, torch.device("cpu"))
            store(family, src)
            state = src.serialize()
        assert not r["phases"]["cpu-source"]["cuda_calls"]
        assert not torch.cuda.is_initialized()
    with phase("empty-owner", r["phases"]):
        owner = build(family, torch.device(selector))
    assert not r["phases"]["empty-owner"]["cuda_calls"] and not torch.cuda.is_initialized()
    if direction == "store":
        with phase("store-first", r["phases"]):
            store(family, owner)
        r["stored"] = retained(family, owner, target)
        with phase("serialize", r["phases"]):
            state = owner.serialize()
    with phase("prepare", r["phases"]):
        material = owner.prepare_serialized(state, expected_obs_dim=width, lineage=None)
    with phase("install", r["phases"]):
        owner.load_prepared(material, lineage=None)
    r["installed"] = retained(family, owner, target)
    with phase("sample", r["phases"]):
        sample = owner.sample_batch(_request(family) if width == 2 else _sequence_request(), lineage=None)
    r["sample"] = sample_record(family, sample, target)
    for name, observation in r["phases"].items():
        expected = [] if target.type == "cpu" or name in ("empty-owner", "cpu-source") else [target.index]
        expected_resolutions = (2 if name == "sample" else 1) if expected else 0
        assert len(observation["resolutions"]) == expected_resolutions, (name, observation["resolutions"])
        assert observation["completed"] == expected, (name, observation["completed"], expected)
    target = str(target)
    if target == "cpu":
        assert all(not p["cuda_calls"] and not p["initialized_after"] for p in r["phases"].values())
    else:
        first = "store-first" if direction == "store" else "prepare"
        assert not r["phases"][first]["initialized_before"] and r["phases"][first]["initialized_after"]
        r["device_uuid"] = str(torch.cuda.get_device_properties(torch.device(target)).uuid)
        assert os.environ["CUDA_VISIBLE_DEVICES"].split(",")[int(target[-1])] == "GPU-" + r["device_uuid"].removeprefix("GPU-")
    return r


def all_states(warm):
    np_state = np.random.get_state()
    py_state = random.getstate()
    states = {
        "python": digest(repr(py_state).encode()),
        "numpy": digest(repr((np_state[0], np_state[2:])).encode() + np_state[1].tobytes()),
        "cpu": tdigest(torch.get_rng_state()),
    }
    clone_py = random.Random()
    clone_py.setstate(py_state)
    clone_np = np.random.RandomState()
    clone_np.set_state(np_state)
    clone_t = torch.Generator().set_state(torch.get_rng_state())
    nexts = {"python": clone_py.random(), "numpy": clone_np.rand(), "cpu": torch.rand(6, generator=clone_t).tolist()}
    if warm:
        for k, s in enumerate(torch.cuda.get_rng_state_all()):
            states[f"cuda:{k}"] = tdigest(s)
            gen = torch.Generator(device=f"cuda:{k}").set_state(s)
            nexts[f"cuda:{k}"] = torch.rand(6, device=f"cuda:{k}", generator=gen).cpu().tolist()
    return states, nexts


def h2(direction, seed):
    r = {"phases": {}}
    domain = process_rng_domain()
    owner = Owner()
    participant = register(domain, owner, ())
    assert not torch.cuda.is_initialized()
    warm = direction == "already-initialized"
    if warm:
        with phase("warm-setup", r["phases"]):
            torch.cuda.init()
            assert torch.cuda.device_count() == len(seed["cuda"]) == 2
            for i, device_seed in enumerate(seed["cuda"]):
                torch.cuda.default_generators[i].manual_seed(device_seed)
                torch.rand(i + 3, device=f"cuda:{i}")
    token = prepare_token(domain, participant)
    currency = domain._currency
    revision = domain.status()[1]
    before, expected = all_states(warm)
    with phase("first-resolution", r["phases"]):
        with domain.admission(lineage=None) as gate:
            assert gate.resolve_cuda(torch.device("cuda:1")) == 1
    after_first = (domain._currency, domain.status()[1])
    assert after_first == (currency + int(not warm), revision)
    if warm:
        validate_token(domain, participant, token)
    else:
        try:
            validate_token(domain, participant, token)
        except ValueError as err:
            assert "stale" in str(err)
            r["first_token_refusal"] = str(err)
        else:
            raise AssertionError("real bootstrap retained old preparation")
    token = prepare_token(domain, participant)
    prior = (domain._currency, domain.status()[1])
    with phase("ready-resolution", r["phases"]):
        with domain.admission(lineage=None) as gate:
            assert gate.resolve_cuda(torch.device("cuda:1")) == 1
    for name in ("first-resolution", "ready-resolution"):
        expected_resolution = dict(selector="cuda:1", result=1, initialized=True, count=2)
        assert r["phases"][name]["resolutions"] == [expected_resolution], (name, r["phases"][name]["resolutions"])
    after_second = (domain._currency, domain.status()[1])
    assert prior == after_second
    validate_token(domain, participant, token)
    after, nexts = all_states(warm)
    actual = {"python": random.random(), "numpy": np.random.rand(), "cpu": torch.rand(6).tolist()}
    if warm:
        for i in range(torch.cuda.device_count()):
            actual[f"cuda:{i}"] = torch.rand(6, device=f"cuda:{i}").cpu().tolist()
    assert before == after and expected == nexts == actual
    r.update(
        prior_currency=currency,
        after_first_currency=after_first[0],
        before_second_currency=prior[0],
        after_second_currency=after_second[0],
        prior_operation_revision=revision,
        after_first_revision=after_first[1],
        before_second_revision=prior[1],
        after_second_revision=after_second[1],
        before=before,
        after=after,
        expected_continuations=expected,
        actual_continuations=actual,
        first_currency_delta=after_first[0] - currency,
        first_operation_revision_delta=after_first[1] - revision,
        second_token_valid=True,
        existing_cuda_state_at_entry=warm,
        device_uuids=[str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())],
    )
    assert ["GPU-" + x.removeprefix("GPU-") for x in r["device_uuids"]] == os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    return r


def observe(tag, seed):
    assert not torch.cuda.is_initialized()
    random.seed(seed["python"])
    np.random.seed(seed["numpy"])
    torch.random.default_generator.manual_seed(seed["torch"])
    family, selector, first = CASES[tag]
    started = time.monotonic_ns()
    details = h2(first, seed) if family == "core" else h1(family, selector, first)
    return dict(
        tag=tag, family=family, selector=selector, direction=first, seed=seed, start_ns=started, end_ns=time.monotonic_ns(), details=details
    )


def main(tag):
    context = json.load(sys.stdin)
    (launch,) = context["lifecycle"]
    authority = identity._load(launch)
    assert authority["case_id"] == f"{NODE}[{tag}]" and authority["instance_id"] == tag and authority["child_role_id"] == "fresh-child"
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
            f"fresh-{tag}-observation.json",
            dict(
                schema="bac-hardware-cuda-fresh-observation-v1",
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
