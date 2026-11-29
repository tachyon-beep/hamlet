"""Observe failed real CUDA admission and quarantine through public APIs in a single process."""

import json
import os
import random
import sys
import time
from unittest.mock import patch

import bac_hardware_identity_v1 as identity
import numpy as np
import torch
from child_cuda_fresh_init import all_states, build, store
from owner_cuda_injected_failures import CASES, NODE
from replay_cuda_observations import retained
from test_replay_cuda_producer import _request
from test_replay_rng_custody import _sequence_request
from test_rng_cuda_admission import prepare_token, validate_token

from townlet.exploration.rng_custody import process_rng_domain


def h9(family, route, seed):
    cpu = torch.device("cpu")
    owner = build(family, cpu)
    store(family, owner)
    width = 2 if family in ("flat", "per") else 1
    saved = owner.serialize()
    handle = owner.prepare_serialized(saved, expected_obs_dim=width, lineage=None)
    domain = process_rng_domain()
    member = owner.rng_participant
    token = prepare_token(domain, member)
    assert not torch.cuda.is_initialized()
    warm = route in ("invalid-ready", "current-after-real")
    fault = route in ("init-after-real", "current-after-real")
    if warm:
        torch.cuda.init()
        for i, value in enumerate(seed["cuda"]):
            torch.cuda.default_generators[i].manual_seed(value)
            torch.rand(i + 3, device=torch.device("cuda", i))

    def state():
        return dict(
            native_initialized=torch.cuda.is_initialized(),
            status=list(domain.status()),
            currency=domain._currency,
            ready=domain._cuda_ready,
            owner_revision=owner._replay_revision,
            member_devices=list(domain._members[member].cuda_devices),
            retained=retained(family, owner, cpu),
        )

    before = state()
    assert before["native_initialized"] is warm
    rng_before, next_before = all_states(warm)
    label = "current_device" if route == "current-after-real" else "init"
    real = getattr(torch.cuda, label)
    primary = RuntimeError("injected after delegated CUDA " + route)
    native = torch._C._cuda_getDevice if label == "current_device" else torch._C._cuda_init
    calls = []
    delegated = []

    def audit(frame, event, arg):
        if event == "c_return" and arg is native:
            assert not calls, "repeated native bootstrap or selection"
            calls.append(dict(source="native." + native.__name__, ns=time.monotonic_ns()))

    def inject():
        result = real()
        assert not delegated, "repeated CUDA delegation"
        delegated.append(dict(source=label, value=result, initialized=torch.cuda.is_initialized(), ns=time.monotonic_ns()))
        if fault:
            raise primary
        return result

    selector = "cuda" if fault else "cuda:9"
    begin = time.monotonic_ns()
    with patch.object(torch.cuda, label, inject):
        try:
            sys.setprofile(audit)
            try:
                with domain.admission(lineage=None) as gate:
                    gate.resolve_cuda(torch.device(selector))
            finally:
                sys.setprofile(None)
        except (ValueError, RuntimeError) as error:
            raised = dict(type=type(error).__name__, message=str(error), identity=id(error), ns=time.monotonic_ns())
            if fault:
                assert error is primary and domain._poison is primary
            else:
                assert isinstance(error, ValueError) and "outside initialized runtime inventory" in str(error) and domain._poison is None
        else:
            raise AssertionError("invalid or uncertain admission succeeded")
    end = time.monotonic_ns()
    assert len(calls) == len(delegated) == int(route != "invalid-ready")
    if calls:
        assert begin < calls[0]["ns"] < delegated[0]["ns"] < raised["ns"] < end
    after = state()
    assert after["native_initialized"] is True
    assert after["currency"] == before["currency"] + int(not warm) and after["ready"] == (not fault)
    assert before["status"][:2] == after["status"][:2]
    for key in ("owner_revision", "member_devices", "retained"):
        assert after[key] == before[key], key
    rng_after, next_after = all_states(warm)
    assert rng_before == rng_after and next_before == next_after
    request = _request(family) if width == 2 else _sequence_request()
    refused = {}
    if fault:
        for name, action in [
            ("sample", lambda: owner.sample_batch(request, lineage=None)),
            ("new_prepare", lambda: owner.prepare_serialized(saved, expected_obs_dim=width, lineage=None)),
            ("old_install", lambda: owner.load_prepared(handle, lineage=None)),
        ]:
            try:
                action()
            except RuntimeError as error:
                assert error.__cause__ is primary and "poisoned" in str(error)
                refused[name] = dict(cause=id(error.__cause__), message=str(error))
            else:
                raise AssertionError("poisoned " + name + " succeeded")
        try:
            validate_token(domain, member, token)
        except RuntimeError as error:
            assert error.__cause__ is primary
            refused["token"] = dict(cause=id(error.__cause__), message=str(error))
        else:
            raise AssertionError("poisoned token accepted")
    elif warm:
        validate_token(domain, member, token)
        refused["token"] = "current"
    else:
        try:
            validate_token(domain, member, token)
        except ValueError as error:
            assert "stale" in str(error)
            refused["token"] = str(error)
        else:
            raise AssertionError("pre-init token current")
    final = state()
    expected_final = dict(after)
    if not fault:
        generation, revision, poison = after["status"]
        expected_final["status"] = [generation, revision + 1, poison]
        expected_final["currency"] += int(not warm)
    assert final == expected_final
    return dict(
        family=family,
        route=route,
        before=before,
        after=after,
        after_public_checks=final,
        rng_before=rng_before,
        rng_after=rng_after,
        next_before=next_before,
        next_after=next_after,
        start_ns=begin,
        end_ns=end,
        selector=selector,
        native_returns=calls,
        delegations=delegated,
        exception=raised,
        injected_identity=id(primary) if fault else None,
        first_poison=id(domain._poison) if domain._poison is not None else None,
        public_checks=refused,
    )


def observe(tag, seed):
    assert not torch.cuda.is_initialized() and len(seed["cuda"]) == 2
    random.seed(seed["python"])
    np.random.seed(seed["numpy"])
    torch.random.default_generator.manual_seed(seed["torch"])
    case = CASES[tag]
    start = time.monotonic_ns()
    if case[0] == "h9":
        details = h9(case[1], case[2], seed)
    else:
        from cuda_fault_quarantine import exercise

        details = exercise(*case[1:])
    physical = ["GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-") for i in range(torch.cuda.device_count())]
    assert physical == os.environ["CUDA_VISIBLE_DEVICES"].split(",") and len(physical) == 2
    return dict(tag=tag, physical=physical, seed=seed, start_ns=start, end_ns=time.monotonic_ns(), details=details)


def main(tag):
    context = json.load(sys.stdin)
    (launch,) = context["lifecycle"]
    authority = identity._load(launch)
    assert authority["case_id"] == f"{NODE}[{tag}]" and authority["instance_id"] == tag and authority["child_role_id"] == "fault-child"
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
            f"fault-{tag}-observation.json",
            dict(
                schema="bac-hardware-cuda-fault-observation-v1",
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
