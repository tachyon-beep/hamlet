"""Run precisely one isolated work child for each explicit indexed-device RNG case."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import bac_hardware_identity_v1 as identity
import pytest

KIND = "cuda-nondefault-rng"
NODE = "tools/bac_hardware/owner_cuda_nondefault_rng.py::test_cuda_nondefault_rng"
CASES = {}
GROUPS = {}
for layout in ("single", "dual"):
    for group, workloads in (
        ("flat", ("flat", "per")),
        ("recurrent", ("sequence", "sequence-per")),
        ("core", ("fresh", "already-initialized")),
    ):
        group_name = f"rng-{layout}-{group}"
        tags = [f"{layout}-{workload}" for workload in workloads]
        GROUPS[group_name] = [f"{NODE}[{tag}]" for tag in tags]
        for tag, workload in zip(tags, workloads, strict=True):
            CASES[tag] = (layout, workload)


@pytest.mark.parametrize("tag", tuple(CASES))
def test_cuda_nondefault_rng(tag, request):
    parent = identity.current_process_context()
    assert parent is not None, "fresh CUDA qualification requires an active hardware process ledger"
    context = parent["context"]
    spec = identity._load(context["spec"], "spec")
    (job,) = (j for j in spec["jobs"] if j["id"] == context["job_id"])
    assert job["id"] in GROUPS and GROUPS[job["id"]] == job["required_collected_ids"]
    (obligation,) = (o for o in job["obligations"] if o["kind"] == KIND and request.node.nodeid in o["required_cases"])
    assert obligation["required_cases"] == job["required_collected_ids"] and obligation["minimum_devices"] == len(job["devices"]) == (
        1 if CASES[tag][0] == "single" else 2
    )
    launch = identity.prepare_owner_launch(context, parent["start"], obligation["contract"], request.node.nodeid, "rng-child", tag, "spawn")
    argv = [sys.executable, "-B", "-P", "-m", "child_cuda_nondefault_rng", tag]
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        born = identity._identity(child.pid)
        try:
            stdout, _ = child.communicate(json.dumps(launch["context"]), timeout=job["timeout_seconds"])
        except BaseException:
            child.kill()
            child.wait()
            raise
        ended_ns = time.monotonic_ns()
        assert child.returncode == 0, f"fresh child {tag} exited {child.returncode}"
    observed = json.loads(stdout)
    assert set(observed) == {"child_start", "child_end", "observation"}
    start = identity._load(observed["child_start"], "process")
    end = identity._load(observed["child_end"], "process")
    assert start["identity"] == end["identity"] == born
    assert born["ppid"] == os.getpid() and start["phase"] == "start" and end["phase"] == "end"
    assert start["argv"] == end["argv"] == argv
    assert start["role_id"] == end["role_id"] == "rng-child"
    assert start["parent_identity"] == end["parent_identity"] == [identity._identity()]
    assert observed["observation"]["path"] == str(Path(job["output"]) / f"indexed-{tag}-observation.json")
    raw = identity._load(observed["observation"])
    assert raw["identity"] == born and raw["tag"] == tag and raw["child_start"] == observed["child_start"]
    assert raw["launch"] == launch["reference"] and start["monotonic_ns"] <= raw["start_ns"] <= raw["end_ns"] <= end["monotonic_ns"]
    payload = identity._write(
        job["output"],
        f"indexed-{tag}-payload.json",
        {
            "schema": "bac-hardware-cuda-indexed-rng-payload-v1",
            "case_id": request.node.nodeid,
            "tag": tag,
            "parent_start": parent["start"],
            "launch": launch["reference"],
            **observed,
            "child_pid": born["pid"],
            "child_birth": born["start_identity"],
            "child_exit": child.returncode,
            "wait_end_ns": ended_ns,
        },
    )
    identity._write(
        job["output"],
        f"indexed-{tag}-evidence.json",
        {
            "schema": identity.protocol.SCHEMA,
            "kind": "obligation-evidence",
            "attempt_id": spec["attempt_id"],
            "job_id": job["id"],
            "spec": context["spec"],
            "obligation_id": obligation["id"],
            "obligation_kind": KIND,
            "contract": obligation["contract"],
            "validator": obligation["validator"],
            "case_id": request.node.nodeid,
            "evidence_class": "real-cuda",
            "payload": payload,
            "producer_process": parent["start"],
            "related_attempts": [],
        },
        "obligation-evidence",
    )
