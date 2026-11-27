"""Check cgroup v2 domain limits with a native root and a nondelegated cpuset."""

import copy

import pytest
import run_bac_hardware_v1 as runner

ROOT = "/sys/fs/cgroup"
MOUNT = "22 1 0:42 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n"


@pytest.fixture
def native():
    def group(path, cpuset, quota, limit, current, controllers, delegated):
        return dict(
            path=ROOT + path,
            cpuset=cpuset,
            cpu_max=quota,
            memory_max=limit,
            memory_current=current,
            controllers=controllers,
            subtree_control=delegated,
        )

    return {
        "schema": "bac-hardware-discovery-linux-v2",
        "profile": "cpu",
        "cgroup_root": ROOT,
        "cgroup_leaf": ROOT + "/user.slice/session.scope",
        "ancestry_complete": True,
        "affinity": [0, 1, 2, 3],
        "meminfo": "MemTotal: 64 kB\nMemAvailable: 32 kB\n",
        "scratch_free_bytes": 8192,
        "scratch_free_inodes": 256,
        "linux_cgroup": {
            "kernel_release": "7.0.0-43-generic",
            "cgroup_namespace": "cgroup:[4026531835]",
            "membership": "0::/user.slice/session.scope\n",
            "mountinfo": MOUNT,
            "init_membership": "0::/init.scope\n",
            "init_mountinfo": MOUNT,
            "online_cpus": "0-3",
            "controllers": "cpu cpuset memory",
        },
        "cgroups": [
            group("", "0-3", None, None, None, "cpu cpuset memory", "cpu cpuset memory"),
            group("/user.slice", "1-3", "150000 100000", "4096", "1024", "cpu cpuset memory", "cpu memory"),
            group("/user.slice/session.scope", None, "max 100000", "8192", "512", "cpu memory", ""),
        ],
    }


def test_native_root_and_inherited_cpuset_keep_tighter_ancestor_limits(native):
    budget, facts, parsed = runner._raw_capacity(native)
    assert budget == dict(cpu_slots=1, ram_bytes=3072, scratch_bytes=8192, scratch_inodes=256)
    assert facts["effective_cpu_capacity"] == 1.5
    assert facts["ram_current_bytes"] == 512
    assert parsed[native["cgroup_leaf"]]["cpuset"] == [1, 2, 3]


@pytest.mark.parametrize(
    "invalid", ["delegated_missing", "missing_cpu", "missing_memory", "unexpected_root_limit", "hidden_mount", "wrong_namespace"]
)
def test_native_incomplete_or_contradictory_capacity_is_refused(native, invalid):
    raw = copy.deepcopy(native)
    root, parent, leaf = raw["cgroups"]
    if invalid == "delegated_missing":
        parent["subtree_control"] = leaf["controllers"] = "cpu memory cpuset"
    elif invalid == "missing_cpu":
        leaf["cpu_max"] = None
    elif invalid == "missing_memory":
        parent["memory_max"] = None
    elif invalid == "unexpected_root_limit":
        root["cpu_max"] = "max 100000"
    elif invalid == "hidden_mount":
        raw["linux_cgroup"]["init_mountinfo"] = MOUNT.replace("0:42", "0:43")
    else:
        raw["linux_cgroup"]["cgroup_namespace"] = "cgroup:[123]"
    with pytest.raises(ValueError):
        runner._raw_capacity(raw)


def test_capture_and_independent_verifier_agree_on_native_limits(native, tmp_path):
    import json

    import capture_bac_hardware_v1 as capture
    import verify_bac_hardware_v1 as verifier

    raw = dict(
        native,
        identity={"pid": 22, "ppid": 1, "start_identity": "42", "host": "test", "boot_id": "unit"},
        at="2026-11-27T00:00:00.000000Z",
        argv=["/python"],
        interpreter="/python",
        cwd="/",
        inherited_visibility=None,
        effective_visibility="",
        tmpdir=str(tmp_path),
        cpu_topology="0-3",
        numa_topology="0",
        gpu_topology=None,
        competing_workloads=[],
        torch_build=None,
        cuda_runtime=None,
        driver=None,
        devices=[],
        probe_errors=[],
        commands=[],
        python_version="3.13",
        dependencies=[],
        torch_origin=None,
    )
    path = tmp_path / "raw.json"
    path.write_text(json.dumps(raw))
    ref = capture.protocol.file_reference(path)
    budget = dict(cpu_slots=1, ram_bytes=3072, scratch_bytes=8192, scratch_inodes=256)
    zeros = dict.fromkeys(budget, 0)
    request = dict(
        profile="cpu",
        reserve=zeros,
        minimum=zeros,
        jobs=[],
        requested_job_concurrency=1,
        requested_visibility="",
        scratch_root=str(tmp_path),
    )
    allocation = dict(authorized_cpu_ids=raw["affinity"], overhead=zeros, capacity=budget)
    result = capture.assess_resources(request, raw, ref)
    assert result["reasons"] == []
    assert result["admitted_budget"] == budget
    admission = dict(result, schema=capture.protocol.NATIVE_ADMISSION_SCHEMA, reserve=zeros, minimum=zeros)
    verifier.capture_resources(raw, ref, request, admission, dict(profile="cpu", budget=budget), allocation)
    admission["cgroups"][-1]["cpuset"]["value"] = [0, 1, 2, 3]
    with pytest.raises(ValueError, match="capture cgroup derived facts"):
        verifier.capture_resources(raw, ref, request, admission, dict(profile="cpu", budget=budget), allocation)


def test_native_discovery_and_live_recheck_read_the_same_delegation(native, tmp_path, monkeypatch):
    from types import SimpleNamespace

    import capture_bac_hardware_v1 as capture

    witness = native["linux_cgroup"]
    files = {
        "/proc/self/mountinfo": MOUNT,
        "/proc/1/mountinfo": MOUNT,
        "/proc/self/cgroup": witness["membership"],
        "/proc/1/cgroup": witness["init_membership"],
        "/sys/devices/system/cpu/online": "0-3",
        "/proc/meminfo": native["meminfo"],
        "/proc/cpuinfo": "cpu",
    }
    for group in native["cgroups"]:
        for field, filename in (
            ("controllers", "cgroup.controllers"),
            ("subtree_control", "cgroup.subtree_control"),
            ("cpu_max", "cpu.max"),
            ("cpuset", "cpuset.cpus.effective"),
            ("memory_max", "memory.max"),
            ("memory_current", "memory.current"),
        ):
            if group[field] is not None:
                files[group["path"] + "/" + filename] = group[field]

    def read(path):
        if str(path) not in files:
            raise FileNotFoundError(path)
        return files[str(path)]

    monkeypatch.setattr(capture, "read_kernel", read)
    monkeypatch.setattr(runner, "_kernel", read)
    monkeypatch.setattr(
        capture, "process_identity", lambda pid: {"pid": pid, "ppid": 1, "start_identity": "1", "host": "native", "boot_id": "test"}
    )
    monkeypatch.setattr(capture, "kernel_pids", lambda: [])
    monkeypatch.setattr(capture.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    monkeypatch.setattr(capture.os, "uname", lambda: SimpleNamespace(release=witness["kernel_release"]))
    def read_namespace(path):
        if path != "/proc/self/ns/cgroup":
            raise PermissionError(path)
        return witness["cgroup_namespace"]

    monkeypatch.setattr(capture.os, "readlink", read_namespace)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    raw = capture.collect_discovery(dict(profile="cpu", scratch_root=str(tmp_path)), {"dependencies": []}, None)
    assert raw["probe_errors"] == [] and raw["cgroups"] == native["cgroups"]
    assert raw["linux_cgroup"] == witness
    assert runner._live_capacity(raw, tmp_path)["ram_bytes"] == 3072
    files[ROOT + "/user.slice/memory.max"] = "2048"
    assert runner._live_capacity(raw, tmp_path)["ram_bytes"] == 1024
    files[ROOT + "/user.slice/cgroup.subtree_control"] += " cpuset"
    with pytest.raises(ValueError, match="controller delegation"):
        runner._live_capacity(raw, tmp_path)


@pytest.mark.parametrize("platform", ["Darwin-24", "Linux-6.6-microsoft-standard-WSL2"])
def test_native_observations_require_native_linux_environment(platform):
    import capture_bac_hardware_v1 as capture
    import verify_bac_hardware_v1 as verifier

    assert not capture.discovery_platform_matches(platform, capture.NATIVE_SCHEMA)
    with pytest.raises(ValueError, match="native Linux environment"):
        verifier.verify_discovery_platform(platform, verifier.NATIVE_DISCOVERY)
