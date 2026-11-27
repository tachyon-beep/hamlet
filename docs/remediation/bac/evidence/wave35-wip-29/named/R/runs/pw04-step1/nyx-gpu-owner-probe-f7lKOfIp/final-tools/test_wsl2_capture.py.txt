"""Resource accounting for the BAC WSL2 guest CPU profile."""

import json
from pathlib import Path

import capture_bac_hardware_v1 as capture
import pytest

ROOT = "/sys/fs/cgroup"
MOUNT = "18 17 0:23 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n"


def guest(member):
    groups = [
        {"path": ROOT, "cpu_max": None, "cpuset": "0-3", "memory_max": None, "memory_current": None},
        {"path": ROOT + "/jobs", "cpu_max": "15000 10000", "cpuset": "0-2", "memory_max": "1024", "memory_current": "900"},
        {"path": ROOT + "/jobs/work", "cpu_max": "max 10000", "cpuset": "0-2", "memory_max": "max", "memory_current": "200"},
    ]
    leaf = Path(ROOT) / member.lstrip("/")
    return {
        "schema": capture.WSL_SCHEMA,
        "profile": "cpu",
        "at": "2026-11-22T00:00:00.000000Z",
        "identity": {"pid": 12, "ppid": 1, "start_identity": "8", "host": "guest", "boot_id": "unit"},
        "argv": ["/python"],
        "interpreter": "/python",
        "cwd": "/",
        "inherited_visibility": None,
        "effective_visibility": "",
        "tmpdir": "/tmp",
        "cgroup_root": ROOT,
        "cgroup_leaf": str(leaf),
        "ancestry_complete": True,
        "cgroups": [g for g in groups if leaf.is_relative_to(g["path"])],
        "affinity": [0, 1, 2, 3],
        "meminfo": "MemTotal: 4 kB\nMemAvailable: 3 kB\n",
        "scratch_free_bytes": 10000,
        "scratch_free_inodes": 100,
        "cpu_topology": None,
        "numa_topology": None,
        "gpu_topology": None,
        "competing_workloads": [],
        "torch_build": None,
        "cuda_runtime": None,
        "driver": None,
        "devices": [],
        "probe_errors": [],
        "commands": [],
        "python_version": "3.13.5",
        "dependencies": [],
        "torch_origin": None,
        "wsl2": {
            "kernel_release": "6.6.87.2-microsoft-standard-WSL2",
            "membership": f"0::{member}\n",
            "cgroup_namespace": "cgroup:[4026531835]",
            "mountinfo": MOUNT,
            "init_mountinfo": MOUNT,
            "init_membership": "0::/init.scope\n",
            "controllers": "cpuset cpu memory",
            "online_cpus": "0-2",
        },
    }


def assess(tmp_path, raw):
    path = tmp_path / "raw.json"
    path.write_text(json.dumps(raw))
    budget = dict(cpu_slots=1, ram_bytes=1, scratch_bytes=1, scratch_inodes=1)
    request = {
        "profile": "cpu",
        "requested_visibility": "",
        "requested_job_concurrency": 1,
        "minimum": budget,
        "reserve": dict.fromkeys(budget, 0),
        "jobs": [{"budget": budget, "roles": [{"count": 1, "replacement_limit": 0, "peak_cpu_slots": 1}]}],
    }
    return capture.assess_resources(request, raw, capture.protocol.file_reference(path))


def test_guest_root_budget(tmp_path):
    result = assess(tmp_path, guest("/"))
    assert result["reasons"] == []
    assert result["admitted_budget"]["cpu_slots"] == 3
    assert result["admitted_budget"]["ram_bytes"] == 3072
    assert result["limited_ram_bytes"]["value"] == 4096
    assert result["ram_current_bytes"]["state"] == "unsupported"
    assert result["cgroups"][0]["cpu_quota_us"]["state"] == "unsupported"


def test_parent_headroom_constrains_guest_child(tmp_path):
    result = assess(tmp_path, guest("/jobs/work"))
    assert result["reasons"] == []
    assert result["effective_cpu_capacity"]["value"] == 1.5
    assert result["admitted_budget"]["cpu_slots"] == 1
    assert result["admitted_budget"]["ram_bytes"] == 124
    assert result["ram_current_bytes"]["value"] == 200


@pytest.mark.parametrize("absent", ["cpu_max", "memory_max", "memory_current", "cpuset"])
def test_missing_child_controller_refuses(tmp_path, absent):
    raw = guest("/jobs/work")
    raw["cgroups"][1][absent] = None
    assert assess(tmp_path, raw)["reasons"]


def test_cgroup_mount_requires_numeric_device_identity(tmp_path):
    raw = guest("/")
    for key in ("mountinfo", "init_mountinfo"):
        raw["wsl2"][key] = MOUNT.replace("0:23", "unknown")
    assert "WSL2 cgroup mount device number" in assess(tmp_path, raw)["reasons"]


@pytest.mark.parametrize(
    "platform,schema,agrees",
    [
        ("Linux-microsoft-standard-WSL2", capture.WSL_SCHEMA, True),
        ("Linux-generic", "bac-hardware-discovery-v1", True),
        ("Linux-microsoft-standard-WSL2", "bac-hardware-discovery-v1", False),
        ("Linux-generic", capture.WSL_SCHEMA, False),
    ],
)
def test_discovery_platform_must_match_environment(platform, schema, agrees):
    assert capture.discovery_platform_matches(platform, schema) is agrees


@pytest.mark.parametrize("member", ["/", "/jobs/work"])
def test_captured_cpu_budget_validates_under_its_admission_schema(tmp_path, member):
    raw = guest(member)
    record = assess(tmp_path, raw)
    reference = record["affinity"]["provenance"]
    zero = dict.fromkeys(record["admitted_budget"], 0)
    record.update(
        schema=capture.protocol.WSL2_ADMISSION_SCHEMA,
        kind="admission",
        profile="cpu",
        disposition="admitted",
        at=raw["at"],
        request=reference,
        discovery_process=reference,
        environment=reference,
        probe_errors=[],
        minimum=zero,
        reserve=zero,
    )
    capture.protocol.validate_record("admission", record)
    if member == "/":
        with pytest.raises(ValueError, match="leaf memory usage unavailable"):
            capture.protocol.validate_record("admission", dict(record, schema=capture.protocol.SCHEMA))
    with pytest.raises(ValueError, match="cannot attest physical CUDA exclusivity"):
        capture.protocol.validate_record("admission", dict(record, profile="cuda"))
