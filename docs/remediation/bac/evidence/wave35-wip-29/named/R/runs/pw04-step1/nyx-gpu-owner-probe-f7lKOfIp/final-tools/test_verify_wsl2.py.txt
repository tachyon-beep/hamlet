"""Independent, synthetic verifier fixtures for guest-root and descendant observations."""

from pathlib import Path

import pytest
import verify_bac_hardware_v1 as verifier


@pytest.mark.parametrize("membership", ["/", "/session/job"])
def test_wsl2_resource_facts(membership):
    root = Path("/sys/fs/cgroup")
    leaf = root / membership.lstrip("/")
    mount = "25 5 0:31 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n"
    reference = {"path": "/discovery", "bytes": 0, "sha256": "0" * 64}

    def fact(value, state="measured", reason=""):
        return dict(value=value, state=state, reason=reason, provenance=reference)

    witness = dict(
        kernel_release="6.6.87.2-microsoft-standard-WSL2",
        cgroup_namespace="cgroup:[4026531835]",
        membership=f"0::{membership}\n",
        init_membership="0::/init.scope\n",
        mountinfo=mount,
        init_mountinfo=mount,
        online_cpus="0-5",
        controllers="cpu memory cpuset",
    )
    groups = [dict(path=str(root), cpuset="0-7", cpu_max=None, memory_max=None, memory_current=None)]
    unsupported = fact(None, "unsupported", "WSL2 guest root has no cgroup controller limit")
    converted = [
        dict(
            path=str(root), cpuset=fact(list(range(8))), cpu_quota_us=unsupported, cpu_period_us=unsupported, memory_limit_bytes=unsupported
        )
    ]
    capacity, memory_limit, available = 6, 102400, 81920
    current = fact(None, "unsupported", "WSL2 guest root has no memory.current")
    if membership != "/":
        for path, quota, memory_max, used in [(leaf.parent, 250000, 50000, 20000), (leaf, 400000, 60000, 4000)]:
            groups.append(
                dict(path=str(path), cpuset="0-6", cpu_max=f"{quota} 100000", memory_max=str(memory_max), memory_current=str(used))
            )
            converted.append(
                dict(
                    path=str(path),
                    cpuset=fact(list(range(7))),
                    cpu_quota_us=fact(quota),
                    cpu_period_us=fact(100000),
                    memory_limit_bytes=fact(memory_max),
                )
            )
        capacity, memory_limit, available, current = 2.5, 50000, 30000, fact(4000)
    raw = dict(
        schema=verifier.WSL_DISCOVERY,
        wsl2=witness,
        profile="cpu",
        cgroup_root=str(root),
        cgroup_leaf=str(leaf),
        affinity=list(range(8)),
        ancestry_complete=True,
        cgroups=groups,
        meminfo="MemTotal: 100 kB\nMemAvailable: 80 kB\n",
        scratch_free_bytes=10000,
        scratch_free_inodes=100,
        competing_workloads=[],
        cpu_topology="0-7",
        numa_topology="0",
        gpu_topology=None,
        tmpdir="/scratch",
        effective_visibility="",
        devices=[],
    )
    budget = dict(cpu_slots=int(capacity) - 1, ram_bytes=available, scratch_bytes=10000, scratch_inodes=100)
    zeros = dict.fromkeys(budget, 0)
    request = dict(
        profile="cpu", reserve=zeros, minimum=zeros, jobs=[], requested_job_concurrency=1, requested_visibility="", scratch_root="/scratch"
    )
    allocation = dict(authorized_cpu_ids=raw["affinity"], overhead=dict(zeros, cpu_slots=1), capacity=dict.fromkeys(budget, 200000))
    admission = dict(
        schema=verifier.protocol.WSL2_ADMISSION_SCHEMA,
        cgroups=converted,
        effective_cpu_capacity=fact(capacity),
        host_ram_bytes=fact(102400),
        limited_ram_bytes=fact(memory_limit),
        ram_current_bytes=current,
        gpu_topology=fact(None, "unsupported", "gpu_topology not observed"),
        reserve=zeros,
        minimum=zeros,
        tmpdir="/scratch",
        requested_visibility="",
        effective_visibility="",
        devices=[],
        admitted_budget=budget,
    )
    for key in ("affinity", "scratch_free_bytes", "scratch_free_inodes", "competing_workloads", "cpu_topology", "numa_topology"):
        admission[key] = fact(raw[key])
    verifier.capture_resources(raw, reference, request, admission, dict(profile="cpu", budget=budget), allocation)
    request["profile"] = "cuda"
    with pytest.raises(ValueError, match="GPU competing workload visibility unavailable"):
        verifier.capture_resources(raw, reference, request, admission, dict(profile="cuda", budget=budget), allocation)


@pytest.mark.parametrize("platform", ["Linux-6.6.87.2-microsoft-standard-WSL2-x86_64", "Linux-6.11.0-generic-x86_64"])
def test_discovery_schema_matches_platform(platform):
    native_schema = "bac-hardware-discovery-v1"
    matched, crossed = (verifier.WSL_DISCOVERY, native_schema) if "WSL2" in platform else (native_schema, verifier.WSL_DISCOVERY)
    verifier.verify_discovery_platform(platform, matched)
    with pytest.raises(ValueError, match="environment/discovery platform mismatch"):
        verifier.verify_discovery_platform(platform, crossed)
