"""Resource accounting for the WSL2 guest root and bounded descendants."""

from types import SimpleNamespace

import pytest
import run_bac_hardware_v1 as runner

ROOT = "/sys/fs/cgroup"
MOUNT = f"22 1 0:42 / {ROOT} rw - cgroup2 cgroup rw\n"


def guest(nested=False):
    leaf = ROOT + "/service" if nested else ROOT
    root = {"path": ROOT, "cpuset": "1-4", "cpu_max": None, "memory_current": None, "memory_max": None}
    groups = [root]
    if nested:
        groups.append({"path": leaf, "cpuset": "1-3", "cpu_max": "150000 100000", "memory_max": "4096", "memory_current": "1024"})
    return {
        "schema": runner.WSL_SCHEMA,
        "profile": "cpu",
        "cgroup_root": ROOT,
        "cgroup_leaf": leaf,
        "cgroups": groups,
        "affinity": [0, 1, 2, 3, 4],
        "ancestry_complete": True,
        "meminfo": "MemTotal: 20 kB\nMemAvailable: 10 kB\n",
        "scratch_free_bytes": 1000,
        "scratch_free_inodes": 10,
        "wsl2": {
            "kernel_release": "6.6.87.2-microsoft-standard-WSL2",
            "cgroup_namespace": "cgroup:[4026531835]",
            "membership": "0::/service\n" if nested else "0::/\n",
            "init_membership": "0::/init\n",
            "mountinfo": MOUNT,
            "init_mountinfo": MOUNT,
            "online_cpus": "0-3",
            "controllers": "cpu cpuset memory",
        },
    }


@pytest.mark.parametrize(("nested", "slots", "ram", "usage"), [(False, 3, 10240, None), (True, 1, 3072, 1024)])
def test_guest_budget(nested, slots, ram, usage):
    measured, facts, groups = runner._raw_capacity(guest(nested))
    assert (measured["cpu_slots"], measured["ram_bytes"], facts["ram_current_bytes"]) == (slots, ram, usage)
    assert groups[ROOT] == {"quota": None, "period": None, "cpuset": [1, 2, 3, 4], "limit": None, "usage": None}


@pytest.mark.parametrize("change", ["missing-child-limit", "root-interface", "cuda", "pid1-device", "namespace", "reordered"])
def test_unknown_platform_or_limits_refuse(change):
    raw = guest(True)
    if change == "missing-child-limit":
        raw["cgroups"][1]["memory_max"] = None
    elif change == "root-interface":
        raw["cgroups"][0]["cpu_max"] = "max 100000"
    elif change == "cuda":
        raw["profile"] = "cuda"
    elif change == "pid1-device":
        raw["wsl2"]["init_mountinfo"] = MOUNT.replace("0:42", "0:43")
    elif change == "reordered":
        raw["cgroups"].reverse()
    else:
        raw["wsl2"]["cgroup_namespace"] = "cgroup:[1234]"
    with pytest.raises(ValueError):
        runner._raw_capacity(raw)


def test_live_reobservation(tmp_path, monkeypatch):
    raw = guest()
    wsl = raw["wsl2"]
    files = {
        "/proc/self/cgroup": wsl["membership"],
        "/proc/self/mountinfo": MOUNT,
        "/proc/1/cgroup": wsl["init_membership"],
        "/proc/1/mountinfo": MOUNT,
        "/sys/devices/system/cpu/online": "0-2",
        ROOT + "/cgroup.controllers": wsl["controllers"],
        ROOT + "/cpuset.cpus.effective": "1-4",
        "/proc/meminfo": "MemTotal: 20 kB\nMemAvailable: 4 kB\n",
    }

    def read(path):
        try:
            return files[str(path)]
        except KeyError:
            raise FileNotFoundError(path) from None

    monkeypatch.setattr(runner, "_kernel", read)
    monkeypatch.setattr(runner.os, "uname", lambda: SimpleNamespace(release=wsl["kernel_release"]))
    monkeypatch.setattr(runner.os, "readlink", lambda path: wsl["cgroup_namespace"])
    monkeypatch.setattr(runner.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    available = runner._live_capacity(raw, tmp_path)
    assert (available["cpu_slots"], available["ram_bytes"]) == (2, 4096)
    files["/proc/1/cgroup"] = "0::/different-init\n"
    with pytest.raises(ValueError, match="live WSL2"):
        runner._live_capacity(raw, tmp_path)
    files["/proc/1/cgroup"] = wsl["init_membership"]
    files[ROOT + "/memory.max"] = "4096"
    with pytest.raises(ValueError, match="unexpected WSL2 root"):
        runner._live_capacity(raw, tmp_path)


def test_native_record_cannot_run_on_wsl(tmp_path, monkeypatch):
    raw = guest()
    raw["schema"] = "bac-hardware-discovery-v1"
    monkeypatch.setattr(runner.os, "uname", lambda: SimpleNamespace(release=raw["wsl2"]["kernel_release"]))
    paths = {"/proc/self/cgroup": "0::/\n", "/proc/self/mountinfo": MOUNT}
    monkeypatch.setattr(runner, "_kernel", paths.__getitem__)
    with pytest.raises(ValueError, match="live host differs"):
        runner._live_capacity(raw, tmp_path)


@pytest.mark.parametrize(
    ("profile", "timing", "rows", "admissible"),
    [
        ("cpu", "ordinary", ["41 (python) S ..."], True),
        ("cpu", "ordinary", [], True),
        ("cpu", "ordinary", None, False),
        ("cpu", "ordinary", [" "], False),
        ("cpu", "exclusive-host", ["41 (python) S ..."], False),
        ("cuda", "ordinary", ["GPU-a,41,work"], False),
    ],
)
def test_competing_workload_inventory(profile, timing, rows, admissible):
    raw = {"profile": profile, "competing_workloads": rows}
    if admissible:
        runner._validate_competing_workloads(raw, [{"timing": timing}])
    else:
        with pytest.raises(ValueError, match="competing workload"):
            runner._validate_competing_workloads(raw, [{"timing": timing}])
