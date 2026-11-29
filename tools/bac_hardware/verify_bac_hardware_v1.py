"""Independent BAC evidence verification, with no APP/hardware/executable dispatch.

Only the root-authorized exact spec under no-writer custody is an authority input.
Hashes detect observed changes; they are not proof of authorship. Common checks do
not implement strict child/fork/phase, application or real CUDA case validators.
"""

import csv
import datetime
import hashlib
import io
import itertools
import json
import math
import os
import re
import stat
from functools import wraps
from pathlib import Path

import bac_hardware_protocol_v1 as protocol

COMMON = frozenset(("process-custody", "source-freeze", "required-cases"))
PHASES = ("setup", "call", "teardown")
STRICT = frozenset(("strict-child-core", "strict-child-producer", "rng-custody", "fork-three-trials", "phase-pair"))
CAPTURE_SHA256 = "eb0566a542888bbb75f79b8750edae0ad2dc69eff3d02e24c6e3e0159afb64a4"
P5_SHA256 = "1168525a2637508e7132052f8a8c5430c0d45567a894a0bebc37b05d5f3ee8cb"
PROTOCOL_SHA256 = "56c08687347b1981ba658f4bce08c578ddc62fda7cb91da3fda06eeace90a2d0"


class IncompleteEvidenceError(ValueError):
    """A terminal attempt lacks a witness; this is never qualification."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evidence_errors(function):
    """Keep malformed private transport failures inside the public error contract."""

    @wraps(function)
    def checked(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (KeyError, TypeError, IndexError, AttributeError, OverflowError, csv.Error) as exc:
            raise ValueError("malformed evidence in " + function.__name__) from exc

    return checked


def exact(value, fields, label):
    require(type(value) is dict and set(value) == set(fields.split()), label + ": exact fields required")


def pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def read_bytes(reference):
    protocol.validate_record("reference", reference)
    descriptors = _safe_parent(reference["path"])
    try:
        fd = os.open(Path(reference["path"]).name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptors[-1])
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            require(stat.S_ISREG(before.st_mode), "nonregular referenced file")
            data = stream.read()
            after = os.fstat(stream.fileno())
        require(
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
            "reference changed while reading",
        )
        require(
            len(data) == reference["bytes"] and hashlib.sha256(data).hexdigest() == reference["sha256"], "reference changed while reading"
        )
        check = _safe_parent(reference["path"])
        try:
            require(
                len(check) == len(descriptors)
                and all(
                    (os.fstat(a).st_dev, os.fstat(a).st_ino) == (os.fstat(b).st_dev, os.fstat(b).st_ino) for a, b in zip(check, descriptors)
                ),
                "read namespace changed",
            )
            current = os.stat(Path(reference["path"]).name, dir_fd=check[-1], follow_symlinks=False)
            require((current.st_dev, current.st_ino) == (before.st_dev, before.st_ino), "read leaf changed")
        finally:
            for fd in reversed(check):
                os.close(fd)
        protocol.validate_record("reference", reference)
        return data
    except OSError as exc:
        raise ValueError("unsafe referenced file") from exc
    finally:
        for fd in reversed(descriptors):
            os.close(fd)


def decode(data, *, container=dict):
    try:
        value = json.loads(data, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
        require(type(value) is container, "JSON object required" if container is dict else "JSON array required")
        return value
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("unreadable JSON record") from exc


def load(reference, kind=None):
    value = decode(read_bytes(reference))
    if kind:
        protocol.validate_record(kind, value)
    return value


def ref(path):
    return protocol.file_reference(Path(path))


def key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def unique(values, label):
    require(len(values) == len({key(v) for v in values}), label + ": duplicate")


def same_set(first, second, label):
    unique(first, label)
    unique(second, label)
    require({key(v) for v in first} == {key(v) for v in second}, label + ": set mismatch")


def bound(value, spec_ref, spec, job=None):
    require(value["spec"] == spec_ref and value["attempt_id"] == spec["attempt_id"], "spec/attempt binding")
    if job:
        require(value["job_id"] == job["id"], "job binding")


def utc():
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def identity():
    raw = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    return {
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "start_identity": raw[19],
        "host": os.uname().nodename,
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    }


def _safe_parent(path):
    raw = str(path)
    require(
        raw.startswith("/") and "\\" not in raw and "\x00" not in raw and all(p not in ("", ".", "..") for p in raw[1:].split("/")),
        "unsafe destination",
    )
    fds = [os.open("/", os.O_RDONLY | os.O_DIRECTORY)]
    try:
        for part in raw[1:].split("/")[:-1]:
            fds.append(os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fds[-1]))
        return fds
    except OSError as exc:
        for fd in reversed(fds):
            os.close(fd)
        raise ValueError("unsafe receipt parent") from exc


def publish(path, value):
    fds = _safe_parent(path)
    try:
        fd = os.open(Path(path).name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fds[-1])
        with os.fdopen(fd, "wb") as output:
            output.write((json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
            output.flush()
            os.fsync(output.fileno())
        # Revalidate namespace after publication; preserve incomplete artifacts.
        check = _safe_parent(path)
        try:
            require(
                all((os.fstat(a).st_dev, os.fstat(a).st_ino) == (os.fstat(b).st_dev, os.fstat(b).st_ino) for a, b in zip(fds, check)),
                "receipt namespace changed",
            )
        finally:
            for descriptor in reversed(check):
                os.close(descriptor)
        return ref(path)
    except FileExistsError:
        raise
    except OSError as exc:
        raise ValueError("receipt publication failed") from exc
    finally:
        for descriptor in reversed(fds):
            os.close(descriptor)


def source_check(reference, candidate_ref, candidate, freeze_ref, freeze, grant, expected_identity=None):
    witness = load(reference, "source-witness")
    require(witness["candidate"] == candidate_ref and witness["source_freeze"] == freeze_ref, "source binding")
    require(witness["head"] == candidate["head"] and witness["tree"] == candidate["tree"], "source head/tree")
    inputs = [row["reference"] for rows in candidate["inventory"].values() for row in rows]
    same_set(witness["inventory"], inputs, "source inventory")
    require(witness["at"] >= freeze["start"] and witness["at"] >= grant["start"], "source witness before freeze")
    if freeze["end"]["state"] == "measured":
        require(witness["at"] <= freeze["end"]["value"], "source freeze expired")
    if grant["end"] is not None:
        require(witness["at"] <= grant["end"], "grant expired")
    if expected_identity is not None:
        require(witness["process_identity"] == expected_identity, "source observer identity")
    return witness


def initial(spec_path, job_id):
    spec_ref = ref(spec_path)
    spec = load(spec_ref, "spec")
    jobs = [j for j in spec["jobs"] if j["id"] == job_id]
    require(len(jobs) == 1, "unknown job")
    job = jobs[0]
    tools = {t["name"]: t["reference"] for t in spec["tools"]}
    require(tools["protocol"] == ref(protocol.__file__) and tools["protocol"]["sha256"] == PROTOCOL_SHA256, "unpinned protocol")
    require(tools["verifier"] == ref(__file__), "verifier source mismatch")
    require(tools["capture"]["sha256"] == CAPTURE_SHA256, "unpinned capture tool")
    capture_result_ref = ref(Path(spec_path).parent / "result.json")
    captured = load(capture_result_ref)
    exact(captured, "schema disposition reasons admission spec", "capture terminal")
    require(
        captured
        == {
            "schema": "bac-hardware-capture-result-v1",
            "disposition": "admitted",
            "reasons": [],
            "admission": spec["admission"],
            "spec": spec_ref,
        },
        "capture terminal did not admit exact spec",
    )
    admission = load(spec["admission"], "admission")
    require(
        admission["disposition"] == "admitted"
        and admission["profile"] == spec["profile"]
        and admission["admitted_budget"] == spec["budget"],
        "admission/spec binding",
    )
    require(admission["environment"] == spec["dependencies"], "dependency admission binding")
    dependencies = load(spec["dependencies"], "environment")
    require(dependencies["interpreter"]["path"] == job["interpreter"], "interpreter binding")
    request = load(admission["request"], "admission-request")
    for field in (
        "attempt_id",
        "profile",
        "authorized_root",
        "output_root",
        "scratch_root",
        "lease_root",
        "source_freeze",
        "tools",
        "dependencies",
    ):
        require(request[field] == spec[field], "request/spec " + field)
    require(request["requested_job_concurrency"] == spec["job_concurrency"], "concurrency binding")
    require(len(request["jobs"]) == len(spec["jobs"]), "job inventory binding")
    for requested, normalized in zip(request["jobs"], spec["jobs"]):
        a, b = dict(requested), dict(normalized)
        a["devices"] = [{k: v for k, v in d.items() if k != "mapping_provenance"} for d in a["devices"]]
        b["devices"] = [{k: v for k, v in d.items() if k != "mapping_provenance"} for d in b["devices"]]
        require(a == b, "normalized job differs from requested contract")
        require(all(d in admission["devices"] for d in normalized["devices"]), "device assignment not admitted")
    candidate = load(spec["candidate"], "candidate")
    freeze = load(spec["source_freeze"], "source-freeze")
    require(
        candidate["authorized_root"] == freeze["authorized_root"] == spec["authorized_root"]
        and candidate["source_freeze"] == spec["source_freeze"],
        "candidate/freeze binding",
    )
    grant = load(freeze["grant"])
    exact(
        grant,
        'schema authorized_root head tree import_roots inputs start end no_writer_barrier includes_untracked authority '
        'allocation_grant cpu_reservation_evidence',
        "source grant",
    )
    require(
        grant["schema"] == "bac-hardware-source-grant-v1" and grant["no_writer_barrier"] is True and grant["includes_untracked"] is True,
        "root no-writer grant required",
    )
    for field in ("authorized_root", "head", "tree", "import_roots"):
        require(grant[field] == candidate[field], "grant/candidate " + field)
    inputs = [r["reference"] for rows in candidate["inventory"].values() for r in rows]
    same_set(grant["inputs"], inputs, "grant inputs")
    protocol.validate_record("reference", grant["allocation_grant"])
    for item in grant["cpu_reservation_evidence"]:
        protocol.validate_record("reference", item)
    require(type(grant["authority"]) is str and grant["authority"].strip(), "missing authority statement")
    require(grant["start"] <= freeze["start"], "freeze starts before grant")
    capture_files = capture_custody(spec_ref, spec, request, admission, candidate, dependencies, tools)
    return spec_ref, spec, job, tools, candidate, freeze, grant, dependencies, capture_result_ref, capture_files


def kernel_birth(value):
    return type(value) is str and re.fullmatch(r"[0-9]+", value) is not None


@evidence_errors
def capture_footprint(spec_ref, allocation):
    """Observe retained allocated blocks; P1's earlier projection is not recorded."""
    directory = Path(spec_ref["path"]).parent
    names = sorted(
        (
            "start.json",
            "source-before.json",
            "source-after.json",
            "source-before-git.json",
            "source-after-git.json",
            "discovery.json",
            "discovery-command.json",
            "admission.json",
            "spec.json",
            "result.json",
        )
    )
    descriptors = _safe_parent(str(directory / ".footprint-check"))
    children = []

    def observed(value):
        blocks = getattr(value, "st_blocks", None)
        require(type(blocks) is int and blocks >= 0, "capture allocated block observation unavailable")
        return {
            "device": value.st_dev,
            "inode": value.st_ino,
            "mode": value.st_mode,
            "links": value.st_nlink,
            "size": value.st_size,
            "mtime_ns": value.st_mtime_ns,
            "ctime_ns": value.st_ctime_ns,
            "allocated_bytes": blocks * 512,
        }

    try:
        parent = descriptors[-1]
        before = observed(os.fstat(parent))
        require(sorted(os.listdir(parent)) == names, "capture retained namespace must contain exactly ten fixed files")
        files = []
        for name in names:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            children.append(fd)
            value = os.fstat(fd)
            require(stat.S_ISREG(value.st_mode), "capture retained leaf is not regular")
            files.append({"reference": ref(directory / name), **observed(value)})
        require(before == observed(os.fstat(parent)), "capture directory changed during footprint observation")
        for name, fd, value in zip(names, children, files):
            expected = {k: v for k, v in value.items() if k != "reference"}
            require(
                expected == observed(os.fstat(fd)) == observed(os.stat(name, dir_fd=parent, follow_symlinks=False)),
                "capture retained leaf changed during footprint observation",
            )
        check = _safe_parent(str(directory / ".footprint-check"))
        try:
            require(
                len(check) == len(descriptors)
                and all(
                    (os.fstat(a).st_dev, os.fstat(a).st_ino) == (os.fstat(b).st_dev, os.fstat(b).st_ino) for a, b in zip(check, descriptors)
                ),
                "capture footprint namespace changed",
            )
        finally:
            for fd in reversed(check):
                os.close(fd)
        rows = [before, *files]
        require(len({(r["device"], r["inode"]) for r in rows}) == len(rows), "capture retained inode aliases")
        allocated = sum(r["allocated_bytes"] for r in rows)
        require(allocated <= allocation["overhead"]["scratch_bytes"], "capture retained allocated bytes exceed overhead")
        require(len(rows) <= allocation["overhead"]["scratch_inodes"], "capture retained inodes including directory exceed overhead")
        return {"directory": {"path": str(directory), **before}, "files": files, "allocated_bytes": allocated, "inodes": len(rows)}
    except OSError as exc:
        raise ValueError("capture retained footprint unavailable or unsafe") from exc
    finally:
        for fd in reversed(descriptors + children):
            os.close(fd)


def same_capture_namespace(first, second):
    # Allocation may change on the same filesystem without a content/namespace
    # write. Each observed cut is independently budgeted, and both are retained.
    def namespace(value):
        return [{k: v for k, v in row.items() if k != "allocated_bytes"} for row in [value["directory"], *value["files"]]]

    require(namespace(first) == namespace(second), "capture retained namespace changed before publication")


def capture_utc(value):
    require(type(value) is str and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z", value), "capture UTC")
    datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=datetime.UTC)
    return value


def capture_path(value, *, directory=False):
    require(type(value) is str and value.startswith("/") and "\\" not in value and "\x00" not in value, "capture absolute path")
    require(value == "/" or all(p not in ("", ".", "..") for p in value[1:].split("/")), "capture canonical path")
    if directory:
        descriptors = _safe_parent(value.rstrip("/") + "/.capture-directory-check")
        for fd in reversed(descriptors):
            os.close(fd)
    return Path(value)


@evidence_errors
def capture_authority(spec_ref, spec, request, candidate, dependencies, raw, start, end):
    retained = []

    def take(reference, kind=None):
        value = load(reference, kind)
        if reference not in retained:
            retained.append(reference)
        return value

    def active(value):
        capture_utc(value["start"])
        if value["end"] is not None:
            capture_utc(value["end"])
        require(value["start"] <= start and (value["end"] is None or end <= value["end"]), "capture authority interval")
        require(type(value["authority"]) is str and value["authority"].strip(), "capture authority statement")

    def distinct(values, integer=False):
        require(type(values) is list, "allocation list")
        require(
            all(type(v) is int and v >= 0 for v in values) if integer else all(type(v) is str and v.strip() for v in values),
            "allocation item",
        )
        require(len(set(values)) == len(values), "allocation duplicate")

    directory = Path(spec_ref["path"]).parent
    require(
        spec_ref["path"] == str(directory / "spec.json") and spec["admission"] == ref(directory / "admission.json"), "capture fixed paths"
    )
    roots = [capture_path(request[k], directory=True) for k in ("authorized_root", "output_root", "scratch_root", "lease_root")]
    roots.append(capture_path(str(directory), directory=True))
    require(
        all(not a.is_relative_to(b) and not b.is_relative_to(a) for i, a in enumerate(roots) for b in roots[i + 1 :]),
        "capture roots overlap",
    )
    require(len({os.stat(p).st_dev for p in (roots[1], roots[2], directory)}) == 1, "capture capacity filesystems differ")
    require(dependencies["interpreter"] == request["interpreter"], "capture interpreter pin")
    freeze = take(spec["source_freeze"], "source-freeze")
    require(
        freeze["start"] <= start and (freeze["end"]["state"] == "unavailable" or end <= freeze["end"]["value"]), "capture freeze interval"
    )
    grant = take(freeze["grant"])
    exact(
        grant,
        'schema authorized_root head tree import_roots inputs start end no_writer_barrier includes_untracked authority '
        'allocation_grant cpu_reservation_evidence',
        "capture grant",
    )
    active(grant)
    require(
        grant["schema"] == "bac-hardware-source-grant-v1" and grant["no_writer_barrier"] is True and grant["includes_untracked"] is True,
        "capture source authority",
    )
    require(grant["start"] <= freeze["start"], "capture grant starts after freeze")
    for field in ("authorized_root", "head", "tree", "import_roots"):
        require(grant[field] == candidate[field], "capture source grant binding")
    inputs = [
        row["reference"]
        for name in ("source", "tests", "configs", "scripts", "ratchet", "artifacts")
        for row in candidate["inventory"][name]
    ]
    require(len({r["path"] for r in inputs}) == len(inputs) and grant["inputs"] == inputs, "capture ordered unique inputs")
    for root in candidate["import_roots"]:
        capture_path(root, directory=True)
    for reference in inputs:
        read_bytes(reference)
    registry = read_bytes(candidate["registry"]).decode()
    paths = [line[9:] for line in registry.splitlines() if line.startswith("worktree ")]
    require(paths and len(paths) == len(set(paths)), "capture registry worktree paths")
    availability = []
    for path in paths:
        actual = capture_path(path)
        require('"' not in path and "\t" not in path, "capture porcelain path")
        availability.append({"path": path, "directory_exists": actual.is_dir()})
    observed = take(candidate["availability"])
    exact(observed, "schema worktrees", "capture availability")
    require(
        observed["schema"] == "bac-hardware-availability-v1" and key(observed["worktrees"]) == key(availability),
        "capture availability observations",
    )
    accepted = grant["cpu_reservation_evidence"]
    require(type(accepted) is list, "capture CPU bounds list")
    unique(accepted, "capture accepted CPU bounds")
    used = []
    for job in request["jobs"]:
        require(job["interpreter"] == request["interpreter"]["path"], "capture job interpreter")
        for role in job["roles"]:
            owner_resources({"role_id": role["id"]}, {"sampler_policy": []}, job, candidate, grant)
            bound = take(role["cpu_reservation_evidence"])
            for reference in bound["justification"]:
                read_bytes(reference)
                if reference not in retained:
                    retained.append(reference)
            if role["cpu_reservation_evidence"] not in used:
                used.append(role["cpu_reservation_evidence"])
    same_set(used, accepted, "capture used CPU bounds")
    allocation = take(grant["allocation_grant"])
    exact(
        allocation,
        'schema allocation_id pool_id host boot_id lease_root capacity overhead partition_basis partition_evidence '
        'authorized_cpu_ids authorized_devices start end authority no_writer_barrier',
        "capture allocation",
    )
    require(
        allocation["schema"] == "bac-hardware-resource-allocation-v1" and allocation["no_writer_barrier"] is True,
        "capture allocation authority",
    )
    active(allocation)
    for field in ("allocation_id", "pool_id", "host", "boot_id"):
        require(type(allocation[field]) is str and allocation[field].strip(), "capture allocation identity")
    for field in ("capacity", "overhead"):
        protocol.validate_record("budget", allocation[field])
    require(
        allocation["overhead"]["cpu_slots"] >= 1 and allocation["lease_root"] == request["lease_root"], "capture allocation overhead/lease"
    )
    distinct(allocation["authorized_cpu_ids"], True)
    distinct(allocation["authorized_devices"])
    require(
        allocation["authorized_cpu_ids"] and set(request["authorized_devices"]) <= set(allocation["authorized_devices"]),
        "capture allocation authorization",
    )
    require(all(raw["identity"][k] == allocation[k] for k in ("host", "boot_id")), "capture allocation host/boot")
    basis, partitions = allocation["partition_basis"], allocation["partition_evidence"]
    require(
        basis in ("exclusive-pool", "root-proven-disjoint")
        and type(partitions) is list
        and len(partitions) == (basis == "root-proven-disjoint"),
        "capture partition evidence",
    )
    if partitions:
        part = take(partitions[0])
        exact(part, "schema pool_id host boot_id lease_root pool_capacity allocations start end authority", "capture partition")
        require(part["schema"] == "bac-hardware-capacity-partition-v1", "capture partition schema")
        active(part)
        protocol.validate_record("budget", part["pool_capacity"])
        require(all(part[k] == allocation[k] for k in ("pool_id", "host", "boot_id", "lease_root")), "capture partition pool")
        require(type(part["allocations"]) is list and part["allocations"], "capture partition rows")
        ids, cpus, devices, matches = set(), set(), set(), []
        totals = dict.fromkeys(allocation["capacity"], 0)
        for row in part["allocations"]:
            exact(row, "allocation_id capacity authorized_cpu_ids authorized_devices", "capture partition row")
            protocol.validate_record("budget", row["capacity"])
            distinct(row["authorized_cpu_ids"], True)
            distinct(row["authorized_devices"])
            require(
                type(row["allocation_id"]) is str
                and row["allocation_id"].strip()
                and row["allocation_id"] not in ids
                and row["authorized_cpu_ids"],
                "capture partition identity",
            )
            require(
                not cpus.intersection(row["authorized_cpu_ids"]) and not devices.intersection(row["authorized_devices"]),
                "capture partition overlap",
            )
            ids.add(row["allocation_id"])
            cpus.update(row["authorized_cpu_ids"])
            devices.update(row["authorized_devices"])
            for dimension in totals:
                totals[dimension] += row["capacity"][dimension]
            if row["allocation_id"] == allocation["allocation_id"]:
                matches.append(row)
        require(all(totals[k] <= part["pool_capacity"][k] for k in totals), "capture partition capacity")
        require(len(matches) == 1 and all(matches[0][k] == allocation[k] for k in matches[0]), "capture partition current allocation")
    return allocation, retained


NATIVE_DISCOVERY = "bac-hardware-discovery-linux-v2"
WSL_DISCOVERY = "bac-hardware-discovery-wsl2-v1"


def verify_discovery_platform(platform, schema):
    if schema == NATIVE_DISCOVERY:
        require(platform.startswith("Linux-") and "microsoft" not in platform.lower(), "native Linux environment/discovery mismatch")
    require(("wsl2" in platform.lower()) == (schema == WSL_DISCOVERY), "capture environment/discovery platform mismatch")


def verify_cgroup_topology(witness, root, leaf, *, native=False):
    """Reconstruct both cgroup mount views and the discovery process membership."""
    exact(
        witness,
        "kernel_release cgroup_namespace membership mountinfo " "init_membership init_mountinfo online_cpus controllers",
        "capture WSL2 witness",
    )
    require(all(type(value) is str and "\x00" not in value for value in witness.values()), "capture WSL2 witness text")
    release = witness["kernel_release"]
    if native:
        version = re.fullmatch(r"[0-9]+(?:\.[0-9]+)+[A-Za-z0-9._+-]*", release)
        require(version and "microsoft" not in release.lower(), "capture native Linux release")
        require(root != leaf, "capture native root-only membership")
    else:
        require(re.fullmatch(r"[0-9]+(?:\.[0-9]+)+-microsoft-standard-WSL2", release), "capture WSL2 release")
    require(witness["cgroup_namespace"] == "cgroup:[4026531835]", "capture WSL2 initial namespace")
    require(root == Path("/sys/fs/cgroup"), "capture WSL2 root")
    require({"cpu", "cpuset", "memory"} <= set(witness["controllers"].split()), "capture WSL2 root controllers")
    devices = []
    for prefix in ("", "init_"):
        memberships = witness[prefix + "membership"].splitlines()
        require(len(memberships) == 1 and memberships[0].startswith("0::"), "capture WSL2 unified membership")
        member = capture_path(memberships[0][3:])
        if not prefix:
            require(root / member.relative_to("/") == leaf, "capture WSL2 process leaf")
        mount_devices = []
        for line in witness[prefix + "mountinfo"].splitlines():
            sides = line.split(" - ")
            require(len(sides) == 2, "capture WSL2 mountinfo record")
            fields, fs = sides[0].split(), sides[1].split()
            require(len(fields) >= 6 and len(fs) >= 3, "capture WSL2 mountinfo fields")
            mount = Path(fields[4])
            if fs[0] == "cgroup2":
                require(mount == root and fields[3] == "/" and re.fullmatch(r"[0-9]+:[0-9]+", fields[2]), "capture WSL2 full cgroup mount")
                mount_devices.append(fields[2])
            else:
                require(not mount.is_relative_to(root), "capture WSL2 overlaid cgroup mount")
        require(len(mount_devices) == 1, "capture WSL2 unique hierarchy")
        devices.append(mount_devices[0])
    require(devices[0] == devices[1], "capture WSL2 shared hierarchy")


@evidence_errors
def capture_resources(raw, raw_ref, request, admission, spec, allocation):
    """Independently derive admitted facts and reservations from raw discovery."""

    def fact(value, reason="", state="measured"):
        return {"state": state, "value": value, "reason": reason, "provenance": raw_ref}

    def number(value):
        require(type(value) is str and re.fullmatch(r"\d+", value.strip()), "capture unsigned cgroup fact")
        return int(value.strip())

    def cpuset(value):
        require(type(value) is str and value.strip(), "capture cpuset")
        cpus = set()
        for part in value.strip().split(","):
            require(re.fullmatch(r"\d+(?:-\d+)?", part), "capture cpuset token")
            bounds = [int(v) for v in part.split("-")]
            require(0 <= bounds[0] <= bounds[-1] <= 1048575, "capture cpuset range")
            values = set(range(bounds[0], bounds[-1] + 1))
            require(not values.intersection(cpus), "capture duplicate cpuset")
            cpus.update(values)
        return cpus

    affinity = raw["affinity"]
    require(type(affinity) is list and affinity and all(type(v) is int and v >= 0 for v in affinity), "capture affinity type")
    require(len(set(affinity)) == len(affinity) and set(affinity) == set(allocation["authorized_cpu_ids"]), "capture affinity allocation")
    require(raw["ancestry_complete"] is True and type(raw["cgroups"]) is list and raw["cgroups"], "capture complete ancestry")
    root, leaf = capture_path(raw["cgroup_root"]), capture_path(raw["cgroup_leaf"])
    wsl = raw["schema"] == WSL_DISCOVERY
    native = raw["schema"] == NATIVE_DISCOVERY
    require((admission["schema"] == protocol.NATIVE_ADMISSION_SCHEMA) == native, "capture native schema mismatch")
    if native:
        verify_cgroup_topology(raw["linux_cgroup"], root, leaf, native=True)
    require((admission["schema"] == protocol.WSL2_ADMISSION_SCHEMA) == wsl, "capture admission/discovery schema mismatch")
    if wsl:
        require(raw["profile"] == request["profile"] == spec["profile"] == "cpu", "WSL2 GPU competing workload visibility unavailable")
        verify_cgroup_topology(raw["wsl2"], root, leaf)
    require((wsl or leaf != root) and leaf.is_relative_to(root), "capture hidden ancestry")
    ancestors, current = [str(leaf)], leaf
    while current != root:
        current = current.parent
        ancestors.append(str(current))
    require([g["path"] for g in raw["cgroups"]] == list(reversed(ancestors)), "capture ordered ancestry")
    cpus, quotas, limits, headrooms, converted = set(affinity), [], [], [], []
    current_memory = None
    if wsl:
        cpus.intersection_update(cpuset(raw["wsl2"]["online_cpus"]))
    if native:
        cpus.intersection_update(cpuset(raw["linux_cgroup"]["online_cpus"]))
        supplied = set(raw["linux_cgroup"]["controllers"].split())
    for group in raw["cgroups"]:
        exact(group, "path cpu_max cpuset memory_max memory_current" + (" controllers subtree_control" if native else ""), "capture cgroup")
        if native:
            require(type(group["controllers"]) is str and type(group["subtree_control"]) is str, "missing controller inventory")
            enabled = set(group["controllers"].split())
            require(enabled == supplied and {"cpu", "memory"} <= enabled, "capture native controller mismatch")
            supplied = set(group["subtree_control"].split())
            require(supplied <= enabled, "capture invalid subtree delegation")
        if native and "cpuset" not in enabled:
            require(converted and group["cpuset"] is None, "capture nondelegated cpuset")
            subset = set(converted[-1]["cpuset"]["value"])
        else:
            subset = cpuset(group["cpuset"])
        cpus.intersection_update(subset)
        if (native or wsl) and group["path"] == str(root):
            require(all(group[k] is None for k in ("cpu_max", "memory_max", "memory_current")), "capture WSL2 root controller interface")
            reason = "native cgroup v2 root has no controller limit" if native else "WSL2 guest root has no cgroup controller limit"
            absent = fact(None, reason, "unsupported")
            converted.append(
                dict(path=group["path"], cpu_quota_us=absent, cpu_period_us=absent, memory_limit_bytes=absent, cpuset=fact(sorted(subset)))
            )
            continue
        require(type(group["cpu_max"]) is str, "capture cpu.max")
        parts = group["cpu_max"].split()
        require(len(parts) == 2, "capture quota/period")
        period = number(parts[1])
        require(period > 0, "capture positive CPU period")
        if parts[0] == "max":
            quota = fact(None, "cpu.max is max", "unlimited")
        else:
            value = number(parts[0])
            require(value > 0, "capture positive CPU quota")
            quotas.append(value / period)
            quota = fact(value)
        current_memory = number(group["memory_current"])
        if group["memory_max"] == "max":
            limit = fact(None, "memory.max is max", "unlimited")
        else:
            value = number(group["memory_max"])
            limits.append(value)
            headrooms.append(max(0, value - current_memory))
            limit = fact(value)
        converted.append(
            {
                "path": group["path"],
                "cpu_quota_us": quota,
                "cpu_period_us": fact(period),
                "cpuset": fact(sorted(subset)),
                "memory_limit_bytes": limit,
            }
        )
    require(key(admission["cgroups"]) == key(converted), "capture cgroup derived facts")
    require(type(raw["meminfo"]) is str and "\x00" not in raw["meminfo"], "capture memory observation")
    memory = {}
    for line in raw["meminfo"].splitlines():
        match = re.fullmatch(r"(MemTotal|MemAvailable):\s*(\d+) kB", line)
        if match:
            require(match[1] not in memory, "capture duplicate memory fact")
            memory[match[1]] = int(match[2]) * 1024
    require(
        set(memory) == {"MemTotal", "MemAvailable"} and 0 < memory["MemTotal"] and memory["MemAvailable"] <= memory["MemTotal"],
        "capture host memory facts",
    )
    capacity = min([len(cpus), *quotas])
    require(capacity > 0 and math.isfinite(capacity), "capture positive CPU capacity")
    expected = {
        "affinity": fact(affinity),
        "effective_cpu_capacity": fact(capacity),
        "host_ram_bytes": fact(memory["MemTotal"]),
        "limited_ram_bytes": fact(min([memory["MemTotal"], *limits])),
        "ram_current_bytes": (
            fact(None, "WSL2 guest root has no memory.current", "unsupported") if wsl and root == leaf else fact(current_memory)
        ),
    }
    for name in ("scratch_free_bytes", "scratch_free_inodes"):
        require(type(raw[name]) is int and raw[name] >= 0, "capture scratch unsigned facts")
        expected[name] = fact(raw[name])
    require(
        type(raw["competing_workloads"]) is list
        and all(type(v) is str and v.strip() and "\x00" not in v for v in raw["competing_workloads"]),
        "capture workload facts",
    )
    expected["competing_workloads"] = fact(raw["competing_workloads"])
    for name in ("cpu_topology", "numa_topology", "gpu_topology"):
        value = raw[name]
        require(value is None or type(value) is str and value.strip() and "\x00" not in value, "capture topology fact")
        expected[name] = fact(value) if value is not None else fact(None, name + " not observed", "unsupported")
    for name, value in expected.items():
        require(key(admission[name]) == key(value), "capture derived " + name)
    for name in ("minimum", "reserve", "requested_visibility"):
        require(admission[name] == request[name], "capture request " + name)
    require(
        admission["tmpdir"] == raw["tmpdir"] == request["scratch_root"]
        and admission["effective_visibility"] == raw["effective_visibility"] == request["requested_visibility"],
        "capture resource context",
    )
    require(type(raw["devices"]) is list, "capture device list")
    require(key(admission["devices"]) == key([dict(d, mapping_provenance=raw_ref) for d in raw["devices"]]), "capture device provenance")
    available = {
        "cpu_slots": math.floor(capacity),
        "ram_bytes": min([memory["MemAvailable"], *headrooms]),
        "scratch_bytes": raw["scratch_free_bytes"],
        "scratch_inodes": raw["scratch_free_inodes"],
    }
    budget = {}
    for dimension, measured in available.items():
        reserve, overhead = request["reserve"][dimension], allocation["overhead"][dimension]
        first = max(0, measured - reserve)
        budget[dimension] = max(0, min(first + reserve, allocation["capacity"][dimension]) - reserve - overhead)
        count = len(request["jobs"]) if dimension.startswith("scratch_") else request["requested_job_concurrency"]
        demand = sum(sorted((j["budget"][dimension] for j in request["jobs"]), reverse=True)[:count])
        require(budget[dimension] >= max(request["minimum"][dimension], demand), "capture allocation budget insufficient")
        if request["profile"] == "cuda":
            require(min(measured, allocation["capacity"][dimension]) >= overhead + reserve, "capture CUDA preflight budget")
    require(admission["admitted_budget"] == spec["budget"] == budget, "capture derived allocation budget")
    for job in request["jobs"]:
        require(
            job["budget"]["cpu_slots"] >= sum((r["count"] + r["replacement_limit"]) * r["peak_cpu_slots"] for r in job["roles"]),
            "capture concurrent role CPU reservations",
        )
    if request["profile"] == "cuda":
        require(allocation["overhead"]["ram_bytes"] > 0, "capture CUDA discovery overhead")


@evidence_errors
def capture_cuda(raw, request, admission, dependencies, latest):
    """Consume the fixed driver command grammar, including optional topology failure."""
    pins = {d["name"]: d for d in dependencies["dependencies"]}
    require({"torch", "nvidia-smi"} <= pins.keys(), "capture CUDA dependency pins")
    executable = pins["nvidia-smi"]["reference"]
    read_bytes(executable)
    tails = [
        ["--version"],
        ["--query-gpu=index,uuid,name,memory.total,driver_version,mig.mode.current", "--format=csv,noheader,nounits"],
        ["--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader,nounits"],
        ["topo", "-m"],
    ]
    require(
        len(raw["commands"]) == 5 and raw["commands"][0].get("schema") == "bac-hardware-git-command-v1", "capture CUDA command inventory"
    )
    previous = raw["commands"][0]["end"]
    rows = raw["commands"][1:]
    for index, (row, tail) in enumerate(zip(rows, tails)):
        exact(row, "argv executable identity start end exit_code stdout stderr errors", "capture driver command")
        require(row["argv"] == [executable["path"], *tail] and row["executable"] == executable, "capture driver dispatch")
        require(type(row["exit_code"]) is int and type(row["stdout"]) is str and type(row["stderr"]) is str, "capture driver scalar types")
        require(
            type(row["errors"]) is list and all(type(v) is str and v.strip() and "\x00" not in v for v in row["errors"]),
            "capture driver errors",
        )
        require(previous <= capture_utc(row["start"]) <= capture_utc(row["end"]) <= latest, "capture driver interval")
        previous = row["end"]
        if row["identity"] is not None:
            ident = row["identity"]
            protocol.validate_record("identity", ident)
            require(
                kernel_birth(ident["start_identity"])
                and ident["pid"] != raw["identity"]["pid"]
                and ident["ppid"] == raw["identity"]["pid"]
                and all(ident[k] == raw["identity"][k] for k in ("host", "boot_id")),
                "capture driver child identity",
            )
        else:
            require(index == 3 and row["errors"], "capture missing driver identity")
        require(index == 3 or row["exit_code"] == 0 and not row["errors"], "capture mandatory driver failure")
    match = re.search(r"^NVIDIA-SMI version\s*:\s*(\S+)\s*$", rows[0]["stdout"], re.MULTILINE)
    require(match is not None and match[1] == pins["nvidia-smi"]["version"], "capture driver executable version")
    inventory, indices, drivers = {}, set(), set()
    for row in csv.reader(io.StringIO(rows[1]["stdout"]), strict=True):
        row = [v.strip() for v in row]
        require(len(row) == 6, "capture driver GPU columns")
        ordinal, gpu, model, memory, driver, mig = row
        require(
            ordinal.isdecimal() and int(ordinal) not in indices and gpu.startswith("GPU-") and gpu not in inventory,
            "capture driver GPU identity",
        )
        require(
            model and memory.isdecimal() and int(memory) > 0 and driver and mig in ("Disabled", "[N/A]", "N/A"),
            "capture driver GPU facts/MIG",
        )
        indices.add(int(ordinal))
        drivers.add(driver)
        inventory[gpu] = {"model": model, "vram_bytes": int(memory) * 1024**2}
    require(inventory and len(drivers) == 1 and raw["driver"] in drivers, "capture driver inventory/version")
    workloads = []
    for row in csv.reader(io.StringIO(rows[2]["stdout"]), strict=True):
        row = [v.strip() for v in row]
        require(len(row) == 3 and row[0] in inventory and row[1].isdecimal() and int(row[1]) > 0 and row[2], "capture driver workloads")
        workloads.append(",".join(row))
    topology = rows[3]["stdout"] if rows[3]["exit_code"] == 0 and not rows[3]["errors"] else None
    require(raw["gpu_topology"] == topology, "capture optional GPU topology")
    require(raw["torch_origin"] == pins["torch"]["reference"], "capture Torch origin")
    read_bytes(raw["torch_origin"])
    for name in ("torch_build", "cuda_runtime", "driver"):
        require(type(raw[name]) is str and raw[name].strip() and "\x00" not in raw[name], "capture CUDA build fact")
        require(dependencies[name]["state"] == "measured" and dependencies[name]["value"] == raw[name], "capture CUDA environment " + name)
    require("cpu" not in raw["torch_build"].lower(), "capture CPU-only Torch build")
    require(
        raw["inherited_visibility"] is None or raw["inherited_visibility"] == request["requested_visibility"],
        "capture inherited CUDA visibility",
    )
    visible = raw["effective_visibility"].split(",")
    require(
        visible
        and len(set(visible)) == len(visible)
        and (all(v.isdecimal() for v in visible) or all(v.startswith("GPU-") for v in visible)),
        "capture CUDA visibility syntax",
    )
    devices = raw["devices"]
    require(devices and len(devices) == len(visible), "capture CUDA device cardinality")
    selected = set()
    for index, device in enumerate(devices):
        exact(device, "logical_index gpu_uuid mig_uuid physical_parent_uuid model vram_bytes isolation", "capture raw GPU")
        mapped = dict(device, mapping_provenance=admission["affinity"]["provenance"])
        protocol.validate_record("device", mapped)
        gpu = device["gpu_uuid"]
        require(
            device["logical_index"] == index and gpu in inventory and gpu not in selected and gpu in request["authorized_devices"],
            "capture logical GPU mapping",
        )
        require(
            device["mig_uuid"] is None and device["physical_parent_uuid"] == gpu and device["isolation"] == "physical-exclusive",
            "capture physical GPU isolation",
        )
        require(
            device["model"] == inventory[gpu]["model"] and device["vram_bytes"] <= inventory[gpu]["vram_bytes"],
            "capture driver/Torch GPU facts",
        )
        if visible[0].startswith("GPU-"):
            require(gpu == visible[index], "capture full UUID visibility order")
        selected.add(gpu)
    require(
        raw["competing_workloads"] == [line for line in workloads if line.split(",", 1)[0] in selected] == [],
        "capture selected GPU competing workload",
    )
    for job in request["jobs"]:
        if job["profile"] == "cuda":
            require(
                [{k: v for k, v in d.items() if k != "mapping_provenance"} for d in job["devices"]] == devices
                and job["environment"].get("CUDA_VISIBLE_DEVICES") == raw["effective_visibility"],
                "capture requested CUDA devices",
            )


@evidence_errors
def capture_custody(spec_ref, spec, request, admission, candidate, dependencies, tools):
    """Fixed capture siblings require the caller's external namespace custody."""
    directory = Path(spec_ref["path"]).parent
    files = {
        name: ref(directory / name)
        for name in (
            "start.json",
            "source-before.json",
            "source-after.json",
            "source-before-git.json",
            "source-after-git.json",
            "discovery.json",
            "discovery-command.json",
        )
    }
    start, wrapper, raw = (load(files[name]) for name in ("start.json", "discovery-command.json", "discovery.json"))
    exact(start, "at candidate request tools dependencies", "capture start")
    require(
        start["candidate"] == spec["candidate"]
        and start["request"] == admission["request"]
        and start["tools"] == spec["tools"]
        and start["dependencies"] == spec["dependencies"],
        "capture start binding",
    )
    exact(
        wrapper,
        "schema request capture executable capture_identity argv cwd environment start end identity exit_code stdout stderr errors",
        "discovery wrapper",
    )
    require(
        wrapper["schema"] == "bac-hardware-discovery-command-v1"
        and admission["discovery_process"] == files["discovery-command.json"]
        and wrapper["request"] == admission["request"]
        and wrapper["capture"] == tools["capture"]
        and wrapper["executable"] == request["interpreter"],
        "discovery wrapper pins",
    )
    require(type(wrapper["stdout"]) is str and type(wrapper["stderr"]) is str, "discovery output types")
    exact(
        raw,
        "schema profile identity at argv interpreter cwd inherited_visibility effective_visibility tmpdir cgroup_root cgroup_leaf "
        "ancestry_complete cgroups affinity meminfo scratch_free_bytes scratch_free_inodes cpu_topology numa_topology gpu_topology "
        "competing_workloads torch_build cuda_runtime driver devices probe_errors commands python_version dependencies torch_origin"
        + (" linux_cgroup" if raw.get("schema") == NATIVE_DISCOVERY else " wsl2" if raw.get("schema") == WSL_DISCOVERY else ""),
        "raw discovery",
    )
    verify_discovery_platform(dependencies["platform"], raw["schema"])
    require(type(raw["commands"]) is list and all(type(row) is dict for row in raw["commands"]), "discovery commands type")
    require(
        raw["inherited_visibility"] is None or type(raw["inherited_visibility"]) is str and "\x00" not in raw["inherited_visibility"],
        "inherited visibility type",
    )
    require(
        raw["schema"] in ("bac-hardware-discovery-v1", WSL_DISCOVERY, NATIVE_DISCOVERY)
        and decode(wrapper["stdout"].encode()) == raw
        and wrapper["identity"] == raw["identity"]
        and raw["profile"] == spec["profile"]
        and type(wrapper["exit_code"]) is int
        and wrapper["exit_code"] == 0
        and wrapper["errors"] == []
        and admission["reasons"] == admission["probe_errors"] == raw["probe_errors"] == [],
        "discovery successful binding",
    )
    for ident in (wrapper["capture_identity"], raw["identity"]):
        protocol.validate_record("identity", ident)
        require(kernel_birth(ident["start_identity"]), "capture kernel birth identity")
    require(
        raw["identity"]["pid"] != wrapper["capture_identity"]["pid"]
        and raw["identity"]["ppid"] == wrapper["capture_identity"]["pid"]
        and all(raw["identity"][k] == wrapper["capture_identity"][k] for k in ("host", "boot_id")),
        "discovery actual parent",
    )
    bootstrap = (
        "import sys;sys.path.insert(0,"
        + repr(str(Path(tools["capture"]["path"]).parent))
        + ");from capture_bac_hardware_v1 import discovery_main;discovery_main()"
    )
    expected_argv = [
        request["interpreter"]["path"],
        "-I",
        "-B",
        "-c",
        bootstrap,
        admission["request"]["path"],
        json.dumps(raw["inherited_visibility"]),
    ]
    environment = dict(dependencies["environment"], CUDA_VISIBLE_DEVICES=request["requested_visibility"], TMPDIR=request["scratch_root"])
    require("BAC_CAPTURE_LEASE_FDS" not in environment, "caller supplied capture lease descriptors")
    lease_text = wrapper["environment"].get("BAC_CAPTURE_LEASE_FDS")
    try:
        leases = json.loads(lease_text)
    except (TypeError, ValueError) as exc:
        raise ValueError("discovery lease descriptors") from exc
    require(
        type(leases) is list
        and leases
        and all(type(fd) is int and fd > 2 for fd in leases)
        and len(set(leases)) == len(leases)
        and json.dumps(leases) == lease_text,
        "discovery lease descriptor shape",
    )
    environment["BAC_CAPTURE_LEASE_FDS"] = lease_text
    require(
        wrapper["argv"] == raw["argv"] == expected_argv
        and wrapper["environment"] == environment
        and wrapper["cwd"] == raw["cwd"] == spec["authorized_root"]
        and raw["interpreter"] == request["interpreter"]["path"]
        and raw["tmpdir"] == request["scratch_root"]
        and raw["effective_visibility"] == request["requested_visibility"]
        and raw["python_version"] == dependencies["python_version"],
        "discovery actual context",
    )
    same_set(raw["dependencies"], dependencies["dependencies"], "discovery dependencies")
    git = [row for row in dependencies["dependencies"] if row["name"] == "git"]
    require(len(git) == 1, "capture one Git dependency")
    git_ref = git[0]["reference"]
    read_bytes(git_ref)
    git_env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}

    def timestamp(value):
        require(
            type(value) is str and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z", value),
            "capture UTC type",
        )
        datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=datetime.UTC)
        return value

    for value in (start["at"], wrapper["start"], wrapper["end"], raw["at"], admission["at"]):
        timestamp(value)

    def native(row, argv, parent, earliest, latest):
        exact(
            row,
            "schema argv executable executable_after cwd environment identity start end exit_code stdout stderr errors",
            "native Git command",
        )
        protocol.validate_record("identity", row["identity"])
        timestamp(row["start"])
        timestamp(row["end"])
        require(kernel_birth(row["identity"]["start_identity"]) and row["identity"]["pid"] != parent["pid"], "native Git birth identity")
        require(
            row["schema"] == "bac-hardware-git-command-v1"
            and row["argv"] == argv
            and row["executable"] == row["executable_after"] == git_ref
            and row["cwd"] == spec["authorized_root"]
            and row["environment"] == git_env
            and type(row["exit_code"]) is int
            and row["exit_code"] == 0
            and row["errors"] == []
            and type(row["stdout"]) is str
            and type(row["stderr"]) is str,
            "native Git successful command",
        )
        require(
            row["identity"]["ppid"] == parent["pid"]
            and all(row["identity"][k] == parent[k] for k in ("host", "boot_id"))
            and earliest <= row["start"] <= row["end"] <= latest,
            "native Git parent/interval",
        )

    require(wrapper["start"] <= raw["at"] <= wrapper["end"], "discovery interval")
    versions = [row for row in raw["commands"] if row.get("schema") == "bac-hardware-git-command-v1"]
    require(len(versions) == 1, "discovery one native version command")
    native(versions[0], [git_ref["path"], "--version"], raw["identity"], raw["at"], wrapper["end"])
    version = versions[0]["stdout"].removesuffix("\n")
    require(re.fullmatch(r"git version [^\r\n\x00]+", version) and version == git[0]["version"], "observed Git version")
    if spec["profile"] == "cpu":
        require(
            raw["commands"] == versions
            and not raw["devices"]
            and raw["effective_visibility"] == ""
            and all(raw[name] is None for name in ("torch_origin", "torch_build", "cuda_runtime", "driver", "gpu_topology")),
            "CPU discovery native-only",
        )
    allocation, authority_refs = capture_authority(spec_ref, spec, request, candidate, dependencies, raw, start["at"], admission["at"])
    capture_resources(raw, files["discovery.json"], request, admission, spec, allocation)
    if spec["profile"] == "cuda":
        capture_cuda(raw, request, admission, dependencies, wrapper["end"])
    prefix = [
        git_ref["path"],
        "--no-optional-locks",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.pager=cat",
        "-c",
        "index.threads=1",
        "-c",
        "core.preloadIndex=false",
        "-C",
        spec["authorized_root"],
    ]
    tails = [["rev-parse", "HEAD"], ["diff-index", "--cached", "--quiet", candidate["tree"], "--"], ["worktree", "list", "--porcelain"]]
    inputs = [
        row["reference"]
        for name in ("source", "tests", "configs", "scripts", "ratchet", "artifacts")
        for row in candidate["inventory"][name]
    ]
    for phase, earliest, latest in (("before", start["at"], wrapper["start"]), ("after", wrapper["end"], admission["at"])):
        source = load(files["source-" + phase + ".json"])
        exact(source, "at head tree inventory registry availability", "capture source")
        timestamp(source["at"])
        require(
            source["head"] == candidate["head"]
            and source["tree"] == candidate["tree"]
            and source["inventory"] == inputs
            and earliest <= source["at"] <= latest,
            "capture source binding",
        )
        commands = json.loads(
            read_bytes(files["source-" + phase + "-git.json"]),
            object_pairs_hook=pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite capture command")),
        )
        require(type(commands) is list and len(commands) == 3, "capture three native source commands")
        previous = earliest
        for row, tail in zip(commands, tails):
            native(row, prefix + tail, wrapper["capture_identity"], previous, source["at"])
            previous = row["end"]
        require(
            commands[0]["stdout"].strip() == candidate["head"]
            and commands[2]["stdout"] == source["registry"] == read_bytes(candidate["registry"]).decode()
            and source["availability"] == load(candidate["availability"])["worktrees"],
            "capture source query observations",
        )
    for reference in files.values():
        read_bytes(reference)
    for reference in authority_refs:
        read_bytes(reference)
    capture_footprint(spec_ref, allocation)
    return [*files.values(), *authority_refs]


def _policy(job, spec_ref):
    args = job["argv"]
    values = []
    for flag in ("--bac-identity-policy", "--bac-identity-policy-sha256"):
        require(args.count(flag) == 1 and not any(a.startswith(flag + "=") for a in args), "identity policy argv")
        index = args.index(flag)
        require(index + 1 < len(args), "missing policy argument")
        values.append(args[index + 1])
    policy_ref = ref(values[0])
    require(policy_ref["sha256"] == values[1], "policy hash")
    policy = load(policy_ref)
    exact(policy, "schema spec_path command_path runtime_path job_id role_id required_imports worker_roles environment_delta", "policy")
    require(
        policy["schema"] == "bac-hardware-identity-policy-v1" and policy["spec_path"] == spec_ref["path"] and policy["job_id"] == job["id"],
        "policy binding",
    )
    require(
        policy["command_path"] == str(Path(job["output"]) / "command.json")
        and policy["runtime_path"] == str(Path(job["output"]) / "runtime-context.json"),
        "policy paths",
    )
    exact(policy["environment_delta"], "common worker", "environment delta")
    for group, allowed in (("common", {"PYTEST_VERSION", "LC_CTYPE"}), ("worker", {"COLUMNS", "LINES"})):
        values = policy["environment_delta"][group]
        require(
            type(values) is dict
            and all(
                type(k) is str and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) and type(v) is str and "\x00" not in v
                for k, v in values.items()
            ),
            "environment delta types",
        )
        require(set(values) <= allowed and not (set(values) & set(job["environment"])), "environment additions")
    roles = {r["id"]: r for r in job["roles"]}
    require(policy["role_id"] in roles and roles[policy["role_id"]]["role"] == "controller", "policy controller")
    require(type(policy["worker_roles"]) is list and len(policy["worker_roles"]) == job["xdist_workers"], "policy worker inventory")
    for role in roles.values():
        if role["role"] == "worker":
            require(policy["worker_roles"].count(role["id"]) == role["count"], "worker role policy count")
    unique([r["name"] for r in policy["required_imports"]], "required imports")
    for required in policy["required_imports"]:
        exact(required, "name reference phases", "required import")
        protocol.validate_record("named-reference", {k: required[k] for k in ("name", "reference")})
        unique(required["phases"], "import phases")
        require(bool(required["phases"]) and set(required["phases"]) <= {"start", "end"}, "required import phases")
    return policy_ref, policy


def _worker(value, job):
    exact(value, "workerid workercount testrunuid mainargv", "worker identity")
    require(type(value["workerid"]) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value["workerid"]), "worker ID")
    require(type(value["workercount"]) is int and value["workercount"] == job["xdist_workers"], "worker count")
    require(
        type(value["testrunuid"]) is str and len(value["testrunuid"]) == 32 and all(c in "0123456789abcdef" for c in value["testrunuid"]),
        "worker run UID",
    )
    require(
        type(value["mainargv"]) is list and value["mainargv"] and all(type(x) is str and x for x in value["mainargv"]), "worker main argv"
    )


def processes(result, spec_ref, spec, job, command_ref, candidate, freeze, grant, dependencies):
    policy_ref, policy = _policy(job, spec_ref)
    require(policy_ref not in grant["inputs"], "policy cannot be candidate input")
    runtime_ref = ref(policy["runtime_path"])
    runtime = load(runtime_ref)
    exact(runtime, "schema spec command trusted_grant policy runner_identity runner_source_start", "runtime")
    require(
        runtime["schema"] == "bac-hardware-identity-runtime-v1"
        and runtime["spec"] == spec_ref
        and runtime["command"] == command_ref
        and runtime["trusted_grant"] == freeze["grant"]
        and runtime["policy"] == policy_ref,
        "runtime delegation",
    )
    protocol.validate_record("identity", runtime["runner_identity"])
    runner_start = source_check(
        runtime["runner_source_start"], spec["candidate"], candidate, spec["source_freeze"], freeze, grant, runtime["runner_identity"]
    )
    by_id, by_ref, raw_by_ref = {}, {}, {}
    unique(result["process_records"], "process records")
    roles = {r["id"]: r for r in job["roles"]}
    allowed_imports = [r["reference"] for rows in candidate["inventory"].values() for r in rows] + [
        d["reference"] for d in dependencies["dependencies"]
    ]
    for reference in result["process_records"]:
        process = load(reference, "process")
        bound(process, spec_ref, spec, job)
        require(process["role_id"] in roles and process["role"] == roles[process["role_id"]]["role"], "process role")
        role = roles[process["role_id"]]
        require(
            process["cwd"] == job["cwd"] and process["interpreter"] == dependencies["interpreter"] and process["devices"] == job["devices"],
            "process execution context",
        )
        require(process["at"] >= runner_start["at"] and process["at"] >= result["start"], "process before launch")
        if result["end"]["state"] == "measured":
            require(process["at"] <= result["end"]["value"], "process after terminal")
        require(
            process["source_witness"]["path"] == str(Path(job["output"]) / f"source-{process['process_id']}-{process['phase']}.json"),
            "process source path",
        )
        source = source_check(
            process["source_witness"], spec["candidate"], candidate, spec["source_freeze"], freeze, grant, process["identity"]
        )
        require(
            source["at"] == process["at"] if role["role"] == "fork-guard" else source["at"] >= process["at"],
            "source/process observation chronology",
        )
        require(all(i["reference"] in allowed_imports for i in process["imports"]), "unexpected import origin")
        for required in policy["required_imports"]:
            if process["phase"] in required["phases"]:
                require({k: required[k] for k in ("name", "reference")} in process["imports"], "required import absent")
        provenances = [process[k]["provenance"] for k in ("intra_op", "inter_op", "debug")]
        require(provenances[0] == provenances[1] == provenances[2], "fact provenance differs")
        raw_ref = provenances[0]
        require(
            raw_ref["path"] == str(Path(job["output"]) / f"process-{process['process_id']}-observation-{process['phase']}.json"),
            "raw observation path",
        )
        raw = load(raw_ref)
        exact(
            raw,
            "schema context identity phase environment worker_identity torch_loaded cuda_marker observation_limit at "
            "python_debug python_optimize torch_anomaly source_method recorder_mode module_names_before_sha256 "
            "module_names_after_sha256 owner_claim sampler",
            "raw",
        )
        require(raw["schema"] == "bac-hardware-process-observation-v2", "current raw schema")
        require(
            raw["python_debug"] is True and type(raw["python_optimize"]) is int and raw["python_optimize"] == 0,
            "Python assertions disabled or optimization mistyped",
        )
        require(raw["source_method"] == "direct-git", "raw source method")
        require(raw["recorder_mode"] == ("fork-guard" if role["role"] == "fork-guard" else "ordinary"), "raw recorder mode")
        for name in ("module_names_before_sha256", "module_names_after_sha256"):
            require(type(raw[name]) is str and re.fullmatch("[a-f0-9]{64}", raw[name]), "raw module-name digest")
        for name in ("owner_claim", "sampler"):
            require(type(raw[name]) is list and len(raw[name]) <= 1, "raw owner reference cardinality")
            for item in raw[name]:
                protocol.validate_record("reference", item)
        if role["role"] in ("controller", "worker"):
            require(not raw["owner_claim"] and not raw["sampler"], "raw unexpected owner claim/sampler")
        exact(raw["torch_anomaly"], "state value reason", "raw Torch anomaly")
        for field in ("identity", "phase", "environment", "at"):
            require(raw[field] == process[field], "raw/process " + field)
        require(type(raw["torch_loaded"]) is bool and (raw["cuda_marker"] is None or type(raw["cuda_marker"]) is bool), "raw bool types")
        require(type(raw["observation_limit"]) is str and raw["observation_limit"].strip(), "observation limitation required")
        context = raw["context"]
        exact(
            context,
            'schema spec command trusted_grant job_id role_id required_imports worker_roles environment_delta parent_start '
            'replacement_start lifecycle worker_identity policy runtime',
            "context",
        )
        require(
            context["schema"] == "bac-hardware-identity-context-v1"
            and context["spec"] == spec_ref
            and context["command"] == command_ref
            and context["trusted_grant"] == freeze["grant"]
            and context["job_id"] == job["id"]
            and context["role_id"] == process["role_id"],
            "context binding",
        )
        if process["role"] in ("controller", "worker"):
            require(
                context["policy"] == [policy_ref] and context["runtime"] == [runtime_ref], "missing delegated policy/runtime provenance"
            )
        for field in ("required_imports", "worker_roles", "environment_delta"):
            require(context[field] == policy[field], "derived policy mismatch")
        for field in ("parent_start", "replacement_start", "lifecycle"):
            require(type(context[field]) is list and len(context[field]) <= 1, "context reference cardinality")
            for item in context[field]:
                protocol.validate_record("reference", item)
        expected_env = {**job["environment"], **policy["environment_delta"]["common"]}
        if process["role"] == "controller":
            require(process["argv"] == job["argv"] and process["role_id"] == policy["role_id"], "controller argv/role")
            require(
                not any(context[f] for f in ("parent_start", "replacement_start", "lifecycle")) and context["worker_identity"] is None,
                "controller context ancestry",
            )
            require(not process["parent_identity"] and not process["replacement_of"], "controller parent fields")
            require(
                process["identity"]["ppid"] == runtime["runner_identity"]["pid"]
                and all(process["identity"][k] == runtime["runner_identity"][k] for k in ("host", "boot_id")),
                "controller runner identity",
            )
        elif process["role"] == "worker":
            _worker(context["worker_identity"], job)
            worker = context["worker_identity"]
            expected_env.update(policy["environment_delta"]["worker"])
            expected_env.update(
                PYTEST_XDIST_WORKER=worker["workerid"],
                PYTEST_XDIST_WORKER_COUNT=str(worker["workercount"]),
                PYTEST_XDIST_TESTRUNUID=worker["testrunuid"],
            )
            require(len(context["parent_start"]) == len(context["lifecycle"]) == 1, "worker missing parent lifecycle")
        else:
            expected_env = owner_context(process, raw, result, spec_ref, spec, job, command_ref, candidate, freeze, grant)
        require(
            raw["worker_identity"] == context["worker_identity"] and process["environment"] == expected_env,
            "actual environment/context mismatch",
        )
        if role["observer"] == "guard-only":
            require(
                process["torch_observation"] == "forbidden-inherited-module-witness" and process["cuda_observation"] == "forbidden",
                "guard observations",
            )
        elif not raw["torch_loaded"]:
            require(
                process["torch_observation"] == "not-loaded"
                and process["cuda_observation"] == "uninitialized"
                and raw["cuda_marker"] is None,
                "absent Torch observations",
            )
            require(
                not (process["phase"] == "end" and (role["observer"] == "work" or role["torch_policy"] == "work")),
                "work end has no Torch observations",
            )
        else:
            require(
                type(raw["cuda_marker"]) is bool
                and process["cuda_observation"] == ("initialized" if raw["cuda_marker"] else "uninitialized"),
                "CUDA marker",
            )
            require(role["cuda_policy"] != "no-initialize" or raw["cuda_marker"] is False, "observer initialized CUDA")
            require(
                process["torch_observation"]
                == ("work" if role["observer"] == "work" or role["torch_policy"] == "work" else "loaded-without-calls"),
                "Torch observation mode",
            )
        measured = raw["torch_loaded"] and process["torch_observation"] == "work"
        anomaly = raw["torch_anomaly"]
        require(anomaly["state"] == ("measured" if measured else "unavailable"), "raw Torch anomaly availability")
        require(
            (
                (type(anomaly["value"]) is bool and anomaly["reason"] == "")
                if measured
                else (anomaly["value"] is None and type(anomaly["reason"]) is str and bool(anomaly["reason"].strip()))
            ),
            "raw Torch anomaly observation",
        )
        for field in ("intra_op", "inter_op", "debug"):
            observed = role["role"] != "fork-guard" if field == "debug" else measured
            fact = process[field]
            require(fact["state"] == ("measured" if observed else "unavailable"), "role fact availability")
            if observed:
                require(type(fact["value"]) is type(role[field]) and fact["value"] == role[field], "role fact mismatch")
            if field == "debug" and observed:
                require(fact["value"] is raw["python_debug"], "Python debug observation mismatch")
        entry = by_id.setdefault(process["process_id"], {})
        require(process["phase"] not in entry, "duplicate process phase")
        entry[process["phase"]] = (reference, process, raw)
        by_ref[key(reference)] = process
        raw_by_ref[key(reference)] = raw
    require(by_id, "missing process observations")
    starts = []
    for phases in by_id.values():
        if set(phases) != {"start", "end"}:
            raise IncompleteEvidenceError("missing process start/end")
        sr, start, raw_start = phases["start"]
        _er, end, raw_end = phases["end"]
        for field in (
            "identity",
            "role_id",
            "role",
            "parent_identity",
            "replacement_of",
            "interpreter",
            "argv",
            "cwd",
            "environment",
            "devices",
        ):
            require(start[field] == end[field], "start/end " + field)
        require(raw_start["context"] == raw_end["context"], "start/end context")
        require(
            end["at"] >= start["at"]
            and end["monotonic_ns"] >= start["monotonic_ns"]
            and end["elapsed_ns"]["value"] == end["monotonic_ns"] - start["monotonic_ns"],
            "process time",
        )
        require(load(start["source_witness"], "source-witness")["at"] <= end["at"], "START source after END entry")
        starts.append((sr, start, raw_start))
    unique([s[1]["identity"] for s in starts], "process identity")
    unique([{k: s[1]["identity"][k] for k in ("pid", "start_identity", "host", "boot_id")} for s in starts], "process start token")
    pid_lifetimes = {}
    for _, process, _ in starts:
        ident = process["identity"]
        require(kernel_birth(ident["start_identity"]), "Linux process start token")
        pid_lifetimes.setdefault((ident["pid"], ident["host"], ident["boot_id"]), []).append(by_id[process["process_id"]])
    for lifetimes in pid_lifetimes.values():
        ordered = sorted(lifetimes, key=lambda row: row["start"][1]["monotonic_ns"])
        for earlier, later in itertools.pairwise(ordered):
            require(
                earlier["end"][1]["monotonic_ns"] <= later["start"][1]["monotonic_ns"]
                and earlier["end"][1]["at"] <= later["start"][1]["at"],
                "overlapping reused PID",
            )
    for role in roles.values():
        rows = [s for s in starts if s[1]["role_id"] == role["id"]]
        initial_rows = [s for s in rows if not s[1]["replacement_of"]]
        require(
            len(initial_rows) == role["count"] and len(rows) <= role["count"] + role["replacement_limit"], "role count/replacement limit"
        )
    owner_pairs(starts, by_ref, raw_by_ref, job, result)
    _lifecycles(starts, by_ref, job, result)
    return by_ref, raw_by_ref, runtime, policy, [s[0] for s in starts]


def uint(value, label):
    require(type(value) is int and value >= 0, label + ": exact nonnegative integer")
    return value


def owner_context(process, raw, result, spec_ref, spec, job, command_ref, candidate, freeze, grant):
    context = raw["context"]
    require(process["role"] in ("spawn-child", "work-child", "fork-guard"), "unsupported owner role")
    require(len(context["parent_start"]) == len(context["lifecycle"]) == len(raw["owner_claim"]) == 1, "owner ancestry/claim")
    parent_ref, launch_ref = context["parent_start"][0], context["lifecycle"][0]
    require(parent_ref in result["process_records"], "owner parent not observed")
    parent = load(parent_ref, "process")
    parent_context = load(parent["debug"]["provenance"])["context"]
    require(parent["phase"] == "start" and parent["identity"] != process["identity"], "owner parent START")
    expected = dict(
        parent_context,
        role_id=process["role_id"],
        parent_start=[parent_ref],
        lifecycle=[launch_ref],
        replacement_start=[],
        worker_identity=None,
        policy=[],
        runtime=[],
    )
    require(context == expected and not process["replacement_of"], "owner exact derived context")
    launch = load(launch_ref)
    exact(
        launch,
        "schema spec command owner_contract parent_process source_witness parent_identity parent_argv case_id pytest_phase "
        "child_role_id instance_id start_method environment python_assertions_enabled inherited_imports module_names_sha256 "
        "sampler_policy owner_deadline_ns sampler_cutoff_ns at monotonic_ns",
        "owner launch",
    )
    require(
        launch["schema"] == "bac-hardware-owner-launch-v1"
        and launch["spec"] == spec_ref
        and launch["command"] == command_ref
        and launch["parent_process"] == parent_ref
        and launch["parent_identity"] == parent["identity"]
        and launch["parent_argv"] == parent["argv"]
        and launch["child_role_id"] == process["role_id"]
        and launch["pytest_phase"] == "call"
        and launch["python_assertions_enabled"] is True,
        "owner launch bindings",
    )
    require(
        type(launch["instance_id"]) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", launch["instance_id"]), "owner instance"
    )
    require(launch_ref["path"] == str(Path(job["output"]) / ("owner-launch-" + launch["instance_id"] + ".json")), "owner launch path")
    require(
        type(launch["module_names_sha256"]) is str and re.fullmatch("[a-f0-9]{64}", launch["module_names_sha256"]), "owner module digest"
    )
    canonical = []
    for obligation in job["obligations"]:
        if (
            obligation["kind"]
            in ("strict-child-core", "strict-child-producer", "cuda-fresh-initialization", "cuda-nondefault-rng", "cuda-injected-failures")
            and launch["case_id"] in obligation["required_cases"]
        ):
            contract = load(obligation["contract"], "case-contract")
            require(all(r in job["roles"] for r in contract["roles"]), "owner canonical role subset")
            for left, right in (
                ("obligation_kind", "kind"),
                ("required_cases", "required_cases"),
                ("validator", "validator"),
                ("evidence_class", "evidence_class"),
                ("minimum_devices", "minimum_devices"),
            ):
                require(contract[left] == obligation[right], "owner canonical obligation binding")
            if any(r["id"] == process["role_id"] for r in contract["roles"]):
                canonical.append(obligation["contract"])
    require(canonical == [launch["owner_contract"]], "owner canonical contract")
    require(
        process["parent_identity"] == [parent["identity"]]
        and process["identity"]["ppid"] == parent["identity"]["pid"]
        and all(process["identity"][f] == parent["identity"][f] for f in ("host", "boot_id")),
        "owner immediate ancestry",
    )
    environment = dict(parent["environment"])
    if parent["role"] in ("controller", "worker"):
        require("PYTEST_CURRENT_TEST" not in environment, "owner unexpected parent phase")
        environment["PYTEST_CURRENT_TEST"] = launch["case_id"] + " (call)"
    else:
        parent_launch = load(parent_context["lifecycle"][0])
        require(
            parent_launch["case_id"] == launch["case_id"] and parent_launch["owner_contract"] == launch["owner_contract"],
            "owner nested case",
        )
    require(launch["environment"] == environment, "owner launch full environment")
    require(
        parent["at"] <= launch["at"] <= process["at"]
        and parent["monotonic_ns"] <= uint(launch["monotonic_ns"], "owner launch") <= process["monotonic_ns"],
        "owner launch chronology",
    )
    require(
        launch["source_witness"]["path"] == str(Path(job["output"]) / ("source-launch-" + launch["instance_id"] + ".json")),
        "owner launch source path",
    )
    source = source_check(launch["source_witness"], spec["candidate"], candidate, spec["source_freeze"], freeze, grant, parent["identity"])
    require(parent["at"] <= source["at"] <= launch["at"], "owner launch source chronology")
    allowed = [r["reference"] for rows in candidate["inventory"].values() for r in rows]
    require(type(launch["inherited_imports"]) is list, "owner inherited imports")
    unique([item["name"] for item in launch["inherited_imports"]], "owner inherited imports")
    for item in launch["inherited_imports"]:
        protocol.validate_record("named-reference", item)
        if item["reference"] not in allowed:
            require(
                any(
                    (process["role_id"], o["kind"])
                    in (
                        ("fresh-child", "cuda-fresh-initialization"),
                        ("rng-child", "cuda-nondefault-rng"),
                        ("fault-child", "cuda-injected-failures"),
                    )
                    and o["contract"] == launch["owner_contract"]
                    for o in job["obligations"]
                ),
                "owner inherited import source",
            )
            dependencies = load(spec["dependencies"], "environment")["dependencies"]
            require(item["name"] in {"numpy", "torch"}
                    and any(d["name"] == item["name"] and d["reference"] == item["reference"] for d in dependencies)
                    and any(d["name"] == item["name"] and d["reference"] == item["reference"] for d in context["required_imports"]),
                    "fresh external import must match admitted dependency and declared import")
    claim_ref = raw["owner_claim"][0]
    claim = load(claim_ref)
    exact(claim, "schema launch identity role_id at monotonic_ns", "owner claim")
    require(
        claim["schema"] == "bac-hardware-owner-claim-v1"
        and claim["launch"] == launch_ref
        and claim["identity"] == process["identity"]
        and claim["role_id"] == process["role_id"]
        and launch["at"] <= claim["at"] <= process["at"]
        and launch["monotonic_ns"] <= uint(claim["monotonic_ns"], "owner claim"),
        "owner claim binding",
    )
    require(claim_ref["path"] == str(Path(job["output"]) / ("owner-claim-" + launch["instance_id"] + ".json")), "owner claim path")
    fork = process["role"] == "fork-guard"
    require(fork or claim["monotonic_ns"] <= process["monotonic_ns"], "owner claim chronology")
    require(launch["start_method"] == ("fork" if fork else "spawn"), "owner start method")
    require(type(launch["sampler_policy"]) is list and len(launch["sampler_policy"]) == int(fork), "owner sampler policy")
    if fork:
        require(
            process["argv"] == launch["parent_argv"] and process["imports"] == launch["inherited_imports"], "owner fork inherited context"
        )
        require(
            raw["module_names_before_sha256"] == raw["module_names_after_sha256"] == launch["module_names_sha256"],
            "owner fork module change",
        )
        require(len(raw["sampler"]) == 1, "owner fork sampler missing")
    else:
        require(not raw["sampler"] and launch["owner_deadline_ns"] is None and launch["sampler_cutoff_ns"] is None, "owner spawn sampler")
        require(process["argv"] != parent["argv"], "owner spawn actual argv")
    owner_resources(process, launch, job, candidate, grant)
    return environment


def owner_resources(process, launch, job, candidate, grant):
    role = next(r for r in job["roles"] if r["id"] == process["role_id"])
    reference = role["cpu_reservation_evidence"]
    require(reference in grant["cpu_reservation_evidence"], "owner CPU bound outside grant")
    bound = load(reference)
    exact(
        bound,
        "schema basis role_id role observer intra_op inter_op debug torch_policy cuda_policy peak_cpu_slots argv environment "
        "required_cases head tree inputs justification authority bound_statement",
        "owner CPU bound",
    )
    require(
        bound["schema"] == "bac-hardware-cpu-bound-v1"
        and bound["basis"] == role["cpu_reservation_basis"]
        and bound["role_id"] == role["id"],
        "owner CPU bound identity",
    )
    for field in ("role", "observer", "intra_op", "inter_op", "debug", "torch_policy", "cuda_policy", "peak_cpu_slots"):
        require(type(bound[field]) is type(role[field]) and bound[field] == role[field], "owner CPU role binding")
    require(
        bound["argv"] == job["argv"]
        and bound["environment"] == job["environment"]
        and bound["required_cases"] == job["required_collected_ids"]
        and bound["head"] == candidate["head"]
        and bound["tree"] == candidate["tree"]
        and bound["inputs"] == grant["inputs"],
        "owner CPU workload binding",
    )
    require(
        type(bound["justification"]) is list
        and bound["justification"]
        and all(type(bound[f]) is str and bound[f].strip() for f in ("authority", "bound_statement")),
        "owner CPU authority",
    )
    for item in bound["justification"]:
        protocol.validate_record("reference", item)
    require(all(r in bound["justification"] for r in launch["sampler_policy"]), "owner sampler justification")


def owner_pairs(starts, by_ref, raws, job, result):
    launches, claims = [], []
    for reference, process, raw in starts:
        if process["role"] not in ("spawn-child", "work-child", "fork-guard"):
            continue
        launch_ref = raw["context"]["lifecycle"][0]
        launch = load(launch_ref)
        launches.append(launch_ref)
        claims.extend(raw["owner_claim"])
        end_ref, end = next((r, p) for r, p in by_ref.items() if p["process_id"] == process["process_id"] and p["phase"] == "end")
        require(raw["owner_claim"] == raws[end_ref]["owner_claim"], "owner start/end claim")
        parent = by_ref[key(launch["parent_process"])]
        parent_end = next(p for p in by_ref.values() if p["process_id"] == parent["process_id"] and p["phase"] == "end")
        require(load(end["source_witness"], "source-witness")["at"] <= parent_end["at"], "owner source after parent end")
        require(end["at"] <= parent_end["at"] and end["monotonic_ns"] <= parent_end["monotonic_ns"], "owner parent lifetime")
    for prefix, used in (("owner-launch-", launches), ("owner-claim-", claims)):
        actual = [
            r for r in result["inventory"] if Path(r["path"]).parent == Path(job["output"]) and Path(r["path"]).name.startswith(prefix)
        ]
        same_set(used, actual, "owner launch/claim inventory")


def owner_sampler(process_ref, process, raw, launch_ref, launch, spec, job, candidate, dependencies, prior=0):
    policy_ref = launch["sampler_policy"][0]
    require(policy_ref in job["prerequisites"], "sampler policy not sealed prerequisite")
    policies = [r for r in job["prerequisites"] if load(r).get("schema") == "bac-hardware-owner-sampler-policy-v1"]
    require(policies == [policy_ref], "sampler unique policy")
    policy = load(policy_ref)
    fixed = {
        "owner_deadline_ns": 10_000_000_000,
        "sampler_cutoff_ns": 8_000_000_000,
        "sampler_total_ns": 6_000_000_000,
        "phase_ns": 3_000_000_000,
        "lock_wait_ns": 250_000_000,
        "command_run_ns": 500_000_000,
        "term_grace_ns": 100_000_000,
        "kill_reap_ns": 400_000_000,
        "emission_reserve_ns": 250_000_000,
        "stdout_limit_bytes": 8192,
        "stderr_limit_bytes": 8192,
    }
    exact(policy, "schema role_ids max_input_bytes cpu_slots scratch_bytes scratch_inodes " + " ".join(fixed), "sampler policy")
    for field in set(policy) - {"schema", "role_ids"}:
        require(uint(policy[field], "sampler policy") > 0, "sampler positive bound")
    require(all(policy[k] == v for k, v in fixed.items()), "sampler policy fixed constants")
    require(type(policy["role_ids"]) is list and process["role_id"] in policy["role_ids"], "sampler policy role")
    unique(policy["role_ids"], "sampler policy roles")
    role = next(r for r in job["roles"] if r["id"] == process["role_id"])
    require(
        policy["cpu_slots"] <= role["peak_cpu_slots"]
        and policy["scratch_bytes"] <= job["budget"]["scratch_bytes"]
        and policy["scratch_inodes"] <= job["budget"]["scratch_inodes"],
        "sampler resource grant",
    )
    for field in ("owner_deadline_ns", "sampler_cutoff_ns"):
        require(uint(launch[field], "sampler absolute deadline") == launch["monotonic_ns"] + policy[field], "sampler absolute deadline")
    sampler_ref = raw["sampler"][0]
    prefix = "sampler-" + process["process_id"] + "-" + process["phase"]
    require(sampler_ref["path"] == str(Path(job["output"]) / (prefix + ".json")), "sampler path")
    sampler = load(sampler_ref)
    exact(
        sampler, "schema policy launch identity phase start_ns end_ns cumulative_ns lock_acquired_ns lock_released_ns commands", "sampler"
    )
    require(
        sampler["schema"] == "bac-hardware-owner-sampler-observation-v1"
        and sampler["policy"] == policy_ref
        and sampler["launch"] == launch_ref
        and sampler["identity"] == process["identity"]
        and sampler["phase"] == process["phase"],
        "sampler binding",
    )
    for name in ("start_ns", "end_ns", "cumulative_ns", "lock_acquired_ns", "lock_released_ns"):
        uint(sampler[name], "sampler clock")
    require(
        sampler["start_ns"] == process["monotonic_ns"]
        and sampler["start_ns"]
        <= sampler["lock_acquired_ns"]
        <= sampler["lock_released_ns"]
        <= sampler["end_ns"]
        <= launch["sampler_cutoff_ns"],
        "sampler source chronology",
    )
    require(
        sampler["end_ns"] - sampler["start_ns"] <= policy["phase_ns"]
        and sampler["cumulative_ns"] == prior + sampler["end_ns"] - sampler["start_ns"] <= policy["sampler_total_ns"],
        "sampler source duration",
    )
    source = load(process["source_witness"], "source-witness")
    require(source["at"] == raw["at"] == process["at"], "fork source UTC")
    claim = load(raw["owner_claim"][0])
    require(
        claim["monotonic_ns"] <= sampler["end_ns"] and (process["phase"] != "start" or sampler["start_ns"] <= claim["monotonic_ns"]),
        "fork claim chronology",
    )
    git = [row["reference"] for row in dependencies["dependencies"] if row["name"] == "git"]
    require(len(git) == 1, "sampler admitted Git")
    read_bytes(git[0])
    argv = [
        [git[0]["path"], "-C", spec["authorized_root"], "rev-parse", "HEAD"],
        [git[0]["path"], "-C", spec["authorized_root"], "diff-index", "--cached", "--quiet", candidate["tree"], "--"],
    ]
    require(type(sampler["commands"]) is list and len(sampler["commands"]) == 2, "sampler two commands")
    members, previous = [sampler_ref], sampler["lock_acquired_ns"]
    for index, command in enumerate(sampler["commands"]):
        exact(command, "argv pid start_ns end_ns exit_code stdout stderr stdout_truncated stderr_truncated", "sampler command")
        require(
            command["argv"] == argv[index]
            and uint(command["pid"], "sampler Git pid") > 0
            and type(command["exit_code"]) is int
            and command["exit_code"] == 0,
            "sampler command result",
        )
        require(
            previous
            <= uint(command["start_ns"], "sampler command")
            <= uint(command["end_ns"], "sampler command")
            <= sampler["lock_released_ns"],
            "sampler command order",
        )
        previous = command["end_ns"]
        for stream in ("stdout", "stderr"):
            require(
                command[stream + "_truncated"] is False
                and command[stream]["path"] == str(Path(job["output"]) / f"{prefix}-{index}.{stream}"),
                "sampler log binding",
            )
            content = read_bytes(command[stream])
            require(len(content) <= policy[stream + "_limit_bytes"], "sampler log cap")
            if index == 0 and stream == "stdout":
                require(content.decode().strip() == candidate["head"], "sampler observed HEAD")
            members.append(command[stream])
        diagnostic = ref(Path(job["output"]) / f"{prefix}-{index}.json")
        require(key(load(diagnostic)) == key(command), "sampler diagnostic correspondence")
        members.append(diagnostic)
    emission_ref = ref(Path(job["output"]) / ("sampler-emission-" + process["process_id"] + "-" + process["phase"] + ".json"))
    emission = load(emission_ref)
    exact(emission, "schema policy launch identity phase sampler raw process emission_end_ns module_names_after_sha256", "sampler emission")
    require(
        emission["schema"] == "bac-hardware-owner-sampler-emission-v1"
        and emission["policy"] == policy_ref
        and emission["launch"] == launch_ref
        and emission["identity"] == process["identity"]
        and emission["phase"] == process["phase"]
        and emission["sampler"] == sampler_ref
        and emission["raw"] == process["debug"]["provenance"]
        and emission["process"] == process_ref
        and emission["module_names_after_sha256"] == launch["module_names_sha256"]
        and sampler["end_ns"] <= uint(emission["emission_end_ns"], "sampler emission") <= launch["sampler_cutoff_ns"],
        "sampler emission correspondence",
    )
    return (process_ref, process, emission_ref, emission, sampler), members + [emission_ref]


def sampler_inputs(raw, launch_ref, launch, spec, job, candidate, dependencies, prior_refs):
    """P3's bounded metadata closure; opaque leaves are hashed, never parsed."""
    freeze = load(spec["source_freeze"], "source-freeze")
    grant = load(freeze["grant"])
    role = next(r for r in job["roles"] if r["id"] == raw["context"]["role_id"])
    policy = load(launch["sampler_policy"][0])
    context = dict(raw["context"], lifecycle=[])
    objects = [
        context,
        spec,
        job,
        candidate,
        dependencies,
        launch["owner_contract"],
        load(launch["owner_contract"], "case-contract"),
        load(role["cpu_reservation_evidence"]),
        policy,
        grant,
        freeze,
    ]
    cursor, seen = context, set()
    while True:
        for field in ("policy", "runtime", "lifecycle"):
            for reference in cursor[field]:
                value = load(reference)
                objects += [reference, value]
                if value.get("schema") == "bac-hardware-identity-runtime-v1":
                    objects.append(load(value["runner_source_start"], "source-witness"))
        if not cursor["parent_start"]:
            break
        parent_ref = cursor["parent_start"][0]
        parent = load(parent_ref, "process")
        require(parent["process_id"] not in seen, "sampler ancestry cycle")
        seen.add(parent["process_id"])
        parent_raw = load(parent["debug"]["provenance"])
        objects += [parent_ref, parent, parent_raw, load(parent["source_witness"], "source-witness")]
        cursor = parent_raw["context"]
    references = {}

    def collect(value):
        if type(value) is dict:
            if set(value) == {"path", "bytes", "sha256"}:
                require(value["path"] not in references or references[value["path"]] == value, "sampler conflicting input")
                references[value["path"]] = value
            else:
                for child in value.values():
                    collect(child)
        elif type(value) is list:
            for child in value:
                collect(child)

    collect(objects)
    require(sum(r["bytes"] for r in references.values()) <= policy["max_input_bytes"], "sampler prepared input cap")
    collect([launch_ref, *prior_refs])
    require(sum(r["bytes"] for r in references.values()) <= policy["max_input_bytes"], "sampler phase input cap")
    for reference in references.values():
        read_bytes(reference)


def owner_completion(completion, result, by_ref, raws, spec, job, candidate, dependencies):
    """Producer snapshot custody precedes the independent strict semantic gate."""
    members, sources, fork_rows, used_forks = [], [], {}, set()
    for refkey, process in by_ref.items():
        reference, raw = json.loads(refkey), raws[refkey]
        members += [reference, process["debug"]["provenance"], process["source_witness"]]
        sources.append(process["source_witness"])
        if process["role"] not in ("spawn-child", "work-child", "fork-guard"):
            continue
        launch_ref = raw["context"]["lifecycle"][0]
        launch = load(launch_ref)
        members += [launch_ref, launch["source_witness"], *raw["owner_claim"]]
        sources.append(launch["source_witness"])
        if process["role"] == "fork-guard" and process["phase"] == "start":
            pair = [(reference, process, raw)] + [
                (json.loads(k), v, raws[k]) for k, v in by_ref.items() if v["process_id"] == process["process_id"] and v["phase"] == "end"
            ]
            rows, prior, prior_refs = [], 0, []
            for pr, pv, rv in pair:
                sampler_inputs(rv, launch_ref, launch, spec, job, candidate, dependencies, prior_refs)
                row, artifacts = owner_sampler(pr, pv, rv, launch_ref, launch, spec, job, candidate, dependencies, prior)
                rows.append(row)
                members += artifacts
                prior = row[4]["cumulative_ns"]
                prior_refs += [pr, pv["source_witness"], pv["debug"]["provenance"], *rv["owner_claim"]]
                prior_refs += [r for r in artifacts if not re.search(r"-[01]\.json$", r["path"])]
            fork_rows[key(launch_ref)] = (launch, rows)
    for reference in completion["obligation_records"]:
        members.append(reference)
        evidence = load(reference, "obligation-evidence")
        payload_ref = evidence["payload"]
        members.append(payload_ref)
        payload = load(payload_ref)
        if payload.get("schema") == "bac-hardware-producer-result-v1":
            outcome_ref = payload["acknowledgement"]["outcome"]
            outcome = load(outcome_ref)
            members += [outcome_ref, outcome["preflight"], payload["parent_baseline"]]
        if payload.get("schema") in (
            "bac-hardware-cuda-fresh-payload-v1",
            "bac-hardware-cuda-indexed-rng-payload-v1",
            "bac-hardware-cuda-fault-payload-v1",
        ):
            members.append(payload["observation"])
        if payload.get("schema") == "bac-hardware-replay-result-v1":
            members.append(payload["acknowledgement"]["result"])
        if payload.get("schema") != "bac-hardware-core-result-v1":
            continue
        child_ref = payload["acknowledgement"]["result"]
        members.append(child_ref)
        child = load(child_ref)
        for observation_ref in child.get("forks", []):
            observation = load(observation_ref)
            terminal_ref = observation["acknowledgement"]["result"]
            members += [observation_ref, terminal_ref]
            terminal, custody = load(terminal_ref), observation["parent_custody"]
            launch_key = key(observation["owner_launch"])
            require(launch_key in fork_rows, "fork payload missing observed owner")
            used_forks.add(launch_key)
            launch, rows = fork_rows[launch_key]
            exact(
                custody, "launch child_identity terminal_payload acknowledgement_received_ns reaped_ns wait_status", "fork parent custody"
            )
            require(
                custody["launch"] == observation["owner_launch"]
                and custody["terminal_payload"] == terminal_ref
                and custody["child_identity"] == rows[0][1]["identity"] == rows[1][1]["identity"]
                and observation["parent_start"] == launch["parent_process"]
                and observation["acknowledgement"]["process_start"] == rows[0][0]
                and observation["acknowledgement"]["process_end"] == rows[1][0],
                "fork terminal custody correspondence",
            )
            require(
                all(type(v) is int and v == 0 for v in (custody["wait_status"], observation["wait_status"], observation["exit_code"])),
                "fork wait status",
            )
            ident = rows[0][1]["identity"]
            require(
                observation["fork_pid"] == observation["waitpid_pid"] == observation["acknowledgement"]["pid"] == ident["pid"]
                and observation["acknowledgement"]["ppid"] == ident["ppid"],
                "fork actual wait identity",
            )
            fork_call_timing(launch, rows, terminal, custody)
    require(used_forks == set(fork_rows), "fork observed owner missing terminal custody")
    for reference in members:
        require(
            reference in completion["inventory"] and Path(reference["path"]).is_relative_to(Path(job["output"])),
            "completion inventory missing owner artifact",
        )
    require(all(reference in completion["source_witnesses"] for reference in sources), "completion missing owner source witness")


def fork_call_timing(launch, rows, terminal, custody):
    returns = terminal["recorder_returns"]
    require(type(returns) is list and len(returns) == len(rows) == 2, "fork requires both actual call returns")
    total, previous = 0, launch["monotonic_ns"]
    for phase, returned, row in zip(("start", "end"), returns, rows):
        process_ref, process, emission_ref, emission, sampler = row
        exact(returned, "phase process emission entry_ns return_ns", "fork return")
        require(
            returned["phase"] == phase
            and returned["process"] == process_ref
            and returned["emission"] == emission_ref
            and emission["process"] == process_ref
            and emission["identity"] == process["identity"]
            and emission["phase"] == phase,
            "fork return/emission correspondence",
        )
        entry, end = uint(returned["entry_ns"], "fork call entry"), uint(returned["return_ns"], "fork call return")
        require(
            previous
            <= entry
            <= uint(sampler["start_ns"], "fork sampler")
            <= uint(sampler["end_ns"], "fork sampler")
            <= uint(emission["emission_end_ns"], "fork emission")
            <= end
            <= launch["sampler_cutoff_ns"],
            "fork full call chronology/cutoff",
        )
        require(end - entry <= 3_000_000_000, "fork complete call exceeds3s")
        total += end - entry
        previous = end
    require(total <= 6_000_000_000, "fork complete calls exceed6s")
    for field in ("acknowledgement_received_ns", "reaped_ns"):
        require(
            previous <= uint(custody[field], "fork parent endpoint") <= launch["owner_deadline_ns"],
            "fork parent endpoint outside returns/deadline",
        )


def _lifecycles(starts, by_ref, job, result):
    workers = [row for row in starts if row[1]["role"] == "worker"]
    if workers:
        first_identity = workers[0][2]["context"]["worker_identity"]
        gateways = {}
        for reference, _process, raw in sorted(workers, key=lambda row: row[1]["monotonic_ns"]):
            context = raw["context"]
            worker = context["worker_identity"]
            require(worker["testrunuid"] == first_identity["testrunuid"], "worker run UID differs across job")
            require(worker["mainargv"] == first_identity["mainargv"], "worker main argv differs across job")
            gateway = worker["workerid"]
            if gateway in gateways:
                require(context["replacement_start"] == [gateways[gateway]], "worker gateway reused without its predecessor")
            gateways[gateway] = reference
    consumed = set()
    lifecycle_records = {}
    for reference in result["inventory"]:
        if not reference["path"].endswith(".json"):
            continue
        item = load(reference)
        if type(item) is dict and item.get("schema") == "bac-hardware-worker-lifecycle-v1":
            exact(
                item,
                "schema phase controller_start worker_identity role_id predecessor_start process_start error at prior_lifecycle",
                "lifecycle",
            )
            require(item["phase"] in ("configure", "down") and type(item["error"]) is str, "worker lifecycle types")
            _worker(item["worker_identity"], job)
            for field in ("predecessor_start", "process_start", "prior_lifecycle"):
                require(type(item[field]) is list and len(item[field]) <= 1, "worker lifecycle reference cardinality")
                for child in item[field]:
                    protocol.validate_record("reference", child)
            lifecycle_records[key(reference)] = item
    used_lifecycles = set()
    for reference, process, raw in starts:
        if process["role"] != "worker":
            continue
        context = raw["context"]
        parent_ref = context["parent_start"][0]
        require(key(parent_ref) in by_ref, "worker parent not observed")
        parent = by_ref[key(parent_ref)]
        require(parent["role"] == "controller" and parent["phase"] == "start", "worker controller parent")
        require(
            process["parent_identity"] == [parent["identity"]] and process["identity"]["ppid"] == parent["identity"]["pid"],
            "worker actual parent",
        )
        configure_ref = context["lifecycle"][0]
        require(key(configure_ref) in lifecycle_records, "worker configure not inventoried")
        used_lifecycles.add(key(configure_ref))
        configure = load(configure_ref)
        downs = [(r, d) for r, d in lifecycle_records.items() if d["phase"] == "down" and d["process_start"] == [reference]]
        require(len(downs) == 1, "worker missing/duplicate down lifecycle")
        down_ref, down = downs[0]
        used_lifecycles.add(down_ref)
        require(
            down["controller_start"] == parent_ref
            and down["role_id"] == process["role_id"]
            and down["worker_identity"] == context["worker_identity"]
            and down["prior_lifecycle"] == [configure_ref]
            and down["predecessor_start"] == context["replacement_start"],
            "worker down lifecycle binding",
        )
        ends = [v for v in by_ref.values() if v["process_id"] == process["process_id"] and v["phase"] == "end"]
        parent_ends = [v for v in by_ref.values() if v["process_id"] == parent["process_id"] and v["phase"] == "end"]
        require(
            len(ends) == len(parent_ends) == 1 and process["at"] <= ends[0]["at"] <= down["at"] <= parent_ends[0]["at"],
            "worker down lifecycle chronology",
        )
        require(
            parent["monotonic_ns"] <= process["monotonic_ns"] <= ends[0]["monotonic_ns"] <= parent_ends[0]["monotonic_ns"],
            "worker monotonic lifetime outside controller interval",
        )
        require(all(process["identity"][k] == parent["identity"][k] for k in ("host", "boot_id")), "worker parent host/boot")
        exact(
            configure,
            "schema phase controller_start worker_identity role_id predecessor_start process_start error at prior_lifecycle",
            "lifecycle",
        )
        require(
            configure["schema"] == "bac-hardware-worker-lifecycle-v1"
            and configure["phase"] == "configure"
            and configure["controller_start"] == parent_ref
            and configure["worker_identity"] == context["worker_identity"]
            and configure["role_id"] == process["role_id"]
            and not configure["process_start"]
            and configure["error"] == ""
            and configure["predecessor_start"] == context["replacement_start"],
            "worker configure binding",
        )
        require(parent["at"] <= configure["at"] <= process["at"], "lifecycle chronology")
        if context["replacement_start"]:
            require(len(configure["prior_lifecycle"]) == 1, "replacement prior lifecycle")
            prior_ref = configure["prior_lifecycle"][0]
            predecessor_ref = context["replacement_start"][0]
            require(key(predecessor_ref) in by_ref, "replacement predecessor missing")
            predecessor = by_ref[key(predecessor_ref)]
            predecessor_downs = [
                (refkey, row)
                for refkey, row in lifecycle_records.items()
                if row["phase"] == "down" and row["process_start"] == [predecessor_ref]
            ]
            require(
                len(predecessor_downs) == 1 and key(prior_ref) == predecessor_downs[0][0],
                "replacement prior is not exact inventoried predecessor down",
            )
            require(key(predecessor_ref) not in consumed, "replacement predecessor reused")
            consumed.add(key(predecessor_ref))
            prior = predecessor_downs[0][1]
            require(
                prior["schema"] == "bac-hardware-worker-lifecycle-v1"
                and prior["phase"] == "down"
                and prior["controller_start"] == parent_ref
                and prior["role_id"] == process["role_id"]
                and prior["process_start"] == [predecessor_ref]
                and type(prior["error"]) is str
                and bool(prior["error"]),
                "replacement down binding",
            )
            require(
                predecessor["phase"] == "start"
                and predecessor["role_id"] == process["role_id"]
                and predecessor["identity"] != process["identity"]
                and process["replacement_of"] == [predecessor["identity"]],
                "replacement identity",
            )
            require(predecessor["at"] <= prior["at"] <= configure["at"], "replacement ordering")
            predecessor_end = next(
                row for row in by_ref.values() if row["process_id"] == predecessor["process_id"] and row["phase"] == "end"
            )
            require(predecessor_end["monotonic_ns"] <= process["monotonic_ns"], "replacement monotonic overlap")
            require(len(prior["prior_lifecycle"]) == 1, "down missing configure link")
            old = load(prior["prior_lifecycle"][0])
            require(
                old["phase"] == "configure"
                and old["worker_identity"] == prior["worker_identity"]
                and old["controller_start"] == parent_ref,
                "down configure ancestry",
            )
        else:
            require(not configure["prior_lifecycle"] and not process["replacement_of"], "initial worker has predecessor")
    require(used_lifecycles == set(lifecycle_records), "orphan worker lifecycle")


def outcomes(result, job, processes_by_ref):
    required = set(job["required_collected_ids"])
    reasons = []
    if set(result["collected_ids"]) != required:
        reasons.append("required collection set mismatch")
    if {o["case_id"] for o in result["outcomes"]} != required:
        reasons.append("required outcomes missing; collection-only is unverified")
    for outcome in result["outcomes"]:
        phases = {}
        for reference in outcome["evidence"]:
            report = load(reference)
            exact(report, "schema process case_id phase outcome longrepr at", "phase report")
            require(
                report["schema"] == "bac-hardware-pytest-report-v1"
                and report["case_id"] == outcome["case_id"]
                and report["phase"] in PHASES,
                "report binding",
            )
            require(report["phase"] not in phases, "duplicate report phase")
            require(key(report["process"]) in processes_by_ref, "report process not observed")
            process = processes_by_ref[key(report["process"])]
            require(process["phase"] == "start" and process["at"] <= report["at"], "report process lifecycle")
            ends = [v for v in processes_by_ref.values() if v["process_id"] == process["process_id"] and v["phase"] == "end"]
            require(len(ends) == 1 and report["at"] <= ends[0]["at"], "report outside process lifecycle")
            require(report["outcome"] == outcome[report["phase"]], "report/outcome mismatch")
            require(type(report["longrepr"]) is str, "report longrepr")
            phases[report["phase"]] = report
        for phase in PHASES:
            if outcome[phase] != "not-run":
                require(phase in phases, "phase report missing")
            else:
                require(phase not in phases, "not-run phase has report")
        ordered = [phases[phase] for phase in PHASES if phase in phases]
        require(len({key(r["process"]) for r in ordered}) <= 1, "case phase reports came from different processes")
        require([r["at"] for r in ordered] == sorted(r["at"] for r in ordered), "report phase chronology")
        if not all(outcome[phase] == "passed" for phase in PHASES):
            reasons.append("required case not all passed: " + outcome["case_id"])
    return reasons


def sealed_capture_references(custody_ref, spec_ref, spec, candidate, dependencies, terminal_ref):
    """Derive P2's external inventory from the controller pin supplied by the verifier caller."""
    admission = load(spec["admission"], "admission")
    if custody_ref is None:
        require(
            admission["schema"] not in (protocol.WSL2_ADMISSION_SCHEMA, protocol.NATIVE_ADMISSION_SCHEMA),
            "platform-specific attempt requires an independently pinned capture custody manifest"
        )
        return [terminal_ref]
    directory = Path(spec_ref["path"]).parent
    manifest = load(custody_ref)
    exact(
        manifest,
        "schema authority capture_directory candidate request tools dependencies git spec admission terminal siblings "
        "capture_identity publication namespace sealed_at",
        "sealed capture custody",
    )
    require(
        manifest["schema"] == "bac-root-p1-capture-custody-v1"
        and manifest["authority"] == "root"
        and manifest["capture_directory"] == str(directory),
        "sealed capture authority",
    )
    git = [row["reference"] for row in dependencies["dependencies"] if row["name"] == "git"]
    require(len(git) == 1, "sealed capture Git dependency")
    expected = dict(
        spec=spec_ref,
        candidate=spec["candidate"],
        request=admission["request"],
        dependencies=spec["dependencies"],
        admission=spec["admission"],
        terminal=terminal_ref,
        git=git[0],
        tools=spec["tools"],
    )
    require(all(manifest[name] == value for name, value in expected.items()), "sealed capture subject binding")
    sibling_names = ("start.json", "source-before.json", "source-after.json", "source-before-git.json", "source-after-git.json")
    require(manifest["siblings"] == [ref(directory / name) for name in sibling_names], "sealed capture sibling inventory")
    namespace = manifest["namespace"]
    exact(namespace, "start end mechanism evidence", "sealed capture namespace")
    publication, lease = load(manifest["publication"]), load(namespace["evidence"])
    exact(
        publication,
        "schema capture_directory capture_tool request capture_identity controller_identity argv cwd launched_at "
        "identity_observed_at wait_observed_at wait_method exit_code terminal terminal_observed_at evidence",
        "sealed capture wait",
    )
    exact(
        lease,
        "schema authorization capture_directory source_authorization request owner mechanism start end absent_before_launch_at "
        "directory_observed_at directory_identity authorized_writers evidence",
        "sealed capture lease",
    )
    require(
        publication["schema"] == "bac-root-p1-producer-wait-v1" and lease["schema"] == "bac-root-p1-capture-namespace-lease-v1",
        "sealed capture custody record schemas",
    )
    require(
        all(row["request"] == admission["request"] and row["capture_directory"] == str(directory) for row in (publication, lease)),
        "sealed capture custody subject",
    )
    require(
        type(publication["evidence"]) is list and publication["evidence"] and type(lease["evidence"]) is list and lease["evidence"],
        "sealed capture controller observations",
    )
    for row in (publication, lease):
        unique([r["path"] for r in row["evidence"]], "sealed capture controller observation paths")
    wrapper = load(admission["discovery_process"])
    capture_tool = next(t["reference"] for t in spec["tools"] if t["name"] == "capture")
    require(
        publication["capture_tool"] == capture_tool
        and publication["terminal"] == terminal_ref
        and publication["capture_identity"] == manifest["capture_identity"] == wrapper["capture_identity"]
        and publication["wait_method"] == "direct-child-wait"
        and type(publication["exit_code"]) is int
        and publication["exit_code"] == 0,
        "sealed capture producer binding",
    )
    freeze = load(spec["source_freeze"])
    require(
        lease["source_authorization"] == freeze["grant"]
        and lease["owner"] == "root"
        and lease["authorized_writers"] == ["p1-producer-until-wait"]
        and namespace["mechanism"] == "root-orchestration-sole-writer"
        and all(lease[name] == namespace[name] for name in ("mechanism", "start", "end")),
        "sealed capture lease binding",
    )
    controller_files = [
        custody_ref,
        manifest["publication"],
        namespace["evidence"],
        lease["authorization"],
        lease["source_authorization"],
        *publication["evidence"],
        *lease["evidence"],
    ]
    require(all(not Path(r["path"]).is_relative_to(directory) for r in controller_files), "sealed controller record in producer directory")
    references = [
        *controller_files,
        spec_ref,
        spec["candidate"],
        admission["request"],
        spec["dependencies"],
        spec["admission"],
        terminal_ref,
        *manifest["siblings"],
        admission["discovery_process"],
        ref(directory / "discovery.json"),
        candidate["registry"],
        candidate["availability"],
        spec["source_freeze"],
        dependencies["interpreter"],
    ]
    references.extend(row["reference"] for group in candidate["inventory"].values() for row in group)
    references.extend(row["reference"] for row in spec["tools"] + dependencies["dependencies"])
    by_path = {}
    for reference in references:
        prior = by_path.setdefault(reference["path"], reference)
        require(prior == reference, "conflicting sealed capture file reference")
    return list(by_path.values())


def _inventory_exact(references, root, excluded, *, external=()):
    unique(references, "file inventory")
    seen = []
    for reference in external:
        require(not Path(reference["path"]).is_relative_to(root), "external capture file overlaps sealed attempt")
        require(ref(reference["path"]) == reference, "external capture file digest mismatch")
        seen.append(reference)
    for path in sorted(Path(root).rglob("*")):
        require(not path.is_symlink(), "symlink in sealed output")
        if path.is_file() and str(path) not in excluded:
            seen.append(ref(path))
        else:
            require(path.is_dir() or str(path) in excluded, "nonregular sealed output")
    same_set(references, seen, "sealed file inventory")


def parent_observations(result, spec_ref, spec, job, command_ref):
    launch_ref = ref(Path(job["output"]) / "launch.json")
    launch = load(launch_ref)
    exact(launch, "schema attempt_id job_id spec command identity affinity at monotonic_ns inherited_leases", "launch")
    require(launch["schema"] == "bac-hardware-runner-launch-v1", "launch schema")
    bound(launch, spec_ref, spec, job)
    require(launch["command"] == command_ref, "launch command")
    protocol.validate_record("identity", launch["identity"])
    require(
        type(launch["affinity"]) is list and bool(launch["affinity"]) and all(type(v) is int and v >= 0 for v in launch["affinity"]),
        "launch affinity",
    )
    require(launch["affinity"] == sorted(set(launch["affinity"])), "launch affinity duplicates/order")
    require(type(launch["monotonic_ns"]) is int and launch["monotonic_ns"] >= 0, "launch monotonic")
    require(type(launch["inherited_leases"]) is list and launch["inherited_leases"], "launch leases absent")
    for lease in launch["inherited_leases"]:
        exact(lease, "fd lock_name device inode", "inherited lease")
        require(
            type(lease["fd"]) is int
            and lease["fd"] > 2
            and type(lease["device"]) is int
            and lease["device"] >= 0
            and type(lease["inode"]) is int
            and lease["inode"] >= 0,
            "lease identity types",
        )
        require(type(lease["lock_name"]) is str and re.fullmatch(r"[0-9a-f]{64}\.lock", lease["lock_name"]), "lease lock name")
    unique([lease["fd"] for lease in launch["inherited_leases"]], "inherited descriptor")
    unique([lease["lock_name"] for lease in launch["inherited_leases"]], "inherited lock")
    waited = load(ref(Path(job["output"]) / "wait.json"))
    exact(
        waited,
        'schema attempt_id job_id spec command launch identity exit_code signal interruption_reason start end '
        'start_monotonic_ns end_monotonic_ns',
        "wait",
    )
    require(waited["schema"] == "bac-hardware-runner-wait-v1", "wait schema")
    bound(waited, spec_ref, spec, job)
    require(
        waited["command"] == command_ref and waited["launch"] == launch_ref and waited["identity"] == launch["identity"],
        "wait launch/identity binding",
    )
    require(
        type(waited["exit_code"]) is int and type(waited["signal"]) is int and type(waited["interruption_reason"]) is str, "wait exit types"
    )
    require(waited["exit_code"] == result["exit_code"] and waited["signal"] == result["signal"], "wait/result exit mismatch")
    require(waited["signal"] == max(0, -waited["exit_code"]), "wait signal mismatch")
    for field in ("start_monotonic_ns", "end_monotonic_ns"):
        require(type(waited[field]) is int and waited[field] >= 0, "wait monotonic type")
    require(waited["start"] == result["start"] and waited["end"] == result["end"]["value"], "wait absolute times")
    require(
        waited["start_monotonic_ns"] <= launch["monotonic_ns"] <= waited["end_monotonic_ns"]
        and result["elapsed_ns"]["value"] == waited["end_monotonic_ns"] - waited["start_monotonic_ns"],
        "wait elapsed mismatch",
    )
    require(waited["start"] <= launch["at"] <= waited["end"], "wait chronology")
    if waited["signal"] or waited["interruption_reason"]:
        require(result["disposition"] == "interrupted", "interrupted wait relabeled")
    elif waited["exit_code"]:
        require(result["disposition"] == "completed-failed", "nonzero wait relabeled")
    else:
        require(result["disposition"] in ("successful", "completed-unverified"), "zero wait relabeled")
    return launch, waited


def collections(result, job, by_ref):
    rows = []
    report_refs = []
    for reference in result["inventory"]:
        if not reference["path"].endswith(".json"):
            continue
        value = load(reference)
        if type(value) is dict and value.get("schema") == "bac-hardware-pytest-report-v1":
            report_refs.append(reference)
        if type(value) is dict and value.get("schema") == "bac-hardware-pytest-collection-v1":
            exact(value, "schema process ids", "collection")
            require(key(value["process"]) in by_ref and by_ref[key(value["process"])]["phase"] == "start", "collection process")
            require(type(value["ids"]) is list and all(type(x) is str and x for x in value["ids"]), "collection IDs")
            same_set(value["ids"], result["collected_ids"], "actual collection/result")
            rows.append(value)
    expected = [
        refkey
        for refkey, process in by_ref.items()
        if process["phase"] == "start" and process["role"] == ("worker" if job["xdist_workers"] else "controller")
    ]
    same_set([key(row["process"]) for row in rows], expected, "actual collection processes")
    same_set(report_refs, [r for o in result["outcomes"] for r in o["evidence"]], "actual phase report inventory")


def validator_inventory(job, tools):
    inventories = []
    for reference in job["prerequisites"]:
        value = load(reference)
        if type(value) is dict and value.get("schema") == "bac-hardware-validator-inventory-v1":
            inventories.append((reference, value))
    require(len(inventories) <= 1, "duplicate validator inventory")
    if not inventories:
        return None
    reference, inventory = inventories[0]
    exact(inventory, "schema authority validators", "validator inventory")
    require(type(inventory["authority"]) is str and inventory["authority"].strip(), "inventory authority statement")
    require(type(inventory["validators"]) is list and 1 <= len(inventory["validators"]) <= 9, "finite validator inventory")
    entries = {}
    for entry in inventory["validators"]:
        exact(entry, "id kinds validator dependencies contracts witness_schemas evidence_classes", "validator entry")
        name = entry["id"]
        require(
            name
            in (
                "p4-common-v1",
                "p5-strict-v1",
                "p4-cuda-switch-v1",
                "p4-cuda-cross-v1",
                "p4-cuda-async-v1",
                "p4-b6-v1",
                "p4-cuda-fresh-v1",
                "p4-cuda-nondefault-rng-v1",
                "p4-cuda-injected-failures-v1",
            )
            and name not in entries,
            "unknown/duplicate validator ID; arbitrary dispatch forbidden",
        )
        same_set(
            entry["kinds"],
            list(
                {
                    "p4-common-v1": COMMON,
                    "p5-strict-v1": STRICT,
                    "p4-cuda-switch-v1": ("cuda-unindexed-switch",),
                    "p4-cuda-cross-v1": ("cuda-cross-device",),
                    "p4-cuda-async-v1": ("cuda-async-completion",),
                    "p4-b6-v1": ("post-poison-b6",),
                    "p4-cuda-fresh-v1": ("cuda-fresh-initialization",),
                    "p4-cuda-nondefault-rng-v1": ("cuda-nondefault-rng",),
                    "p4-cuda-injected-failures-v1": ("cuda-injected-failures",),
                }[name]
            ),
            "validator kinds",
        )
        expected = tools["verifier"] if name != "p5-strict-v1" else ref(Path(__file__).with_name("verify_bac_hardware_children_v1.py"))
        require(entry["validator"] == expected and entry["dependencies"] == [tools["protocol"]], "validator source/dependency pins")
        require(tools["protocol"]["sha256"] == PROTOCOL_SHA256, "validator protocol literal pin")
        require(name != "p5-strict-v1" or expected["sha256"] == P5_SHA256, "validator P5 literal pin")
        require(
            entry["evidence_classes"]
            == (
                ["real-cuda"]
                if name
                in (
                    "p4-cuda-switch-v1",
                    "p4-cuda-cross-v1",
                    "p4-cuda-async-v1",
                    "p4-b6-v1",
                    "p4-cuda-fresh-v1",
                    "p4-cuda-nondefault-rng-v1",
                    "p4-cuda-injected-failures-v1",
                )
                else ["cpu", "cpu-standin"]
            ),
            "validator evidence classes",
        )
        for field in ("contracts", "witness_schemas"):
            unique(entry[field], "validator " + field)
            require(entry[field], "missing validator " + field)
            for item in entry[field]:
                protocol.validate_record("reference", item)
        entries[name] = entry
    return entries


SWITCH_OWNER_PATH = "tools/bac_hardware/owner_cuda_unindexed_switch.py"
SWITCH_FAMILIES = ("flat", "per", "sequence", "sequence-per")
SWITCH_CASES = [f"{SWITCH_OWNER_PATH}::test_unindexed_replay_switch[{family}]" for family in SWITCH_FAMILIES]
SWITCH_OWNER_SHA256 = "47c9ad1eceb2c0201f0dab0f0672072d8adf4fe0cc2ae16ff0d58ede1c6b91f4"
SWITCH_SCHEMA = "bac-hardware-unindexed-switch-v1"


CROSS_OWNER_PATH = "tools/bac_hardware/owner_cuda_cross_device.py"
CROSS_OWNER_SHA256 = "f339e9111eea674b4dec20445586b880803e4f93432fab3169992598f308b1fb"
CROSS_SCHEMA = "bac-hardware-cross-device-owner-v4"
CROSS_CASE_MODES = {
    f"{CROSS_OWNER_PATH}::test_cross_device_prepared_parent[{operation}-{selector}-{family}]": (operation, selector, family)
    for operation in ("install", "stale", "undeclared")
    for selector in ("explicit", "unindexed")
    for family in SWITCH_FAMILIES
}
ASYNC_OWNER_PATH = "tools/bac_hardware/owner_cuda_async_completion.py"
ASYNC_OWNER_SHA256 = "fc676781c699207cb9a91e32ffd1e76ac110be097b738f82e95b69a99b459492"
ASYNC_MODES = {
    f"{ASYNC_OWNER_PATH}::test_replay_completion[{family}-{route}-{scope}]": [family, route, scope]
    for scope, families, routes in [
        ("single", ("flat", "per", "sequence", "sequence-per"), ("sample", "prepare", "serialize", "nested-sample")),
        ("dual", ("flat","per"), ("prepare", "sample", "nested-prepare", "nested-sample")),
    ]
    for family in families for route in routes
}
ASYNC_MODES.update({
    f"{ASYNC_OWNER_PATH}::test_union_completion[{scope}-{index}]": [scope, index]
    for scope in ("full", "subset") for index in (0, 1)
})


ASYNC_MODES[ASYNC_OWNER_PATH + "::test_empty_cpu_completion"] = ["cpu-empty"]
ASYNC_CLEARED_SHA256 = {
    "flat-False": "adf7b0b1b9d756854af93dbd6fa28488d44311778abaccbb678e4ee06223db38",
    "flat-True": "adf7b0b1b9d756854af93dbd6fa28488d44311778abaccbb678e4ee06223db38",
    "per-False": "c65379dffe90bb73753f9c7e9ac735fb947652b5378ceab606833da257952c9a",
    "per-True": "c65379dffe90bb73753f9c7e9ac735fb947652b5378ceab606833da257952c9a",
    "sequence-False": "1cda9a209a114fb11f8ce106299587a4cbd71468d11cdd9cde9bf28e3d5962f5",
    "sequence-True": "1cda9a209a114fb11f8ce106299587a4cbd71468d11cdd9cde9bf28e3d5962f5",
    "sequence-per-False": "09fef7e1a3a9d9fb657c77ea5918c15312d8914075d1ef8904b11086f9d5b75b",
    "sequence-per-True": "4f804abb6b4e5527e5cf7c93fc555b2348df04de0c349ff75682b7ee73f122aa",
    "cpu-empty": "adf7b0b1b9d756854af93dbd6fa28488d44311778abaccbb678e4ee06223db38"
}
ASYNC_ATEN_SHA256 = {
    "test_replay_completion[flat-sample-single]": "2193a41c3a39f0eec52b7817f66c62e50f5f1a6e3a8aea2689e37b6f7567dad1",
    "test_replay_completion[flat-prepare-single]": "33411a106414009932ba0d11a8c268bbdc5e097db9106bebda9c20e4544f50d0",
    "test_replay_completion[flat-serialize-single]": "220af6c6f56ba4b0ae827e0640d276aa02a6ced777ea4fbf7de8a174fec59045",
    "test_replay_completion[flat-nested-sample-single]": "2193a41c3a39f0eec52b7817f66c62e50f5f1a6e3a8aea2689e37b6f7567dad1",
    "test_replay_completion[per-sample-single]": "71e89aa78d8ae6c451a360e2450d99ce4026c434947796ddc27197ae26d809a8",
    "test_replay_completion[per-prepare-single]": "33411a106414009932ba0d11a8c268bbdc5e097db9106bebda9c20e4544f50d0",
    "test_replay_completion[per-serialize-single]": "e4a33a4e01a816f06c3246d091cc357b91f06b73a455c2c2e7583daf15471f9e",
    "test_replay_completion[per-nested-sample-single]": "71e89aa78d8ae6c451a360e2450d99ce4026c434947796ddc27197ae26d809a8",
    "test_replay_completion[sequence-sample-single]": "d9ad0b158e2620a0fcfe6e034f1b06e3883fbbf3634160b566de00bd00fcb3f1",
    "test_replay_completion[sequence-prepare-single]": "88a22b8cc37758161bac8a5a9908c4828da2ef842b0caa4e44db2399fe9ce838",
    "test_replay_completion[sequence-serialize-single]": "3e8cb0ac1d3d5d9a70f30e9c294193b02a6a0e8a9f3eefcb8a1797922d813e8a",
    "test_replay_completion[sequence-nested-sample-single]": "d9ad0b158e2620a0fcfe6e034f1b06e3883fbbf3634160b566de00bd00fcb3f1",
    "test_replay_completion[sequence-per-sample-single]": "4c652992026365fa52ec3e5a90330c013e0bcbfece6fc7aaa69fb9a76660b60e",
    "test_replay_completion[sequence-per-prepare-single]": "88a22b8cc37758161bac8a5a9908c4828da2ef842b0caa4e44db2399fe9ce838",
    "test_replay_completion[sequence-per-serialize-single]": "3e8cb0ac1d3d5d9a70f30e9c294193b02a6a0e8a9f3eefcb8a1797922d813e8a",
    "test_replay_completion[sequence-per-nested-sample-single]": "4c652992026365fa52ec3e5a90330c013e0bcbfece6fc7aaa69fb9a76660b60e",
    "test_replay_completion[flat-prepare-dual]": "c9c44a57bf23f09a0960bf4718a4134367f0e7da71632a4d1701771f90c8c219",
    "test_replay_completion[flat-sample-dual]": "c1aec3289648c9e62a6883f11298e7ad7d3e60b16e5b8871829613e9a9800039",
    "test_replay_completion[flat-nested-prepare-dual]": "c9c44a57bf23f09a0960bf4718a4134367f0e7da71632a4d1701771f90c8c219",
    "test_replay_completion[flat-nested-sample-dual]": "c1aec3289648c9e62a6883f11298e7ad7d3e60b16e5b8871829613e9a9800039",
    "test_replay_completion[per-prepare-dual]": "c9c44a57bf23f09a0960bf4718a4134367f0e7da71632a4d1701771f90c8c219",
    "test_replay_completion[per-sample-dual]": "d52d7fe97d0e89eeb94d288ecf05585451c98d0bb1d6f2593925f128a5f10fd4",
    "test_replay_completion[per-nested-prepare-dual]": "c9c44a57bf23f09a0960bf4718a4134367f0e7da71632a4d1701771f90c8c219",
    "test_replay_completion[per-nested-sample-dual]": "d52d7fe97d0e89eeb94d288ecf05585451c98d0bb1d6f2593925f128a5f10fd4"
}


def async_fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def validate_async_observation(payload, case, identity, physical):
    exact(payload, "schema case physical pid birth start_ns end_ns details owner", "CUDA async witness")
    mode = ASYNC_MODES[case]
    require(payload["schema"] == "bac-async-owner-v1" and payload["owner"] == ASYNC_OWNER_SHA256 and
            type(payload["pid"]) is int and payload["pid"] == identity["pid"] and
            payload["birth"] == identity["start_identity"] and payload["physical"] == physical and
            json.dumps(payload["case"]) == json.dumps(mode), "async process/source/physical/case binding")
    start, end = payload["start_ns"], payload["end_ns"]
    require(type(start) is int and type(end) is int and 0 < start < end, "async interval")
    def timestamp(value):
        return type(value) is int and start < value < end
    details = payload["details"]
    if mode == ["cpu-empty"]:
        exact(details,"accesses remaining serialized","empty CPU operation")
        require(
            details["accesses"] == []
            and type(details["remaining"]) is int
            and details["remaining"] == 0
            and async_fingerprint(details["serialized"]) == ASYNC_CLEARED_SHA256["cpu-empty"],
            "empty operation touched CUDA or changed state",
        )
        return
    if len(mode) == 2:
        _, parent = mode
        child = 1 - parent
        exact(details, "queues calls unrelated_pending values", "outer-union data")
        require(details["unrelated_pending"] is True and details["values"] == [[1.0] * 8] * 2 and
                all(type(v) is float for row in details["values"] for v in row), "unrelated parent work or final values")
        queues, calls = details["queues"], details["calls"]
        require(type(queues) is list and len(queues) == 2 and type(calls) is list and len(calls) == 3, "outer-union events")
        prev = start
        for row, index, tag in zip(queues, (parent, child), ("parent", "child")):
            exact(row,"index tag at pending","stream enqueue")
            require(type(row["index"]) is int and row["index"] == index and row["tag"] == tag and row["pending"] is True and
                    timestamp(row["at"]) and prev < row["at"], "stream enqueue order")
            prev = row["at"]
        for j, (row, index) in enumerate(zip(calls,(child,0,1))):
            exact(row,"index phase start end already_completed done","stream completion")
            require(type(row["index"]) is int and row["index"] == index and row["phase"] == ("nested" if j == 0 else "outer") and
                    row["done"] is True and row["already_completed"] is (j != 0 and index == child) and
                    timestamp(row["start"]) and timestamp(row["end"]) and prev < row["start"] < row["end"], "nested/outer synchronization")
            prev = row["end"]
        return
    family, route, scope = mode
    exact(details, "intervals events operations completions remaining storage_cleared serialized", "replay exclusion data")
    require(type(details["remaining"]) is int and details["remaining"] == 0 and details["storage_cleared"] is True, "post-clear storage")
    require(
        async_fingerprint(details["serialized"]) == ASYNC_CLEARED_SHA256[f"{family}-{'sample' in route}"],
        "serialized outcome differs from serial CPU control",
    )
    batch = ([1] if "prepare" in route else [0,1]) if scope == "dual" else [0]
    expected = batch + (([0,1] if scope == "dual" else [0]) if route.startswith("nested-") else [])
    calls, ops, events = details["completions"], details["operations"], details["events"]
    require(type(calls) is list and len(calls) == len(expected) and type(ops) is list and ops and type(events) is list, "replay inventory")
    labels = ["clear_at_lock"] + ["before_sync","after_sync"] * len(calls) + ["clear_body","cleared"]
    require(len(events) == len(labels), "exclusion event count")
    previous = start
    for event, label in zip(events,labels):
        require(
            type(event) is list and len(event) == 2 and event[0] == label and timestamp(event[1]) and previous < event[1],
            "clear/final completion order",
        )
        previous = event[1]
    intervals = details["intervals"]
    nested = route.startswith("nested-")
    require(type(intervals) is dict and set(intervals) == ({"leaf","outer"} if nested else {"leaf"}), "operation phase inventory")
    for span in intervals.values():
        require(type(span) is list and len(span)==2 and all(timestamp(t) for t in span) and span[0]<span[1],"operation span")
    leaf_start, leaf_end = intervals["leaf"]
    if nested:
        require(intervals["outer"][0] < leaf_start < leaf_end < intervals["outer"][1],"nested operation lifetime")
    previous = start
    for op in ops:
        require(
            type(op) is list
            and len(op) == 3
            and type(op[0]) is str
            and op[0].startswith("aten.")
            and type(op[1]) is int
            and op[1] in batch
            and timestamp(op[2])
            and previous <= op[2]
            and leaf_start < op[2] < leaf_end
            and op[2] < events[-2][1],
            "replay tensor operation outside leaf or owner exclusion",
        )
        previous = op[2]
    require(
        async_fingerprint([op[:2] for op in ops]) == ASYNC_ATEN_SHA256[case.split("::")[-1]],
        "replay operation differs from calibrated route",
    )
    require({op[1] for op in ops} == set(batch), "actual replay tensor devices")
    for i,(row,index) in enumerate(zip(calls,expected)):
        exact(
            row,
            'index phase covered_dispatch dispatch_event_complete producer_stream marker_stream pending complete enqueued '
            'before after pending_at_sync had_replay_tensor value',
            "replay completion",
        )
        phase = "leaf" if i < len(batch) else "outer"
        left,right = intervals[phase]
        require(
            row["phase"] == phase
            and left < row["enqueued"] < row["after"] < right
            and (phase == "leaf" or leaf_end < row["enqueued"])
            and row["after"] < events[-2][1],
            "completion crosses operation or clear boundary",
        )
        matching = [j for j,op in enumerate(ops) if op[1] == index]
        if matching:
            last = matching[-1]
            require(type(row["covered_dispatch"]) is int and row["covered_dispatch"]==last and ops[last][2]<row["enqueued"] and
                    row["dispatch_event_complete"] is True and type(row["producer_stream"]) is int and row["producer_stream"]>=0 and
                    type(row["marker_stream"]) is int and row["marker_stream"]>0 and row["producer_stream"]!=row["marker_stream"],
                    "last dispatch lacks same-target completion inside its operation")
        else:
            require(row["covered_dispatch"] is None and row["dispatch_event_complete"] is None and row["producer_stream"] is None and
                    type(row["marker_stream"]) is int and row["marker_stream"]>0,"fabricated replay dispatch")
        require(type(row["index"]) is int and row["index"]==index and
                row["pending"] is True and row["pending_at_sync"] is True and row["complete"] is True and
                row["had_replay_tensor"] is (index in batch) and type(row["value"]) is list and len(row["value"])==1 and
                type(row["value"][0]) is float and 7.0 <= row["value"][0] <= 15.0 and
                all(timestamp(row[k]) for k in ("enqueued","before","after")) and
                row["enqueued"] < events[1+2*i][1] < row["before"] < row["after"] < events[2+2*i][1] and
                (not i or calls[i-1]["after"] < row["enqueued"]) and
                (not row["had_replay_tensor"] or any(op[1]==index and op[2]<row["enqueued"] for op in ops)),
                "pending replay-derived marker and exclusion interval")


B6_PATH = "tools/bac_hardware/owner_post_poison_b6.py"
B6_SHA = "6464febd2f617e7235447bc03473eae8daf5ed76fe1cfdee8af4e434f51ba16d"
B6_CASE = B6_PATH + "::test_post_poison_ready_suppliers"
B6_SCHEMA = "bac-post-poison-b6-v1"
CUDA_OWNER_DUTIES = {
    "cuda-async-completion": (
        "p4-cuda-async-v1",
        ASYNC_OWNER_PATH,
        ASYNC_OWNER_SHA256,
        "bac-async-owner-v1",
        list(ASYNC_MODES),
        "bac-async-call-v1",
    ),
    "post-poison-b6": ("p4-b6-v1", B6_PATH, B6_SHA, B6_SCHEMA, [B6_CASE], "bac-hardware-b6-call-v1"),
    "cuda-unindexed-switch": (
        "p4-cuda-switch-v1",
        SWITCH_OWNER_PATH,
        SWITCH_OWNER_SHA256,
        SWITCH_SCHEMA,
        SWITCH_CASES,
        "bac-hardware-switch-call-v2",
    ),
    "cuda-cross-device": (
        "p4-cuda-cross-v1",
        CROSS_OWNER_PATH,
        CROSS_OWNER_SHA256,
        CROSS_SCHEMA,
        list(CROSS_CASE_MODES),
        "bac-hardware-cross-call-v1",
    ),
}


def cuda_switch_imports(root, environment, owner_path=SWITCH_OWNER_PATH):
    imports = [{"name": Path(owner_path).stem, "reference": ref(root / owner_path)}]
    dependencies = ("torch", "numpy")
    if owner_path == B6_PATH:
        dependencies += ("random", "pickle")
    if owner_path == ASYNC_OWNER_PATH:
        imports.append({"name": "owner_cuda_cross_device", "reference": ref(root / CROSS_OWNER_PATH)})
    if owner_path in (CROSS_OWNER_PATH, ASYNC_OWNER_PATH):

        dependencies += ("torch.utils._python_dispatch", "torch.utils._pytree", "random", "pickle", "contextlib", "threading", "dis")
    for name in dependencies:
        matches = [row["reference"] for row in environment["dependencies"] if row["name"] == name]
        require(len(matches) == 1, f"unique {name} runtime origin required")
        imports.append({"name": name, "reference": matches[0]})
    for module in ("townlet.training.replay_buffer", "townlet.training.prioritized_replay_buffer",
                   "townlet.training.replay_contract", "townlet.exploration.rng_custody", "townlet.training.state",
                   "townlet.training.sequential_replay_buffer", "townlet.config.bac_options"):
        if owner_path == B6_PATH and module in ("townlet.training.sequential_replay_buffer", "townlet.config.bac_options"):
            continue
        imports.append({"name": module, "reference": ref(root / "src" / (module.replace(".", "/") + ".py"))})
    return imports


def switch_physical_uuids(devices):
    return physical_device_uuids(devices,2)


def physical_device_uuids(devices,count):
    require(type(devices) is list and len(devices) == count, "admitted physical device count")
    physical = []
    for index, device in enumerate(devices):
        uuid = device["gpu_uuid"]
        require(
            type(uuid) is str and re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", uuid) is not None,
            "malformed physical GPU UUID",
        )
        require(
            type(device["logical_index"]) is int
            and device["logical_index"] == index
            and device["physical_parent_uuid"] == uuid
            and device["mig_uuid"] is None
            and device["isolation"] == "physical-exclusive",
            "two whole physical devices required",
        )
        physical.append(uuid)
    require(len(set(physical)) == count, "distinct physical GPU UUIDs required")
    return physical


def validate_cuda_switch_observation(payload, case, identity, physical):
    require(case in SWITCH_CASES, "unregistered replay owner case")
    require(
        type(payload) is dict
        and payload.keys()
        == {
            "schema",
            "family",
            "pid",
            "start_identity",
            "owner_sha256",
            "physical_uuids",
            "observations",
        },
        "closed unindexed replay witness",
    )
    require(payload["schema"] == SWITCH_SCHEMA and payload["owner_sha256"] == SWITCH_OWNER_SHA256, "unexpected owner source or schema")
    require(payload["family"] == SWITCH_FAMILIES[SWITCH_CASES.index(case)], "wrong replay owner family")
    require(
        type(payload["pid"]) is int
        and payload["pid"] > 0
        and payload["pid"] == identity["pid"]
        and payload["start_identity"] == identity["start_identity"],
        "replay owner process birth mismatch",
    )
    require(len(physical) == 2 and physical[0] != physical[1] and payload["physical_uuids"] == physical, "logical/physical mapping differs")
    records = payload["observations"]
    require(type(records) is list and len(records) == 3, "exact switch trace required")
    previous = 0
    for turn, (row, target) in enumerate(zip(records, (0, 1, 0), strict=True)):
        require(
            type(row) is dict
            and row.keys()
            == {
                "selected",
                "selector",
                "storage_device",
                "rows",
                "start_ns",
                "end_ns",
                "sample_device",
                "sample_rows",
                "enrolled_before",
                "enrolled_after_push",
                "enrolled_after_sample",
                "completed_push_devices",
                "completed_sample_devices",
            },
            "closed switch step required",
        )
        require(
            type(row["start_ns"]) is int and type(row["end_ns"]) is int and previous < row["start_ns"] < row["end_ns"],
            "nonsequential owner operations",
        )
        previous = row["end_ns"]
        require(
            type(row["selected"]) is int
            and row["selected"] == target
            and row["selector"] == "cuda"
            and row["storage_device"] == f"cuda:{target}",
            "selected and actual CUDA storage must follow unindexed switching",
        )
        before = ([], [0], [0, 1])[turn]
        after = ([0], [0, 1], [0, 1])[turn]
        for field, expected_devices in (("enrolled_before", before), ("enrolled_after_push", before), ("enrolled_after_sample", after),
                                        ("completed_push_devices", [target]), ("completed_sample_devices", [target])):
            require(type(row[field]) is list and all(type(index) is int for index in row[field]) and row[field] == expected_devices,
                    "wrong actual membership or per-call completion")
        require(row["sample_device"] == f"cuda:{target}", "sample returned on wrong device")
        values = row["rows"]
        require(type(values) is list and len(values) == 4, "observed four replay rows required")
        for i, pair in enumerate(values):
            require(
                type(pair) is list
                and len(pair) == 2
                and all(type(v) is float for v in pair)
                and pair == [10 * turn + 2 * i, 10 * turn + 2 * i + 1],
                "replay output differs from independent expected rows",
            )
        sampled = row["sample_rows"]
        recurrent = payload["family"] in ("sequence", "sequence-per")
        if recurrent:
            require(type(sampled) is list and len(sampled) == 1, "one recurrent window required")
            sampled = sampled[0]
        require(type(sampled) is list and len(sampled) == 2 and all(type(pair) is list and len(pair) == 2 and
                all(type(v) is float for v in pair) and pair in values for pair in sampled) and sampled[0] != sampled[1],
                "invalid sampled rows")
        if recurrent:
            require(any(sampled == values[offset:offset + 2] for offset in range(3)), "invalid recurrent window order")


def cross_boundaries(payload, operation):
    states = payload.get("boundaries")
    phases = {"entry", "admitted", "prepared", "exited"}
    if operation != "undeclared":
        phases.update(("before_install", "installed"))
    require(type(states) is dict and states.keys() == phases, "missing cross-device membership or RNG boundary")
    for state in states.values():
        exact(state, "rng generation participant members", "cross-device state boundary")
        require(type(state["generation"]) is int and state["generation"] >= 0 and
                type(state["participant"]) is int and state["participant"] > 0, "invalid membership identity")
        members = state["members"]
        require(type(members) is list and members, "missing membership inventory")
        ids = []
        for member in members:
            require(type(member) is list and len(member) == 2 and type(member[0]) is int and member[0] > 0
                    and type(member[1]) is list and all(type(i) is int and i in (0, 1) for i in member[1])
                    and sorted(set(member[1])) == member[1], "invalid membership binding")
            ids.append(member[0])
        require(ids == sorted(set(ids)) and state["participant"] in ids, "invalid participant inventory")
        rng = state["rng"]
        exact(rng, "python numpy torch_cpu torch_cuda", "ambient RNG channels")
        require(type(rng["torch_cuda"]) is list and len(rng["torch_cuda"]) == 2, "two CUDA RNG channels required")
        for digest in [rng["python"], rng["numpy"], rng["torch_cpu"], *rng["torch_cuda"]]:
            require(type(digest) is str and re.fullmatch("[0-9a-f]{64}", digest) is not None, "invalid RNG state digest")
    entry = states["entry"]
    who = entry["participant"]
    require(dict(entry["members"])[who] == [], "unexpected initial CUDA membership")
    expected = dict(entry, members=[[pid, ([0, 1] if pid == who and operation != "undeclared" else devices)]
                                    for pid, devices in entry["members"]],
                    generation=entry["generation"] + int(operation != "undeclared"))
    require(all(state == expected for name, state in states.items() if name != "entry"),
            "ambient RNG or admitted membership changed")


def cross_dispatch(payload, operation, installs):
    events = payload.get("events")
    require(type(events) is list, "missing ordered CUDA dispatch trace")
    phases = ("prepare", "mutation", "validate", "install", "parent")
    position = 0
    pending = set()
    observed_sync = []
    transfer = clone = False
    for event in events:
        require(type(event) is list and len(event) >= 2 and event[0] in phases, "invalid CUDA phase")
        phase, kind = event[:2]
        require(phases.index(phase) >= position, "CUDA phase order")
        position = phases.index(phase)
        if kind == "sync":
            require(len(event) == 3 and type(event[2]) is int and event[2] in (0, 1), "invalid completed device")
            pending.discard((phase, event[2]))
            observed_sync.append([phase, event[2]])
            continue
        require(kind == "dispatch" and len(event) == 6 and type(event[2]) is str and event[2], "invalid dispatcher observation")
        for devices in event[3:]:
            require(type(devices) is list and all(type(i) is int and i in (0, 1) for i in devices)
                    and devices == sorted(set(devices)), "invalid dispatcher device indices")
        touched = set().union(*event[3:])
        allowed = {0, 1} if phase == "prepare" and operation != "undeclared" else ({1} if phase == "install" and installs else set())
        require(touched and touched <= allowed, "CUDA work outside the active operation inventory")
        pending.update((phase, i) for i in touched)
        transfer |= phase == "prepare" and event[2:] == ["aten._to_copy.default", [0], [1], [1]]
        clone |= phase == "install" and event[2:] == ["aten.clone.default", [1], [], [1]]
    require(not pending and observed_sync == payload["completions"], "missing or misattributed inner CUDA completion")
    require(transfer == (operation != "undeclared") and clone == installs, "required device transfer or installed clone absent")


def b6_archive(family):
    """Derive the wire values from the public push fixture using CPU scalars."""
    import struct

    def wire(kind, dtype, shape, layout, values):
        packed = struct.pack("<" + layout * len(values), *values)
        return [kind, dtype, shape, hashlib.sha256(packed).hexdigest()]

    def tensor(dtype, shape, layout, values):
        return wire("tensor", "torch." + dtype, shape, layout, values)

    base = 11 if family == "flat" else 21
    data = dict(format_version=5 if family == "flat" else 6, replay_kind="standard" if family == "flat" else "prioritized",
                position=0, capacity=2, action_dim=2, historical_archives=[], legality_mode="recorded",
                observations=tensor("float32", [2, 2], "f", range(base, base+4)),
                next_observations=tensor("float32", [2, 2], "f", range(base+1, base+5)),
                rewards=tensor("float32",[2],"f",[1,2]), actions=tensor("int64",[2],"q",[0,1]),
                dones=tensor("bool",[2],"?",[False,True]), next_action_masks=tensor("bool",[2,2],"?",[True]*4),
                legality_recorded=tensor("bool",[2],"?",[True,True]))
    for component in ("extrinsic","intrinsic","shaping"):
        present = component == "extrinsic"
        data["rewards_"+component] = data["rewards"] if present else None
        data["rewards_"+component+"_present"] = tensor("bool",[2],"?",[present,present])
    if family == "flat":
        data["size"] = 2
    else:
        data.update(alpha=1.0,beta=0.0,beta_initial=0.0,beta_annealing=False,max_priority=1.0,next_unit_id=2,size_current=2,
                    priorities=wire("ndarray","<f4",[2],"f",[1,1]),unit_ids=wire("ndarray","<i8",[2],"q",[0,1]),
                    sampling_mode="successive_without_replacement",sampling_objective_unit="transition",
                    sampling_origin="legacy-constructor",sampling_weight_rule="successive_conditional_residual_v1",
                    sampling_rng=dict(bit_generator=None,ownership="numpy_global_legacy",state=None))
    return data


def validate_b6_observation(payload, case, identity, physical):
    exact(
        payload,
        "schema pid start_identity owner_sha256 physical_uuids start_ns end_ns fault cause refusal before after suppliers refusals",
        "B6 witness",
    )
    require(case == B6_CASE and payload["schema"] == B6_SCHEMA and payload["owner_sha256"] == B6_SHA, "B6 source")
    require(type(payload["pid"]) is int and payload["pid"] == identity["pid"] and payload["start_identity"] == identity["start_identity"]
            and payload["physical_uuids"] == physical, "B6 process and physical mapping")
    require(payload["cause"] == "BAC B6 fault after successful native completion" and
            payload["refusal"] == "Replay owner is quarantined after uncertain publication", "B6 fault/quarantine")
    require(payload["refusals"] == dict.fromkeys(("flat","per","priorities","unit_ids"),
            "Post-poison replay serialization requires ordinary owned data"), "B6 ordinary data refusal")
    rng = payload["before"]
    exact(rng, "python numpy cpu cuda", "B6 ambient streams")
    require(payload["after"] == rng and isinstance(rng["cuda"],list) and len(rng["cuda"]) == 2, "B6 ambient RNG restoration")
    states = [rng["python"],rng["numpy"],rng["cpu"],*rng["cuda"]]
    require(all(type(h) is str and re.fullmatch("[0-9a-f]{64}",h) for h in states) and len(set(states)) == 5, "B6 seeded RNG states")
    exact(payload["suppliers"], "flat per", "B6 suppliers")
    start, terminal = payload["start_ns"], payload["end_ns"]
    require(type(start) is int and type(terminal) is int and 0 < start < terminal, "B6 case interval")
    intervals = [(payload["fault"],0)]
    for target, family in enumerate(("flat","per")):
        row = payload["suppliers"][family]
        exact(row, "interval target before after revision retained mutated", "B6 supplier")
        # JSON encoding keeps booleans, integers and floats distinct.
        expected = json.dumps(b6_archive(family),sort_keys=True)
        require(all(json.dumps(row[k],sort_keys=True) == expected for k in ("before","after")), "B6 archive bytes")
        base = 11 + 10 * target
        require(type(row["target"]) is int and row["target"] == target and row["revision"] == [1,1] and
                all(type(v) is int for v in row["revision"]), "B6 owner revision")
        require(row["retained"] == [[base,base+1],[base+2,base+3]] and row["mutated"] == [[0.,0.],[0.,0.]], "B6 archive independence")
        intervals.append((row["interval"],target))
    for interval, target in intervals:
        exact(interval, "start_ns end_ns events", "B6 call interval")
        times = [interval["start_ns"]]
        events = interval["events"]
        require(isinstance(events,list) and len(events) == 14, "B6 observed 13 CPU copies and one completion")
        for event, name in zip(events, ["tensor.cpu"]*13+["sync"], strict=True):
            require(
                isinstance(event, list) and len(event) == 3 and event[1:] == [name, [target]] and type(event[2][0]) is int,
                "B6 copy and native return order",
            )
            times.append(event[0])
        times.append(interval["end_ns"])
        require(all(type(t) is int for t in times) and start < times[0] and times[-1] < terminal and
                all(a<b for a,b in zip(times,times[1:])), "B6 phase lifetime")
        start = times[-1]


def validate_cuda_cross_observation(payload, case, identity, physical):
    """Check every field from the pinned serial two-GPU producer against its case."""
    require(case in CROSS_CASE_MODES and type(payload) is dict, "unregistered cross-device case or malformed observation")
    operation, selector, family = CROSS_CASE_MODES[case]
    start, end = payload.get("start_ns"), payload.get("end_ns")
    require(type(start) is int and type(end) is int and 0 < start < end, "invalid cross-device observation interval")
    require(type(identity["pid"]) is int and identity["pid"] > 0 and type(identity["start_identity"]) is str and
            len(physical) == 2 and physical[0] != physical[1], "invalid cross-device producer or physical mapping")
    recurrent = family in ("sequence", "sequence-per")
    rows = [[float(i), float(i + 1)] for i in (0, 2, 4, 6)]
    source, target = ({"device": device, "rows": rows} for device in ("cuda:0", "cuda:1"))
    # Freshly constructed lazy replay owners have no enrolled CUDA devices in any family.
    enrolled = []
    expected = dict(schema=CROSS_SCHEMA, family=family, operation=operation, selector_mode=selector,
                    pid=identity["pid"], start_identity=identity["start_identity"], owner_sha256=CROSS_OWNER_SHA256,
                    physical_uuids=physical, start_ns=start, end_ns=end, active_source=source, wire_source=source,
                    prepare_current=1, prepare_selector="cuda:1" if selector == "explicit" else "cuda",
                    enrolled_at_entry=enrolled)
    history = payload.get("call_history")
    require(type(history) is dict and set(history) == {"thread", "start_ns", "end_ns", "calls", "refusal_calls", "violations"},
            "missing interpreter call history")
    require(all(type(history[k]) is int for k in ("thread", "start_ns", "end_ns", "calls", "refusal_calls"))
            and history["thread"] == identity["pid"] and start < history["start_ns"] < history["end_ns"] < end
            and 0 <= history["refusal_calls"] <= history["calls"] and history["calls"] > 0
            and (history["refusal_calls"] > 0) == (operation == "undeclared")
            and history["violations"] == [], "forbidden or unobserved cross-device call history")
    expected["call_history"] = history
    if operation == "undeclared":
        expected.update(refusal="CUDA replay requires idle preflight for its requested inventory",
                        completions=[["parent", device] for device in enrolled])
    else:
        refusal = None
        if operation == "stale":
            refusal = "Prepared replay destination changed"
        elif recurrent and selector == "explicit":
            refusal = "Sequential installation requires a compatible prepared replay candidate"
        install = [] if refusal else [1]
        expected.update(staged=target, live_before=None, issued_revision=0, original_token_current=True,
                        validated_revision=int(operation == "stale"), install_selector="cuda:0" if selector == "explicit" else "cuda",
                        install_current=1 if selector == "explicit" else 0, installed=None if refusal else target,
                        install_completions=install, completions=[["prepare", 0], ["prepare", 1],
                        *[["install", device] for device in install], ["parent", 0], ["parent", 1]])
        if refusal:
            expected["refusal"] = refusal
    require(payload.keys() == expected.keys() | {"events", "boundaries"}, "incomplete or unexpected cross-device observation fields")
    cross_boundaries(payload, operation)
    cross_dispatch(payload, operation, operation == "install" and not (selector == "explicit" and recurrent))
    for name, value in expected.items():
        # Ordinary equality equates true, 1 and 1.0. JSON retains the producer's distinct scalar types.
        require(json.dumps(payload[name], sort_keys=True) == json.dumps(value, sort_keys=True),
                "incorrect cross-device observation: " + name)


def check_serial_owner_windows(windows):
    """A serial controller cannot run two owner cases at once, even for different duties."""
    chronological = sorted(windows, key=lambda w: w["start_ns"])
    for before, after in zip(chronological, chronological[1:]):
        require(before["process"] == after["process"] and before["end_ns"] < after["start_ns"],
                "serial CUDA owner cases overlap or belong to different controllers")


def cuda_switch_validation(
    obligation, contract, evidence, entry, result, by_ref, spec_ref, job, identity, started, outcome_reasons, environment
):
    kind = obligation["kind"]
    require(kind in CUDA_OWNER_DUTIES, "unknown serial GPU owner duty")
    validator_id, owner_path, owner_hash, schema, cases, wrapper_schema = CUDA_OWNER_DUTIES[kind]
    require(entry["id"] == validator_id and entry["kinds"] == [kind], "mismatched serial GPU validator")
    require(job["profile"] == "cuda" and len(job["roles"]) == 1 and job["xdist_workers"] == 0, "serial CUDA owner job required")
    role = job["roles"][0]
    require(
        role["role"] == "controller"
        and role["observer"] == "work"
        and role["cuda_policy"] == "real-work"
        and role["torch_policy"] == "work"
        and role["count"] == 1,
        "real-work controller required",
    )
    require(
        contract["roles"] == job["roles"]
        and contract["obligation_kind"] == kind
        and contract["required_cases"] == cases
        and role["replacement_limit"] == 0
        and obligation["required_cases"] == cases
        and obligation["evidence_class"] == "real-cuda"
        and obligation["minimum_devices"] == 2,
        "exact CUDA switch case contract",
    )
    require(
        obligation["validator"] == entry["validator"]
        and obligation["contract"] in entry["contracts"]
        and contract["witness_schema"] in entry["witness_schemas"]
        and load(contract["witness_schema"]) == {"schema": schema},
        "CUDA switch validator/schema binding",
    )
    expected_imports = cuda_switch_imports(Path(job["cwd"]), environment, owner_path)
    owner_ref = ref(Path(job["cwd"]) / owner_path)
    require(owner_ref["sha256"] == owner_hash, "unreviewed CUDA switch owner bytes")
    require(len(job["devices"]) == 2, "two CUDA devices required")
    reasons = list(outcome_reasons)
    if result["exit_code"] != 0 or result["signal"] != 0:
        reasons.append("ordinary successful exit required")
    if len(evidence) != len(cases) or {load(reference)["case_id"] for reference in evidence} != set(cases):
        reasons.append("exactly one observation per replay owner required")
    payloads, producers = [], []
    windows = {}
    for reference in evidence:
        item = load(reference, "obligation-evidence")
        case = item["case_id"]
        require(
            case in cases
            and item["obligation_kind"] == kind
            and item["obligation_id"] == obligation["id"]
            and not item["related_attempts"],
            "CUDA switch evidence case or related attempts",
        )
        wrapper = load(item["payload"])
        exact(wrapper, "schema report observation window", "CUDA owner payload")
        require(wrapper["schema"] == wrapper_schema and item["payload"] in result["inventory"], "CUDA payload inventory")
        outcome = next(row for row in result["outcomes"] if row["case_id"] == case)
        require(wrapper["report"] in outcome["evidence"], "CUDA owner call report absent from case")
        call = load(wrapper["report"])
        start = by_ref[key(item["producer_process"])]
        require(
            call["case_id"] == case
            and call["phase"] == "call"
            and call["outcome"] == "passed"
            and call["process"] == item["producer_process"]
            and start["phase"] == "start"
            and start["role"] == "controller",
            "CUDA switch owner process/report binding",
        )
        end = [v for v in by_ref.values() if v["process_id"] == start["process_id"] and v["phase"] == "end"]
        require(
            len(end) == 1 and end[0]["cuda_observation"] == "initialized" and end[0]["torch_observation"] == "work",
            "CUDA switch process end state",
        )
        require(all(origin in end[0]["imports"] for origin in expected_imports), "CUDA owner or runtime import origin missing")
        sources = load(start["source_witness"], "source-witness")["inventory"]
        require(owner_ref in sources, "owner source missing from candidate inventory")
        if kind in ("cuda-cross-device", "cuda-async-completion", "post-poison-b6"):
            require(all(row["reference"] in sources for row in expected_imports if row["name"].startswith("townlet.")),
                    "cross-device product source missing from candidate inventory")
        observed = wrapper["observation"]
        physical = switch_physical_uuids(job["devices"])
        if kind == "cuda-async-completion":
            require(
                ref(Path(job["cwd"]) / CROSS_OWNER_PATH)["sha256"] == CROSS_OWNER_SHA256
                and ref(Path(job["cwd"]) / CROSS_OWNER_PATH) in sources,
                "async dependency pin",
            )
            validate_async_observation(observed, case, start["identity"], physical)
            first,last=observed["start_ns"],observed["end_ns"]
        elif kind == "cuda-cross-device":
            validate_cuda_cross_observation(observed, case, start["identity"], physical)
            first, last = observed["start_ns"], observed["end_ns"]
        elif kind == "post-poison-b6":
            validate_b6_observation(observed, case, start["identity"], physical)
            first, last = observed["start_ns"], observed["end_ns"]
        else:
            validate_cuda_switch_observation(observed, case, start["identity"], physical)
            first, last = observed["observations"][0]["start_ns"], observed["observations"][-1]["end_ns"]
        window = wrapper["window"]
        exact(window, "case_id process ordinal start_ns end_ns", "CUDA switch call window")
        require(
            window["case_id"] == case and window["process"] == item["producer_process"]
            and end[0]["identity"] == start["identity"]
            and all(type(window[name]) is int for name in ("ordinal", "start_ns", "end_ns"))
            and 0 <= window["ordinal"] < len(cases),
            "CUDA switch call window identity or order",
        )
        require(
            start["monotonic_ns"] < window["start_ns"] < first
            and last < window["end_ns"] < end[0]["monotonic_ns"],
            "switch outside measured call or producer lifetime",
        )
        if item["producer_process"] not in producers:
            producers.append(item["producer_process"])
        if case in windows:
            require(windows[case] == window, "conflicting windows for the same switch call")
        windows[case] = window
        payloads.append(item["payload"])
    require(len(producers) <= 1, "switch observations must share the serial controller")
    ordered = sorted(windows.values(), key=lambda window: window["ordinal"])
    for earlier, later in zip(ordered, ordered[1:]):
        require(earlier["ordinal"] < later["ordinal"] and earlier["end_ns"] < later["start_ns"],
                "overlapping or misordered serial switch calls")
    return {
        "schema": "bac-hardware-case-validator-receipt-v1",
        "validator_id": validator_id,
        "validator": entry["validator"],
        "dependencies": entry["dependencies"],
        "spec": spec_ref,
        "job_id": job["id"],
        "obligation_id": obligation["id"],
        "contract": obligation["contract"],
        "witness_schema": contract["witness_schema"],
        "evidence_class": obligation["evidence_class"],
        "cases": obligation["required_cases"],
        "evidence": evidence,
        "payloads": payloads,
        "producer_processes": producers,
        "related_attempts": [],
        "validation_process": identity,
        "start": started,
        "end": utc(),
        "verdict": "unsatisfied" if reasons else "satisfied",
        "reasons": reasons,
    }


FRESH_OWNER_SHA256 = "5881f56f76c08ed0491b760923db645b6eb2d1d8a31b8b184672f8d561ea6d1b"
FRESH_CHILD_SHA256 = "96fe1fa732eb67cdb86913030d0de53377951a9b4d5517449fd69aa700c7e071"


def fresh_phases(phases, order, transitions, lo, hi):
    require(type(phases) is dict and set(phases) == set(order), "fresh exact phase names")
    previous = lo
    for name, (before, after) in zip(order, transitions, strict=True):
        phase = phases[name]
        exact(phase, "start_ns end_ns initialized_before initialized_after cuda_calls completed resolutions", "fresh phase")
        require(
            previous < uint(phase["start_ns"], "fresh phase start") < uint(phase["end_ns"], "fresh phase end") < hi,
            "fresh ordered phase bounds",
        )
        previous = phase["end_ns"]
        require(phase["initialized_before"] is before and phase["initialized_after"] is after, "fresh initialization transition")
        calls = phase["cuda_calls"]
        require(
            type(calls) is dict
            and len(calls) <= 256
            and all(
                type(k) is str and len(k) <= 128 and k.startswith(("torch.cuda.", "native._cuda_")) and type(v) is int and 0 < v <= 32
                for k, v in calls.items()
            ),
            "fresh CUDA call profile",
        )
        require(sum(calls.values()) <= 256, "bounded CUDA call profile")
        native_limits = {
            "native._cuda_synchronize": 1,
            "native._cuda_exchangeDevice": 1,
            "native._cuda_init": 1,
            "native._cuda_maybeExchangeDevice": 1,
            "native._cuda_isInBadFork": 8,
            "native._cuda_getArchFlags": 2,
            "native._cuda_getDevice": 1,
            "native._cuda_setDevice": 1,
        }
        require(
            all(key in native_limits and count <= native_limits[key] for key, count in calls.items() if key.startswith("native.")),
            "bounded native CUDA call profile",
        )
        require(type(phase["completed"]) is list and type(phase["resolutions"]) is list, "CUDA observation arrays")
        require(len(phase["completed"]) == calls.get("native._cuda_synchronize", 0), "actual native synchronization completions")
        if name == "warm-setup" or not after:
            require(not phase["completed"] and not phase["resolutions"], "unexpected device work during setup")
        require(
            calls.get("torch.cuda.init", 0) == calls.get("native._cuda_init", 0) == int(after and not before),
            "fresh exactly one initialization on transition",
        )
        if not after:
            require(not calls, "fresh CPU or empty-owner touched CUDA")
        elif name in ("first-resolution", "ready-resolution"):
            require(calls.get("torch.cuda.device_count", 0) > 0, "fresh device resolution lacks runtime inventory")
        elif name != "warm-setup":
            require(calls.get("torch.cuda.synchronize", 0) > 0, "fresh replay operation lacks completion synchronization")


def fresh_equal(left, right):
    # Wire numbers and booleans have different meaning, despite Python's True == 1.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def replay_fixture_rows(family):
    flat = family in ("flat", "per")
    if flat:
        rows = dict(
            observations=[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
            actions=[0, 1, 0, 1],
            rewards=[10.0, 20.0, 30.0, 40.0],
            next_observations=[[1.5, 2.5], [3.5, 4.5], [5.5, 6.5], [7.5, 8.5]],
            dones=[False, False, False, True],
            next_action_masks=[[True, False], [False, True], [True, True], [False, False]],
            rewards_extrinsic=[1.0, 2.0, 3.0, 4.0],
            rewards_intrinsic=None,
            rewards_shaping=[0.5] * 4,
        )
    else:
        rows = dict(
            observations=[[1.0], [2.0], [3.0]],
            actions=[0, 1, 0],
            rewards=[1.0, 2.0, 3.0],
            next_observations=[[2.0], [3.0], [4.0]],
            dones=[False, False, True],
            next_action_masks=[[True, True]] * 3,
            rewards_extrinsic=None,
            rewards_intrinsic=None,
            rewards_shaping=None,
        )
    n = len(rows["actions"])
    rows["legality_recorded"] = [True] * n
    for name in ("rewards_extrinsic", "rewards_intrinsic", "rewards_shaping"):
        rows[name + "_present"] = [rows[name] is not None] * n
    return rows


def replay_tensor_fields(values, target):
    fields = {}
    for name, data in values.items():
        if data is None:
            fields[name] = None
            continue
        dims = []
        item = data
        while type(item) is list:
            dims.append(len(item))
            item = item[0]
        dtype = {bool: "bool", int: "int64", float: "float64" if name == "weights" else "float32"}[type(item)]
        fields[name] = dict(device=target, dtype="torch." + dtype, shape=dims, values=data)
    return fields


def replay_fixture_storage(family, target):
    rows = replay_fixture_rows(family)
    if family in ("flat", "per"):
        rows["rewards_intrinsic"] = [0.0] * 4
    else:
        rows = {k: v for k, v in rows.items() if not k.endswith("_present")}
        rows["transition_ids"] = [0, 1, 2]
    return dict(device=target, rows=rows["observations"], fields=replay_tensor_fields(rows, target))


def replay_fixture_sample(family, target, indices):
    rows = replay_fixture_rows(family)
    flat = family in ("flat", "per")
    columns = {}
    for name, data in rows.items():
        if data is None:
            columns[name] = None
        else:
            selected = [data[i] for i in indices]
            columns[name] = selected if flat else [selected]
    units = list(indices) if flat else [indices[1] if family == "sequence" else indices[0]]
    weights = [1.0] * len(units)
    columns.update(unit_ids=units, weights=weights, lengths=[1, 1] if flat else [2], loss_mask=[True, True] if flat else [[True, True]])
    modes = {
        "flat": "uniform_without_replacement",
        "per": "successive_without_replacement",
        "sequence-per": "successive_without_replacement",
        "sequence": "legacy_episode_length_with_replacement",
    }
    rules = {
        "flat": "unit_weights",
        "per": "successive_conditional_residual_v1",
        "sequence": "uniform",
        "sequence-per": "successive_conditional_residual_v1",
    }
    receipt = dict(
        indices=units,
        weights=weights,
        population_size=4 if flat else 2,
        conditional_draw_probabilities=[0.25, 1 / 3] if flat else [0.5],
        mode=modes[family],
        objective_unit="transition" if flat else "window",
        weight_rule=rules[family],
    )
    return dict(
        device=target,
        fields=replay_tensor_fields(columns, target),
        receipt=receipt,
        values=columns["observations"],
        rewards=columns["rewards"],
        masks=columns["next_action_masks"],
    )


def validate_replay_fixture(details, family, target):
    expected = replay_fixture_storage(family, target)
    for name in ("stored", "installed"):
        if name in details:
            require(fresh_equal(details[name], expected), "replay retained semantic fields and device")
    options = [(i, j) for i in range(4) for j in range(4) if i != j] if family in ("flat", "per") else [(0, 1), (1, 2)]
    require(
        any(fresh_equal(details["sample"], replay_fixture_sample(family, target, ids)) for ids in options),
        "replay batch or sampling receipt changed",
    )


def fresh_h1(details, family, selector, direction, physical, lo, hi):
    gpu = selector != "cpu"
    fields = ["phases", "installed", "sample"]
    if direction == "store":
        fields.append("stored")
    if gpu:
        fields.append("device_uuid")
    exact(details, " ".join(fields), "fresh H1 observation")
    order = (["empty-owner", "store-first", "serialize"] if direction == "store" else ["cpu-source", "empty-owner"]) + [
        "prepare",
        "install",
        "sample",
    ]
    first = "store-first" if direction == "store" else "prepare"
    transitions = [(gpu and i > order.index(first), gpu and i >= order.index(first)) for i in range(len(order))]
    fresh_phases(details["phases"], order, transitions, lo, hi)
    target = "cuda:0" if selector == "cuda" else selector
    if gpu:
        require(
            type(details["device_uuid"]) is str and "GPU-" + details["device_uuid"].removeprefix("GPU-") == physical[int(target[-1])],
            "fresh H1 physical device mismatch",
        )
    for name, (_, active) in zip(order, transitions, strict=True):
        phase = details["phases"][name]
        index = int(target[-1]) if gpu else None
        require(fresh_equal(phase["completed"], [index] if active else []), "fresh actual native completion device")
        if active:
            require(len(phase["resolutions"]) == (2 if name == "sample" else 1), "fresh exact resolver return count")
            for resolution in phase["resolutions"]:
                require(
                    any(
                        fresh_equal(resolution, dict(selector=s, result=index, initialized=True, count=len(physical)))
                        for s in (selector, target)
                    ),
                    "fresh actual replay resolution device",
                )
    validate_replay_fixture(details, family, target)


def fresh_h2(details, warm, physical, lo, hi):
    fields = (
        "phases prior_currency after_first_currency before_second_currency after_second_currency prior_operation_revision "
        "after_first_revision before_second_revision after_second_revision before after expected_continuations actual_continuations "
        "first_currency_delta first_operation_revision_delta second_token_valid existing_cuda_state_at_entry device_uuids"
    )
    exact(details, fields + ("" if warm else " first_token_refusal"), "fresh H2 observation")
    order = (["warm-setup"] if warm else []) + ["first-resolution", "ready-resolution"]
    fresh_phases(details["phases"], order, [(False, True)] + [(True, True)] * (len(order) - 1), lo, hi)
    for name in ("first-resolution", "ready-resolution"):
        phase = details["phases"][name]
        require(
            not phase["completed"]
            and fresh_equal(phase["resolutions"], [dict(selector="cuda:1", result=1, initialized=True, count=len(physical))]),
            "fresh actual core resolver device",
        )
    for name in (
        "prior_currency",
        "after_first_currency",
        "before_second_currency",
        "after_second_currency",
        "prior_operation_revision",
        "after_first_revision",
        "before_second_revision",
        "after_second_revision",
        "first_currency_delta",
        "first_operation_revision_delta",
    ):
        uint(details[name], "fresh H2 " + name)
    delta = int(not warm)
    require(
        details["first_currency_delta"] == delta
        and details["after_first_currency"] == details["prior_currency"] + delta
        and details["before_second_currency"] == details["after_second_currency"]
        and details["before_second_currency"] >= details["after_first_currency"]
        and details["first_operation_revision_delta"] == 0
        and details["prior_operation_revision"] == details["after_first_revision"]
        and details["before_second_revision"] == details["after_second_revision"]
        and details["before_second_revision"] >= details["after_first_revision"]
        and details["second_token_valid"] is True
        and details["existing_cuda_state_at_entry"] is warm,
        "fresh H2 token currency/revision",
    )
    if not warm:
        require(type(details["first_token_refusal"]) is str and "stale" in details["first_token_refusal"], "fresh stale token refusal")
    keys = {"python", "numpy", "cpu"} | ({"cuda:0", "cuda:1"} if warm else set())
    for name in ("before", "after", "expected_continuations", "actual_continuations"):
        require(type(details[name]) is dict and set(details[name]) == keys, "fresh H2 RNG domains")
    require(
        all(type(v) is str and re.fullmatch(r"[0-9a-f]{64}", v) for v in details["before"].values())
        and details["before"] == details["after"],
        "fresh H2 RNG state conservation",
    )
    expected = details["expected_continuations"]
    for k in keys:
        values = [expected[k]] if k in ("python", "numpy") else expected[k]
        require(
            type(values) is list
            and len(values) == (1 if k in ("python", "numpy") else 6)
            and all(type(v) is float and 0 <= v < 1 for v in values),
            "fresh H2 RNG continuation shape",
        )
    require(fresh_equal(expected, details["actual_continuations"]), "fresh H2 actual RNG continuation mismatch")
    uuids = details["device_uuids"]
    require(
        type(uuids) is list and all(type(v) is str for v in uuids) and ["GPU-" + v.removeprefix("GPU-") for v in uuids] == physical,
        "fresh H2 physical device mapping",
    )


def check_child_origins(observed, end, root, environment):
    torch_dep = [v for v in environment["dependencies"] if v["name"] == "torch"]
    require(
        len(torch_dep) == 1
        and environment["torch_build"]["state"] == "measured"
        and type(observed["torch_version"]) is str
        and bool(observed["torch_version"])
        and observed["torch_version"] == environment["torch_build"]["value"],
        "fresh child actual torch version",
    )
    origins = [{"name": v["name"], "reference": v["reference"]} for v in environment["dependencies"] if v["name"] in ("numpy", "torch")]
    require(len(origins) == 2, "fresh Torch/NumPy dependency origins")
    helper = ref(root / "tools/bac_hardware/replay_cuda_observations.py")
    require(
        helper["sha256"] == "90e7ab6c931976813d7b5b07fbc78b2412edd2070ea8aeabda72a621d0c287b7", "fresh measurement helper source mismatch"
    )
    origins.append({"name": "replay_cuda_observations", "reference": helper})
    for module in (
        "townlet.exploration.rng_custody",
        "townlet.training.replay_buffer",
        "townlet.training.prioritized_replay_buffer",
        "townlet.training.sequential_replay_buffer",
        "townlet.training.replay_contract",
        "townlet.training.state",
    ):
        origins.append({"name": module, "reference": ref(root / "src" / (module.replace(".", "/") + ".py"))})
    for module in ("test_replay_cuda_producer", "test_replay_rng_custody", "test_rng_cuda_admission"):
        origins.append({"name": module, "reference": ref(root / "tests/test_townlet/regressions/bac" / (module + ".py"))})
    require(all(o in end["imports"] for o in origins), "fresh child actual runtime and fixture imports")


def rng_streams(physical, initialized):
    return {"python", "numpy", "cpu"} | ({f"cuda:{i}" for i in range(len(physical))} if initialized else set())


def check_rng_values(values, streams, hashes):
    require(type(values) is dict and set(values) == streams, "indexed RNG stream inventory")
    for name, value in values.items():
        if hashes:
            require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "indexed RNG state digest")
        else:
            scalar = name in ("python", "numpy")
            draws = [value] if scalar else value
            require(
                type(draws) is list and len(draws) == (1 if scalar else 6) and all(type(v) is float and 0 <= v < 1 for v in draws),
                "indexed RNG continuation values",
            )


def indexed_core(details, warm, index, physical, lo, hi):
    exact(details, "phases accounting before after predicted actual existing_cuda_state_at_entry", "indexed core observation")
    order = (["warm-setup"] if warm else []) + ["first-resolution", "ready-resolution"]
    fresh_phases(details["phases"], order, [(False, True)] + [(True, True)] * (len(order) - 1), lo, hi)
    require(
        details["existing_cuda_state_at_entry"] is warm and type(details["accounting"]) is list and len(details["accounting"]) == 2,
        "indexed core setup",
    )
    previous = None
    for i, name in enumerate(("first-resolution", "ready-resolution")):
        phase = details["phases"][name]
        require(
            not phase["completed"]
            and fresh_equal(phase["resolutions"], [dict(selector=f"cuda:{index}", result=index, initialized=True, count=len(physical))]),
            "indexed actual resolver device",
        )
        row = details["accounting"][i]
        exact(row, "stage entry exit token resolved actual_current", "indexed core accounting")
        first_cold = i == 0 and not warm
        require(
            type(row["entry"]) is list and len(row["entry"]) == 2 and all(type(v) is int and v >= 0 for v in row["entry"]),
            "indexed core starting currency",
        )
        currency, revision = row["entry"]
        require(
            row["stage"] == name
            and fresh_equal(row["exit"], [currency + int(first_cold), revision])
            and row["token"] == ("stale" if first_cold else "valid")
            and fresh_equal(row["resolved"], index)
            and fresh_equal(row["actual_current"], 0),
            "indexed currentness and selection",
        )
        require(previous is None or (currency >= previous[0] and revision >= previous[1]), "indexed core clock regression")
        previous = row["exit"]
    streams = rng_streams(physical, warm)
    check_rng_values(details["before"], streams, True)
    check_rng_values(details["predicted"], streams, False)
    require(
        fresh_equal(details["before"], details["after"]) and fresh_equal(details["predicted"], details["actual"]),
        "indexed core RNG preservation",
    )


def indexed_snapshot(value, streams, private):
    exact(value, "states next owned", "indexed RNG snapshot")
    check_rng_values(value["states"], streams, True)
    check_rng_values(value["next"], streams, False)
    if private:
        exact(value["owned"], "state next", "indexed owner RNG")
        check_rng_values({"owned": value["owned"]["state"]}, {"owned"}, True)
        check_rng_values({"owned": value["owned"]["next"]}, {"owned"}, False)
    else:
        require(value["owned"] is None, "unexpected owned RNG")


def indexed_cuda_returns(row, index):
    events = row["events"]
    require(type(events) is list and 2 <= len(events) <= 257, "indexed CUDA event count")
    last_ns = row["start_ns"]
    for position, event in enumerate(events):
        require(type(event) is list and len(event) == 3, "indexed CUDA return record")
        returned_ns, source, devices = event
        require(last_ns < uint(returned_ns, "indexed CUDA return") < row["end_ns"], "indexed CUDA return chronology")
        require(type(source) is str and len(source) <= 128 and fresh_equal(devices, [index]), "indexed operation source/device")
        if position == len(events) - 1:
            require(source == "torch._C._cuda_synchronize", "indexed completion must cover the last dispatch")
        else:
            require(source.startswith("aten."), "indexed unexpected non-dispatch return")
        last_ns = returned_ns


def indexed_replay(details, family, index, physical, lo, hi):
    exact(details, "phases work stored installed sample member_before member_after selector actual_next owned_next", "indexed replay")
    fresh_phases(details["phases"], ["empty-owner", "warm-setup"], [(False, False), (False, True)], lo, hi)
    phases = ("store", "serialize", "prepare", "install", "sample")
    require(type(details["work"]) is dict and set(details["work"]) == set(phases), "indexed operation coverage")
    previous = None
    prev_end = details["phases"]["warm-setup"]["end_ns"]
    target = f"cuda:{index}"
    private = family == "sequence-per"
    require(
        details["member_before"] == [] and fresh_equal(details["member_after"], [index]) and details["selector"] == target,
        "indexed replay membership",
    )
    streams = rng_streams(physical, True)
    for name in phases:
        row = details["work"][name]
        exact(row, "before after events resolutions selected_before selected_after start_ns end_ns", "indexed phase")
        require(
            prev_end < uint(row["start_ns"], "indexed phase start") < uint(row["end_ns"], "indexed phase end") < hi,
            "indexed phase chronology",
        )
        prev_end = row["end_ns"]
        require(
            fresh_equal(row["selected_before"], 0) and fresh_equal(row["selected_after"], 0),
            "indexed real completion and selection",
        )
        resolution = dict(selector=target, result=index, initialized=True, count=len(physical))
        require(fresh_equal(row["resolutions"], [resolution] * (2 if name == "sample" else 1)), "indexed exact resolver count and device")
        indexed_cuda_returns(row, index)
        before, after = row["before"], row["after"]
        indexed_snapshot(before, streams, private)
        indexed_snapshot(after, streams, private)
        require(previous is None or fresh_equal(previous, before), "indexed stream continuity across phases")
        expected = (
            {"flat": {target}, "per": {"numpy"}, "sequence": {"python"}, "sequence-per": set()}[family] if name == "sample" else set()
        )
        for field in ("states", "next"):
            require({k for k in streams if before[field][k] != after[field][k]} == expected, "indexed exact ambient changes")
        if private:
            for field in ("state", "next"):
                require((before["owned"][field] != after["owned"][field]) == (name == "sample"), "indexed owned RNG changes")
        previous = after
    require(
        fresh_equal(previous["next"], details["actual_next"])
        and fresh_equal(previous["owned"]["next"] if private else None, details["owned_next"]),
        "indexed actual continuations",
    )
    validate_replay_fixture(details, family, target)


def validate_indexed_observation(observed, tag, child, end, physical, root, environment, job_seed):
    exact(
        observed,
        'schema launch child_start identity torch_version visible tag layout workload target current physical '
        'target_uuid seed start_ns end_ns details',
        "indexed child observation",
    )
    layout, workload = tag.split("-", 1)
    index = 0 if layout == "single" else 1
    require(
        (layout in ("single", "dual") and workload in ("flat", "per", "sequence", "sequence-per", "fresh", "already-initialized"))
        and observed["schema"] == "bac-hardware-cuda-indexed-rng-observation-v1"
        and observed["tag"] == tag
        and observed["layout"] == layout
        and observed["workload"] == workload
        and fresh_equal(observed["target"], index)
        and fresh_equal(observed["current"], 0)
        and len(physical) == len(job_seed["cuda"]) == index + 1
        and observed["physical"] == physical
        and observed["visible"] == ",".join(physical)
        and observed["target_uuid"] == physical[index]
        and observed["identity"] == child["identity"]
        and fresh_equal(observed["seed"], job_seed)
        and end["cuda_observation"] == "initialized",
        "indexed process/layout/device binding",
    )
    check_child_origins(observed, end, root, environment)
    for name, sha in (
        ("child_cuda_fresh_init", FRESH_CHILD_SHA256),
        ("owner_cuda_fresh_init", FRESH_OWNER_SHA256),
        ("owner_cuda_nondefault_rng", INDEXED_OWNER_SHA256),
    ):
        origin = ref(root / "tools/bac_hardware" / (name + ".py"))
        require(origin["sha256"] == sha and {"name": name, "reference": origin} in end["imports"], "indexed shared owner source binding")
    lo, hi = uint(observed["start_ns"], "indexed start"), uint(observed["end_ns"], "indexed end")
    require(child["monotonic_ns"] < lo < hi < end["monotonic_ns"], "indexed child observation lifetime")
    if workload in ("fresh", "already-initialized"):
        indexed_core(observed["details"], workload == "already-initialized", index, physical, lo, hi)
    else:
        indexed_replay(observed["details"], workload, index, physical, lo, hi)


def validate_cuda_fresh_observation(observed, tag, child, end, physical, root, environment, job_seed):
    exact(
        observed,
        "schema launch child_start identity torch_version visible tag family selector direction seed start_ns end_ns details",
        "fresh child observation",
    )
    require(
        observed["schema"] == FRESH_SCHEMA
        and observed["identity"] == child["identity"]
        and observed["tag"] == tag
        and observed["visible"] == ",".join(physical)
        and fresh_equal(observed["seed"], job_seed)
        and len(job_seed["cuda"]) == 2,
        "fresh child observation binding",
    )
    check_child_origins(observed, end, root, environment)
    lo, hi = uint(observed["start_ns"], "fresh observation start"), uint(observed["end_ns"], "fresh observation end")
    require(child["monotonic_ns"] < lo < hi < end["monotonic_ns"], "fresh observation outside child lifetime")
    family, selector, direction = observed["family"], observed["selector"], observed["direction"]
    spelling = "cuda1" if selector == "cuda:1" else selector
    require(
        selector in ("cpu", "cuda", "cuda:1")
        and (
            (family in SWITCH_FAMILIES and direction in ("store", "prepare"))
            or (family == "core" and direction in ("fresh", "already-initialized"))
        )
        and tag == f"{family}-{spelling}-{direction}",
        "fresh case family, selector and direction",
    )
    require(end["cuda_observation"] == ("uninitialized" if selector == "cpu" else "initialized"), "fresh child terminal CUDA state")
    if family == "core":
        fresh_h2(observed["details"], direction == "already-initialized", physical, lo, hi)
    else:
        fresh_h1(observed["details"], family, selector, direction, physical, lo, hi)


FRESH_OWNER_PATH = "tools/bac_hardware/owner_cuda_fresh_init.py"
FRESH_CHILD_PATH = "tools/bac_hardware/child_cuda_fresh_init.py"
FRESH_SCHEMA = "bac-hardware-cuda-fresh-observation-v1"
FRESH_TAGS = [
    f"{family}-{selector}-{first}" for family in SWITCH_FAMILIES for selector in ("cpu", "cuda", "cuda1") for first in ("store", "prepare")
] + ["core-cuda1-fresh", "core-cuda1-already-initialized"]
FRESH_CASES = {f"{FRESH_OWNER_PATH}::test_cuda_fresh_init[{tag}]": tag for tag in FRESH_TAGS}


FRESH_GROUPS = {
    group: [
        case
        for case, tag in FRESH_CASES.items()
        if tag in (f"{group}-store", f"{group}-prepare", f"{group}-fresh", f"{group}-already-initialized")
    ]
    for group in [f"{family}-{selector}" for family in SWITCH_FAMILIES for selector in ("cpu", "cuda", "cuda1")] + ["core-cuda1"]
}


INDEXED_OWNER_PATH = "tools/bac_hardware/owner_cuda_nondefault_rng.py"
INDEXED_CHILD_PATH = "tools/bac_hardware/child_cuda_nondefault_rng.py"
INDEXED_OWNER_SHA256 = "b5705fe69dfc0058af450c220429731d8a6b5af5bc3813e4043363ae7acca0e7"
INDEXED_CHILD_SHA256 = "3a21f443258c452a3180c36c2f8f1e795323be9d3f326c5dfcf1e1285b8258fa"
INDEXED_GROUPS = {
    f"rng-{layout}-{suite}": [f"{INDEXED_OWNER_PATH}::test_cuda_nondefault_rng[{layout}-{w}]" for w in workloads]
    for layout in ("single", "dual")
    for suite, workloads in (
        ("flat", ("flat", "per")),
        ("recurrent", ("sequence", "sequence-per")),
        ("core", ("fresh", "already-initialized")),
    )
}
INDEXED_CASES = {case: case.split("[", 1)[1][:-1] for cases in INDEXED_GROUPS.values() for case in cases}



def fault_groups():
    groups = {}
    for family in ("flat", "per", "sequence", "sequence-per"):
        for mode, routes in (("invalid", ("invalid-fresh", "invalid-ready")), ("poison", ("init-after-real", "current-after-real"))):
            groups[f"fault-h9-{family}-{mode}"] = [("h9", family, route) for route in routes]
    for route in ("local", "operation"):
        for scenario in ("clean", "body", "same"):
            groups[f"fault-h10-{route}-{scenario}"] = [("h10", family, route, scenario) for family in ("flat", "per")]
    return groups


FAULT_OWNER_PATH = "tools/bac_hardware/owner_cuda_injected_failures.py"
FAULT_CHILD_PATH = "tools/bac_hardware/child_cuda_injected_failures.py"
FAULT_TAGS = {"-".join(case): case for cases in fault_groups().values() for case in cases}
FAULT_GROUPS = {
    g: [FAULT_OWNER_PATH + "::test_cuda_injected_failures[" + "-".join(c) + "]" for c in cases] for g, cases in fault_groups().items()
}
FAULT_CASES = {node: node.split("[", 1)[1][:-1] for nodes in FAULT_GROUPS.values() for node in nodes}
FAULT_OWNER_SHA256 = "bff75b98269fcc35dd871c2eeed12feefbd245a618de4b80efb31f1b4b601a83"
FAULT_CHILD_SHA256 = "66139c356477f2a09728ace46ae84b15aff402645de0275ff7d0e33cea5ceb46"
FAULT_QUARANTINE_SHA256 = "23d9a2fc350c441b235f54c883bf62323d772d69f0bf51432a43dfe7ba7a03ec"


def fault_h9(details, family, route, physical, lo, hi):
    exact(
        details,
        "family route before after after_public_checks rng_before rng_after next_before next_after "
        "start_ns end_ns selector native_returns delegations exception injected_identity first_poison public_checks",
        "H9 child data",
    )
    warm = route in ("invalid-ready", "current-after-real")
    fault = route in ("init-after-real", "current-after-real")
    require(
        details["family"] == family and details["route"] == route and details["selector"] == ("cuda" if fault else "cuda:9"),
        "H9 case identity",
    )
    start, end = uint(details["start_ns"], "H9 phase start"), uint(details["end_ns"], "H9 phase end")
    require(lo < start < end < hi, "H9 admission scope")
    for name in ("before", "after"):
        state = details[name]
        exact(state, "native_initialized status currency ready owner_revision member_devices retained", "H9 public owner state")
        require(
            fresh_equal(state["retained"], replay_fixture_storage(family, "cpu")) and state["member_devices"] == [],
            "H9 unpublished owner state",
        )
        for counter in ("owner_revision", "currency"):
            uint(state[counter], "H9 counter")
    before, after = details["before"], details["after"]
    require(
        fresh_equal(before["status"], [1, 2, False])
        and fresh_equal(after["status"], [1, 2, fault])
        and before["native_initialized"] is warm
        and after["native_initialized"] is True
        and before["ready"] is False
        and after["ready"] is (not fault)
        and before["currency"] == 0
        and after["currency"] == int(not warm)
        and before["owner_revision"] == after["owner_revision"] == 1
        and fresh_equal(
            dict(after, status=[1, 2 + int(not fault), fault], currency=after["currency"] + int(not warm and not fault)),
            details["after_public_checks"],
        ),
        "H9 currency, owner and poison accounting",
    )
    streams = rng_streams(physical, warm)
    check_rng_values(details["rng_before"], streams, True)
    check_rng_values(details["next_before"], streams, False)
    require(
        fresh_equal(details["rng_before"], details["rng_after"]) and fresh_equal(details["next_before"], details["next_after"]),
        "H9 draw-free refusal",
    )
    error = details["exception"]
    exact(error, "type message identity ns", "H9 primary exception")
    require(
        uint(error["identity"], "H9 exception identity") > 0 and start < uint(error["ns"], "H9 exception timestamp") < end,
        "H9 exception lifetime",
    )
    native, delegations = details["native_returns"], details["delegations"]
    require(
        type(native) is list and type(delegations) is list and len(native) == len(delegations) == int(route != "invalid-ready"),
        "H9 real delegation count",
    )
    if native:
        native, delegation = native[0], delegations[0]
        exact(native, "source ns", "H9 native return")
        exact(delegation, "source value initialized ns", "H9 delegated return")
        current = route == "current-after-real"
        require(
            native["source"] == ("native._cuda_getDevice" if current else "native._cuda_init")
            and delegation["source"] == ("current_device" if current else "init")
            and delegation["initialized"] is True
            and fresh_equal(delegation["value"], 0 if current else None)
            and start < uint(native["ns"], "H9 native return") < uint(delegation["ns"], "H9 delegated return") < error["ns"],
            "H9 native action before fault",
        )
    checks = details["public_checks"]
    if fault:
        require(
            error["type"] == "RuntimeError"
            and error["message"] == "injected after delegated CUDA " + route
            and fresh_equal(error["identity"], details["injected_identity"])
            and fresh_equal(error["identity"], details["first_poison"]),
            "H9 exact injected primary/poison identity",
        )
        require(
            fresh_equal(
                checks,
                {
                    name: dict(cause=error["identity"], message="Ambient RNG domain is poisoned after failed restoration")
                    for name in ("sample", "new_prepare", "old_install", "token")
                },
            ),
            "H9 public poison refusal identity",
        )
    else:
        require(
            error["type"] == "ValueError"
            and error["message"] == "CUDA device index is outside initialized runtime inventory"
            and details["injected_identity"] is details["first_poison"] is None
            and checks == {"token": "current" if warm else "RNG preparation is stale after intervening nested work"},
            "H9 clean index refusal and token status",
        )


def fault_h10_dispatches(family, route, scenario):
    """Expected PyTorch 2.11.0+cu130 dispatches on the declared two-device fixture."""

    def ops(device, *names):
        return [("aten." + name, device) for name in names]

    if route == "local":
        if scenario != "clean":
            return ops([0], "slice.Tensor")
        columns = ([0],) * 9 + ([1],) + ([0],) * 3
        methods = (
            ("slice.Tensor", "slice.Tensor", "cat.default", "detach.default", "_to_copy.default")
            if family == "flat"
            else ("slice.Tensor", "detach.default", "_to_copy.default")
        )
        return [pair for device in columns for pair in ops(device, *methods)]
    if family == "flat":
        prefix = ops([0], "randperm.default", "slice.Tensor")
        if scenario != "clean":
            return prefix
        take = ("index.Tensor", "clone.default")
        return prefix + ops([0], *(take * 5), "ones.default", *take) + ops([0, 1], "_to_copy.default") + ops([1], *take)
    if scenario != "clean":
        return ops([0], "_to_copy.default", "index.Tensor")
    return (
        ops([0], "_to_copy.default", *(("index.Tensor",) * 5), "_to_copy.default", "index.Tensor")
        + ops([0, 1], "_to_copy.default")
        + ops([1], "index.Tensor")
    )


def fault_h10(details, family, route, scenario, physical, child, lo, hi):
    exact(
        details,
        "exception_ids body_id first_id second_id poison_id result_count family route scenario events exceptions "
        "retained revision poison refusal physical pid birth start_ns end_ns",
        "H10 public result",
    )
    require(
        details["family"] == family
        and details["route"] == route
        and details["scenario"] == scenario
        and details["physical"] == physical
        and details["pid"] == child["identity"]["pid"]
        and details["birth"] == child["identity"]["start_identity"],
        "H10 physical child binding",
    )
    start, end = uint(details["start_ns"], "H10 start"), uint(details["end_ns"], "H10 end")
    require(lo < start < end < hi, "H10 operation scope")
    body, first, second = details["body_id"], details["first_id"], details["second_id"]
    require(
        uint(first, "H10 first exception") > 0
        and uint(second, "H10 second exception") > 0
        and first != second
        and fresh_equal(first, details["poison_id"]),
        "H10 retained first poison",
    )
    require(
        (body is None if scenario == "clean" else uint(body, "H10 body exception") > 0)
        and (scenario != "same" or body == first)
        and (scenario != "body" or (body != first and body != second)),
        "H10 distinct body/cleanup identities",
    )
    expected_ids = ([body] if scenario == "body" else []) + [first, second]
    expected_messages = (["body after actual tensor operation"] if scenario == "body" else []) + [
        "body after actual tensor operation" if scenario == "same" else "first cleanup following physical completion",
        "second cleanup following physical completion",
    ]
    require(
        fresh_equal(details["exception_ids"], expected_ids)
        and details["exceptions"] == expected_messages
        and details["poison"] == expected_messages[-2],
        "H10 ordered exception inventory",
    )
    require(
        fresh_equal(details["result_count"], 0)
        and fresh_equal(details["retained"], [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
        and type(details["revision"]) is list
        and len(details["revision"]) == 2
        and uint(details["revision"][0], "H10 original owner revision") == 1
        and uint(details["revision"][1], "H10 terminal owner revision") == details["revision"][0] + 1 + int(route == "operation")
        and details["refusal"] == "Replay owner is quarantined after uncertain publication",
        "H10 owner exclusion and no publication",
    )
    events = details["events"]
    require(type(events) is list and 1 <= len(events) <= 512, "H10 bounded event inventory")
    planned = fault_h10_dispatches(family, route, scenario)
    require(
        len(events) > len(planned)
        and fresh_equal([(event.get("op"), event.get("devices")) for event in events[: len(planned)]], planned)
        and all(event.get("event") == "dispatch" for event in events[: len(planned)])
        and all(event.get("event") != "dispatch" for event in events[len(planned) :]),
        "H10 exact public operation dispatches and completion boundary",
    )
    previous = start
    worker = set()
    peer = set()
    essential = []
    dispatched = set()
    synced = set()
    native = []
    wrapped = []
    for event in events:
        name = event["event"]
        extra = {
            "dispatch": "op devices",
            "body-failure": "",
            "competitor-enter": "",
            "native-sync": "device locked",
            "sync": "device marker locked",
            "completion-marker": "failed locked",
            "quarantined": "healthy",
            "competitor-acquired": "healthy",
        }
        require(name in extra, "H10 known event")
        exact(event, ("event ns thread " + extra[name]).strip(), "H10 exact event fields")
        require(previous < uint(event["ns"], "H10 event time") < end, "H10 actual ordered event")
        previous = event["ns"]
        tid = uint(event["thread"], "H10 native thread")
        require(tid > 0, "H10 positive thread")
        (peer if name in ("competitor-enter", "competitor-acquired") else worker).add(tid)
        if name == "dispatch":
            devices = event["devices"]
            require(
                type(event["op"]) is str
                and len(event["op"]) <= 128
                and event["op"].startswith("aten.")
                and any(fresh_equal(devices, k) for k in ([0], [1], [0, 1]))
                and not set(devices) & synced,
                "H10 concrete dispatch before completion",
            )
            dispatched.update(devices)
            continue
        essential.append(name)
        if name == "native-sync":
            idx = uint(event["device"], "H10 native synchronization")
            require(event["locked"] is True, "H10 owner lock during native completion")
            native.append(idx)
            synced.add(idx)
        elif name == "sync":
            idx = uint(event["device"], "H10 completed device")
            require(event["locked"] is True and event["marker"] is (idx in dispatched), "H10 physical stream marker and lock")
            wrapped.append(idx)
        elif name == "completion-marker":
            require(event["failed"] is True and event["locked"] is True, "H10 live gate failure marker")
        elif name in ("competitor-acquired", "quarantined"):
            require(event["healthy"] is False, "H10 quarantine before release")
    expected = (["body-failure"] if scenario != "clean" else []) + [
        "competitor-enter",
        "native-sync",
        "sync",
        "native-sync",
        "sync",
        "completion-marker",
        "quarantined",
        "competitor-acquired",
    ]
    require(
        essential == expected and native == wrapped == [0, 1] and dispatched and len(worker) == len(peer) == 1 and worker.isdisjoint(peer),
        "H10 two-device completion under authentic owner exclusion",
    )


def validate_fault_observation(observed, tag, child, end, physical, root, environment, job_seed):
    exact(
        observed,
        "schema launch child_start identity torch_version visible tag physical seed start_ns end_ns details",
        "injected child observation",
    )
    require(
        observed["schema"] == "bac-hardware-cuda-fault-observation-v1"
        and observed["identity"] == child["identity"]
        and observed["tag"] == tag
        and fresh_equal(observed["seed"], job_seed)
        and len(job_seed["cuda"]) == 2
        and observed["physical"] == physical
        and len(physical) == 2
        and observed["visible"] == ",".join(physical)
        and end["cuda_observation"] == "initialized",
        "injected CUDA binding",
    )
    check_child_origins(observed, end, root, environment)
    modules = [
        ("child_cuda_fresh_init", FRESH_CHILD_SHA256),
        ("owner_cuda_fresh_init", FRESH_OWNER_SHA256),
        ("owner_cuda_injected_failures", FAULT_OWNER_SHA256),
    ]
    case = FAULT_TAGS[tag]
    if case[0] == "h10":
        modules.append(("cuda_fault_quarantine", FAULT_QUARANTINE_SHA256))
    for name, checksum in modules:
        origin = ref(root / "tools/bac_hardware" / (name + ".py"))
        require(
            origin["sha256"] == checksum and {"name": name, "reference": origin} in end["imports"], "injected child frozen import binding"
        )
    lo, hi = uint(observed["start_ns"], "injected start"), uint(observed["end_ns"], "injected end")
    require(child["monotonic_ns"] < lo < hi < end["monotonic_ns"], "injected child lifetime")
    if case[0] == "h9":
        fault_h9(observed["details"], case[1], case[2], physical, lo, hi)
    else:
        fault_h10(observed["details"], *case[1:], physical, child, lo, hi)


def fresh_child_custody(wrapper, item, tag, result, by_ref, job, spec_ref, contract_ref):
    case = item["case_id"]
    indexed = case in INDEXED_CASES
    role = "rng-child" if indexed else "fresh-child"
    child_module = "child_cuda_nondefault_rng" if indexed else "child_cuda_fresh_init"
    prefix = "indexed" if indexed else "fresh"
    payload_schema = "bac-hardware-cuda-indexed-rng-payload-v1" if indexed else "bac-hardware-cuda-fresh-payload-v1"
    if case in FAULT_CASES:
        role, child_module, prefix, payload_schema = (
            "fault-child",
            "child_cuda_injected_failures",
            "fault",
            "bac-hardware-cuda-fault-payload-v1",
        )
    exact(
        wrapper,
        "schema case_id tag parent_start launch child_start child_end observation child_pid child_birth child_exit wait_end_ns",
        "fresh child payload",
    )
    require(
        wrapper["schema"] == payload_schema
        and wrapper["case_id"] == case
        and wrapper["tag"] == tag
        and wrapper["parent_start"] == item["producer_process"],
        "fresh wrapper binding",
    )
    for field in ("parent_start", "launch", "child_start", "child_end", "observation"):
        require(wrapper[field] in result["inventory"], "fresh reference missing from inventory: " + field)
    for name, suffix in (("launch", f"owner-launch-{tag}.json"), ("observation", f"{prefix}-{tag}-observation.json")):
        require(wrapper[name]["path"] == str(Path(job["output"]) / suffix), "fresh record namespace")
    parent, child, end = [by_ref[key(wrapper[k])] for k in ("parent_start", "child_start", "child_end")]
    launch = load(wrapper["launch"])
    require(
        launch["spec"] == spec_ref
        and launch["case_id"] == case
        and launch["instance_id"] == tag
        and launch["owner_contract"] == contract_ref
        and launch["parent_process"] == wrapper["parent_start"]
        and launch["start_method"] == "spawn"
        and launch["child_role_id"] == role,
        "fresh child launch binding",
    )
    require(
        parent["phase"] == child["phase"] == "start"
        and end["phase"] == "end"
        and parent["role"] == "controller"
        and child["role"] == end["role"] == "work-child"
        and child["role_id"] == end["role_id"] == role
        and child["process_id"] == end["process_id"]
        and child["identity"] == end["identity"]
        and child["parent_identity"] == [parent["identity"]]
        and not child["replacement_of"]
        and not end["replacement_of"],
        "fresh parent and child process binding",
    )
    for process in (child, end):
        provenance = load(process["debug"]["provenance"])
        require(
            provenance["context"]["lifecycle"] == [wrapper["launch"]]
            and provenance["context"]["parent_start"] == [wrapper["parent_start"]],
            "fresh process launch lineage",
        )
    observed = load(wrapper["observation"])
    require(observed["launch"] == wrapper["launch"] and observed["child_start"] == wrapper["child_start"], "fresh observation provenance")
    identity = child["identity"]
    require(
        type(wrapper["child_pid"]) is int
        and wrapper["child_pid"] == identity["pid"]
        and type(wrapper["child_birth"]) is str
        and wrapper["child_birth"] == identity["start_identity"]
        and identity["ppid"] == parent["identity"]["pid"]
        and identity["pid"] != identity["ppid"]
        and type(wrapper["child_exit"]) is int
        and wrapper["child_exit"] == 0,
        "fresh parent-observed child identity/exit",
    )
    require(child["argv"] == end["argv"] == [job["interpreter"], "-B", "-P", "-m", child_module, tag], "fresh child actual exec argv")
    parent_ends = [p for p in by_ref.values() if p["process_id"] == parent["process_id"] and p["phase"] == "end"]
    require(len(parent_ends) == 1 and parent_ends[0]["identity"] == parent["identity"], "fresh controller end")
    require(child["cuda_observation"] == "uninitialized" and end["torch_observation"] == "work", "fresh process CUDA state")
    require(
        parent["monotonic_ns"]
        < launch["monotonic_ns"]
        < child["monotonic_ns"]
        < end["monotonic_ns"]
        < uint(wrapper["wait_end_ns"], "fresh parent wait")
        < parent_ends[0]["monotonic_ns"],
        "fresh process chronology",
    )
    outcomes = [v for v in result["outcomes"] if v["case_id"] == case]
    require(len(outcomes) == 1, "fresh distinct case outcome")
    reports = [load(r) for r in outcomes[0]["evidence"]]
    require(
        len(
            [
                r
                for r in reports
                if r["case_id"] == case
                and r["phase"] == "call"
                and r["outcome"] == "passed"
                and r["process"] == wrapper["parent_start"]
                and end["at"] <= r["at"]
            ]
        )
        == 1,
        "fresh child completion before case return",
    )
    return observed, child, end, parent_ends[0], launch["monotonic_ns"]


def cuda_fresh_validation(obligation, contract, evidence, entry, result, by_ref, spec_ref, job, identity, started, reasons, environment):
    indexed = obligation.get("kind") == "cuda-nondefault-rng"
    groups, cases = (INDEXED_GROUPS, INDEXED_CASES) if indexed else (FRESH_GROUPS, FRESH_CASES)
    role_id, prefix = ("rng-child", "indexed") if indexed else ("fresh-child", "fresh")
    owner_module = "owner_cuda_nondefault_rng" if indexed else "owner_cuda_fresh_init"
    kind = "cuda-nondefault-rng" if indexed else "cuda-fresh-initialization"
    validator_id = "p4-cuda-nondefault-rng-v1" if indexed else "p4-cuda-fresh-v1"
    payload_schema = "bac-hardware-cuda-indexed-rng-payload-v1" if indexed else "bac-hardware-cuda-fresh-payload-v1"
    fault = obligation.get("kind") == "cuda-injected-failures"
    if fault:
        groups, cases = FAULT_GROUPS, FAULT_CASES
        role_id, prefix = "fault-child", "fault"
        owner_module = "owner_cuda_injected_failures"
        kind, validator_id, payload_schema = "cuda-injected-failures","p4-cuda-injected-failures-v1","bac-hardware-cuda-fault-payload-v1"
    group = job["id"]
    count = 1 if indexed and group.startswith("rng-single-") else 2
    require(
        job["profile"] == "cuda" and job["xdist_workers"] == 0 and len(job["roles"]) == 2 and contract["roles"] == job["roles"],
        "fresh roles",
    )
    roles = {role["role"]: role for role in job["roles"]}
    require(
        set(roles) == {"controller", "work-child"}
        and roles["controller"]["count"] == 1
        and roles["work-child"]["count"] == 2
        and roles["work-child"]["id"] == role_id
        and all(
            role["replacement_limit"] == 0 and role["intra_op"] == role["inter_op"] == 1 and role["debug"] is True
            for role in roles.values()
        )
        and all(
            role["observer"] == "work" and role["cuda_policy"] == "real-work" and role["torch_policy"] == "work" for role in roles.values()
        ),
        "fresh serial child role contract",
    )
    physical = physical_device_uuids(job["devices"], count)
    require(
        group in groups
        and obligation["required_cases"] == job["required_collected_ids"] == groups[group]
        and obligation["evidence_class"] == "real-cuda"
        and obligation["minimum_devices"] == count,
        "fresh exact canonical cases and device minimum",
    )
    require(
        obligation["validator"] == entry["validator"]
        and obligation["contract"] in entry["contracts"]
        and contract["witness_schema"] in entry["witness_schemas"]
        and load(contract["witness_schema"]) == {"schema": payload_schema},
        "fresh sealed schema and validator binding",
    )
    require(entry["id"] == validator_id and entry["kinds"] == [kind], "fresh registered validator")
    root = Path(job["cwd"])
    owner_ref, child_ref = ref(root / (FAULT_OWNER_PATH if fault else INDEXED_OWNER_PATH if indexed else FRESH_OWNER_PATH)), ref(
        root / (FAULT_CHILD_PATH if fault else INDEXED_CHILD_PATH if indexed else FRESH_CHILD_PATH)
    )
    require(
        owner_ref["sha256"] == (FAULT_OWNER_SHA256 if fault else INDEXED_OWNER_SHA256 if indexed else FRESH_OWNER_SHA256)
        and child_ref["sha256"] == (FAULT_CHILD_SHA256 if fault else INDEXED_CHILD_SHA256 if indexed else FRESH_CHILD_SHA256),
        "fresh reviewed owner or child source mismatch",
    )
    reasons = list(reasons)
    if result["exit_code"] != 0 or result["signal"] != 0:
        reasons.append("ordinary successful exit required")
    tags, processes, seen = set(), [], set()
    intervals, payloads = [], []
    for reference in evidence:
        item = load(reference, "obligation-evidence")
        case = item["case_id"]
        require(case in cases and case not in tags and not item["related_attempts"], "fresh distinct selected case")
        tags.add(case)
        tag = cases[case]
        require(
            item["payload"] in result["inventory"] and item["payload"]["path"] == str(Path(job["output"]) / f"{prefix}-{tag}-payload.json"),
            "fresh retained payload",
        )
        wrapper = load(item["payload"])
        observation, child, end, controller_end, launch_ns = fresh_child_custody(
            wrapper, item, tag, result, by_ref, job, spec_ref, obligation["contract"]
        )
        require(
            all(
                {"name": v["name"], "reference": v["reference"]} in controller_end["imports"]
                for v in environment["dependencies"]
                if v["name"] in ("torch", "numpy")
            )
            and {"name": owner_module, "reference": owner_ref} in controller_end["imports"]
            and {"name": "__main__", "reference": child_ref} in end["imports"],
            "fresh actual supplier import origins",
        )
        require(child["process_id"] not in seen, "fresh process identity reused within serial case set")
        seen.add(child["process_id"])
        validate_observation = (
            validate_fault_observation if fault else validate_indexed_observation if indexed else validate_cuda_fresh_observation
        )
        validate_observation(observation, tag, child, end, physical, root, environment, job["seed"])
        if not processes:
            processes.append(item["producer_process"])
        require(item["producer_process"] == processes[0], "fresh cases require one controller")
        processes.append(wrapper["child_start"])
        intervals.append((launch_ns, wrapper["wait_end_ns"]))
        payloads.append(item["payload"])
    if tags != set(groups[group]):
        reasons.append("fresh complete paired case set missing")
    intervals.sort()
    require(all(left[1] < right[0] for left, right in zip(intervals, intervals[1:])), "overlapping fresh serial child cases")
    return dict(
        schema="bac-hardware-case-validator-receipt-v1",
        validator_id=validator_id,
        validator=entry["validator"],
        dependencies=entry["dependencies"],
        spec=spec_ref,
        job_id=job["id"],
        obligation_id=obligation["id"],
        contract=obligation["contract"],
        witness_schema=contract["witness_schema"],
        evidence_class=obligation["evidence_class"],
        cases=obligation["required_cases"],
        evidence=evidence,
        payloads=payloads,
        producer_processes=processes,
        related_attempts=[],
        validation_process=identity,
        start=started,
        end=utc(),
        verdict="unsatisfied" if reasons else "satisfied",
        reasons=reasons,
    )


def common_validation(
    obligation, contract, evidence, entry, result, by_ref, spec_ref, job, validation_identity, validation_start, outcome_reasons
):
    require(obligation["kind"] in COMMON, "unknown built-in common validator kind")
    require(load(contract["witness_schema"]) == {"schema": "bac-hardware-common-observation-v1"}, "common witness schema declaration")
    require(
        obligation["contract"] in entry["contracts"] and contract["witness_schema"] in entry["witness_schemas"],
        "common contract/schema not authorized",
    )
    require(
        obligation["validator"] == entry["validator"]
        and obligation["evidence_class"] in entry["evidence_classes"]
        and obligation["minimum_devices"] == 0,
        "common validator binding/class",
    )
    require(len(evidence) == len(obligation["required_cases"]), "common evidence case inventory")
    outcomes_by_case = {o["case_id"]: o for o in result["outcomes"]}
    payloads = []
    producers = []
    for reference in evidence:
        item = load(reference, "obligation-evidence")
        require(item["case_id"] in outcomes_by_case, "common outcome absent")
        outcome = outcomes_by_case[item["case_id"]]
        payload = load(item["payload"])
        exact(payload, "schema kind case_id reports processes source_witnesses", "common payload")
        require(
            payload["schema"] == "bac-hardware-common-observation-v1"
            and payload["kind"] == obligation["kind"]
            and payload["case_id"] == item["case_id"],
            "common payload binding",
        )
        same_set(payload["reports"], outcome["evidence"], "common payload reports")
        same_set(payload["processes"], result["process_records"], "common payload processes")
        same_set(payload["source_witnesses"], result["source_witnesses"], "common payload source witnesses")
        report_producers = {key(load(r)["process"]) for r in payload["reports"]}
        require(key(item["producer_process"]) in report_producers, "common producer did not execute case reports")
        require(all(by_ref[key(load(r)["process"])]["phase"] == "start" for r in payload["reports"]), "common report lifecycle")
        require(not item["related_attempts"], "common unrelated attempt")
        payloads.append(item["payload"])
        if item["producer_process"] not in producers:
            producers.append(item["producer_process"])
    verdict = "unsatisfied" if outcome_reasons or result["exit_code"] != 0 or result["signal"] != 0 else "satisfied"
    reasons = list(outcome_reasons)
    if result["exit_code"] != 0 or result["signal"] != 0:
        reasons.append("execution did not complete with ordinary zero exit")
    return {
        "schema": "bac-hardware-case-validator-receipt-v1",
        "validator_id": "p4-common-v1",
        "validator": entry["validator"],
        "dependencies": entry["dependencies"],
        "spec": spec_ref,
        "job_id": job["id"],
        "obligation_id": obligation["id"],
        "contract": obligation["contract"],
        "witness_schema": contract["witness_schema"],
        "evidence_class": obligation["evidence_class"],
        "cases": obligation["required_cases"],
        "evidence": evidence,
        "payloads": payloads,
        "producer_processes": producers,
        "related_attempts": [],
        "validation_process": validation_identity,
        "start": validation_start,
        "end": utc(),
        "verdict": verdict,
        "reasons": reasons,
    }


@evidence_errors
def private_leaves(value):
    """Explicit transport edges only: no path-shaped dictionary discovery."""
    schema = value.get("schema", "")
    fields = {
        "bac-hardware-owner-launch-v1": "spec command owner_contract parent_process source_witness",
        "bac-hardware-owner-claim-v1": "launch",
        "bac-hardware-owner-sampler-observation-v1": "policy launch",
        "bac-hardware-owner-sampler-emission-v1": "policy launch sampler raw process",
        "bac-hardware-strict-child-receipt-v1": "spec validator contract witness_schema",
    }
    refs = [value[name] for name in fields.get(schema, "").split()]
    if schema == "bac-hardware-process-observation-v2":
        context = value["context"]
        refs += [context[name] for name in ("spec", "command", "trusted_grant")]
        refs += [r["reference"] for r in context["required_imports"]]
        refs += [r for name in ("parent_start", "replacement_start", "lifecycle", "policy", "runtime") for r in context[name]]
        refs += value["owner_claim"] + value["sampler"]
    if schema == "bac-hardware-owner-launch-v1":
        refs += value["sampler_policy"] + [r["reference"] for r in value["inherited_imports"]]
    if schema == "bac-hardware-owner-sampler-observation-v1":
        refs += [row[name] for row in value["commands"] for name in ("stdout", "stderr")]
    if schema == "bac-hardware-strict-child-receipt-v1":
        refs += value["validator_dependencies"] + value["documents"]
        refs += [r for name in ("evidence", "payloads", "producer_processes", "related_attempts") for r in value["result"][name]]
    for reference in refs:
        read_bytes(reference)


@evidence_errors
def strict_subject(spec_ref, job_id, obligation_id, *, nested=False):
    """Collect the finite public consumed graph, never private P5 implementation."""
    documents = {}

    def take(reference, kind=None):
        protocol.validate_record("reference", reference)
        prior = documents.get(reference["path"])
        require(prior is None or prior["reference"] == reference, "strict conflicting document reference")
        content = read_bytes(reference)
        value = decode(content)
        if kind:
            protocol.validate_record(kind, value)
        private_leaves(value)
        documents[reference["path"]] = {"reference": reference, "content": content}
        return value

    spec = take(spec_ref, "spec")
    jobs = [job for job in spec["jobs"] if job["id"] == job_id]
    require(len(jobs) == 1, "strict unknown job")
    job = jobs[0]
    if nested:
        require(len(spec["jobs"]) == 1 and all(o["kind"] != "phase-pair" for o in job["obligations"]), "nested phase pair")
    selected = [o for o in job["obligations"] if o["id"] == obligation_id]
    require(len(selected) == 1, "strict unknown obligation")
    obligation = selected[0]
    contract = take(obligation["contract"], "case-contract")
    take(contract["witness_schema"])
    take(spec["candidate"], "candidate")

    def process(reference):
        row = take(reference, "process")
        raw = take(row["debug"]["provenance"])
        take(row["source_witness"], "source-witness")
        for claim in raw["owner_claim"]:
            take(claim)
        for sampler in raw["sampler"]:
            take(sampler)
        return row

    def owner(payload):
        process(payload["parent_start"])
        launch = take(payload["owner_launch"])
        take(launch["source_witness"], "source-witness")
        for reference in launch["sampler_policy"]:
            take(reference)
        for name in ("process_start", "process_end"):
            process(payload["acknowledgement"][name])

    if obligation["kind"] in STRICT and obligation["evidence_class"] in ("cpu", "cpu-standin"):
        completion = take(ref(Path(job["output"]) / "completion.json"), "job-evidence")
        result = take(ref(Path(job["output"]) / "result.json"), "job-result")
        if result["disposition"] == "successful":
            for case in obligation["required_cases"]:
                outcomes = [row for row in completion["outcomes"] if row["case_id"] == case]
                require(len(outcomes) == 1, "strict selected outcome")
                for report in outcomes[0]["evidence"]:
                    take(report)
            evidence = [take(r, "obligation-evidence") for r in completion["obligation_records"]]
            selected_evidence = [row for row in evidence if row["obligation_id"] == obligation_id]
            for item in selected_evidence:
                payload = take(item["payload"])
                if obligation["kind"] == "phase-pair":
                    require(not nested, "nested phase pair")
                    for subject in payload["subjects"]:
                        receipt = take(subject["strict_receipt"])
                        inner = strict_subject(subject["spec"], subject["job_id"], receipt["obligation_id"], nested=True)
                        same_set(receipt["documents"], [r["reference"] for r in inner["documents"]], "phase receipt consumed documents")
                        for row in inner["documents"]:
                            take(row["reference"])
                    continue
                for reference in completion["process_records"]:
                    process(reference)
                family = "strict-child-producer" if payload.get("schema") == "bac-hardware-producer-result-v1" else "strict-child-core"
                for candidate in job["obligations"]:
                    if candidate["kind"] == family and item["case_id"] in candidate["required_cases"]:
                        take(candidate["contract"], "case-contract")
                owner(payload)
                acknowledgement = payload["acknowledgement"]
                if family == "strict-child-producer":
                    outcome = take(acknowledgement["outcome"])
                    take(outcome["preflight"])
                    take(payload["parent_baseline"])
                else:
                    child = take(acknowledgement["result"])
                    for reference in child.get("forks", []):
                        observation = take(reference)
                        owner(observation)
                        terminal = take(observation["acknowledgement"]["result"])
                        for returned in terminal["recorder_returns"]:
                            emission = take(returned["emission"])
                            take(emission["sampler"])
    for row in documents.values():
        read_bytes(row["reference"])
    return {
        "schema": "bac-hardware-strict-validation-subject-v1",
        "spec": spec_ref,
        "job_id": job_id,
        "obligation_id": obligation_id,
        "documents": list(documents.values()),
    }


def phase_common(spec_ref, job_id, *, capture_custody_ref=None):
    initial_rows = initial(spec_ref["path"], job_id)
    actual, spec, job, tools, candidate, freeze, grant, dependencies, capture_ref, capture_files = initial_rows
    capture_allocation = load(grant["allocation_grant"])
    capture_state = capture_footprint(actual, capture_allocation)
    require(
        actual == spec_ref and len(spec["jobs"]) == 1 and all(o["kind"] != "phase-pair" for o in job["obligations"]), "phase common spec"
    )
    output = Path(job["output"])
    result_ref, completion_ref, command_ref = (ref(output / name) for name in ("result.json", "completion.json", "command.json"))
    result, completion, command = load(result_ref, "job-result"), load(completion_ref, "job-evidence"), load(command_ref, "command")
    for value in (result, completion, command):
        bound(value, actual, spec, job)
    require(
        result["disposition"] == "successful"
        and result["command"] == completion["command"] == command_ref
        and command["runner"] == tools["runner"],
        "phase common terminal",
    )
    for field in ("argv", "cwd", "environment", "seed"):
        require(command[field] == job[field], "phase common command")
    for field in ("collected_ids", "outcomes", "process_records", "obligation_records", "source_witnesses"):
        require(completion[field] == result[field], "phase common copied arrays")
    _inventory_exact(result["inventory"], output, {str(output / "result.json")})
    launch, waited = parent_observations(result, actual, spec, job, command_ref)
    by_ref, raws, runtime, _policy_record, _starts = processes(
        result, actual, spec, job, command_ref, candidate, freeze, grant, dependencies
    )
    controllers = [p for p in by_ref.values() if p["role"] == "controller" and p["phase"] == "start"]
    require(len(controllers) == 1 and controllers[0]["identity"] == launch["identity"], "phase controller launch")
    require(launch["identity"]["ppid"] == runtime["runner_identity"]["pid"], "phase runner ancestry")
    for process in by_ref.values():
        require(
            all(process["identity"][field] == runtime["runner_identity"][field] for field in ("host", "boot_id"))
            and waited["start_monotonic_ns"] <= process["monotonic_ns"] <= waited["end_monotonic_ns"],
            "phase process lifetime",
        )
    owner_completion(completion, result, by_ref, raws, spec, job, candidate, dependencies)
    collections(result, job, by_ref)
    require(not outcomes(result, job, by_ref), "phase required reports incomplete")
    start_ref, seal_ref = ref(output.parent / "start.json"), ref(output.parent / "seal.json")
    start, seal = load(start_ref, "attempt-start"), load(seal_ref, "attempt-seal")
    for row in (start, seal):
        bound(row, actual, spec)
    require(
        seal["start"] == start_ref
        and seal["job_results"] == [result_ref]
        and seal["disposition"] == "successful"
        and seal["source_freeze"] == start["source_freeze"] == spec["source_freeze"]
        and start["at"] <= command["at"] <= result["start"] <= result["end"]["value"] <= seal["at"],
        "phase attempt seal",
    )
    source_check(start["source_witness"], spec["candidate"], candidate, spec["source_freeze"], freeze, grant, runtime["runner_identity"])
    sealed_capture = sealed_capture_references(capture_custody_ref, spec_ref, spec, candidate, dependencies, capture_ref)
    _inventory_exact(seal["inventory"], output.parent, {str(output.parent / "seal.json")}, external=sealed_capture)
    require(capture_ref in seal["inventory"] and runtime["runner_source_start"] in seal["inventory"], "phase runner sealed sources")
    sources = [
        source_check(r, spec["candidate"], candidate, spec["source_freeze"], freeze, grant, runtime["runner_identity"])
        for r in seal["inventory"]
        if Path(r["path"]).parent == output.parent and re.fullmatch(r"source-[0-9]{4}\.json", Path(r["path"]).name)
    ]
    require(
        sources and min(row["at"] for row in sources) <= result["start"] and max(row["at"] for row in sources) >= result["end"]["value"],
        "phase runner pre/post sources",
    )
    for reference in [capture_ref, *capture_files, *result["inventory"], actual]:
        read_bytes(reference)
    same_capture_namespace(capture_state, capture_footprint(actual, capture_allocation))


def strict_validation(obligation, contract, entry, spec_ref, job, validation_identity, validation_start):
    require(
        obligation["contract"] in entry["contracts"]
        and contract["witness_schema"] in entry["witness_schemas"]
        and obligation["validator"] == entry["validator"]
        and obligation["evidence_class"] in entry["evidence_classes"],
        "strict inventory binding",
    )
    expected = ref(Path(__file__).with_name("verify_bac_hardware_children_v1.py"))
    require(
        expected == entry["validator"]
        and expected["sha256"] == P5_SHA256
        and entry["dependencies"] == [ref(protocol.__file__)]
        and entry["dependencies"][0]["sha256"] == PROTOCOL_SHA256,
        "strict literal source pins",
    )
    import verify_bac_hardware_children_v1

    require(ref(verify_bac_hardware_children_v1.__file__) == expected, "strict imported source mismatch")
    subject = strict_subject(spec_ref, job["id"], obligation["id"])
    checked = verify_bac_hardware_children_v1.validate_child_obligation(subject)
    exact(checked, "schema obligation_id verdict reasons cases evidence payloads producer_processes related_attempts", "strict result")
    require(
        checked["schema"] == "bac-hardware-strict-validation-result-v1"
        and checked["obligation_id"] == obligation["id"]
        and checked["verdict"] in ("satisfied", "unsatisfied", "unrun"),
        "strict result binding",
    )
    if checked["verdict"] == "satisfied" and obligation["kind"] == "phase-pair":
        for reference in checked["evidence"]:
            wrapper = load(load(reference, "obligation-evidence")["payload"])
            for inner in wrapper["subjects"]:
                phase_common(inner["spec"], inner["job_id"])
    for row in subject["documents"]:
        value = decode(read_bytes(row["reference"]))
        if value.get("schema") == protocol.SCHEMA:
            protocol.validate_record(value["kind"], value)
        private_leaves(value)
    require(ref(verify_bac_hardware_children_v1.__file__) == expected, "strict source changed")
    return {
        "schema": "bac-hardware-case-validator-receipt-v1",
        "validator_id": "p5-strict-v1",
        "validator": expected,
        "dependencies": entry["dependencies"],
        "spec": spec_ref,
        "job_id": job["id"],
        "obligation_id": obligation["id"],
        "contract": obligation["contract"],
        "witness_schema": contract["witness_schema"],
        "evidence_class": obligation["evidence_class"],
        **{k: checked[k] for k in ("verdict", "reasons", "cases", "evidence", "payloads", "producer_processes", "related_attempts")},
        "validation_process": validation_identity,
        "start": validation_start,
        "end": utc(),
    }


def components(spec_ref, job, observed, obligations, validator_receipts):
    common = [o for o in obligations if next(j for j in job["obligations"] if j["id"] == o["id"])["kind"] in COMMON]
    strict_kinds = {"strict-child-core", "strict-child-producer", "rng-custody", "fork-three-trials", "phase-pair"}
    strict = [o for o in obligations if next(j for j in job["obligations"] if j["id"] == o["id"])["kind"] in strict_kinds]

    def state(rows):
        return (
            "satisfied"
            if rows and all(r["disposition"] == "satisfied" for r in rows)
            else "unsatisfied" if any(r["disposition"] == "unsatisfied" for r in rows) else "unrun"
        )

    hardware = [o for o in obligations if next(j for j in job["obligations"] if j["id"] == o["id"])["evidence_class"] == "real-cuda"]
    complete = all(o["disposition"] == "satisfied" for o in obligations) and observed == "successful"
    reason = (
        []
        if complete
        else [
            (
                "aggregate obligation gate incomplete; common source/process custody independently satisfied"
                if state(common) == "satisfied"
                else "common or required case obligations incomplete"
            )
        ]
    )
    return {
        "schema": "bac-hardware-component-classification-v1",
        "spec": spec_ref,
        "job_id": job["id"],
        "common_custody": state(common),
        "strict_custody": state(strict) if strict else "not-required",
        "test_outcome": observed,
        "hardware": state(hardware) if hardware else "unrun",
        "overall": "satisfied" if complete else "incomplete",
        "reasons": reason,
        "validator_receipts": validator_receipts,
    }


@evidence_errors
def verify(spec_path, job_id, destination, *, capture_custody_ref=None):
    """Verify one exact root-authorized attempt; exclusive immutable receipt.

    Invalid evidence raises ValueError. Well-formed observed failures retain their
    terminal classification. Missing case validators never produce satisfaction.
    """
    require(type(spec_path) is str and type(job_id) is str and type(destination) is str, "string API arguments required")
    # Reject destination aliases before any artifact can be created.
    fds = _safe_parent(destination)
    for descriptor in reversed(fds):
        os.close(descriptor)
    require(not os.path.lexists(destination), "receipt destination exists")
    validation_start, validation_identity = utc(), identity()
    spec_ref, spec, job, tools, candidate, freeze, grant, dependencies, capture_ref, capture_files = initial(spec_path, job_id)
    capture_observation_start = utc()
    capture_allocation = load(grant["allocation_grant"])
    capture_state = capture_footprint(spec_ref, capture_allocation)
    accepted_validator = validator_inventory(job, tools)
    output = Path(job["output"])
    require(
        not Path(destination).is_relative_to(Path(spec["output_root"]))
        and not Path(destination).is_relative_to(Path(spec["authorized_root"]))
        and not Path(destination).is_relative_to(Path(spec_ref["path"]).parent),
        "receipt inside sealed attempt/source/capture",
    )
    result_ref = ref(output / "result.json")
    result = load(result_ref, "job-result")
    bound(result, spec_ref, spec, job)
    command_ref = ref(output / "command.json")
    command = load(command_ref, "command")
    bound(command, spec_ref, spec, job)
    require(result["command"] == command_ref and command["runner"] == tools["runner"], "command/runner reference")
    for field in ("argv", "cwd", "environment", "seed"):
        require(command[field] == job[field], "exact command " + field)
    require(result["log"] == ref(output / "stdout.log"), "log binding")
    start_ref = ref(output.parent / "start.json")
    start = load(start_ref, "attempt-start")
    bound(start, spec_ref, spec)
    require(start["source_freeze"] == spec["source_freeze"], "attempt freeze")
    seal_ref = ref(output.parent / "seal.json")
    seal = load(seal_ref, "attempt-seal")
    bound(seal, spec_ref, spec)
    require(
        seal["start"] == start_ref and seal["source_freeze"] == spec["source_freeze"] and result_ref in seal["job_results"], "seal binding"
    )
    require(seal["at"] >= start["at"] and command["at"] >= start["at"] and result["start"] >= command["at"], "attempt chronology")
    if result["end"]["state"] == "measured":
        require(seal["at"] >= result["end"]["value"], "seal before completion")
    _inventory_exact(result["inventory"], output, {str(output / "result.json")})
    require(capture_ref in seal["inventory"], "sealed capture terminal missing")
    sealed_capture = sealed_capture_references(capture_custody_ref, spec_ref, spec, candidate, dependencies, capture_ref)
    _inventory_exact(seal["inventory"], output.parent, {str(output.parent / "seal.json")}, external=sealed_capture)
    expected_results = [str(Path(j["output"]) / "result.json") for j in spec["jobs"]]
    same_set([r["path"] for r in seal["job_results"]], expected_results, "sealed jobs")
    statuses = []
    for sealed_result_ref in seal["job_results"]:
        sealed_result = load(sealed_result_ref, "job-result")
        bound(sealed_result, spec_ref, spec)
        require(
            sealed_result_ref["path"]
            == str(Path(next(j for j in spec["jobs"] if j["id"] == sealed_result["job_id"])["output"]) / "result.json"),
            "sealed result job binding",
        )
        statuses.append(sealed_result["disposition"])
    precedence = ("interrupted", "completed-failed", "completed-unverified", "refused", "unrun", "successful")
    require(seal["disposition"] == next(status for status in precedence if status in statuses), "seal disposition mismatch")
    source_check(start["source_witness"], spec["candidate"], candidate, spec["source_freeze"], freeze, grant)
    source_rows = [source_check(r, spec["candidate"], candidate, spec["source_freeze"], freeze, grant) for r in result["source_witnesses"]]
    require(source_rows or result["disposition"] in ("refused", "unrun"), "missing source witnesses")
    reasons = []
    by_ref = {}
    never_run = result["disposition"] in ("refused", "unrun")
    generic_complete = False
    if not never_run:
        try:
            launch, waited = parent_observations(result, spec_ref, spec, job, command_ref)
            if not (output / "completion.json").exists():
                raise IncompleteEvidenceError("missing process completion envelope")
            completion_ref = ref(output / "completion.json")
            completion = load(completion_ref, "job-evidence")
            for field in (
                "attempt_id",
                "job_id",
                "spec",
                "command",
                "collected_ids",
                "outcomes",
                "process_records",
                "obligation_records",
                "source_witnesses",
            ):
                require(completion[field] == result[field], "completion/result " + field)
            by_ref, _raws, runtime, _policy_record, _starts = processes(
                result, spec_ref, spec, job, command_ref, candidate, freeze, grant, dependencies
            )
            controllers = [row for row in by_ref.values() if row["role"] == "controller" and row["phase"] == "start"]
            require(len(controllers) == 1 and controllers[0]["identity"] == launch["identity"], "parent launch/controller identity")
            require(launch["identity"]["ppid"] == runtime["runner_identity"]["pid"], "launch/runtime parent")
            for process in by_ref.values():
                require(
                    all(process["identity"][field] == runtime["runner_identity"][field] for field in ("host", "boot_id"))
                    and waited["start_monotonic_ns"] <= process["monotonic_ns"] <= waited["end_monotonic_ns"],
                    "process monotonic lifetime outside parent wait interval",
                )
                require(
                    process["intra_op"]["provenance"] in completion["inventory"], "completion inventory missing process raw observation"
                )
            attempt_source = load(start["source_witness"], "source-witness")
            require(attempt_source["process_identity"] == runtime["runner_identity"], "attempt/runner source identity")
            runner_sources = [
                source_check(r, spec["candidate"], candidate, spec["source_freeze"], freeze, grant, runtime["runner_identity"])
                for r in seal["inventory"]
                if Path(r["path"]).parent == output.parent and re.fullmatch(r"source-[0-9]{4}\.json", Path(r["path"]).name)
            ]
            require(runtime["runner_source_start"] in seal["inventory"], "runner start source not sealed")
            require(
                runner_sources
                and min(row["at"] for row in runner_sources) <= result["start"]
                and max(row["at"] for row in runner_sources) >= result["end"]["value"],
                "runner pre/post source observations",
            )
            owner_completion(completion, result, by_ref, _raws, spec, job, candidate, dependencies)
            collections(result, job, by_ref)
            reasons += outcomes(result, job, by_ref)
            generic_complete = True
        except IncompleteEvidenceError as exc:
            reasons.append(str(exc))
    elif result["end"]["state"] == "unavailable":
        reasons.append("absolute finish and duration unavailable: " + result["end"]["reason"])
    observed = result["disposition"]
    if observed == "successful" and reasons:
        observed = "completed-unverified"
    if observed != "successful":
        reasons.append(result["reason"])
    obligations = []
    validation_receipts = []
    serial_owner_windows = []
    for obligation in job["obligations"]:
        contract = load(obligation["contract"], "case-contract")
        for left, right in (
            ("obligation_kind", "kind"),
            ("required_cases", "required_cases"),
            ("validator", "validator"),
            ("evidence_class", "evidence_class"),
            ("minimum_devices", "minimum_devices"),
        ):
            require(contract[left] == obligation[right], "case contract binding")
        if obligation["kind"] in COMMON:
            require(contract["roles"] == job["roles"], "case contract roles")
        else:
            require(all(role in job["roles"] for role in contract["roles"]), "case contract role subset")
        evidence = []
        for reference in result["obligation_records"]:
            item = load(reference, "obligation-evidence")
            bound(item, spec_ref, spec, job)
            require(item["obligation_id"] in {o["id"] for o in job["obligations"]}, "unknown obligation evidence")
            if item["obligation_id"] != obligation["id"]:
                continue
            for left, right in (
                ("obligation_kind", "kind"),
                ("contract", "contract"),
                ("validator", "validator"),
                ("evidence_class", "evidence_class"),
            ):
                require(item[left] == obligation[right], "obligation evidence binding")
            require(item["case_id"] in obligation["required_cases"], "obligation case")
            if generic_complete:
                require(
                    key(item["producer_process"]) in by_ref and by_ref[key(item["producer_process"])]["phase"] == "start",
                    "obligation producer missing",
                )
            evidence.append(reference)
        unique([load(r)["case_id"] for r in evidence], "obligation cases")
        disposition = {
            "id": obligation["id"],
            "disposition": "unrun" if not evidence else "unsatisfied",
            "reason": "required accepted case validator is unimplemented or lacks evidence",
            "contract": obligation["contract"],
            "validator": obligation["validator"],
            "evidence": evidence,
            "validator_receipt": [],
        }
        if accepted_validator and "p4-common-v1" in accepted_validator and generic_complete and obligation["kind"] in COMMON and evidence:
            validated = common_validation(
                obligation,
                contract,
                evidence,
                accepted_validator["p4-common-v1"],
                result,
                by_ref,
                spec_ref,
                job,
                validation_identity,
                validation_start,
                reasons,
            )
            validation_receipts.append((disposition, validated))
            disposition["disposition"] = validated["verdict"]
            disposition["reason"] = "" if validated["verdict"] == "satisfied" else "; ".join(validated["reasons"])
        if (
            accepted_validator
            and obligation["kind"] in CUDA_OWNER_DUTIES
            and CUDA_OWNER_DUTIES[obligation["kind"]][0] in accepted_validator
            and generic_complete
            and evidence
        ):
            validated = cuda_switch_validation(
                obligation,
                contract,
                evidence,
                accepted_validator[CUDA_OWNER_DUTIES[obligation["kind"]][0]],
                result,
                by_ref,
                spec_ref,
                job,
                validation_identity,
                validation_start,
                reasons,
                dependencies,
            )
            serial_owner_windows.extend(load(payload)["window"] for payload in validated["payloads"])
            validation_receipts.append((disposition, validated))
            disposition["disposition"] = validated["verdict"]
            disposition["reason"] = "; ".join(validated["reasons"])
        paired_validator = {
            "cuda-fresh-initialization": "p4-cuda-fresh-v1",
            "cuda-nondefault-rng": "p4-cuda-nondefault-rng-v1",
            "cuda-injected-failures": "p4-cuda-injected-failures-v1",
        }.get(obligation["kind"])
        if accepted_validator and paired_validator in accepted_validator and generic_complete and evidence:
            validated = cuda_fresh_validation(obligation, contract, evidence, accepted_validator[paired_validator],
                                              result, by_ref, spec_ref, job, validation_identity, validation_start, reasons, dependencies)
            validation_receipts.append((disposition, validated))
            disposition["disposition"] = validated["verdict"]
            disposition["reason"] = "; ".join(validated["reasons"])
        if (
            accepted_validator
            and "p5-strict-v1" in accepted_validator
            and obligation["kind"] in STRICT
            and (evidence or observed != "successful")
            and (generic_complete or never_run or result["disposition"] != "successful")
        ):
            validated = strict_validation(
                obligation, contract, accepted_validator["p5-strict-v1"], spec_ref, job, validation_identity, validation_start
            )
            require(validated["verdict"] != "satisfied" or (generic_complete and observed == "successful"), "strict without common custody")
            validation_receipts.append((disposition, validated))
            disposition["disposition"] = validated["verdict"]
            disposition["reason"] = "; ".join(validated["reasons"])
        obligations.append(disposition)
    check_serial_owner_windows(serial_owner_windows)
    load(spec_ref, "spec")
    load(spec["candidate"], "candidate")
    load(spec["dependencies"], "environment")
    for reference in [capture_ref, *capture_files, *result["inventory"], seal_ref]:
        read_bytes(reference)
    capture_final = capture_footprint(spec_ref, capture_allocation)
    same_capture_namespace(capture_state, capture_final)
    capture_observation_end = utc()
    assets = destination + ".components"
    parent_fds = _safe_parent(assets)
    try:
        os.mkdir(Path(assets).name, 0o700, dir_fd=parent_fds[-1])
    except OSError as exc:
        raise ValueError("component destination occupied or unsafe") from exc
    finally:
        for fd in reversed(parent_fds):
            os.close(fd)
    footprint_ref = publish(
        str(Path(assets) / ".capture-footprint.json"),
        {
            "schema": "bac-hardware-capture-footprint-v1",
            "spec": spec_ref,
            "allocation": grant["allocation_grant"],
            "validation_process": validation_identity,
            "start": capture_observation_start,
            "end": capture_observation_end,
            "initial": capture_state,
            "final": capture_final,
            "producer_prepublication": {
                "state": "unavailable",
                "value": None,
                "reason": "P1 does not record its prepublication allocation/projection; these are retained verification cuts only",
            },
        },
    )
    retained_receipts = []
    for disposition, validated in validation_receipts:
        retained = publish(str(Path(assets) / (disposition["id"] + ".json")), validated)
        retained_receipts.append(retained)
        if disposition["disposition"] == "satisfied":
            disposition["validator_receipt"] = [retained]
    component = components(spec_ref, job, observed, obligations, retained_receipts)
    component_ref = publish(str(Path(assets) / "classification.json"), component)
    reasons += component["reasons"]
    receipt = record_receipt(
        spec,
        job,
        spec_ref,
        tools["verifier"],
        result_ref,
        component,
        obligations,
        reasons,
        [
            spec_ref,
            result_ref,
            command_ref,
            start_ref,
            seal_ref,
            capture_ref,
            *capture_files,
            *([capture_custody_ref] if capture_custody_ref is not None else []),
            footprint_ref,
            component_ref,
            *retained_receipts,
        ],
    )
    protocol.validate_record("receipt", receipt)
    publish(destination, receipt)
    return receipt


def record_receipt(spec, job, spec_ref, verifier_ref, result_ref, component, obligations, reasons, inventory):
    complete = component["overall"] == "satisfied"
    hardware = component["hardware"]
    if hardware == "satisfied" and not complete:
        hardware = "unsatisfied"
    return {
        "schema": protocol.SCHEMA,
        "kind": "receipt",
        "attempt_id": spec["attempt_id"],
        "job_id": job["id"],
        "spec": spec_ref,
        "verifier": verifier_ref,
        "at": utc(),
        "result": result_ref,
        "custody": "satisfied" if complete else "unsatisfied",
        "test_outcome": component["test_outcome"],
        "hardware": hardware,
        "obligations": obligations,
        "reasons": [r for r in reasons if r],
        "inventory": inventory,
    }
