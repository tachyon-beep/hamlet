"""BAC hardware P2 orchestration with root-adopted, closed v1 transport.

No application, Torch, CUDA, historical tool or plugin imports. Structured
completion is orchestration evidence; independent P3/P4/P5 qualification remains
mandatory. Root must authorize the exact spec/grants and maintain their barriers.
"""

import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import socket
import stat
import subprocess
import threading
import time
from contextlib import AbstractContextManager
from pathlib import Path

import bac_hardware_protocol_v1 as protocol
from bac_hardware_protocol_v1 import file_reference, validate_record, validate_spec

NATIVE_SCHEMA = "bac-hardware-discovery-linux-v2"
WSL_SCHEMA = "bac-hardware-discovery-wsl2-v1"
WSL_LIMIT_REASON = "WSL2 guest root has no cgroup controller limit"
WSL_CURRENT_REASON = "WSL2 guest root has no memory.current"
RESOURCE_KEYS = ("cpu_slots", "ram_bytes", "scratch_bytes", "scratch_inodes")
GIT_ENVIRONMENT = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
PROTOCOL_SHA256 = "56c08687347b1981ba658f4bce08c578ddc62fda7cb91da3fda06eeace90a2d0"
CAPTURE_SHA256 = "eb0566a542888bbb75f79b8750edae0ad2dc69eff3d02e24c6e3e0159afb64a4"
CAPTURE_BYTES = 79033
# Root-approved invocation bytes are data for matching observed argv, never executed here.
CAPTURE_BOOTSTRAP = (
    'import hashlib, importlib.util, sys\n'
    'from pathlib import Path\n'
    'if len(sys.argv) != 6:\n'
    '    raise ValueError("exact capture invocation arguments required")\n'
    'candidate, request, destination, capture_path, protocol_path = map(Path, sys.argv[1:])\n'
    'for path, digest in ((protocol_path, "56c08687347b1981ba658f4bce08c578ddc62fda7cb91da3fda06eeace90a2d0"), '
    '(capture_path, "eb0566a542888bbb75f79b8750edae0ad2dc69eff3d02e24c6e3e0159afb64a4")):\n'
    '    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:\n'
    '        raise ValueError("capture invocation source mismatch")\n'
    'for name, path in (("bac_hardware_protocol_v1", protocol_path), ("bac_hardware_capture_invocation", capture_path)):\n'
    '    spec = importlib.util.spec_from_file_location(name, path)\n'
    '    if spec is None or spec.loader is None:\n'
    '        raise ValueError("capture invocation module unavailable")\n'
    '    module = importlib.util.module_from_spec(spec)\n'
    '    sys.modules[name] = module\n'
    '    spec.loader.exec_module(module)\n'
    'result = sys.modules["bac_hardware_capture_invocation"].capture(candidate, request, destination)\n'
    'if type(result) is not dict or result.get("disposition") != "admitted":\n'
    '    raise SystemExit(1)\n'
)
CAPTURE_SIBLINGS = ("start.json", "source-before.json", "source-after.json", "source-before-git.json", "source-after-git.json")


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _directory(path):
    """Walk the live namespace through no-follow directory descriptors."""
    raw = str(path)
    _require(raw.startswith("/") and all(p not in ("", ".", "..") for p in raw[1:].split("/")), "unsafe directory path")
    current = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in raw[1:].split("/"):
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            os.close(current)
            current = child
        return current
    except BaseException:
        os.close(current)
        raise


def _same_directory(path, fd):
    live = _directory(path)
    try:
        old, new = os.fstat(fd), os.fstat(live)
        _require((old.st_dev, old.st_ino) == (new.st_dev, new.st_ino), "directory namespace replaced")
    finally:
        os.close(live)


def _create_below(base, fd, relative):
    """Exclusively create every component; siblings may share owned ancestors."""
    _same_directory(base, fd)
    current = os.dup(fd)
    try:
        for name in relative.parts:
            _require(name not in ("", ".", ".."), "unsafe relative directory")
            os.mkdir(name, mode=0o700, dir_fd=current)
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            os.close(current)
            current = child
        return current
    except BaseException:
        os.close(current)
        raise


class Attempt:
    """Own exclusively-created attempt roots and direct job directories.

    Failed reservation is deliberately retained. No cleanup deletes evidence.
    """

    def __init__(self, spec):
        self.fds = {}
        self.paths = {}
        self.logs = {}
        self.closed = False
        try:
            attempt_id = spec["attempt_id"]
            _require(type(attempt_id) is str and attempt_id not in ("", ".", "..") and "/" not in attempt_id, "unsafe attempt ID")
            planned = []
            for kind, root_key, job_key in (("output", "output_root", "output"), ("scratch", "scratch_root", "scratch")):
                base = Path(spec[root_key])
                attempt_path = base / attempt_id
                for job in spec["jobs"]:
                    path = Path(job[job_key])
                    _require(path.parent == attempt_path, "job directory must be a direct child of its attempt")
                    _require(path.name not in ("", ".", ".."), "unsafe job directory")
                    planned.append(path)
                root_fd = _directory(base)
                try:
                    fd = _create_below(base, root_fd, Path(attempt_id))
                finally:
                    os.close(root_fd)
                self.fds[kind] = fd
                self.paths[kind] = attempt_path
            _require(len(set(planned)) == len(planned), "overlapping job destinations")
            for job in spec["jobs"]:
                for kind in ("output", "scratch"):
                    path = Path(job[kind])
                    key = (kind, job["id"])
                    self.fds[key] = _create_below(self.paths[kind], self.fds[kind], Path(path.name))
                    self.paths[key] = path
                self.logs[job["id"]] = self.open_file(job["id"], "stdout.log")
        except BaseException:
            self.close()
            raise

    def check(self):
        for key, fd in self.fds.items():
            _same_directory(self.paths[key], fd)

    def open_file(self, job_id, name):
        _require("/" not in name and name not in ("", ".", ".."), "unsafe evidence name")
        self.check()
        return os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.fds[("output", job_id)])

    def write(self, job_id, name, value):
        fd = self.open_file(job_id, name)
        with os.fdopen(fd, "w") as output:
            json.dump(value, output, sort_keys=True, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())

    def write_attempt(self, name, value):
        self.check()
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.fds["output"])
        with os.fdopen(fd, "w") as output:
            json.dump(value, output, sort_keys=True, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        return file_reference(self.paths["output"] / name)

    def close(self):
        if not self.closed:
            for fd in list(self.logs.values()) + list(self.fds.values()):
                os.close(fd)
            self.closed = True


class HeldLeases(AbstractContextManager):
    def __init__(self, descriptors, root, root_fd, names):
        self.descriptors = descriptors
        self.root = root
        self.root_fd = os.dup(root_fd)
        self.names = names

    def check(self):
        _same_directory(self.root, self.root_fd)
        for descriptor, name in zip(self.descriptors, self.names):
            current = os.stat(name, dir_fd=self.root_fd, follow_symlinks=False)
            retained = os.fstat(descriptor)
            _require(
                stat.S_ISREG(current.st_mode) and (current.st_dev, current.st_ino) == (retained.st_dev, retained.st_ino),
                "held lease pathname replaced",
            )

    def close(self):
        for descriptor in reversed(self.descriptors):
            os.close(descriptor)
        self.descriptors.clear()
        if self.root_fd is not None:
            os.close(self.root_fd)
            self.root_fd = None

    def __exit__(self, *args):
        self.close()


class Leases:
    """Cooperating physical-parent/RNG/host timing leases in one owned namespace.

    The root authority must supply one shared namespace for the entire host and
    prohibit its mutation while admitted work is active. This is coordination,
    not isolation from noncooperating external GPU workloads.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.fd = _directory(self.root)

    def try_acquire(self, job):
        names = {"device:" + d["physical_parent_uuid"] for d in job["devices"]}
        names.update("domain:" + value for value in job["serialization_domains"])
        host_mode = fcntl.LOCK_EX if job["timing"] == "exclusive-host" else fcntl.LOCK_SH
        keys = [("host-timing", host_mode)] + [(key, fcntl.LOCK_EX) for key in sorted(names)]
        return self._acquire(keys)

    def try_allocation(self, allocation):
        mode = fcntl.LOCK_EX if allocation["partition_basis"] == "exclusive-pool" else fcntl.LOCK_SH
        return self._acquire(
            [
                ("pool:" + allocation["pool_id"], mode),
                ("allocation:" + allocation["pool_id"] + ":" + allocation["allocation_id"], fcntl.LOCK_EX),
            ]
        )

    def _acquire(self, keys):
        _same_directory(self.root, self.fd)
        descriptors = []
        names = []
        try:
            for key, mode in keys:
                name = hashlib.sha256(key.encode()).hexdigest() + ".lock"
                fd = os.open(name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=self.fd)
                descriptors.append(fd)
                names.append(name)
                _require(stat.S_ISREG(os.fstat(fd).st_mode), "lease must be a regular file")
                try:
                    fcntl.flock(fd, mode | fcntl.LOCK_NB)
                except BlockingIOError:
                    for item in reversed(descriptors):
                        os.close(item)
                    return None
                live = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
                opened = os.fstat(fd)
                _require((live.st_dev, live.st_ino) == (opened.st_dev, opened.st_ino), "lease replaced during acquisition")
            _same_directory(self.root, self.fd)
            return HeldLeases(descriptors, self.root, self.fd, names)
        except BaseException:
            for item in reversed(descriptors):
                os.close(item)
            raise

    def close(self):
        os.close(self.fd)


def check_resources(spec):
    """Check static reservations; active CPU/RAM sums are enforced by scheduling."""
    for key in RESOURCE_KEYS:
        _require(type(spec["budget"][key]) is int and spec["budget"][key] >= 0, "invalid admitted budget")
    _require(type(spec["job_concurrency"]) is int and spec["job_concurrency"] > 0, "invalid job concurrency")
    _require(len({j["id"] for j in spec["jobs"]}) == len(spec["jobs"]), "duplicate job ID")
    for job in spec["jobs"]:
        for key in RESOURCE_KEYS:
            value = job["budget"][key]
            _require(type(value) is int and 0 <= value <= spec["budget"][key], "job exceeds admitted " + key)
        required = sum((role["count"] + role["replacement_limit"]) * role["peak_cpu_slots"] for role in job["roles"])
        _require(job["budget"]["cpu_slots"] >= required > 0, "CPU reservation omits controller/worker/child/replacement overlap")
        for key in ("timeout_seconds", "termination_grace_seconds"):
            value = job[key]
            _require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "invalid " + key)
        _require(job["timeout_seconds"] > 0, "timeout must be positive")
        _require(job["argv"][0] == job["interpreter"], "interpreter mismatch")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            _require(job["environment"].get(key) == "1", "one-thread environment required")
    # Scratch survives completed jobs, so it cannot be released for the next job.
    for key in ("scratch_bytes", "scratch_inodes"):
        _require(
            sum(job["budget"][key] for job in spec["jobs"]) <= spec["budget"][key], "persistent " + key + " reservation exceeds admission"
        )


def _utc():
    import datetime

    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _terminate(process, grace):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(min(0.01, max(0, deadline - time.monotonic())))
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return process.wait()


def execute_jobs(spec, cancel_event=None, custody=None):
    """Run admitted mechanics, returning actual observations for transport sealing.

    This entry point does not authenticate admission and is not a qualification
    entry point. Only run() may eventually integrate the root-approved transport.
    """
    check_resources(spec)
    stop = cancel_event if cancel_event is not None else threading.Event()
    attempt = Attempt(spec)
    try:
        leases = Leases(Path(spec["lease_root"]))
    except BaseException:
        attempt.close()
        raise
    previous_handlers = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, lambda received, frame: stop.set())
    pending = list(spec["jobs"])
    active = []
    results = []
    try:
        if custody is not None:
            source = custody.source(attempt, pending, active)
            start_record = {
                "schema": "bac-hardware-v1",
                "kind": "attempt-start",
                "attempt_id": spec["attempt_id"],
                "spec": custody.spec_ref,
                "at": _utc(),
                "source_witness": source,
                "source_freeze": spec["source_freeze"],
                "retention": custody.freeze["retention"],
            }
            validate_record("attempt-start", start_record)
            start_ref = attempt.write_attempt("start.json", start_record)
            for job in pending:
                command = {
                    "schema": "bac-hardware-v1",
                    "kind": "command",
                    "attempt_id": spec["attempt_id"],
                    "job_id": job["id"],
                    "spec": custody.spec_ref,
                    "runner": custody.runner_ref,
                    "at": _utc(),
                    **{key: job[key] for key in ("argv", "environment", "cwd", "seed")},
                }
                validate_record("command", command)
                attempt.write(job["id"], "command.json", command)
                custody.commands[job["id"]] = file_reference(Path(job["output"]) / "command.json")
        while pending or active:
            now = time.monotonic()
            for state in list(active):
                job, process = state["job"], state["process"]
                state["held"].check()
                # Observe terminal status without reaping: retain the leader PID
                # until group cleanup so it cannot name a recycled process group.
                status = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                code = None if status is None else (status.si_status if status.si_code == os.CLD_EXITED else -status.si_status)
                reason = ""
                terminated = False
                if code is None and (stop.is_set() or now - state["started"] >= job["timeout_seconds"]):
                    reason = "runner interruption" if stop.is_set() else "job timeout"
                    code = _terminate(process, job["termination_grace_seconds"])
                    terminated = True
                if code is None:
                    continue
                if code < 0 and not reason:
                    reason = "command terminated by signal"
                # A completed leader does not mean its descendants released the
                # device. Reap the group before releasing any resource leases.
                if not terminated:
                    code = _terminate(process, job["termination_grace_seconds"])
                end_ns = time.monotonic_ns()
                # Never turn a real zero command exit into invented process evidence.
                disposition = "interrupted" if reason else ("completed-failed" if code else "completed-unverified")
                result = {
                    "job_id": job["id"],
                    "exit_code": code,
                    "signal": -code if code < 0 else 0,
                    "disposition": disposition,
                    "reason": reason or ("command failed" if code else "completion transport not integrated"),
                    "start": state["at"],
                    "end": _utc(),
                    "monotonic_start_ns": state["start_ns"],
                    "monotonic_end_ns": end_ns,
                    "process_records": [],
                    "command": file_reference(Path(job["output"]) / "command.json"),
                    "log": file_reference(Path(job["output"]) / "stdout.log"),
                }
                if custody is not None:
                    wait_record = {
                        "schema": "bac-hardware-runner-wait-v1",
                        "attempt_id": spec["attempt_id"],
                        "job_id": job["id"],
                        "spec": custody.spec_ref,
                        "command": custody.commands[job["id"]],
                        "launch": custody.launches[job["id"]],
                        "identity": custody.processes[job["id"]],
                        "exit_code": code,
                        "signal": result["signal"],
                        "interruption_reason": reason,
                        "start": result["start"],
                        "end": result["end"],
                        "start_monotonic_ns": result["monotonic_start_ns"],
                        "end_monotonic_ns": result["monotonic_end_ns"],
                    }
                    attempt.write(job["id"], "wait.json", wait_record)
                    result = custody.result(job, result, attempt)
                attempt.write(job["id"], "result.json", result)
                results.append(result)
                state["held"].check()
                state["held"].close()
                active.remove(state)
            for job in list(pending):
                if stop.is_set():
                    result = {
                        "job_id": job["id"],
                        "exit_code": None,
                        "signal": 0,
                        "disposition": "unrun",
                        "reason": "runner interrupted",
                        "process_records": [],
                    }
                    if custody is not None:
                        result = custody.result(job, result, attempt)
                    attempt.write(job["id"], "result.json", result)
                    results.append(result)
                    pending.remove(job)
                    continue
                if len(active) >= spec["job_concurrency"]:
                    continue
                if any(
                    sum(state["job"]["budget"][key] for state in active) + job["budget"][key] > spec["budget"][key]
                    for key in ("cpu_slots", "ram_bytes")
                ):
                    continue
                held = leases.try_acquire(job)
                if held is None:
                    continue
                try:
                    attempt.check()
                    command = {key: job[key] for key in ("argv", "environment", "cwd", "seed")}
                    command["at"] = _utc()
                    if custody is None:
                        attempt.write(job["id"], "command.json", command)
                    else:
                        source = custody.source(attempt, pending, active)
                        custody.prepare_identity(job, attempt, source)
                        custody.capture_boundary()
                    launch_at = _utc()
                    start_ns = time.monotonic_ns()
                    inherited = list(zip(held.descriptors, held.names))
                    if custody is not None:
                        inherited += list(zip(custody.allocation_lease.descriptors, custody.allocation_lease.names))
                    pass_fds = tuple(sorted(fd for fd, name in inherited))
                    process = subprocess.Popen(
                        job["argv"],
                        cwd=job["cwd"],
                        env=job["environment"],
                        stdin=subprocess.DEVNULL,
                        stdout=attempt.logs[job["id"]],
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        close_fds=True,
                        pass_fds=pass_fds,
                    )
                    active.append(
                        {"job": job, "process": process, "held": held, "start_ns": start_ns, "started": time.monotonic(), "at": launch_at}
                    )
                    pending.remove(job)
                    if custody is not None:
                        custody.processes[job["id"]] = _identity(process.pid)
                        affinity = custody.affinity(process.pid)
                        launch = {
                            "schema": "bac-hardware-runner-launch-v1",
                            "attempt_id": spec["attempt_id"],
                            "job_id": job["id"],
                            "spec": custody.spec_ref,
                            "command": custody.commands[job["id"]],
                            "identity": custody.processes[job["id"]],
                            "affinity": affinity,
                            "at": _utc(),
                            "monotonic_ns": time.monotonic_ns(),
                            "inherited_leases": [
                                {"fd": fd, "lock_name": name, "device": os.fstat(fd).st_dev, "inode": os.fstat(fd).st_ino}
                                for fd, name in sorted(inherited)
                            ],
                        }
                        attempt.write(job["id"], "launch.json", launch)
                        custody.launches[job["id"]] = file_reference(Path(job["output"]) / "launch.json")
                except OSError as exc:
                    if any(state["held"] is held for state in active):
                        raise  # A launched process cannot be relabeled refused.
                    result = {
                        "job_id": job["id"],
                        "exit_code": None,
                        "signal": 0,
                        "disposition": "refused",
                        "reason": "launch refused: " + str(exc),
                        "process_records": [],
                    }
                    if custody is not None:
                        result = custody.result(job, result, attempt)
                    attempt.write(job["id"], "result.json", result)
                    results.append(result)
                    pending.remove(job)
                    held.close()
                except BaseException:
                    if not any(state["held"] is held for state in active):
                        held.close()
                    raise
            if pending or active:
                time.sleep(0.01)
        if custody is not None:
            custody.source(attempt, pending, active)
            inventory = _inventory(attempt.paths["output"]) + custody.capture_refs
            dispositions = {value["disposition"] for value in results}
            final = next(
                value
                for value in ("interrupted", "completed-failed", "completed-unverified", "refused", "unrun", "successful")
                if value in dispositions
            )
            seal = {
                "schema": "bac-hardware-v1",
                "kind": "attempt-seal",
                "attempt_id": spec["attempt_id"],
                "spec": custody.spec_ref,
                "start": start_ref,
                "disposition": final,
                "job_results": [file_reference(Path(j["output"]) / "result.json") for j in spec["jobs"]],
                "inventory": inventory,
                "at": _utc(),
                "source_freeze": spec["source_freeze"],
            }
            validate_record("attempt-seal", seal)
            custody.capture_boundary()
            attempt.write_attempt("seal.json", seal)
        return results
    except BaseException as exc:
        if custody is not None:
            try:
                attempt.write_attempt(
                    "failure.json",
                    {
                        "schema": "bac-hardware-runner-failure-v1",
                        "spec": custody.spec_ref,
                        "at": _utc(),
                        "error_type": type(exc).__name__,
                        "reason": str(exc),
                    },
                )
            except (OSError, ValueError):
                pass  # A lost output namespace must not receive a fabricated receipt.
        raise
    finally:
        for state in active:
            _terminate(state["process"], state["job"]["termination_grace_seconds"])
            state["held"].close()
        leases.close()
        attempt.close()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def _json(path):
    def pairs(items):
        value = {}
        for key, item in items:
            _require(key not in value, "duplicate JSON field")
            value[key] = item
        return value

    return json.loads(
        path.read_text(), object_pairs_hook=pairs, parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON"))
    )


def _read(reference, kind=None):
    validate_record("reference", reference)
    value = _json(Path(reference["path"]))
    validate_record("reference", reference)
    if kind is not None:
        validate_record(kind, value)
    return value


def _closed(value, keys, schema):
    _require(type(value) is dict and set(value) == set(keys.split()) | {"schema"}, "closed private " + schema)
    _require(value["schema"] == schema, "unsupported private schema")


VALIDATOR_KINDS = {
    "p4-cuda-switch-v1": {"cuda-unindexed-switch"},
    "p4-cuda-cross-v1": {"cuda-cross-device"},
    "p4-cuda-async-v1": {"cuda-async-completion"},
    "p4-b6-v1": {"post-poison-b6"},
    "p4-cuda-nondefault-rng-v1": {"cuda-nondefault-rng"},
    "p4-cuda-injected-failures-v1": {"cuda-injected-failures"},
    "p4-cuda-fresh-v1": {"cuda-fresh-initialization"},
    "p4-common-v1": {"process-custody", "source-freeze", "required-cases"},
    "p5-strict-v1": {"strict-child-core", "strict-child-producer", "rng-custody", "fork-three-trials", "phase-pair"},
}
P5_SHA256 = "1168525a2637508e7132052f8a8c5430c0d45567a894a0bebc37b05d5f3ee8cb"


def _validator_inventory(inventory, job, tools):
    """Validate sealed declarative inputs. Execution and verdicts belong to P4/P5."""
    _closed(inventory, "authority validators", "bac-hardware-validator-inventory-v1")
    _require(type(inventory["authority"]) is str and inventory["authority"].strip(), "missing validator inventory authority")
    entries = inventory["validators"]
    _require(type(entries) is list and 1 <= len(entries) <= len(VALIDATOR_KINDS), "finite validator inventory required")
    seen = set()
    for entry in entries:
        _require(type(entry) is dict and set(entry) == {
            "id", "kinds", "validator", "dependencies", "contracts", "witness_schemas", "evidence_classes",
        }, "closed validator inventory entry")
        name = entry["id"]
        _require(type(name) is str and name in VALIDATOR_KINDS and name not in seen, "unknown or duplicate validator")
        seen.add(name)
        kinds = entry["kinds"]
        _require(type(kinds) is list and all(type(k) is str for k in kinds)
                 and len(kinds) == len(VALIDATOR_KINDS[name]) and set(kinds) == VALIDATOR_KINDS[name], "validator kinds")
        verifier = Path(__file__).with_name("verify_bac_hardware_v1.py")
        _require(tools["verifier"] == file_reference(verifier), "sealed verifier source mismatch")
        expected = tools["verifier"]
        if name == "p5-strict-v1":
            expected = file_reference(verifier.with_name("verify_bac_hardware_children_v1.py"))
            _require(expected["sha256"] == P5_SHA256, "strict validator source mismatch")
        _require(entry["validator"] == expected and entry["dependencies"] == [tools["protocol"]]
                 and tools["protocol"] == file_reference(Path(protocol.__file__)), "validator source or dependency mismatch")
        _require(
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
            _require(type(entry[field]) is list and entry[field], "missing validator " + field)
            _unique(entry[field], "duplicate validator " + field)
            for reference in entry[field]:
                validate_record("reference", reference)
        for obligation in job["obligations"]:
            if obligation["kind"] not in VALIDATOR_KINDS[name]:
                continue
            _require(obligation["contract"] in entry["contracts"] and obligation["validator"] == expected
                     and obligation["evidence_class"] in entry["evidence_classes"], "validator obligation binding")
            contract = _read(obligation["contract"], "case-contract")
            _require(contract["witness_schema"] in entry["witness_schemas"], "validator witness schema binding")
            _require(contract["obligation_kind"] == obligation["kind"] and all(
                contract[k] == obligation[k] for k in ("required_cases", "validator", "evidence_class", "minimum_devices")
            ), "validator contract binding")


def _active(value):
    for key in ("start", "end"):
        if value[key] is not None:
            _require(type(value[key]) is str and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z", value[key]), "invalid grant time")
    _require(value["start"] <= _utc() and (value["end"] is None or _utc() <= value["end"]), "inactive authority interval")
    _require(type(value["authority"]) is str and bool(value["authority"].strip()), "missing root authority declaration")


def _unique(values, reason):
    _require(len(values) == len({json.dumps(v, sort_keys=True) for v in values}), reason)


def _identity(pid):
    # /proc stat's comm can contain spaces or parentheses; split after final ')'.
    raw = Path(f"/proc/{pid}/stat").read_text()
    fields = raw[raw.rfind(")") + 2 :].split()
    return {
        "pid": pid,
        "ppid": int(fields[1]),
        "start_identity": fields[19],
        "host": socket.gethostname(),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    }


def _typed_equal(first, second):
    """Compare JSON values recursively without Python numeric coercions."""
    if type(first) is not type(second):
        return False
    if type(first) is dict:
        return first.keys() == second.keys() and all(_typed_equal(value, second[key]) for key, value in first.items())
    if type(first) is list:
        return len(first) == len(second) and all(_typed_equal(a, b) for a, b in zip(first, second))
    return first == second


def _timestamp(value):
    _require(type(value) is str and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z", value), "invalid capture UTC")
    datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=datetime.UTC)
    return value


def _canonical_path(value):
    _require(
        type(value) is str
        and value.startswith("/")
        and "\x00" not in value
        and (value == "/" or all(part not in ("", ".", "..") for part in value[1:].split("/"))),
        "noncanonical capture path",
    )
    return Path(value)


def _child_identity(child, parent):
    validate_record("identity", child)
    validate_record("identity", parent)
    _require(
        child["ppid"] == parent["pid"] and child["pid"] != parent["pid"] and all(child[key] == parent[key] for key in ("host", "boot_id")),
        "capture child/parent identity mismatch",
    )


def _git_argv(root, args, git_ref):
    return [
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
        str(root),
        *args,
    ]


def _native_git_command(row, *, git_ref, argv, cwd, parent_identity, lower, upper):
    _closed(
        row,
        "argv executable executable_after cwd environment identity start end exit_code stdout stderr errors",
        "bac-hardware-git-command-v1",
    )
    for reference in (git_ref, row["executable"], row["executable_after"]):
        validate_record("reference", reference)
    _require(_typed_equal(row["executable"], git_ref) and _typed_equal(row["executable_after"], git_ref), "native Git executable changed")
    _require(
        type(row["argv"]) is list
        and row["argv"]
        and all(type(item) is str and item and "\x00" not in item for item in row["argv"])
        and _typed_equal(row["argv"], argv),
        "native Git argv mismatch",
    )
    _canonical_path(row["cwd"])
    _require(row["cwd"] == str(cwd) and _typed_equal(row["environment"], GIT_ENVIRONMENT), "native Git context mismatch")
    _require(
        type(row["exit_code"]) is int and row["exit_code"] == 0 and type(row["errors"]) is list and not row["errors"],
        "native Git command incomplete",
    )
    _require(type(row["stdout"]) is str and type(row["stderr"]) is str, "native Git streams must be strings")
    _child_identity(row["identity"], parent_identity)
    _require(
        _timestamp(lower) <= _timestamp(row["start"]) <= _timestamp(row["end"]) <= _timestamp(upper),
        "native Git command chronology mismatch",
    )


def _git(root, args, *, git_ref):
    _canonical_path(str(root))
    validate_record("reference", git_ref)
    try:
        result = subprocess.run(
            _git_argv(root, args, git_ref),
            cwd=root,
            env=dict(GIT_ENVIRONMENT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    finally:
        validate_record("reference", git_ref)
    _require(type(result.returncode) is int and result.returncode == 0, "read-only Git observation failed: " + result.stderr.strip())
    return result.stdout


def _budget_check(value):
    validate_record("budget", value)


def _inventory(root):
    result = []
    for current, directories, files in os.walk(root, followlinks=False):
        for name in directories:
            _require(not (Path(current) / name).is_symlink(), "symlink in evidence directory")
        for name in sorted(files):
            result.append(file_reference(Path(current) / name))
    return sorted(result, key=lambda item: item["path"])


def _observed(value=None, reason="not observed"):
    return (
        {"state": "unavailable", "value": None, "reason": reason} if value is None else {"state": "measured", "value": value, "reason": ""}
    )


def _ascii_digits(value):
    return type(value) is str and re.fullmatch(r"[0-9]+", value) is not None


def _cpus(text):
    _require(type(text) is str and text.strip(), "missing cpuset")
    values = []
    for term in text.strip().split(","):
        _require(re.fullmatch(r"[0-9]+(?:-[0-9]+)?", term) is not None, "invalid cpuset")
        parts = [int(x) for x in term.split("-")]
        start, end = parts[0], parts[-1]
        _require(0 <= start <= end < 1048576, "unbounded cpuset")
        values.extend(range(start, end + 1))
    _unique(values, "duplicate cpuset CPU")
    return set(values)


def _cgroup_mount_device(mountinfo, membership, root, leaf):
    entries = membership.splitlines()
    _require(len(entries) == 1 and entries[0].startswith("0::"), "ambiguous WSL2 cgroup membership")
    member = _canonical_path(entries[0][3:])
    _require(leaf is None or root / member.relative_to("/") == leaf, "WSL2 cgroup membership differs")
    devices = []
    for line in mountinfo.splitlines():
        before, sep, after = line.partition(" - ")
        fields, details = before.split(), after.split()
        _require(sep and len(fields) >= 6 and len(details) >= 3, "invalid WSL2 mountinfo")
        mount = Path(fields[4])
        if details[0] == "cgroup2":
            _require(fields[3] == "/" and mount == root, "hidden WSL2 cgroup ancestry")
            devices.append(fields[2])
        else:
            _require(not mount.is_relative_to(root), "WSL2 cgroup mount is overlaid")
    _require(len(devices) == 1 and re.fullmatch(r"[0-9]+:[0-9]+", devices[0]), "ambiguous WSL2 cgroup mount")
    return devices[0]


def _cgroup_mount_identity(raw, *, native):
    proof = raw["linux_cgroup" if native else "wsl2"]
    fields = {
        "kernel_release",
        "cgroup_namespace",
        "membership",
        "mountinfo",
        "init_membership",
        "init_mountinfo",
        "online_cpus",
        "controllers",
    }
    _require(type(proof) is dict and set(proof) == fields and all(type(v) is str for v in proof.values()), "WSL2 topology fields")
    if native:
        release = proof["kernel_release"]
        _require(re.fullmatch(r"[0-9]+(?:\.[0-9]+)+[A-Za-z0-9._+-]*", release) and "microsoft" not in release.lower(),
                 "unsupported native Linux kernel")
    else:
        _require(raw["profile"] == "cpu", "WSL2 CUDA exclusivity is unverified")
        _require(re.fullmatch(r"[0-9]+(?:\.[0-9]+)+-microsoft-standard-WSL2", proof["kernel_release"]), "unsupported WSL2 kernel")
    _require(proof["cgroup_namespace"] == "cgroup:[4026531835]", "WSL2 requires initial cgroup namespace")
    root, leaf = _canonical_path(raw["cgroup_root"]), _canonical_path(raw["cgroup_leaf"])
    _require(root == Path("/sys/fs/cgroup"), "unexpected WSL2 cgroup mount path")
    device = _cgroup_mount_device(proof["mountinfo"], proof["membership"], root, leaf)
    init_device = _cgroup_mount_device(proof["init_mountinfo"], proof["init_membership"], root, None)
    _require(device == init_device, "PID 1 cgroup mount differs")
    _require({"cpu", "cpuset", "memory"} <= set(proof["controllers"].split()), "WSL2 root controller inventory")
    return device


def _validate_competing_workloads(raw, jobs):
    workloads = raw["competing_workloads"]
    _require(
        type(workloads) is list and all(type(row) is str and row.strip() and "\x00" not in row for row in workloads),
        "competing workload inventory unavailable or malformed",
    )
    if raw["profile"] == "cuda" or any(job["timing"] == "exclusive-host" for job in jobs):
        _require(not workloads, "competing workloads preclude exclusive admission")


def _raw_capacity(raw):
    _require(raw["ancestry_complete"] is True, "incomplete cgroup ancestry")
    _require(
        type(raw["affinity"]) is list and raw["affinity"] and all(type(v) is int and v >= 0 for v in raw["affinity"]),
        "missing raw affinity",
    )
    _unique(raw["affinity"], "duplicate raw affinity")
    cpus = set(raw["affinity"])
    wsl = raw.get("schema") == WSL_SCHEMA
    native = raw.get("schema") == NATIVE_SCHEMA
    if wsl or native:
        _cgroup_mount_identity(raw, native=native)
        cpus &= _cpus(raw["linux_cgroup" if native else "wsl2"]["online_cpus"])
    quotas = []
    limits = []
    headroom = []
    memory = {}
    _require(type(raw["meminfo"]) is str, "missing raw meminfo")
    for line in raw["meminfo"].splitlines():
        fields = line.split()
        if fields and fields[0] in ("MemTotal:", "MemAvailable:"):
            _require(len(fields) == 3 and _ascii_digits(fields[1]) and fields[2] == "kB", "invalid raw meminfo")
            _require(fields[0] not in memory, "duplicate meminfo field")
            memory[fields[0]] = int(fields[1]) * 1024
    _require(set(memory) == {"MemTotal:", "MemAvailable:"}, "missing memory observations")
    _require(0 < memory["MemTotal:"] and memory["MemAvailable:"] <= memory["MemTotal:"], "host memory observation inconsistent")
    groups = raw["cgroups"]
    _require(type(groups) is list and groups, "missing cgroups")
    expected = []
    current = Path(raw["cgroup_leaf"])
    root = Path(raw["cgroup_root"])
    _require(current.is_relative_to(root), "cgroup leaf outside observed root")
    while True:
        expected.append(str(current))
        if current == root:
            break
        current = current.parent
    _require([g["path"] for g in groups] == list(reversed(expected)), "missing, duplicate or reordered cgroup ancestor")
    parsed = {}
    group_fields = {"path", "cpu_max", "cpuset", "memory_max", "memory_current"}
    if native:
        group_fields.update(("controllers", "subtree_control"))
        _require(Path(raw["cgroup_leaf"]) != root, "native Linux runner requires non-root cgroup membership")
        available = set(raw["linux_cgroup"]["controllers"].split())
    for group in groups:
        _require(set(group) == group_fields, "closed raw cgroup")
        if native:
            _require(isinstance(group["controllers"], str) and isinstance(group["subtree_control"], str), "missing controller delegation")
            controllers = set(group["controllers"].split())
            delegated = set(group["subtree_control"].split())
            _require(controllers == available and delegated <= controllers, "controller delegation differs from parent")
            _require({"cpu", "memory"} <= controllers, "native CPU or memory controller unavailable")
            available = delegated
        if native and "cpuset" not in controllers:
            _require(group["cpuset"] is None and group["path"] != str(root), "contradictory nondelegated cpuset")
            cpuset = set(parsed[str(Path(group["path"]).parent)]["cpuset"])
        else:
            cpuset = _cpus(group["cpuset"])
        cpus &= cpuset
        if (native or wsl) and group["path"] == str(root):
            _require(all(group[k] is None for k in ("cpu_max", "memory_max", "memory_current")), "unexpected WSL2 root controller")
            parsed[group["path"]] = {"quota": None, "period": None, "cpuset": sorted(cpuset), "limit": None, "usage": None}
            continue
        _require(type(group["cpu_max"]) is str, "missing CPU quota")
        quota = group["cpu_max"].split()
        _require(len(quota) == 2 and _ascii_digits(quota[1]) and int(quota[1]) > 0, "invalid CPU period")
        _require(quota[0] == "max" or _ascii_digits(quota[0]) and int(quota[0]) > 0, "invalid CPU quota")
        if quota[0] != "max":
            quotas.append(int(quota[0]) / int(quota[1]))
        _require(_ascii_digits(group["memory_current"]), "missing memory current")
        usage = int(group["memory_current"])
        limit = group["memory_max"]
        _require(type(limit) is str and (limit == "max" or _ascii_digits(limit)), "missing memory limit")
        if limit != "max":
            limits.append(int(limit))
            headroom.append(max(0, int(limit) - usage))
        parsed[group["path"]] = {
            "quota": None if quota[0] == "max" else int(quota[0]),
            "period": int(quota[1]),
            "cpuset": sorted(cpuset),
            "limit": None if limit == "max" else int(limit),
            "usage": usage,
        }
    _require(cpus, "no effective CPUs")
    cpu = min([len(cpus), *quotas])
    for key in ("scratch_free_bytes", "scratch_free_inodes"):
        _require(type(raw[key]) is int and raw[key] >= 0, "missing scratch observation")
    return (
        {
            "cpu_slots": math.floor(cpu),
            "ram_bytes": min([memory["MemAvailable:"], *headroom]),
            "scratch_bytes": raw["scratch_free_bytes"],
            "scratch_inodes": raw["scratch_free_inodes"],
        },
        {
            "effective_cpu_capacity": cpu,
            "host_ram_bytes": memory["MemTotal:"],
            "limited_ram_bytes": min([memory["MemTotal:"], *limits]),
            "ram_current_bytes": parsed[raw["cgroup_leaf"]]["usage"],
        },
        parsed,
    )


def _kernel(path):
    return Path(path).read_text()


def _live_capacity(raw, scratch):
    """Read current CPU/memory/storage headroom without importing hardware code."""
    member_text = _kernel("/proc/self/cgroup")
    mount_text = _kernel("/proc/self/mountinfo")
    membership = [line.split(":", 2)[2] for line in member_text.splitlines() if line.startswith("0::")]
    mounts = []
    for line in mount_text.splitlines():
        before, separator, after = line.partition(" - ")
        if separator and after.split()[0] == "cgroup2":
            fields = before.split()
            _require(len(fields) >= 5 and fields[3] == "/" and "\\" not in fields[4], "unsupported/hidden cgroup ancestry")
            mounts.append(fields[4])
    _require(
        len(membership) == len(mounts) == 1 and membership[0].startswith("/") and ".." not in Path(membership[0]).parts,
        "ambiguous current cgroup",
    )
    leaf = str(Path(mounts[0]) / membership[0].lstrip("/"))
    _require(raw["cgroup_root"] == mounts[0] and raw["cgroup_leaf"] == leaf, "runner moved to different cgroup")
    current = json.loads(json.dumps(raw))
    release = os.uname().release
    wsl = current.get("schema") == WSL_SCHEMA
    native = current.get("schema") == NATIVE_SCHEMA
    _require(wsl == release.endswith("-microsoft-standard-WSL2"), "live host differs from admitted hardware profile")
    if wsl or native:
        key = "linux_cgroup" if native else "wsl2"
        current[key] = {
            "kernel_release": release,
            "cgroup_namespace": os.readlink("/proc/self/ns/cgroup"),
            "membership": member_text,
            "mountinfo": mount_text,
            "init_membership": _kernel("/proc/1/cgroup"),
            "init_mountinfo": _kernel("/proc/1/mountinfo"),
            "online_cpus": _kernel("/sys/devices/system/cpu/online").strip(),
            "controllers": _kernel(str(Path(mounts[0]) / "cgroup.controllers")).strip(),
        }
        _require(
            release == raw[key]["kernel_release"]
            and current[key]["init_membership"] == raw[key]["init_membership"]
            and _cgroup_mount_identity(raw, native=native) == _cgroup_mount_identity(current, native=native),
            "live Linux kernel or mount identity differs" if native else "live WSL2 kernel or mount identity differs",
        )
    current["affinity"] = sorted(os.sched_getaffinity(0))
    current["meminfo"] = _kernel("/proc/meminfo")
    for group in current["cgroups"]:
        if native:
            for key, filename in (("controllers", "cgroup.controllers"), ("subtree_control", "cgroup.subtree_control")):
                group[key] = _kernel(str(Path(group["path"]) / filename)).strip()
        for key, filename in (
            ("cpu_max", "cpu.max"),
            ("cpuset", "cpuset.cpus.effective"),
            ("memory_max", "memory.max"),
            ("memory_current", "memory.current"),
        ):
            try:
                group[key] = _kernel(str(Path(group["path"]) / filename)).strip()
            except FileNotFoundError:
                root_limit = (native or wsl) and group["path"] == mounts[0] and key != "cpuset"
                inherited_cpuset = native and key == "cpuset" and "cpuset" not in group["controllers"].split()
                if not (root_limit or inherited_cpuset):
                    raise
                group[key] = None
    stats = os.statvfs(scratch)
    current["scratch_free_bytes"] = stats.f_bavail * stats.f_frsize
    current["scratch_free_inodes"] = stats.f_favail
    return _raw_capacity(current)[0]


def _remaining_resources(jobs, pending, active, concurrency, overhead, reserve, ram, storage):
    """Remaining growth, not the admission ceiling, must fit current free space.

    CPU slots are capacity, never consumption credit. Completed RAM is released;
    completed scratch remains allocated, but needs no second fresh reservation.
    Unknown ownership earns zero credit; every credit is capped at its budget.
    """
    indexed = {job["id"]: job["budget"] for job in jobs}
    waiting = max(0, concurrency - len(active))
    result = {}
    for key in RESOURCE_KEYS:
        credit = ram.get("_runner", 0) if key == "ram_bytes" else storage.get("_overhead", {}).get(key, 0)
        result[key] = reserve[key] + max(0, overhead[key] - (0 if key == "cpu_slots" else credit))
        if key in ("cpu_slots", "ram_bytes"):
            result[key] += sum(max(0, indexed[name][key] - (ram.get(name, 0) if key == "ram_bytes" else 0)) for name in active)
            result[key] += sum(sorted((indexed[name][key] for name in pending), reverse=True)[:waiting])
        else:
            result[key] += sum(max(0, indexed[name][key] - storage.get(name, {}).get(key, 0)) for name in [*pending, *active])
    return result


def _private_resident(identity):
    """Conservative resident credit; shared pages and unreadable samples earn none."""
    try:
        if _identity(identity["pid"]) != identity:
            return 0
        membership = Path(f"/proc/{identity['pid']}/cgroup").read_text()
        if membership != Path("/proc/self/cgroup").read_text():
            return 0
        lines = Path(f"/proc/{identity['pid']}/smaps_rollup").read_text().splitlines()
        values = {line.split(":", 1)[0]: line.split(":", 1)[1].split() for line in lines if ":" in line}
        private = sum(
            int(values[key][0]) * 1024
            for key in ("Private_Clean", "Private_Dirty")
            if len(values.get(key, [])) == 2 and values[key][1] == "kB"
        )
        return (
            private if (_identity(identity["pid"]) == identity and Path(f"/proc/{identity['pid']}/cgroup").read_text() == membership) else 0
        )
    except (OSError, ValueError, KeyError):
        return 0


def _owned_resources(spec, spec_ref, active):
    ram = {"_runner": _private_resident(_identity(os.getpid()))}
    for state in active:
        leader = state["process"].pid
        total = 0
        # The unreaped leader keeps this admitted process-group ID from reuse.
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                identity = _identity(int(entry.name))
                raw = (entry / "stat").read_text()
                if int(raw[raw.rfind(")") + 2 :].split()[2]) == leader:
                    total += _private_resident(identity)
            except (OSError, ValueError):
                continue
        ram[state["job"]["id"]] = total
    storage, seen = {}, set()
    filesystem = Path(spec["scratch_root"]).stat().st_dev

    def scan(path, bucket):
        try:
            item = path.lstat()
            identity = (item.st_dev, item.st_ino)
            if identity in seen or item.st_dev != filesystem or stat.S_ISLNK(item.st_mode):
                return
            if not (stat.S_ISDIR(item.st_mode) or (stat.S_ISREG(item.st_mode) and item.st_nlink == 1)):
                return
            seen.add(identity)
            bucket["scratch_bytes"] += item.st_blocks * 512
            bucket["scratch_inodes"] += 1
            if stat.S_ISDIR(item.st_mode):
                for child in path.iterdir():
                    scan(child, bucket)
        except OSError:
            pass  # A vanished or unreadable inode earns no additional credit.

    for job in spec["jobs"]:
        storage[job["id"]] = {"scratch_bytes": 0, "scratch_inodes": 0}
        scan(Path(job["scratch"]), storage[job["id"]])
    storage["_overhead"] = {"scratch_bytes": 0, "scratch_inodes": 0}
    for path in (
        Path(spec["output_root"]) / spec["attempt_id"],
        Path(spec["scratch_root"]) / spec["attempt_id"],
        Path(spec_ref["path"]).parent,
    ):
        scan(path, storage["_overhead"])
    return ram, storage


def _environment_expected(base, delta, worker):
    _require(type(delta) is dict and set(delta) == {"common", "worker"}, "closed environment delta")
    for group, allowed in (("common", {"PYTEST_VERSION", "LC_CTYPE"}), ("worker", {"COLUMNS", "LINES"})):
        _require(
            type(delta[group]) is dict and set(delta[group]) <= allowed and all(type(v) is str for v in delta[group].values()),
            "unaccepted framework environment addition",
        )
        _require(not set(delta[group]) & set(base), "framework delta overrides sealed environment")
    expected = {**base, **delta["common"]}
    if worker is not None:
        _require(type(worker) is dict and set(worker) == {"workerid", "workercount", "testrunuid", "mainargv"}, "closed worker identity")
        _require(
            type(worker["workerid"]) is str
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", worker["workerid"])
            and type(worker["workercount"]) is int
            and worker["workercount"] > 0
            and type(worker["testrunuid"]) is str
            and re.fullmatch(r"[0-9a-f]{32}", worker["testrunuid"])
            and type(worker["mainargv"]) is list
            and worker["mainargv"]
            and all(type(v) is str and v for v in worker["mainargv"]),
            "invalid worker identity",
        )
        dynamic = {
            "PYTEST_XDIST_WORKER": worker["workerid"],
            "PYTEST_XDIST_WORKER_COUNT": str(worker["workercount"]),
            "PYTEST_XDIST_TESTRUNUID": worker["testrunuid"],
        }
        _require(not set(dynamic) & set(base), "worker delta overrides sealed environment")
        expected.update(delta["worker"])
        expected.update(dynamic)
    return expected


class Custody:
    """Recheck sealed authority and observations, never infer authority from hashes.

    Calling run with a spec is an assertion that root has authorized its exact
    grant and subordinate payload references out of band. These checks reconcile
    that declaration; they cannot authenticate its author or prevent root writes.
    """

    def __init__(self, path, *, capture_custody_ref: dict):
        self.capture_custody_ref = capture_custody_ref
        self.capture_custody = _read(capture_custody_ref)
        _closed(
            self.capture_custody,
            "authority capture_directory candidate request tools dependencies git spec admission terminal siblings "
            "capture_identity publication namespace sealed_at",
            "bac-root-p1-capture-custody-v1",
        )
        self.spec_ref = file_reference(path)
        self.spec = _read(self.spec_ref, "spec")
        s = self.spec
        self.capture_terminal_ref = self.capture_custody["terminal"]
        validate_record("reference", self.capture_terminal_ref)
        _require(self.capture_terminal_ref["path"] == str(path.parent / "result.json"), "capture terminal path mismatch")
        terminal = _read(self.capture_terminal_ref)
        _closed(terminal, "disposition reasons admission spec", "bac-hardware-capture-result-v1")
        for key in ("spec", "admission"):
            validate_record("reference", terminal[key])
        _require(
            terminal["disposition"] == "admitted"
            and type(terminal["reasons"]) is list
            and terminal["reasons"] == []
            and _typed_equal(terminal["spec"], self.spec_ref)
            and _typed_equal(terminal["admission"], s["admission"]),
            "capture terminal record does not admit exact spec/admission",
        )
        self.candidate = _read(s["candidate"], "candidate")
        self.freeze = _read(s["source_freeze"], "source-freeze")
        self.environment = _read(s["dependencies"], "environment")
        git_dependencies = [item for item in self.environment["dependencies"] if item["name"] == "git"]
        _require(len(git_dependencies) == 1, "exactly one pinned Git dependency required")
        self.git_ref = git_dependencies[0]["reference"]
        _require(
            "BAC_CAPTURE_LEASE_FDS" not in self.environment["environment"]
            and all("BAC_CAPTURE_LEASE_FDS" not in job["environment"] for job in s["jobs"]),
            "caller supplied capture-only reserved environment key",
        )
        self.admission = _read(s["admission"], "admission")
        self.request = _read(self.admission["request"], "admission-request")
        self.grant = _read(self.freeze["grant"])
        _closed(
            self.grant,
            'authorized_root head tree import_roots inputs start end no_writer_barrier includes_untracked authority '
            'allocation_grant cpu_reservation_evidence',
            "bac-hardware-source-grant-v1",
        )
        self.allocation = _read(self.grant["allocation_grant"])
        a = self.allocation
        _closed(
            a,
            'allocation_id pool_id host boot_id lease_root capacity overhead partition_basis partition_evidence '
            'authorized_cpu_ids authorized_devices start end authority no_writer_barrier',
            "bac-hardware-resource-allocation-v1",
        )
        _budget_check(a["capacity"])
        _budget_check(a["overhead"])
        _require(a["overhead"]["cpu_slots"] >= 1, "allocation overhead omits active orchestration controller")
        for key in ("allocation_id", "pool_id"):
            _require(type(a[key]) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", a[key]), "invalid allocation ID")
        _require(a["partition_basis"] in ("exclusive-pool", "root-proven-disjoint"), "unknown partition basis")
        _require(
            type(a["partition_evidence"]) is list and len(a["partition_evidence"]) == (a["partition_basis"] == "root-proven-disjoint"),
            "partition evidence cardinality",
        )
        _require(
            type(a["authorized_cpu_ids"]) is list
            and a["authorized_cpu_ids"]
            and all(type(i) is int and i >= 0 for i in a["authorized_cpu_ids"]),
            "invalid authorized affinity",
        )
        _unique(a["authorized_cpu_ids"], "duplicate authorized CPU")
        _require(
            type(a["authorized_devices"]) is list and all(type(x) is str and x for x in a["authorized_devices"]),
            "invalid authorized devices",
        )
        _unique(a["authorized_devices"], "duplicate authorized device")
        _require(
            a["no_writer_barrier"] is True and self.grant["no_writer_barrier"] is True and self.grant["includes_untracked"] is True,
            "missing root barriers",
        )
        self.inputs = [
            entry["reference"]
            for category in ("source", "tests", "configs", "scripts", "ratchet", "artifacts")
            for entry in self.candidate["inventory"][category]
        ]
        _unique([v["path"] for v in self.inputs], "duplicate cross-category candidate input")
        _require(_typed_equal(self.inputs, self.grant["inputs"]), "grant ordered input mismatch")
        for key in ("authorized_root", "head", "tree", "import_roots"):
            _require(self.grant[key] == self.candidate[key], "grant candidate mismatch: " + key)
        _require(self.candidate["authorized_root"] == s["authorized_root"] == self.freeze["authorized_root"], "authorized source mismatch")
        _require(self.candidate["source_freeze"] == s["source_freeze"] == self.request["source_freeze"], "source freeze binding mismatch")
        _require(a["lease_root"] == s["lease_root"] == self.request["lease_root"], "lease namespace mismatch")
        _require(self.admission["disposition"] == "admitted", "admission refused")
        _require(s["budget"] == self.admission["admitted_budget"], "spec/admission budget mismatch")
        _require(s["dependencies"] == self.admission["environment"] == self.request["dependencies"], "environment binding mismatch")
        for key in ("attempt_id", "authorized_root", "output_root", "scratch_root", "profile", "tools"):
            _require(s[key] == self.request[key], "request/spec mismatch: " + key)
        _require(s["job_concurrency"] == self.request["requested_job_concurrency"], "concurrency mismatch")
        _require(self.request["interpreter"] == self.environment["interpreter"], "interpreter binding mismatch")
        _require(
            self.request["minimum"] == self.admission["minimum"] and self.request["reserve"] == self.admission["reserve"],
            "reserve/minimum binding mismatch",
        )
        _require(
            self.admission["profile"] == s["profile"] and self.admission["tmpdir"] == s["scratch_root"], "admission profile/TMPDIR mismatch"
        )
        _require(
            self.request["requested_visibility"] == self.admission["requested_visibility"] == self.admission["effective_visibility"],
            "visibility changed during admission",
        )
        for tool in s["tools"]:
            if tool["name"] in ("runner", "protocol"):
                actual = Path(__file__) if tool["name"] == "runner" else Path(protocol.__file__)
                _require(tool["reference"] == file_reference(actual), "loaded tool differs from sealed tool")
            if tool["name"] == "capture":
                _require(
                    tool["reference"]["sha256"] == CAPTURE_SHA256 and tool["reference"]["bytes"] == CAPTURE_BYTES, "unadopted capture bytes"
                )
        _require(
            file_reference(Path(protocol.__file__))["sha256"] == PROTOCOL_SHA256,
            "unadopted protocol bytes",
        )
        self.runner_ref = next(t["reference"] for t in s["tools"] if t["name"] == "runner")
        _require(len(s["jobs"]) == len(self.request["jobs"]), "request job inventory mismatch")
        accepted_bounds = self.grant["cpu_reservation_evidence"]
        _unique(accepted_bounds, "duplicate accepted CPU bound")
        used_bounds = []
        self.policies = {}
        self.runtimes = {}
        for j, requested in zip(s["jobs"], self.request["jobs"]):
            normalized = json.loads(json.dumps(requested))
            if j["profile"] == "cuda":
                _require(j["devices"] == self.admission["devices"], "CUDA job mapping differs from admission")
                _require(len(normalized["devices"]) == len(j["devices"]), "CUDA mapping cardinality changed")
                for device, admitted in zip(normalized["devices"], j["devices"]):
                    device["mapping_provenance"] = admitted["mapping_provenance"]
                _require(j["environment"].get("CUDA_VISIBLE_DEVICES") == self.admission["effective_visibility"], "CUDA visibility mismatch")
            _require(j == normalized, "request job changed beyond measured mapping provenance")
            self.policies[j["id"]] = self.identity_policy(j)
            _require(j["interpreter"] == self.environment["interpreter"]["path"], "job interpreter mismatch")
            for device in j["devices"]:
                _require(
                    device["gpu_uuid"] in a["authorized_devices"] and device["gpu_uuid"] in self.request["authorized_devices"],
                    "device not authorized",
                )
                _require(
                    device["mig_uuid"] is None and device["physical_parent_uuid"] == device["gpu_uuid"], "unsupported physical mapping"
                )
            for role in j["roles"]:
                evidence = role["cpu_reservation_evidence"]
                _require(evidence in accepted_bounds, "CPU bound not root accepted")
                if evidence not in used_bounds:
                    used_bounds.append(evidence)
                bound = _read(evidence)
                _closed(
                    bound,
                    'basis role_id role observer intra_op inter_op debug torch_policy cuda_policy peak_cpu_slots argv environment '
                    'required_cases head tree inputs justification authority bound_statement',
                    "bac-hardware-cpu-bound-v1",
                )
                for key in ("role", "observer", "intra_op", "inter_op", "debug", "torch_policy", "cuda_policy", "peak_cpu_slots"):
                    _require(type(bound[key]) is type(role[key]) and bound[key] == role[key], "CPU bound role configuration mismatch")
                _require(bound["role_id"] == role["id"] and bound["basis"] == role["cpu_reservation_basis"], "CPU bound identity mismatch")
                _require(
                    bound["argv"] == j["argv"]
                    and bound["environment"] == j["environment"]
                    and bound["required_cases"] == j["required_collected_ids"],
                    "CPU bound workload mismatch",
                )
                _require(
                    bound["head"] == self.candidate["head"]
                    and bound["tree"] == self.candidate["tree"]
                    and _typed_equal(bound["inputs"], self.inputs),
                    "CPU bound source mismatch",
                )
                _require(
                    type(bound["justification"]) is list
                    and bound["justification"]
                    and type(bound["authority"]) is str
                    and bound["authority"].strip()
                    and type(bound["bound_statement"]) is str
                    and bound["bound_statement"].strip(),
                    "missing CPU bound justification",
                )
                for ref in bound["justification"]:
                    validate_record("reference", ref)
            self.check_prerequisites(j, {tool["name"]: tool["reference"] for tool in s["tools"]})
        _require(
            sorted(used_bounds, key=lambda v: v["path"]) == sorted(accepted_bounds, key=lambda v: v["path"]),
            "accepted CPU inventory mismatch",
        )
        if a["partition_evidence"]:
            partition = _read(a["partition_evidence"][0])
            _closed(
                partition,
                "pool_id host boot_id lease_root pool_capacity allocations start end authority",
                "bac-hardware-capacity-partition-v1",
            )
            _active(partition)
            _budget_check(partition["pool_capacity"])
            for key in ("pool_id", "host", "boot_id", "lease_root"):
                _require(partition[key] == a[key], "partition allocation mismatch")
            rows = partition["allocations"]
            _require(type(rows) is list and rows, "empty partition")
            for row in rows:
                _require(
                    type(row) is dict and set(row) == {"allocation_id", "capacity", "authorized_cpu_ids", "authorized_devices"},
                    "closed partition row",
                )
                _budget_check(row["capacity"])
            for key in ("allocation_id", "authorized_cpu_ids", "authorized_devices"):
                flattened = [x for row in rows for x in (row[key] if type(row[key]) is list else [row[key]])]
                _unique(flattened, "overlapping partition")
            _require({key: a[key] for key in rows[0]} in rows, "allocation absent from partition")
            for key in RESOURCE_KEYS:
                _require(sum(row["capacity"][key] for row in rows) <= partition["pool_capacity"][key], "partition overcommitted")
        self.partition = partition if a["partition_evidence"] else None
        self._admitted_arithmetic()
        self.capture_sources()
        self.sequence = 0
        self.witnesses = []
        self.processes = {}
        self.launches = {}
        self.commands = {}
        self.observations = {}

    def check_prerequisites(self, job, tools):
        sampler_policies = []
        has_inventory = False
        for field in ("prerequisites", "timing_contract"):
            for ref in job[field]:
                record = _read(ref)
                schema = record.get("schema") if type(record) is dict else None
                if field == "prerequisites" and schema == "bac-hardware-validator-inventory-v1":
                    _require(not has_inventory, "duplicate validator inventory")
                    _validator_inventory(record, job, tools)
                    has_inventory = True
                elif field == "prerequisites" and schema == "bac-hardware-owner-sampler-policy-v1":
                    self.owner_sampler_policy(job, ref)
                    sampler_policies.append(ref)
                else:
                    validate_record("receipt", record)
                    _require(
                        record["custody"] == "satisfied" and record["test_outcome"] == "successful"
                        and all(o["disposition"] == "satisfied" for o in record["obligations"]),
                        "prerequisite receipt unsatisfied",
                    )
        _require(len(sampler_policies) == (1 if any(r["role"] == "fork-guard" for r in job["roles"]) else 0),
                 "fork sampler policy prerequisite cardinality")

    def _admitted_arithmetic(self):
        a, admission = self.allocation, self.admission
        wrapper = _read(admission["discovery_process"])
        _closed(
            wrapper,
            "request capture executable capture_identity argv cwd environment start end identity exit_code stdout stderr errors",
            "bac-hardware-discovery-command-v1",
        )
        for key in ("request", "capture", "executable"):
            validate_record("reference", wrapper[key])
        capture = next(t["reference"] for t in self.spec["tools"] if t["name"] == "capture")
        _require(
            wrapper["request"] == admission["request"]
            and wrapper["capture"] == capture
            and wrapper["executable"] == self.environment["interpreter"],
            "discovery executable/request binding mismatch",
        )
        _require(
            type(wrapper["exit_code"]) is int and wrapper["exit_code"] == 0 and type(wrapper["errors"]) is list and wrapper["errors"] == [],
            "discovery did not complete cleanly",
        )
        _require(type(wrapper["stdout"]) is str and type(wrapper["stderr"]) is str, "invalid discovery streams")
        _child_identity(wrapper["identity"], wrapper["capture_identity"])
        _require(_timestamp(wrapper["start"]) <= _timestamp(wrapper["end"]), "discovery clock rollback")
        for key in ("host", "boot_id"):
            _require(wrapper["identity"][key] == wrapper["capture_identity"][key] == a[key], "discovery host/boot mismatch")
        raw_ref = admission["affinity"]["provenance"]
        raw = _read(raw_ref)
        wsl = type(raw) is dict and raw.get("schema") == WSL_SCHEMA
        native = type(raw) is dict and raw.get("schema") == NATIVE_SCHEMA
        _require(native == (admission["schema"] == protocol.NATIVE_ADMISSION_SCHEMA), "native discovery/admission mismatch")
        _require(wsl == (admission["schema"] == protocol.WSL2_ADMISSION_SCHEMA), "discovery/admission platform mismatch")
        _require(wsl == os.uname().release.endswith("-microsoft-standard-WSL2"), "discovery/live platform mismatch")
        _closed(
            raw,
            'profile identity at argv interpreter cwd inherited_visibility effective_visibility tmpdir cgroup_root '
            'cgroup_leaf ancestry_complete cgroups affinity meminfo scratch_free_bytes scratch_free_inodes cpu_topology '
            'numa_topology gpu_topology torch_build cuda_runtime driver competing_workloads devices probe_errors commands '
            'python_version dependencies torch_origin'
            + (" linux_cgroup" if native else " wsl2" if wsl else ""),
            NATIVE_SCHEMA if native else WSL_SCHEMA if wsl else "bac-hardware-discovery-v1",
        )
        bootstrap = (
            "import sys;sys.path.insert(0,"
            + repr(str(Path(capture["path"]).parent))
            + ");from capture_bac_hardware_v1 import discovery_main;discovery_main()"
        )
        _require(
            wrapper["argv"]
            == [
                wrapper["executable"]["path"],
                "-I",
                "-B",
                "-c",
                bootstrap,
                admission["request"]["path"],
                json.dumps(raw["inherited_visibility"]),
            ],
            "unpinned discovery argv",
        )
        expected_environment = {
            **self.environment["environment"],
            "CUDA_VISIBLE_DEVICES": self.request["requested_visibility"],
            "TMPDIR": self.spec["scratch_root"],
        }
        _require(type(wrapper["environment"]) is dict, "invalid discovery environment")
        descriptor_text = wrapper["environment"].get("BAC_CAPTURE_LEASE_FDS")
        _require(type(descriptor_text) is str, "capture inherited lease observations missing")
        descriptors = json.loads(descriptor_text)
        _require(
            type(descriptors) is list and descriptors and all(type(fd) is int and fd > 2 for fd in descriptors),
            "invalid inherited capture lease descriptors",
        )
        _unique(descriptors, "duplicate inherited capture lease descriptors")
        _require(json.dumps(descriptors) == descriptor_text, "noncanonical capture lease descriptors")
        expected_environment["BAC_CAPTURE_LEASE_FDS"] = descriptor_text
        _require(wrapper["environment"] == expected_environment, "discovery environment differs from sealed environment")

        # Parse via the same strict JSON loader without using stdout as a file.
        def pairs(items):
            value = {}
            for key, item in items:
                _require(key not in value, "duplicate discovery stdout field")
                value[key] = item
            return value

        stdout = json.loads(
            wrapper["stdout"], object_pairs_hook=pairs, parse_constant=lambda text: (_ for _ in ()).throw(ValueError("nonfinite stdout"))
        )
        _require(_typed_equal(stdout, raw), "raw discovery differs from actual retained stdout")
        validate_record("identity", raw["identity"])
        _require(raw["identity"] == wrapper["identity"] and raw["argv"] == wrapper["argv"], "raw discovery process/argv mismatch")
        _require(
            wrapper["cwd"] == raw["cwd"] == self.spec["authorized_root"] and raw["interpreter"] == wrapper["executable"]["path"],
            "discovery context mismatch",
        )
        _require(wrapper["start"] <= _timestamp(raw["at"]) <= wrapper["end"], "discovery timestamp outside launch")
        _require(raw["profile"] == self.spec["profile"] and raw["tmpdir"] == self.spec["scratch_root"], "discovery profile/TMPDIR mismatch")
        _require(
            wrapper["environment"].get("TMPDIR") == raw["tmpdir"]
            and wrapper["environment"].get("CUDA_VISIBLE_DEVICES") == raw["effective_visibility"],
            "discovery environment mismatch",
        )
        _require(
            raw["effective_visibility"] == admission["effective_visibility"] and raw["probe_errors"] == [],
            "discovery errors or visibility drift",
        )
        if raw["inherited_visibility"] is not None and raw["profile"] == "cuda":
            _require(raw["inherited_visibility"] == raw["effective_visibility"], "expanded inherited CUDA visibility")
        _require(raw["inherited_visibility"] is None or type(raw["inherited_visibility"]) is str, "invalid inherited visibility")
        _require(
            type(raw["dependencies"]) is list
            and _typed_equal(raw["dependencies"], self.environment["dependencies"])
            and raw["python_version"] == self.environment["python_version"],
            "discovery dependency inventory mismatch",
        )
        for dependency in raw["dependencies"]:
            validate_record("dependency", dependency)
        git = [entry for entry in self.environment["dependencies"] if entry["name"] == "git"]
        _require(len(git) == 1 and _typed_equal(git[0]["reference"], self.git_ref), "capture Git dependency mismatch")
        commands = raw["commands"]
        _require(type(commands) is list and commands and all(type(row) is dict for row in commands), "missing discovery commands")
        native = [row for row in commands if row.get("schema") == "bac-hardware-git-command-v1"]
        _require(len(native) == 1 and commands[0] is native[0], "native Git version command cardinality/order")
        _native_git_command(
            native[0],
            git_ref=self.git_ref,
            argv=[self.git_ref["path"], "--version"],
            cwd=self.spec["authorized_root"],
            parent_identity=raw["identity"],
            lower=raw["at"],
            upper=wrapper["end"],
        )
        version = native[0]["stdout"].removesuffix("\n")
        _require(version == git[0]["version"], "native Git full version mismatch")
        drivers = commands[1:]
        _validate_competing_workloads(raw, self.spec["jobs"])
        measured, facts, groups = _raw_capacity(raw)
        facts.update(
            {
                key: raw[key]
                for key in (
                    "affinity",
                    "scratch_free_bytes",
                    "scratch_free_inodes",
                    "competing_workloads",
                    "cpu_topology",
                    "numa_topology",
                    "gpu_topology",
                )
            }
        )
        for key, expected in facts.items():
            fact = admission[key]
            if wsl and key == "ram_current_bytes" and raw["cgroup_leaf"] == raw["cgroup_root"]:
                _require(
                    fact["state"] == "unsupported" and fact["value"] is None and fact["reason"] == WSL_CURRENT_REASON,
                    "WSL2 guest root RAM usage is unobservable",
                )
            _require(fact["provenance"] == raw_ref, "fact provenance mismatch")
            _require(
                (expected is None and fact["state"] in ("unavailable", "unsupported"))
                or (expected is not None and fact["state"] == "measured" and fact["value"] == expected),
                "derived admission fact mismatch: " + key,
            )
        _require({g["path"] for g in admission["cgroups"]} == set(groups), "admission ancestry mismatch")
        for group in admission["cgroups"]:
            parsed = groups[group["path"]]
            for key, expected in (
                ("cpu_quota_us", parsed["quota"]),
                ("cpu_period_us", parsed["period"]),
                ("cpuset", parsed["cpuset"]),
                ("memory_limit_bytes", parsed["limit"]),
            ):
                fact = group[key]
                if (native or wsl) and group["path"] == raw["cgroup_root"] and key != "cpuset":
                    reason = "native cgroup v2 root has no controller limit" if native else WSL_LIMIT_REASON
                    _require(
                        fact == {"provenance": raw_ref, "state": "unsupported", "value": None, "reason": reason},
                        "WSL2 root controller state mismatch",
                    )
                    continue
                _require(
                    fact["provenance"] == raw_ref
                    and (
                        (expected is None and fact["state"] == "unlimited")
                        or (expected is not None and fact["state"] == "measured" and fact["value"] == expected)
                    ),
                    "derived cgroup fact mismatch",
                )
        devices = [{**device, "mapping_provenance": raw_ref} for device in raw["devices"]]
        _require(_typed_equal(devices, admission["devices"]), "device provenance/mapping mismatch")
        if self.spec["profile"] == "cpu":
            _require(
                raw["devices"] == []
                and not drivers
                and all(raw[key] is None for key in ("torch_origin", "torch_build", "cuda_runtime", "driver", "gpu_topology")),
                "CPU discovery touched device backend",
            )
        else:
            torch = next((d for d in self.environment["dependencies"] if d["name"] == "torch"), None)
            driver = next((d for d in self.environment["dependencies"] if d["name"] == "nvidia-smi"), None)
            _require(torch is not None and driver is not None and raw["torch_origin"] == torch["reference"], "unpinned CUDA backend")
            _require(
                raw["torch_build"] == self.environment["torch_build"]["value"]
                and raw["cuda_runtime"] == self.environment["cuda_runtime"]["value"]
                and raw["driver"] == self.environment["driver"]["value"],
                "CUDA backend version mismatch",
            )
            _require(drivers, "missing CUDA backend observations")
            previous = native[0]["end"]
            for command in drivers:
                _require(
                    set(command) == {"argv", "executable", "identity", "start", "end", "exit_code", "stdout", "stderr", "errors"},
                    "closed backend command",
                )
                validate_record("reference", command["executable"])
                _require(
                    type(command["argv"]) is list and command["argv"] and all(type(item) is str and item for item in command["argv"]),
                    "invalid backend argv",
                )
                _require(
                    command["executable"] == driver["reference"] and command["argv"][0] == driver["reference"]["path"],
                    "backend executable mismatch",
                )
                _child_identity(command["identity"], raw["identity"])
                _require(
                    type(command["exit_code"]) is int
                    and type(command["errors"]) is list
                    and all(type(item) is str for item in command["errors"])
                    and type(command["stdout"]) is str
                    and type(command["stderr"]) is str,
                    "invalid backend result",
                )
                if command["argv"] != [driver["reference"]["path"], "topo", "-m"]:
                    _require(command["exit_code"] == 0 and not command["errors"], "mandatory backend command failed")
                _require(previous <= _timestamp(command["start"]) <= _timestamp(command["end"]) <= wrapper["end"], "backend clock rollback")
                previous = command["end"]
        self.wrapper = wrapper
        self.raw = raw
        self.raw_ref = raw_ref
        _require(set(admission["affinity"]["value"]) == set(a["authorized_cpu_ids"]), "admission affinity outside allocation")
        for key, available in measured.items():
            maximum = max(0, min(available, a["capacity"][key]) - admission["reserve"][key] - a["overhead"][key])
            _require(admission["admitted_budget"][key] == maximum, "admitted budget differs from sealed measurements/allocation")

    def capture_sources(self):
        """Validate the root-pinned capture graph, including its unlinked siblings.

        The external manifest pin authenticates root's orchestration assertion.
        These checks cannot prove arbitrary-writer exclusion or genuine process
        observations from JSON alone; root must inspect the retained evidence.
        """
        manifest = self.capture_custody
        directory = _canonical_path(manifest["capture_directory"])
        _require(directory == Path(self.spec_ref["path"]).parent and manifest["authority"] == "root", "capture root authority mismatch")
        _require(not Path(self.capture_custody_ref["path"]).is_relative_to(directory), "custody manifest inside producer directory")
        for key in ("authorized_root", "output_root", "scratch_root", "lease_root"):
            root = Path(self.spec[key])
            _require(not (directory.is_relative_to(root) or root.is_relative_to(directory)), "capture directory overlaps execution roots")
        retained = {}

        def retain(reference):
            validate_record("reference", reference)
            path = reference["path"]
            _require(path not in retained or _typed_equal(retained[path], reference), "conflicting capture reference")
            retained[path] = reference

        retain(self.capture_custody_ref)
        for key, expected in (
            ("candidate", self.spec["candidate"]),
            ("request", self.admission["request"]),
            ("dependencies", self.spec["dependencies"]),
            ("git", self.git_ref),
            ("spec", self.spec_ref),
            ("admission", self.spec["admission"]),
            ("terminal", self.capture_terminal_ref),
        ):
            retain(manifest[key])
            _require(_typed_equal(manifest[key], expected), "root capture binding mismatch: " + key)
        _require(type(manifest["tools"]) is list and _typed_equal(manifest["tools"], self.spec["tools"]), "root capture tool mismatch")
        for entry in manifest["tools"]:
            validate_record("named-reference", entry)
            retain(entry["reference"])
        for reference in (
            self.candidate["registry"],
            self.candidate["availability"],
            self.spec["source_freeze"],
            self.request["interpreter"],
            *self.inputs,
        ):
            retain(reference)
        for dependency in self.environment["dependencies"]:
            retain(dependency["reference"])
        _require(type(manifest["siblings"]) is list and len(manifest["siblings"]) == len(CAPTURE_SIBLINGS), "capture sibling cardinality")
        for reference, name in zip(manifest["siblings"], CAPTURE_SIBLINGS):
            retain(reference)
            _require(reference["path"] == str(directory / name), "capture sibling path/order mismatch")
        self.capture_sibling_refs = manifest["siblings"]
        for reference, name in (
            (self.spec_ref, "spec.json"),
            (self.spec["admission"], "admission.json"),
            (self.capture_terminal_ref, "result.json"),
            (self.admission["discovery_process"], "discovery-command.json"),
            (self.raw_ref, "discovery.json"),
        ):
            retain(reference)
            _require(reference["path"] == str(directory / name), "capture producer reference path mismatch")
        expected_names = set(CAPTURE_SIBLINGS) | {"spec.json", "admission.json", "result.json", "discovery-command.json", "discovery.json"}
        _require({entry.name for entry in directory.iterdir()} == expected_names, "capture producer file inventory mismatch")
        validate_record("identity", manifest["capture_identity"])
        _require(_typed_equal(manifest["capture_identity"], self.wrapper["capture_identity"]), "root capture identity mismatch")
        namespace = manifest["namespace"]
        _require(type(namespace) is dict and set(namespace) == {"start", "end", "mechanism", "evidence"}, "closed capture namespace")
        _require(namespace["mechanism"] == "root-orchestration-sole-writer", "unsupported capture namespace assurance")
        _require(_timestamp(namespace["start"]) < _timestamp(namespace["end"]), "invalid capture namespace interval")
        retain(manifest["publication"])
        retain(namespace["evidence"])
        publication = _read(manifest["publication"])
        lease = _read(namespace["evidence"])
        _closed(
            publication,
            "capture_directory capture_tool request capture_identity controller_identity argv cwd launched_at "
            "identity_observed_at wait_observed_at wait_method exit_code terminal terminal_observed_at evidence",
            "bac-root-p1-producer-wait-v1",
        )
        _closed(
            lease,
            "authorization capture_directory source_authorization request owner mechanism start end absent_before_launch_at "
            "directory_observed_at directory_identity authorized_writers evidence",
            "bac-root-p1-capture-namespace-lease-v1",
        )
        capture = next(item["reference"] for item in manifest["tools"] if item["name"] == "capture")
        protocol_ref = next(item["reference"] for item in manifest["tools"] if item["name"] == "protocol")
        for row in (publication, lease):
            _require(row["capture_directory"] == str(directory), "root custody record directory mismatch")
            retain(row["request"])
            _require(_typed_equal(row["request"], manifest["request"]), "root custody record request mismatch")
            _require(type(row["evidence"]) is list and row["evidence"], "missing root custody observations")
            _unique([reference["path"] for reference in row["evidence"]], "duplicate root custody observation")
            for reference in row["evidence"]:
                retain(reference)
        for reference in (publication["capture_tool"], publication["terminal"], lease["authorization"], lease["source_authorization"]):
            retain(reference)
        _require(
            _typed_equal(publication["capture_tool"], capture)
            and _typed_equal(publication["terminal"], self.capture_terminal_ref)
            and _typed_equal(publication["capture_identity"], manifest["capture_identity"]),
            "producer publication binding mismatch",
        )
        _child_identity(publication["capture_identity"], publication["controller_identity"])
        expected_argv = [
            self.request["interpreter"]["path"],
            "-I",
            "-B",
            "-c",
            CAPTURE_BOOTSTRAP,
            manifest["candidate"]["path"],
            manifest["request"]["path"],
            str(directory),
            capture["path"],
            protocol_ref["path"],
        ]
        _require(
            _typed_equal(publication["argv"], expected_argv) and publication["cwd"] == str(Path(capture["path"]).parent),
            "producer invocation differs from root-approved description",
        )
        _require(
            publication["wait_method"] == "direct-child-wait" and type(publication["exit_code"]) is int and publication["exit_code"] == 0,
            "producer successful direct-child wait missing",
        )
        _require(
            lease["owner"] == "root" and _typed_equal(lease["authorized_writers"], ["p1-producer-until-wait"]),
            "unauthorized capture writer",
        )
        _require(all(_typed_equal(lease[key], namespace[key]) for key in ("start", "end", "mechanism")), "namespace lease binding mismatch")
        _require(_typed_equal(lease["source_authorization"], self.freeze["grant"]), "capture lease omits source authorization")
        identity = lease["directory_identity"]
        _require(
            type(identity) is dict
            and set(identity) == {"device", "inode"}
            and all(type(value) is int and value >= 0 for value in identity.values()),
            "invalid capture directory identity",
        )
        for row, keys in (
            (publication, ("launched_at", "identity_observed_at", "wait_observed_at", "terminal_observed_at")),
            (lease, ("absent_before_launch_at", "directory_observed_at")),
        ):
            for key in keys:
                _timestamp(row[key])
        sealed = _timestamp(manifest["sealed_at"])
        _require(
            namespace["start"]
            <= lease["absent_before_launch_at"]
            <= publication["launched_at"]
            <= publication["identity_observed_at"]
            <= publication["wait_observed_at"]
            <= publication["terminal_observed_at"]
            <= sealed
            <= namespace["end"],
            "producer publication chronology mismatch",
        )
        _require(publication["wait_observed_at"] <= lease["directory_observed_at"] <= sealed, "post-wait directory chronology mismatch")
        # Custody records and raw controller observations cannot be producer writes.
        external = [
            self.capture_custody_ref,
            manifest["publication"],
            namespace["evidence"],
            lease["authorization"],
            lease["source_authorization"],
            *publication["evidence"],
            *lease["evidence"],
        ]
        _require(
            all(not Path(reference["path"]).is_relative_to(directory) for reference in external), "root evidence inside producer directory"
        )
        start, before, after, before_commands, after_commands = [_read(reference) for reference in self.capture_sibling_refs]
        _require(type(start) is dict and set(start) == {"at", "candidate", "request", "tools", "dependencies"}, "closed capture start")
        for key in ("candidate", "request", "dependencies"):
            validate_record("reference", start[key])
            _require(_typed_equal(start[key], manifest[key]), "capture start binding mismatch")
        _require(_typed_equal(start["tools"], manifest["tools"]), "capture start tool mismatch")
        _require(publication["launched_at"] <= _timestamp(start["at"]), "capture start precedes producer launch")
        _require(_timestamp(self.admission["at"]) <= publication["wait_observed_at"], "capture admission after producer wait")
        availability = _read(self.candidate["availability"])
        _closed(availability, "worktrees", "bac-hardware-availability-v1")
        registry_bytes = Path(self.candidate["registry"]["path"]).read_bytes()
        tails = [
            ["rev-parse", "HEAD"],
            ["diff-index", "--cached", "--quiet", self.candidate["tree"], "--"],
            ["worktree", "list", "--porcelain"],
        ]
        for source, commands, lower, upper in (
            (before, before_commands, start["at"], self.wrapper["start"]),
            (after, after_commands, self.wrapper["end"], self.admission["at"]),
        ):
            _require(
                type(source) is dict and set(source) == {"at", "head", "tree", "inventory", "registry", "availability"},
                "closed capture source",
            )
            _require(lower <= _timestamp(source["at"]) <= upper, "capture source chronology mismatch")
            _require(
                source["head"] == self.candidate["head"] and source["tree"] == self.candidate["tree"], "capture source HEAD/tree mismatch"
            )
            _require(type(source["inventory"]) is list and _typed_equal(source["inventory"], self.inputs), "capture ordered input mismatch")
            for reference in source["inventory"]:
                validate_record("reference", reference)
            _require(
                type(source["registry"]) is str and source["registry"].encode("utf-8", "surrogateescape") == registry_bytes,
                "capture source registry mismatch",
            )
            _require(type(source["availability"]) is list, "invalid capture availability")
            paths = []
            for line in source["registry"].splitlines():
                if line.startswith("worktree "):
                    path = line[9:]
                    _canonical_path(path)
                    _require(not any(char in path for char in ('"', "\\", "\t")), "unsupported capture registry path")
                    paths.append(path)
            _unique(paths, "duplicate capture worktree")
            for row in source["availability"]:
                _require(
                    type(row) is dict and set(row) == {"path", "directory_exists"} and type(row["directory_exists"]) is bool,
                    "closed capture availability row",
                )
                _canonical_path(row["path"])
            expected = [{"path": path, "directory_exists": Path(path).is_dir()} for path in paths]
            _require(
                _typed_equal(source["availability"], availability["worktrees"]) and _typed_equal(source["availability"], expected),
                "capture availability mismatch",
            )
            _require(type(commands) is list and len(commands) == 3, "capture source Git cardinality")
            previous = lower
            for row, tail in zip(commands, tails):
                _native_git_command(
                    row,
                    git_ref=self.git_ref,
                    argv=_git_argv(self.spec["authorized_root"], tail, self.git_ref),
                    cwd=self.spec["authorized_root"],
                    parent_identity=manifest["capture_identity"],
                    lower=previous,
                    upper=source["at"],
                )
                previous = row["end"]
            _require(
                commands[0]["stdout"].strip() == source["head"] and commands[2]["stdout"] == source["registry"],
                "capture source Git output mismatch",
            )
        self.capture_lease = lease
        self.capture_publication = publication
        self.capture_refs = list(retained.values())
        descriptor = _directory(manifest["capture_directory"])
        try:
            self.capture_file_identities = self._capture_storage(descriptor)
            _same_directory(manifest["capture_directory"], descriptor)
        finally:
            os.close(descriptor)
        self.capture_boundary()

    def _capture_storage(self, descriptor):
        """Observe actual retained allocation, never reconstruct P1's earlier projection."""
        directory = os.fstat(descriptor)
        names = set(CAPTURE_SIBLINGS) | {"spec.json", "admission.json", "result.json", "discovery-command.json", "discovery.json"}
        _require(set(os.listdir(descriptor)) == names, "capture producer file inventory changed")
        allocated_bytes = directory.st_blocks * 512
        identities = {}
        for name in sorted(names):
            item = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
            _require(
                stat.S_ISREG(item.st_mode) and item.st_nlink == 1 and item.st_dev == directory.st_dev,
                "capture storage requires distinct regular files in its capacity pool",
            )
            identities[name] = (item.st_dev, item.st_ino)
            allocated_bytes += item.st_blocks * 512
        _require(len(set(identities.values())) == len(names), "capture files share an inode")
        overhead = self.allocation["overhead"]
        _require(
            allocated_bytes <= overhead["scratch_bytes"] and len(names) + 1 <= overhead["scratch_inodes"],
            "retained capture footprint exceeds allocation overhead",
        )
        for key in ("output_root", "scratch_root"):
            root = _directory(self.spec[key])
            try:
                _require(os.fstat(root).st_dev == directory.st_dev, "capture/output/scratch capacity pools differ")
                _same_directory(self.spec[key], root)
            finally:
                os.close(root)
        return identities

    def capture_boundary(self):
        """Rehash the finite custody closure and recheck the current lease boundary."""
        manifest = self.capture_custody
        _require(manifest["sealed_at"] <= _utc() <= manifest["namespace"]["end"], "capture custody deadline inactive")
        descriptor = _directory(manifest["capture_directory"])
        try:
            actual = os.fstat(descriptor)
            _require(
                _typed_equal(self.capture_lease["directory_identity"], {"device": actual.st_dev, "inode": actual.st_ino}),
                "capture directory identity changed",
            )
            for reference in self.capture_refs:
                validate_record("reference", reference)
            _require(self._capture_storage(descriptor) == self.capture_file_identities, "capture file identity changed")
            _same_directory(manifest["capture_directory"], descriptor)
            _require(manifest["sealed_at"] <= _utc() <= manifest["namespace"]["end"], "capture custody deadline expired")
        finally:
            os.close(descriptor)

    def source(self, attempt, pending, active):
        s = self.spec
        self.capture_boundary()
        self.allocation_lease.check()
        validate_record("reference", self.spec_ref)
        validate_record("reference", self.capture_terminal_ref)
        validate_spec(s)
        validate_record("environment", self.environment)
        validate_record("reference", self.raw_ref)
        validate_record("reference", self.admission["discovery_process"])
        for ref in (self.freeze["grant"], self.grant["allocation_grant"], *self.grant["cpu_reservation_evidence"]):
            validate_record("reference", ref)
        _active(self.grant)
        _active(self.allocation)
        if self.partition is not None:
            _active(self.partition)
            validate_record("reference", self.allocation["partition_evidence"][0])
        _require(
            self.freeze["start"] <= _utc() and (self.freeze["end"]["state"] == "unavailable" or _utc() <= self.freeze["end"]["value"]),
            "inactive source freeze",
        )
        actual = _identity(os.getpid())
        _require(
            actual["host"] == self.allocation["host"] and actual["boot_id"] == self.allocation["boot_id"], "allocation host/boot mismatch"
        )
        self.affinity(os.getpid())
        # Already resident/allocated owned resources are absent from free headroom.
        # Bracket its sample and use only the smaller observed ownership credit.
        before_ram, before_storage = _owned_resources(s, self.spec_ref, active)
        available = _live_capacity(self.raw, s["scratch_root"])
        after_ram, after_storage = _owned_resources(s, self.spec_ref, active)
        ram = {key: min(value, after_ram.get(key, 0)) for key, value in before_ram.items()}
        storage = {
            name: {key: min(value, after_storage.get(name, {}).get(key, 0)) for key, value in values.items()}
            for name, values in before_storage.items()
        }
        required = _remaining_resources(
            s["jobs"],
            [j["id"] for j in pending],
            [v["job"]["id"] for v in active],
            s["job_concurrency"],
            self.allocation["overhead"],
            self.request["reserve"],
            ram,
            storage,
        )
        for key in RESOURCE_KEYS:
            _require(available[key] >= required[key], "current capacity below remaining reservation: " + key)
        head = _git(s["authorized_root"], ["rev-parse", "HEAD"], git_ref=self.git_ref).strip()
        _require(head == self.candidate["head"], "source HEAD drift")
        _git(s["authorized_root"], ["diff-index", "--cached", "--quiet", self.candidate["tree"], "--"], git_ref=self.git_ref)
        _git(s["authorized_root"], ["diff", "--quiet", "--"], git_ref=self.git_ref)
        registry = _git(s["authorized_root"], ["worktree", "list", "--porcelain"], git_ref=self.git_ref)
        _require(registry.encode() == Path(self.candidate["registry"]["path"]).read_bytes(), "worktree registry changed")
        paths = []
        for line in registry.splitlines():
            if line.startswith("worktree "):
                path = line[9:]
                _require(path.startswith("/") and not any(c in path for c in ('"', "\\", "\t")), "unsupported registry path encoding")
                paths.append(path)
        availability = _read(self.candidate["availability"])
        _closed(availability, "worktrees", "bac-hardware-availability-v1")
        _require(
            availability["worktrees"] == [{"path": path, "directory_exists": Path(path).is_dir()} for path in paths],
            "worktree availability changed",
        )
        observed = [file_reference(Path(v["path"])) for v in self.inputs]
        _require(observed == self.inputs, "source inventory drift")
        record = {
            "schema": "bac-hardware-v1",
            "kind": "source-witness",
            "candidate": s["candidate"],
            "source_freeze": s["source_freeze"],
            "head": head,
            "tree": self.candidate["tree"],
            "inventory": observed,
            "at": _utc(),
            "process_identity": actual,
        }
        validate_record("source-witness", record)
        self.sequence += 1
        ref = attempt.write_attempt(f"source-{self.sequence:04d}.json", record)
        self.witnesses.append(ref)
        self.capture_boundary()
        return ref

    def affinity(self, pid):
        actual = sorted(os.sched_getaffinity(pid))
        _require(set(actual) == set(self.allocation["authorized_cpu_ids"]), "actual affinity differs from authorized allocation")
        return actual

    def identity_policy(self, job):
        options = ("--bac-identity-policy", "--bac-identity-policy-sha256")
        if not any(option in job["argv"] for option in options):
            _require(job["xdist_workers"] == 0, "worker jobs require sealed identity policy")
            return None
        values = []
        for option in options:
            _require(job["argv"].count(option) == 1, "ambiguous identity policy option")
            index = job["argv"].index(option)
            _require(index + 1 < len(job["argv"]), "missing identity policy option value")
            values.append(job["argv"][index + 1])
        reference = file_reference(Path(values[0]))
        _require(reference["sha256"] == values[1], "identity policy hash mismatch")
        _require(reference["path"] not in {r["path"] for r in self.inputs}, "identity policy creates candidate reference cycle")
        policy = _read(reference)
        _closed(
            policy,
            "spec_path command_path runtime_path job_id role_id required_imports worker_roles environment_delta",
            "bac-hardware-identity-policy-v1",
        )
        _require(
            policy["spec_path"] == self.spec_ref["path"]
            and policy["job_id"] == job["id"]
            and policy["command_path"] == str(Path(job["output"]) / "command.json")
            and policy["runtime_path"] == str(Path(job["output"]) / "runtime-context.json"),
            "identity policy path/job mismatch",
        )
        roles = {r["id"]: r for r in job["roles"]}
        _require(policy["role_id"] in roles and roles[policy["role_id"]]["role"] == "controller", "policy controller role mismatch")
        _require(
            type(policy["worker_roles"]) is list and len(policy["worker_roles"]) == job["xdist_workers"], "policy worker inventory mismatch"
        )
        for role_id in set(policy["worker_roles"]):
            _require(
                role_id in roles
                and roles[role_id]["role"] == "worker"
                and policy["worker_roles"].count(role_id) == roles[role_id]["count"],
                "policy worker role mismatch",
            )
        _environment_expected(job["environment"], policy["environment_delta"], None)
        _require(type(policy["required_imports"]) is list, "invalid required imports")
        _unique([entry["name"] for entry in policy["required_imports"]], "duplicate required import")
        for entry in policy["required_imports"]:
            _require(
                set(entry) == {"name", "reference", "phases"}
                and type(entry["name"]) is str
                and entry["name"]
                and type(entry["phases"]) is list
                and entry["phases"]
                and set(entry["phases"]) <= {"start", "end"},
                "invalid import policy",
            )
            _unique(entry["phases"], "duplicate import phase")
            validate_record("reference", entry["reference"])
        return (reference, policy)

    def prepare_identity(self, job, attempt, source):
        selected = self.policies[job["id"]]
        if selected is None:
            return
        reference, policy = selected
        validate_record("reference", reference)
        witness = _read(source, "source-witness")
        runtime = {
            "schema": "bac-hardware-identity-runtime-v1",
            "spec": self.spec_ref,
            "command": self.commands[job["id"]],
            "trusted_grant": self.freeze["grant"],
            "policy": reference,
            "runner_identity": witness["process_identity"],
            "runner_source_start": source,
        }
        attempt.write(job["id"], "runtime-context.json", runtime)
        self.runtimes[job["id"]] = file_reference(Path(policy["runtime_path"]))

    def process_context(self, job, record, role, envelope):
        self._process_context(job, record, role, envelope, set())

    def _process_context(self, job, record, role, envelope, ancestry):
        selected = self.policies[job["id"]]
        _require(selected is not None, "process lacks root-sealed identity policy")
        policy_ref, policy = selected
        raw_ref = record["intra_op"]["provenance"]
        _require(
            raw_ref == record["inter_op"]["provenance"] == record["debug"]["provenance"] and raw_ref in envelope["inventory"],
            "process raw provenance missing",
        )
        _require(
            raw_ref["path"] == str(Path(job["output"]) / f"process-{record['process_id']}-observation-{record['phase']}.json"),
            "unexpected raw observation path",
        )
        raw = _read(raw_ref)
        _closed(
            raw,
            "context identity phase environment worker_identity torch_loaded cuda_marker observation_limit at "
            "python_debug python_optimize torch_anomaly source_method recorder_mode "
            "module_names_before_sha256 module_names_after_sha256 owner_claim sampler",
            "bac-hardware-process-observation-v2",
        )
        for key in ("identity", "phase", "environment", "at"):
            _require(raw[key] == record[key], "raw/process observation mismatch")
        _require(
            type(raw["torch_loaded"]) is bool
            and (raw["cuda_marker"] is None or type(raw["cuda_marker"]) is bool)
            and type(raw["observation_limit"]) is str
            and raw["observation_limit"],
            "invalid raw observation facts",
        )
        _require(
            raw["python_debug"] is True and type(raw["python_optimize"]) is int and raw["python_optimize"] == 0,
            "Python assertions/optimization mismatch",
        )
        guard = role["role"] == "fork-guard"
        _require(
            raw["source_method"] == "direct-git" and raw["recorder_mode"] == ("fork-guard" if guard else "ordinary"),
            "unsupported raw source/recorder mode",
        )
        for key in ("module_names_before_sha256", "module_names_after_sha256"):
            _require(type(raw[key]) is str and re.fullmatch("[0-9a-f]{64}", raw[key]) is not None, "invalid module-name digest")
        owner = guard or role["role"] in ("spawn-child", "work-child", "discovery", "observer")
        if not guard:
            _require(raw["sampler"] == [], "ordinary process has fork sampler evidence")
        if not owner:
            _require(raw["owner_claim"] == [], "ordinary delegated process has owner evidence")
        anomaly = raw["torch_anomaly"]
        _require(type(anomaly) is dict and set(anomaly) == {"state", "value", "reason"}, "closed anomaly observation")
        if not guard:
            _require(
                record["debug"]["state"] == "measured"
                and record["debug"]["value"] is raw["python_debug"]
                and record["debug"]["reason"] == ""
                and role["debug"] is raw["python_debug"],
                "Python debug fact mismatch",
            )
        context = raw["context"]
        _closed(
            context,
            'spec command trusted_grant job_id role_id required_imports worker_roles environment_delta parent_start '
            'replacement_start lifecycle worker_identity policy runtime',
            "bac-hardware-identity-context-v1",
        )
        _require(
            context["spec"] == self.spec_ref
            and context["command"] == self.commands[job["id"]]
            and context["trusted_grant"] == self.freeze["grant"]
            and context["job_id"] == job["id"]
            and context["role_id"] == role["id"],
            "runtime context binding mismatch",
        )
        if not owner:
            _require(
                context["policy"] == [policy_ref] and context["runtime"] == [self.runtimes[job["id"]]],
                "missing delegated runtime authority",
            )
        for reference in context["policy"] + context["runtime"]:
            validate_record("reference", reference)
        for key in ("required_imports", "worker_roles", "environment_delta"):
            _require(context[key] == policy[key], "derived context changed static policy")
        for key in ("parent_start", "replacement_start", "lifecycle"):
            _require(type(context[key]) is list and len(context[key]) <= 1, "invalid lifecycle cardinality")
        worker = context["worker_identity"]
        _require(raw["worker_identity"] == worker, "raw/context worker identity mismatch")
        if role["role"] == "controller":
            _require(
                record["identity"] == self.processes[job["id"]] and record["argv"] == job["argv"] and record["cwd"] == job["cwd"],
                "actual controller identity/command mismatch",
            )
            _require(
                role["id"] == policy["role_id"]
                and worker is None
                and not any(context[k] for k in ("parent_start", "replacement_start", "lifecycle")),
                "controller context changed",
            )
        elif role["role"] == "worker":
            _require(
                worker is not None
                and role["id"] in policy["worker_roles"]
                and len(context["parent_start"]) == len(context["lifecycle"]) == 1,
                "worker lineage missing",
            )
            _require(worker["workercount"] == job["xdist_workers"], "worker count mismatch")
            parent = _read(context["parent_start"][0], "process")
            _require(
                parent["phase"] == "start"
                and parent["role"] == "controller"
                and parent["identity"] == self.processes[job["id"]]
                and record["identity"]["ppid"] == parent["identity"]["pid"]
                and parent["spec"] == self.spec_ref,
                "worker/controller ancestry mismatch",
            )
            configure = self.lifecycle(context["lifecycle"][0])
            _require(
                configure["phase"] == "configure"
                and configure["controller_start"] == context["parent_start"][0]
                and configure["role_id"] == role["id"]
                and configure["worker_identity"] == worker
                and configure["predecessor_start"] == context["replacement_start"]
                and configure["process_start"] == []
                and configure["error"] == ""
                and parent["at"] <= configure["at"] <= record["at"],
                "worker configure binding mismatch",
            )
            if context["replacement_start"]:
                _require(len(configure["prior_lifecycle"]) == 1, "replacement missing down lifecycle")
                down = self.lifecycle(configure["prior_lifecycle"][0])
                _require(
                    down["phase"] == "down"
                    and down["error"]
                    and down["process_start"] == context["replacement_start"]
                    and down["controller_start"] == context["parent_start"][0]
                    and down["role_id"] == role["id"]
                    and down["at"] <= configure["at"],
                    "replacement predecessor mismatch",
                )
                predecessor = _read(context["replacement_start"][0], "process")
                _require(
                    predecessor["phase"] == "start"
                    and predecessor["role_id"] == role["id"]
                    and predecessor["identity"] != record["identity"]
                    and predecessor["spec"] == self.spec_ref,
                    "replacement process mismatch",
                )
            else:
                _require(configure["prior_lifecycle"] == [], "initial worker has replacement history")
        elif owner:
            launch = self.owner_context(job, record, role, raw, envelope, ancestry)
            if guard:
                self.owner_sampler(job, record, role, raw, launch, envelope)
        else:
            raise ValueError("child identity requires separately accepted owner context integration")
        if not owner:
            _require(
                record["environment"] == _environment_expected(job["environment"], policy["environment_delta"], worker),
                "actual environment differs from delegated policy",
            )
        for entry in policy["required_imports"]:
            if record["phase"] in entry["phases"]:
                _require({"name": entry["name"], "reference": entry["reference"]} in record["imports"], "required process import missing")
        if guard:
            reason = "guard-only: no Torch/CUDA calls permitted"
            _require(
                raw["cuda_marker"] is None
                and raw["observation_limit"] == reason
                and anomaly == {"state": "unavailable", "value": None, "reason": reason}
                and all(
                    record[k]["state"] == "unavailable" and record[k]["value"] is None and record[k]["reason"] == reason
                    for k in ("intra_op", "inter_op", "debug")
                ),
                "guard runtime observations forbidden",
            )
            return
        work = role["observer"] == "work" or role["torch_policy"] == "work"
        if not raw["torch_loaded"]:
            limit = "Torch absent; no import or runtime configuration observation"
            _require(
                record["torch_observation"] == "not-loaded"
                and record["cuda_observation"] == "uninitialized"
                and raw["cuda_marker"] is None,
                "absent Torch observation mismatch",
            )
            _require(record["phase"] == "start" or not work, "work END lacks mandatory runtime observations")
            _require(
                all(
                    record[key]["state"] == "unavailable" and record[key]["value"] is None and record[key]["reason"] == limit
                    for key in ("intra_op", "inter_op")
                ),
                "absent Torch fabricated runtime facts",
            )
            _require(
                anomaly == {"state": "unavailable", "value": None, "reason": limit} and raw["observation_limit"] == limit,
                "absent Torch anomaly observation mismatch",
            )
        elif work:
            _require(
                record["torch_observation"] == "work" and all(record[key]["state"] == "measured" for key in ("intra_op", "inter_op")),
                "work runtime observations missing",
            )
            _require(
                anomaly["state"] == "measured"
                and type(anomaly["value"]) is bool
                and anomaly["reason"] == ""
                and raw["observation_limit"] == "loaded Torch initialization state only, not independent proof of native device work",
                "work anomaly observation mismatch",
            )
        else:
            limit = "loaded Torch initialization marker only, not every native CUDA context; runtime calls prohibited"
            _require(
                record["torch_observation"] == "loaded-without-calls"
                and type(raw["cuda_marker"]) is bool
                and role["torch_policy"] == "observe-loaded"
                and all(
                    record[key]["state"] == "unavailable" and record[key]["value"] is None and record[key]["reason"] == limit
                    for key in ("intra_op", "inter_op")
                ),
                "observer runtime calls/facts forbidden",
            )
            _require(
                anomaly == {"state": "unavailable", "value": None, "reason": limit} and raw["observation_limit"] == limit,
                "observer anomaly observation mismatch",
            )
        if raw["torch_loaded"]:
            _require(
                type(raw["cuda_marker"]) is bool
                and record["cuda_observation"] == ("initialized" if raw["cuda_marker"] else "uninitialized"),
                "CUDA marker/observation mismatch",
            )
        if role["cuda_policy"] == "no-initialize":
            _require(record["cuda_observation"] == "uninitialized", "uninitialized role initialized CUDA")

    def owner_context(self, job, record, role, raw, envelope, ancestry):
        """Validate owner ancestry only, not sampler or source-owned actions.

        Sampler correspondence is checked separately by owner_sampler. All
        ancestry is derived from declared, hash-verified START records; no empty
        delegated-policy list or claimed start method can acquire authority.
        """
        validate_record("process", record)
        context = raw["context"]
        _require(
            context["worker_identity"] is None
            and context["replacement_start"] == []
            and context["policy"] == context["runtime"] == []
            and len(context["parent_start"]) == len(context["lifecycle"]) == 1,
            "owner context derivation mismatch",
        )
        _require(type(raw["owner_claim"]) is list and len(raw["owner_claim"]) == 1, "owner claim cardinality")
        process_ref = file_reference(Path(job["output"]) / f"process-{record['process_id']}-{record['phase']}.json")
        _require(
            process_ref in envelope["process_records"] and _read(process_ref, "process") == record, "owner process declaration missing"
        )
        key = (process_ref["path"], process_ref["bytes"], process_ref["sha256"])
        _require(key not in ancestry, "owner ancestry cycle")
        ancestry = ancestry | {key}
        launch_ref = context["lifecycle"][0]
        launch = _read(launch_ref)
        _closed(
            launch,
            "spec command owner_contract parent_process source_witness parent_identity parent_argv case_id pytest_phase "
            "child_role_id instance_id start_method environment python_assertions_enabled inherited_imports module_names_sha256 "
            "sampler_policy owner_deadline_ns sampler_cutoff_ns at monotonic_ns",
            "bac-hardware-owner-launch-v1",
        )
        instance = launch["instance_id"]
        _require(
            type(instance) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", instance) is not None, "invalid owner instance"
        )
        _require(launch_ref["path"] == str(Path(job["output"]) / f"owner-launch-{instance}.json"), "owner launch path mismatch")
        validate_record("reference", launch["source_witness"])
        _require(
            launch["source_witness"]["path"] == str(Path(job["output"]) / f"source-launch-{instance}.json"),
            "owner launch source path mismatch",
        )
        _require(
            launch["spec"] == self.spec_ref
            and launch["command"] == self.commands[job["id"]]
            and launch["child_role_id"] == role["id"]
            and launch["pytest_phase"] == "call"
            and launch["python_assertions_enabled"] is True,
            "owner launch authority mismatch",
        )
        guard = role["role"] == "fork-guard"
        if guard:
            _require(
                launch["start_method"] == "fork"
                and type(launch["sampler_policy"]) is list
                and len(launch["sampler_policy"]) == 1
                and launch["sampler_policy"][0] in job["prerequisites"],
                "fork owner policy declaration mismatch",
            )
            validate_record("reference", launch["sampler_policy"][0])
            _require(
                all(type(launch[k]) is int and launch[k] > 0 for k in ("owner_deadline_ns", "sampler_cutoff_ns")),
                "invalid fork declared deadline",
            )
            _require(
                record["argv"] == launch["parent_argv"]
                and raw["module_names_before_sha256"] == raw["module_names_after_sha256"] == launch["module_names_sha256"],
                "fork inherited argv/modules mismatch",
            )
        else:
            _require(
                role["role"] in ("spawn-child", "work-child", "discovery", "observer")
                and launch["start_method"] == "spawn"
                and launch["sampler_policy"] == []
                and launch["owner_deadline_ns"] is None
                and launch["sampler_cutoff_ns"] is None,
                "spawn owner profile mismatch",
            )
        _require(
            type(launch["module_names_sha256"]) is str and re.fullmatch("[0-9a-f]{64}", launch["module_names_sha256"]) is not None,
            "invalid launch module digest",
        )
        _require(
            type(launch["parent_argv"]) is list
            and launch["parent_argv"]
            and all(type(x) is str and x and "\x00" not in x for x in launch["parent_argv"]),
            "invalid owner parent argv",
        )
        _require(type(launch["inherited_imports"]) is list, "invalid inherited imports")
        for entry in launch["inherited_imports"]:
            validate_record("named-reference", entry)
        _unique([entry["name"] for entry in launch["inherited_imports"]], "duplicate inherited import")
        allowed_imports = {entry["path"]: entry for entry in self.inputs}
        allowed_imports.update({entry["reference"]["path"]: entry["reference"] for entry in self.environment["dependencies"]})
        required_imports = {entry["name"]: entry for entry in context["required_imports"]}
        for observed_imports in (launch["inherited_imports"], record["imports"]):
            for entry in observed_imports:
                reference = entry["reference"]
                path = Path(reference["path"])
                _require(allowed_imports.get(reference["path"]) == reference, "owner inherited import is not frozen")
                in_source = path.is_relative_to(Path(self.candidate["authorized_root"]))
                _require(
                    not in_source or any(path.is_relative_to(Path(root)) for root in self.candidate["import_roots"]),
                    "owner inherited import outside import roots",
                )
                _require(in_source or entry["name"] in required_imports, "owner unrequested external import")
                if entry["name"] in required_imports:
                    _require(reference == required_imports[entry["name"]]["reference"], "owner required import reference mismatch")
        for entry in context["required_imports"]:
            if "end" in entry["phases"]:
                _require(
                    {"name": entry["name"], "reference": entry["reference"]} in launch["inherited_imports"],
                    "owner launch required end import missing",
                )
        contract = _read(launch["owner_contract"], "case-contract")
        selected_obligations = [
            obligation
            for obligation in job["obligations"]
            if obligation["contract"] == launch["owner_contract"] and obligation["kind"] == contract["obligation_kind"]
        ]
        _require(
            len(selected_obligations) == 1 and launch["case_id"] in selected_obligations[0]["required_cases"], "owner contract not selected"
        )
        _require(
            launch["case_id"] in contract["required_cases"]
            and launch["case_id"] in job["required_collected_ids"]
            and role in contract["roles"],
            "owner contract case/role mismatch",
        )
        parent_ref = context["parent_start"][0]
        _require(parent_ref == launch["parent_process"] and parent_ref in envelope["process_records"], "owner parent declaration missing")
        parent = _read(parent_ref, "process")
        _require(
            parent["phase"] == "start"
            and parent["spec"] == self.spec_ref
            and parent["job_id"] == job["id"]
            and parent["attempt_id"] == self.spec["attempt_id"]
            and parent["identity"] == launch["parent_identity"],
            "owner parent binding mismatch",
        )
        parent_role = next((item for item in job["roles"] if item["id"] == parent["role_id"]), None)
        _require(parent_role is not None and parent["role"] == parent_role["role"], "owner parent role not admitted")
        _require(
            parent_ref["path"] == str(Path(job["output"]) / f"process-{parent['process_id']}-start.json"), "owner parent path mismatch"
        )
        _require(
            record["identity"]["ppid"] == parent["identity"]["pid"]
            and record["identity"] != parent["identity"]
            and record["identity"]["pid"] != parent["identity"]["pid"]
            and record["parent_identity"] == [parent["identity"]]
            and record["replacement_of"] == []
            and all(record["identity"][k] == parent["identity"][k] == self.allocation[k] for k in ("host", "boot_id")),
            "owner immediate ancestry mismatch",
        )
        _require(
            record["spec"] == self.spec_ref
            and record["job_id"] == job["id"]
            and record["attempt_id"] == self.spec["attempt_id"]
            and record["role_id"] == role["id"]
            and record["role"] == role["role"]
            and record["interpreter"] == self.environment["interpreter"]
            and record["cwd"] == parent["cwd"]
            and record["devices"] == job["devices"],
            "owner process binding mismatch",
        )
        self._process_context(job, parent, parent_role, envelope, ancestry)
        parent_raw = _read(parent["intra_op"]["provenance"])
        copied = ("schema", "spec", "command", "trusted_grant", "job_id", "required_imports", "worker_roles", "environment_delta")
        _require(all(context[k] == parent_raw["context"][k] for k in copied), "owner changed inherited context")
        expected = dict(parent["environment"])
        if parent["role"] in ("controller", "worker"):
            _require("PYTEST_CURRENT_TEST" not in expected, "parent start has unowned pytest phase")
            expected["PYTEST_CURRENT_TEST"] = launch["case_id"] + " (call)"
        else:
            parent_launch = _read(parent_raw["context"]["lifecycle"][0])
            _require(parent_launch["case_id"] == launch["case_id"] and parent_launch["pytest_phase"] == "call", "nested owner changed case")
        _require(
            launch["parent_argv"] == parent["argv"] and launch["environment"] == expected and record["environment"] == expected,
            "owner parent argv/environment mismatch",
        )
        claim_ref = raw["owner_claim"][0]
        claim = _read(claim_ref)
        _closed(claim, "launch identity role_id at monotonic_ns", "bac-hardware-owner-claim-v1")
        _require(
            claim_ref["path"] == str(Path(job["output"]) / f"owner-claim-{instance}.json")
            and claim["launch"] == launch_ref
            and claim["identity"] == record["identity"]
            and claim["role_id"] == role["id"],
            "owner claim binding mismatch",
        )
        observed = self.observations[job["id"]]
        for value in (launch, claim):
            _require(
                type(value["monotonic_ns"]) is int
                and value["monotonic_ns"] >= 0
                and type(value["at"]) is str
                and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z", value["at"]),
                "invalid owner clock observation",
            )
            time.strptime(value["at"], "%Y-%m-%dT%H:%M:%S.%fZ")
        _require(
            observed["start"] <= parent["at"] <= launch["at"] <= claim["at"] <= record["at"] <= observed["end"]
            and observed["monotonic_start_ns"]
            <= parent["monotonic_ns"]
            <= launch["monotonic_ns"]
            <= record["monotonic_ns"]
            <= observed["monotonic_end_ns"]
            and launch["monotonic_ns"] <= claim["monotonic_ns"] <= observed["monotonic_end_ns"],
            "owner clock outside causal lifetime",
        )
        if guard and record["phase"] == "start":
            _require(record["monotonic_ns"] <= claim["monotonic_ns"], "fork entry/claim ordering mismatch")
        else:
            _require(claim["monotonic_ns"] <= record["monotonic_ns"], "owner claim/process ordering mismatch")
        # Ordinary process.at is sampled before its own source query. Source
        # witnesses have UTC only, so retain the actual command window rather
        # than inventing a source monotonic time or reversing that causal order.
        for reference, identity, lower, upper in (
            (parent["source_witness"], parent["identity"], observed["start"], observed["end"]),
            (launch["source_witness"], parent["identity"], observed["start"], launch["at"]),
            (record["source_witness"], record["identity"], observed["start"], observed["end"]),
        ):
            witness = _read(reference, "source-witness")
            _require(reference in envelope["inventory"] and reference in envelope["source_witnesses"], "owner source declaration missing")
            _require(
                witness["process_identity"] == identity
                and witness["candidate"] == self.spec["candidate"]
                and witness["source_freeze"] == self.spec["source_freeze"]
                and witness["head"] == self.candidate["head"]
                and witness["tree"] == self.candidate["tree"]
                and lower <= witness["at"] <= upper
                and sorted(witness["inventory"], key=lambda item: item["path"]) == sorted(self.inputs, key=lambda item: item["path"]),
                "owner source identity/input/lifetime mismatch",
            )
        for reference in (process_ref, parent_ref, launch_ref, claim_ref):
            _require(reference in envelope["inventory"], "owner transport inventory incomplete")
        return launch

    def owner_sampler_policy(self, job, reference):
        policy = _read(reference)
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
        _closed(
            policy,
            "role_ids max_input_bytes cpu_slots scratch_bytes scratch_inodes " + " ".join(fixed),
            "bac-hardware-owner-sampler-policy-v1",
        )
        _require(reference in job["prerequisites"], "sampler policy absent from prerequisites")
        for key in set(policy) - {"schema", "role_ids"}:
            _require(type(policy[key]) is int and policy[key] > 0, "sampler policy requires positive integers")
        _require(all(policy[k] == v for k, v in fixed.items()), "sampler timing/output profile changed")
        ids = policy["role_ids"]
        _require(type(ids) is list and ids and all(type(x) is str for x in ids), "invalid sampler roles")
        _unique(ids, "duplicate sampler role")
        guards = [role for role in job["roles"] if role["role"] == "fork-guard"]
        _require(
            guards and all(role["id"] in ids for role in guards) and all(any(role["id"] == name for role in guards) for name in ids),
            "sampler policy role mismatch",
        )
        for role in guards:
            bound_ref = role["cpu_reservation_evidence"]
            bound = _read(bound_ref)
            _closed(
                bound,
                "basis role_id role observer intra_op inter_op debug torch_policy cuda_policy peak_cpu_slots "
                "argv environment required_cases head tree inputs justification authority bound_statement",
                "bac-hardware-cpu-bound-v1",
            )
            _require(
                bound_ref in self.grant["cpu_reservation_evidence"]
                and bound["basis"] == role["cpu_reservation_basis"]
                and bound["role_id"] == role["id"],
                "sampler CPU authority mismatch",
            )
            for key in ("role", "observer", "intra_op", "inter_op", "debug", "torch_policy", "cuda_policy", "peak_cpu_slots"):
                _require(type(bound[key]) is type(role[key]) and bound[key] == role[key], "sampler CPU role mismatch")
            _require(
                type(bound["justification"]) is list
                and reference in bound["justification"]
                and all(type(bound[k]) is str and bound[k].strip() for k in ("authority", "bound_statement")),
                "sampler CPU justification missing",
            )
            for ref in bound["justification"]:
                validate_record("reference", ref)
            _require(
                bound["argv"] == job["argv"]
                and bound["environment"] == job["environment"]
                and bound["required_cases"] == job["required_collected_ids"]
                and bound["head"] == self.candidate["head"]
                and bound["tree"] == self.candidate["tree"]
                and bound["inputs"] == self.grant["inputs"],
                "sampler CPU workload mismatch",
            )
            _require(policy["cpu_slots"] <= role["peak_cpu_slots"], "sampler CPU budget exceeds role")
        _require(all(policy[k] <= job["budget"][k] for k in ("scratch_bytes", "scratch_inodes")), "sampler scratch exceeds reservation")
        return policy

    def owner_sampler(self, job, record, role, raw, launch, envelope):
        """Check source-stage transport only; no recorder return/ack/reap proof."""
        policy_ref = launch["sampler_policy"][0]
        policy = self.owner_sampler_policy(job, policy_ref)
        candidates = [ref for ref in job["prerequisites"] if _read(ref).get("schema") == "bac-hardware-owner-sampler-policy-v1"]
        _require(candidates == [policy_ref], "sampler policy selection mismatch")
        _require(type(raw["sampler"]) is list and len(raw["sampler"]) == 1, "guard sampler cardinality")
        output = Path(job["output"])
        stem = f"{record['process_id']}-{record['phase']}"
        launch_ref = raw["context"]["lifecycle"][0]
        sampler_ref = raw["sampler"][0]
        _require(sampler_ref["path"] == str(output / f"sampler-{stem}.json"), "sampler path mismatch")
        sampler = _read(sampler_ref)
        _closed(
            sampler,
            "policy launch identity phase start_ns end_ns cumulative_ns lock_acquired_ns lock_released_ns commands",
            "bac-hardware-owner-sampler-observation-v1",
        )
        process_ref = file_reference(output / f"process-{stem}.json")
        emission_ref = file_reference(output / f"sampler-emission-{stem}.json")
        emission = _read(emission_ref)
        _closed(
            emission,
            "policy launch identity phase sampler raw process emission_end_ns module_names_after_sha256",
            "bac-hardware-owner-sampler-emission-v1",
        )
        for item in (sampler, emission):
            _require(
                item["policy"] == policy_ref
                and item["launch"] == launch_ref
                and item["identity"] == record["identity"]
                and item["phase"] == record["phase"],
                "sampler/emission owner binding mismatch",
            )
        _require(
            emission["sampler"] == sampler_ref
            and emission["raw"] == record["debug"]["provenance"]
            and emission["process"] == process_ref
            and emission["module_names_after_sha256"]
            == raw["module_names_before_sha256"]
            == raw["module_names_after_sha256"]
            == launch["module_names_sha256"],
            "emission payload/module correspondence mismatch",
        )
        for key in ("start_ns", "end_ns", "cumulative_ns", "lock_acquired_ns", "lock_released_ns"):
            _require(type(sampler[key]) is int and sampler[key] >= 0, "invalid sampler clock")
        _require(type(emission["emission_end_ns"]) is int and emission["emission_end_ns"] >= 0, "invalid emission clock")
        begin, end = sampler["start_ns"], sampler["end_ns"]
        _require(
            launch["owner_deadline_ns"] == launch["monotonic_ns"] + policy["owner_deadline_ns"]
            and launch["sampler_cutoff_ns"] == launch["monotonic_ns"] + policy["sampler_cutoff_ns"],
            "launch deadline changed",
        )
        _require(
            launch["monotonic_ns"]
            <= begin
            == record["monotonic_ns"]
            <= sampler["lock_acquired_ns"]
            <= sampler["lock_released_ns"]
            <= end
            <= emission["emission_end_ns"]
            <= launch["sampler_cutoff_ns"],
            "sampler/emission chronology mismatch",
        )
        _require(
            emission["emission_end_ns"] <= self.observations[job["id"]]["monotonic_end_ns"],
            "sampler/emission exceeds observed job wait endpoint",
        )
        _require(
            end - begin <= policy["phase_ns"]
            and sampler["cumulative_ns"] <= policy["sampler_total_ns"]
            and emission["emission_end_ns"] - begin <= policy["phase_ns"],
            "sampler stage exceeds necessary timing bound",
        )
        _require(record["source_witness"]["path"] == str(output / f"source-{stem}.json"), "guard source path mismatch")
        witness = _read(record["source_witness"], "source-witness")
        _require(witness["at"] == record["at"], "guard source/raw/process UTC mismatch")
        git_refs = [entry["reference"] for entry in self.environment["dependencies"] if entry["name"] == "git"]
        _require(len(git_refs) == 1 and _typed_equal(git_refs[0], self.git_ref), "pinned Git dependency missing or changed")
        validate_record("reference", git_refs[0])
        expected = [
            [git_refs[0]["path"], "-C", self.spec["authorized_root"], "rev-parse", "HEAD"],
            [git_refs[0]["path"], "-C", self.spec["authorized_root"], "diff-index", "--cached", "--quiet", self.candidate["tree"], "--"],
        ]
        commands = sampler["commands"]
        _require(type(commands) is list and len(commands) == 2, "sampler command cardinality")
        closure = [sampler_ref, emission_ref]
        prior = sampler["lock_acquired_ns"]
        for i, row in enumerate(commands):
            _require(
                type(row) is dict
                and set(row)
                == {"argv", "pid", "start_ns", "end_ns", "exit_code", "stdout", "stderr", "stdout_truncated", "stderr_truncated"},
                "closed sampler command row",
            )
            _require(
                row["argv"] == expected[i]
                and type(row["pid"]) is int
                and row["pid"] > 0
                and row["pid"] != record["identity"]["pid"]
                and type(row["exit_code"]) is int
                and row["exit_code"] == 0
                and row["stdout_truncated"] is False
                and row["stderr_truncated"] is False,
                "sampler command unsuccessful",
            )
            _require(
                all(type(row[k]) is int and row[k] >= 0 for k in ("start_ns", "end_ns"))
                and prior <= row["start_ns"] <= row["end_ns"] <= sampler["lock_released_ns"]
                and row["end_ns"] - row["start_ns"] <= policy["command_run_ns"],
                "sampler command chronology mismatch",
            )
            prior = row["end_ns"]
            for stream in ("stdout", "stderr"):
                ref = row[stream]
                validate_record("reference", ref)
                _require(
                    ref["path"] == str(output / f"sampler-{stem}-{i}.{stream}") and ref["bytes"] <= policy[stream + "_limit_bytes"],
                    "sampler output path/cap mismatch",
                )
                closure.append(ref)
            diagnostic = file_reference(output / f"sampler-{stem}-{i}.json")
            # Canonical JSON equality preserves recursive number/bool types;
            # Python structural equality would accept False==0 or 1.0==1.
            _require(_typed_equal(_read(diagnostic), row), "sampler diagnostic differs from command")
            closure.append(diagnostic)
        _require(Path(commands[0]["stdout"]["path"]).read_text().strip() == self.candidate["head"], "sampled Git HEAD mismatch")
        _require(all(ref in envelope["inventory"] for ref in closure), "owner sampler/emission inventory incomplete")
        duration = end - begin
        if record["phase"] == "end":
            first_ref = file_reference(output / f"sampler-{record['process_id']}-start.json")
            first = _read(first_ref)
            first_emission = _read(file_reference(output / f"sampler-emission-{record['process_id']}-start.json"))
            _require(
                first_ref in envelope["inventory"] and first_emission["emission_end_ns"] <= begin, "sampler phases overlap or START missing"
            )
            duration += first["end_ns"] - first["start_ns"]
        _require(sampler["cumulative_ns"] == duration, "sampler source-stage cumulative mismatch")
        # Reconstruct the producer's explicit metadata reference set, without
        # decoding arbitrary source/config/artifact files or inventing returns.
        refs = {}

        def collect(value):
            if type(value) is dict:
                if set(value) == {"path", "bytes", "sha256"}:
                    validate_record("reference", value)
                    _require(value["path"] not in refs or refs[value["path"]] == value, "conflicting sampler input refs")
                    refs[value["path"]] = value
                else:
                    for item in value.values():
                        collect(item)
            elif type(value) is list:
                for item in value:
                    collect(item)

        context = json.loads(json.dumps(raw["context"]))
        context["lifecycle"] = []
        for value in (
            context,
            self.spec,
            job,
            self.candidate,
            self.environment,
            launch["owner_contract"],
            _read(launch["owner_contract"]),
            _read(role["cpu_reservation_evidence"]),
            policy,
            self.grant,
            self.freeze,
        ):
            collect(value)
        cursor = context
        seen = set()
        while cursor["parent_start"]:
            ref = cursor["parent_start"][0]
            _require(ref["path"] not in seen, "sampler input ancestry cycle")
            seen.add(ref["path"])
            parent = _read(ref, "process")
            parent_raw = _read(parent["debug"]["provenance"])
            for value in (ref, parent, parent_raw, _read(parent["source_witness"])):
                collect(value)
            cursor = parent_raw["context"]
            for ref in cursor["policy"] + cursor["runtime"] + cursor["lifecycle"]:
                collect(ref)
                metadata = _read(ref)
                collect(metadata)
                if metadata["schema"] == "bac-hardware-identity-runtime-v1":
                    collect(_read(metadata["runner_source_start"]))
        collect([git_refs[0], record["interpreter"], launch_ref])
        if record["phase"] == "end":
            for name in (
                f"source-{record['process_id']}-start.json",
                f"sampler-{record['process_id']}-start.json",
                f"process-{record['process_id']}-observation-start.json",
                f"process-{record['process_id']}-start.json",
                f"sampler-emission-{record['process_id']}-start.json",
            ):
                collect(file_reference(output / name))
            collect(raw["owner_claim"])
            for row in first["commands"]:
                collect([row["stdout"], row["stderr"]])
        _require(sum(ref["bytes"] for ref in refs.values()) <= policy["max_input_bytes"], "sampler input byte cap exceeded")

    @staticmethod
    def lifecycle(reference):
        value = _read(reference)
        _closed(
            value,
            "phase controller_start worker_identity role_id predecessor_start process_start error at prior_lifecycle",
            "bac-hardware-worker-lifecycle-v1",
        )
        _require(value["phase"] in ("configure", "down") and type(value["error"]) is str, "invalid lifecycle event")
        for key in ("predecessor_start", "process_start", "prior_lifecycle"):
            _require(type(value[key]) is list and len(value[key]) <= 1, "invalid lifecycle references")
            for ref in value[key]:
                validate_record("reference", ref)
        validate_record("reference", value["controller_start"])
        return value

    def evidence(self, job):
        path = Path(job["output"]) / "completion.json"
        value = _read(file_reference(path), "job-evidence")
        _require(file_reference(Path(job["output"]) / "command.json") == self.commands[job["id"]], "recorded launch command was changed")
        _require(
            value["attempt_id"] == self.spec["attempt_id"]
            and value["job_id"] == job["id"]
            and value["spec"] == self.spec_ref
            and value["command"] == file_reference(Path(job["output"]) / "command.json"),
            "completion command/spec/job binding mismatch",
        )
        _require(set(value["collected_ids"]) == set(job["required_collected_ids"]), "required collection differs")
        _require({x["case_id"] for x in value["outcomes"]} == set(job["required_collected_ids"]), "required outcomes missing")
        _require(
            all(outcome[phase] == "passed" for outcome in value["outcomes"] for phase in ("setup", "call", "teardown")),
            "required phase did not pass",
        )
        _unique([ref["path"] for ref in value["inventory"]], "duplicate or contradictory completion inventory path")
        roles = {role["id"]: role for role in job["roles"]}
        observed = self.observations[job["id"]]
        groups = {}
        for reference in value["process_records"]:
            _require(Path(reference["path"]).is_relative_to(Path(job["output"])), "process record outside job output")
            record = _read(reference, "process")
            _require(
                observed["start"] <= record["at"] <= observed["end"]
                and observed["monotonic_start_ns"] <= record["monotonic_ns"] <= observed["monotonic_end_ns"],
                "process observation outside actual command lifetime",
            )
            _require(
                record["attempt_id"] == self.spec["attempt_id"] and record["job_id"] == job["id"] and record["spec"] == self.spec_ref,
                "process attempt/job/spec binding mismatch",
            )
            _require(record["role_id"] in roles, "unadmitted process role")
            role = roles[record["role_id"]]
            _require(record["role"] == role["role"], "process role mismatch")
            _require(
                record["identity"]["host"] == self.allocation["host"] and record["identity"]["boot_id"] == self.allocation["boot_id"],
                "process host mismatch",
            )
            _require(
                record["interpreter"] == self.environment["interpreter"] and record["devices"] == job["devices"],
                "process interpreter/device mismatch",
            )
            self.process_context(job, record, role, value)
            if role["role"] == "controller":
                _require(
                    record["identity"] == self.processes[job["id"]] and record["argv"] == job["argv"] and record["cwd"] == job["cwd"],
                    "actual controller identity/command mismatch",
                )
            if role["role"] != "fork-guard":
                for key in ("intra_op", "inter_op", "debug"):
                    if record[key]["state"] == "measured":
                        _require(
                            type(record[key]["value"]) is type(role[key]) and record[key]["value"] == role[key],
                            "process thread/debug mismatch",
                        )
            witness = _read(record["source_witness"], "source-witness")
            _require(observed["start"] <= witness["at"] <= observed["end"], "source witness outside command lifetime")
            _require(
                witness["candidate"] == self.spec["candidate"]
                and witness["source_freeze"] == self.spec["source_freeze"]
                and witness["process_identity"] == record["identity"]
                and witness["head"] == self.candidate["head"]
                and witness["tree"] == self.candidate["tree"],
                "process source witness mismatch",
            )
            _require(
                sorted(witness["inventory"], key=lambda v: v["path"]) == sorted(self.inputs, key=lambda v: v["path"]),
                "process source inventory mismatch",
            )
            group = groups.setdefault(record["process_id"], {})
            _require(record["phase"] not in group, "duplicate process phase")
            group[record["phase"]] = record
        counts = {key: 0 for key in roles}
        identities = []
        for phases in groups.values():
            _require(set(phases) == {"start", "end"}, "missing process start/end")
            start, end = phases["start"], phases["end"]
            _require(start["identity"] == end["identity"] and start["role_id"] == end["role_id"], "process phase identity mismatch")
            if start["role"] in ("spawn-child", "work-child", "discovery", "observer", "fork-guard"):
                first_raw = _read(start["intra_op"]["provenance"])
                last_raw = _read(end["intra_op"]["provenance"])
                _require(
                    first_raw["owner_claim"] == last_raw["owner_claim"]
                    and first_raw["context"] == last_raw["context"]
                    and start["parent_identity"] == end["parent_identity"]
                    and start["argv"] == end["argv"]
                    and start["cwd"] == end["cwd"],
                    "owner phase launch/claim/context mismatch",
                )
            _require(
                end["monotonic_ns"] >= start["monotonic_ns"]
                and end["at"] >= start["at"]
                and end["elapsed_ns"]["value"] == end["monotonic_ns"] - start["monotonic_ns"],
                "process elapsed mismatch",
            )
            counts[start["role_id"]] += 1
            identities.append(start["identity"])
        _unique(identities, "duplicate process identity")
        for role_id, count in counts.items():
            role = roles[role_id]
            _require(role["count"] <= count <= role["count"] + role["replacement_limit"], "process role cardinality mismatch")
        actual_obligations = set()
        expected = {o["id"]: o for o in job["obligations"]}
        for reference in value["obligation_records"]:
            _require(Path(reference["path"]).is_relative_to(Path(job["output"])), "obligation record outside job")
            record = _read(reference, "obligation-evidence")
            _require(
                record["attempt_id"] == self.spec["attempt_id"] and record["job_id"] == job["id"] and record["spec"] == self.spec_ref,
                "obligation attempt/job/spec mismatch",
            )
            _require(record["obligation_id"] in expected, "unplanned obligation")
            obligation = expected[record["obligation_id"]]
            for key, target in (
                ("obligation_kind", "kind"),
                ("contract", "contract"),
                ("validator", "validator"),
                ("evidence_class", "evidence_class"),
            ):
                _require(record[key] == obligation[target], "obligation contract mismatch")
            _require(
                record["case_id"] in obligation["required_cases"] and record["producer_process"] in value["process_records"],
                "obligation producer/case mismatch",
            )
            actual_obligations.add((record["obligation_id"], record["case_id"]))
        _require(
            actual_obligations == {(o["id"], case) for o in job["obligations"] for case in o["required_cases"]},
            "missing obligation evidence",
        )
        _require(value["source_witnesses"], "missing emitted source witnesses")
        for ref in value["source_witnesses"]:
            witness = _read(ref, "source-witness")
            _require(
                witness["candidate"] == self.spec["candidate"] and witness["source_freeze"] == self.spec["source_freeze"],
                "source envelope binding mismatch",
            )
        return value

    def result(self, job, observation, attempt):
        fields = ("collected_ids", "outcomes", "process_records", "obligation_records", "source_witnesses")
        evidence = {key: [] for key in fields}
        code = observation["exit_code"]
        self.observations[job["id"]] = observation
        disposition = observation["disposition"]
        reason = observation["reason"]
        if code is not None:
            try:
                evidence = self.evidence(job)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                reason += "; evidence incomplete: " + str(exc)
            else:
                if code == 0 and disposition != "interrupted":
                    disposition, reason = "successful", ""
        value = {
            "schema": "bac-hardware-v1",
            "kind": "job-result",
            "attempt_id": self.spec["attempt_id"],
            "job_id": job["id"],
            "spec": self.spec_ref,
            "disposition": disposition,
            "exit_code": code,
            "signal": observation["signal"],
            "reason": reason,
            "start": observation.get("start", _utc()),
            "end": _observed(observation.get("end")),
            "elapsed_ns": (
                _observed(observation["monotonic_end_ns"] - observation["monotonic_start_ns"]) if code is not None else _observed()
            ),
            "command": file_reference(Path(job["output"]) / "command.json"),
            "log": file_reference(Path(job["output"]) / "stdout.log"),
            **{key: evidence[key] for key in fields},
            "inventory": _inventory(Path(job["output"])),
        }
        validate_record("job-result", value)
        return value


def run(spec_path: Path, *, capture_custody_ref: dict) -> int:
    custody = Custody(spec_path, capture_custody_ref=capture_custody_ref)
    s = custody.spec
    leases = Leases(Path(s["lease_root"]))
    held = None
    try:
        custody.affinity(os.getpid())
        held = leases.try_allocation(custody.allocation)
        _require(held is not None, "resource allocation/pool already occupied")
        custody.allocation_lease = held
        results = execute_jobs(s, custody=custody)
        held.check()
        custody.capture_boundary()
        return 0 if all(result["disposition"] == "successful" for result in results) else 1
    finally:
        if held is not None:
            held.close()
        leases.close()


if __name__ == "__main__":
    import sys

    try:
        _require(len(sys.argv) == 5, "usage: runner SPEC CUSTODY_PATH CUSTODY_SHA256 CUSTODY_BYTES")
        _require(re.fullmatch(r"0|[1-9][0-9]*", sys.argv[4]) is not None, "custody byte count must be strict decimal")
        reference = {"path": sys.argv[2], "sha256": sys.argv[3], "bytes": int(sys.argv[4])}
        raise SystemExit(run(Path(sys.argv[1]), capture_custody_ref=reference))
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
