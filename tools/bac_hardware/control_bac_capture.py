"""Direct-parent P1 observations for an independently authorized sole-writer interval."""
import argparse
import json
import os
import signal
import subprocess
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import bac_hardware_protocol_v1 as protocol
import run_bac_hardware_v1 as runner


def grant_for_launch(candidate, request, destination, evidence, proof, digest):
    proof_ref = protocol.file_reference(proof)
    runner._require(proof_ref["sha256"] == digest, "external authorization digest differs")
    authorization = runner._read(proof_ref)
    runner._closed(authorization, "candidate request source_authorization allocation controller capture_directory evidence_directory "
                   "host boot_id start end owner mechanism authorized_writers", "bac-root-p1-controller-authorization-v1")
    candidate_ref, request_ref = protocol.file_reference(candidate), protocol.file_reference(request)
    req = runner._read(request_ref, "admission-request")
    source = runner._read(candidate_ref, "candidate")
    freeze = runner._read(req["source_freeze"], "source-freeze")
    grant = runner._read(freeze["grant"])
    allocation = runner._read(grant["allocation_grant"])
    identity = runner._identity(os.getpid())
    expected = dict(
        candidate=candidate_ref,
        request=request_ref,
        source_authorization=freeze["grant"],
        allocation=grant["allocation_grant"],
        controller=protocol.file_reference(Path(__file__).absolute()),
        capture_directory=str(destination),
        evidence_directory=str(evidence),
        host=identity["host"],
        boot_id=identity["boot_id"],
        owner="root",
        mechanism="root-orchestration-sole-writer",
        authorized_writers=["p1-producer-until-wait"],
    )
    runner._require(all(authorization[k] == v for k, v in expected.items()), "authorization does not cover exact controller invocation")
    runner._require(source["source_freeze"] == req["source_freeze"] and
                    all(allocation[k] == identity[k] for k in ("host", "boot_id")), "source or allocation binding differs")
    runner._require(set(allocation["authorized_cpu_ids"]) == set(os.sched_getaffinity(0)), "controller affinity outside allocation")
    start, end = authorization["start"], authorization["end"]
    runner._require(runner._timestamp(start) < runner._timestamp(end) and start <= runner._utc() < end, "inactive authorization")
    for authority in (grant, allocation):
        runner._require(authority["start"] <= start and (authority["end"] is None or end <= authority["end"]),
                        "controller interval outside authority")
    runner._require(freeze["start"] <= start and (freeze["end"]["state"] == "unavailable" or end <= freeze["end"]["value"]),
                    "controller interval outside source freeze")
    paths = [destination, evidence, *(Path(req[k]) for k in ("authorized_root", "output_root", "scratch_root", "lease_root"))]
    runner._require(all(not a.is_relative_to(b) and not b.is_relative_to(a) for i, a in enumerate(paths) for b in paths[i + 1:]),
                    "capture, evidence, source and execution directories must be disjoint")
    tools = {row["name"]: row["reference"] for row in req["tools"]}
    runner._require(tools["runner"] == protocol.file_reference(Path(runner.__file__)) and
                    tools["protocol"] == protocol.file_reference(Path(protocol.__file__)), "controller bootstrap tool pins")
    runner._require(tools["capture"]["sha256"] == runner.CAPTURE_SHA256 and tools["capture"]["bytes"] == runner.CAPTURE_BYTES,
                    "unapproved capture source")
    return authorization, proof_ref, req, tools, identity


class Evidence:
    def __init__(self, path, fd):
        self.path = path
        self.fd = fd

    def open(self, name):
        runner._same_directory(self.path, self.fd)
        descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.fd)
        return os.fdopen(descriptor, "wb")

    def write(self, name, value):
        with self.open(name) as stream:
            stream.write((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(self.fd)
        return protocol.file_reference(self.path / name)


def fd_identity(fd):
    stat = os.fstat(fd)
    return {"device": stat.st_dev, "inode": stat.st_ino}


def observe_child(pid, argv, cwd):
    proc = Path("/proc") / str(pid)
    identity = runner._identity(pid)
    actual_argv = [os.fsdecode(word) for word in (proc / "cmdline").read_bytes().removesuffix(b"\0").split(b"\0")]
    actual_cwd = os.readlink(proc / "cwd")
    actual_exe = os.readlink(proc / "exe")
    runner._require(actual_argv == argv and actual_cwd == str(cwd) and actual_exe == argv[0], "live producer command differs")
    runner._require(identity == runner._identity(pid) and identity["ppid"] == os.getpid(), "live direct child identity differs")
    return {"identity": identity, "argv": actual_argv, "cwd": actual_cwd, "exe": actual_exe, "observed_at": runner._utc()}


def observe_producer(authorization, req, tools, identity, destination, parent, evidence, stack):
    argv = [req["interpreter"]["path"], "-I", "-B", "-c", runner.CAPTURE_BOOTSTRAP, authorization["candidate"]["path"],
            authorization["request"]["path"], str(destination), tools["capture"]["path"], tools["protocol"]["path"]]
    cwd = Path(tools["capture"]["path"]).parent
    try:
        os.stat(destination.name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        absent_at = runner._utc()
    else:
        raise ValueError("capture destination already exists")
    absent_ref = evidence.write("absent.json", dict(at=absent_at, path=str(destination), parent=fd_identity(parent)))
    stdout = stack.enter_context(evidence.open("producer.stdout"))
    stderr = stack.enter_context(evidence.open("producer.stderr"))
    runner._same_directory(destination.parent, parent)
    launched_at = runner._utc()
    runner._require(launched_at < authorization["end"], "authorization expired before launch")
    process = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, start_new_session=True)
    directory_fd = None
    try:
        child = observe_child(process.pid, argv, cwd)
        launched = evidence.write("launch.json", dict(controller=identity, launched_at=launched_at, **child))
        end = datetime.fromisoformat(authorization["end"]).timestamp()
        while time.time() < end:
            if directory_fd is None:
                try:
                    directory_fd = os.open(destination.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                except FileNotFoundError:
                    pass
                else:
                    stack.callback(os.close, directory_fd)
            try:
                code = process.wait(timeout=min(0.2, max(0, end - time.time())))
                break
            except subprocess.TimeoutExpired:
                continue
        else:
            raise ValueError("producer exceeded authorized interval")
        waited_at = runner._utc()
        wait_ref = evidence.write("wait.json", dict(pid=process.pid, exit_code=code, at=waited_at,
                                                   stdout=protocol.file_reference(evidence.path / "producer.stdout"),
                                                   stderr=protocol.file_reference(evidence.path / "producer.stderr")))
        runner._require(code == 0, f"producer exited {code}")
    finally:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            terminated = process.wait()
            evidence.write("termination.json", dict(pid=process.pid, exit_code=terminated, at=runner._utc()))
    if directory_fd is None:
        directory_fd = runner._directory(destination)
        stack.callback(os.close, directory_fd)
    runner._same_directory(destination, directory_fd)
    runner._same_directory(destination.parent, parent)
    dir_time = runner._utc()
    directory_id = fd_identity(directory_fd)
    dir_ref = evidence.write("directory.json", dict(directory_identity=directory_id, path=str(destination), at=dir_time))
    terminal_ref = protocol.file_reference(destination / "result.json")
    terminal = runner._read(terminal_ref)
    terminal_time = runner._utc()
    terminal_observation = evidence.write("terminal.json", dict(at=terminal_time, terminal=terminal_ref))
    runner._closed(terminal, "disposition reasons admission spec", "bac-hardware-capture-result-v1")
    runner._require(terminal["disposition"] == "admitted" and terminal["reasons"] == [], "producer terminal did not admit")
    base = dict(capture_directory=str(destination), request=authorization["request"])
    publication = dict(
        schema="bac-root-p1-producer-wait-v1",
        **base,
        capture_tool=tools["capture"],
        capture_identity=child["identity"],
        controller_identity=identity,
        argv=child["argv"],
        cwd=child["cwd"],
        launched_at=launched_at,
        identity_observed_at=child["observed_at"],
        wait_observed_at=waited_at,
        wait_method="direct-child-wait",
        exit_code=code,
        terminal=terminal_ref,
        terminal_observed_at=terminal_time,
        evidence=[launched, wait_ref, terminal_observation],
    )
    return (publication, terminal, directory_fd, dict(**base, absent_before_launch_at=absent_at, directory_observed_at=dir_time,
                                                     directory_identity=directory_id, evidence=[absent_ref, dir_ref]))


def control(candidate, request, destination, evidence_path, proof, digest):
    authorization, auth_ref, req, tools, identity = grant_for_launch(candidate, request, destination, evidence_path, proof, digest)
    with ExitStack() as stack:
        parent = runner._directory(destination.parent)
        stack.callback(os.close, parent)
        evidence_parent = runner._directory(evidence_path.parent)
        stack.callback(os.close, evidence_parent)
        evidence_fd = runner._create_below(evidence_path.parent, evidence_parent, Path(evidence_path.name))
        stack.callback(os.close, evidence_fd)
        evidence = Evidence(evidence_path, evidence_fd)
        try:
            observed, terminal, directory_fd, namespace_observations = observe_producer(
                authorization, req, tools, identity, destination, parent, evidence, stack
            )
            publication = evidence.write("publication.json", observed)
            common = {k: authorization[k] for k in ("start", "end", "mechanism")}
            lease = evidence.write("namespace.json", dict(schema="bac-root-p1-capture-namespace-lease-v1", authorization=auth_ref,
                                   **common, **namespace_observations, source_authorization=authorization["source_authorization"],
                                   owner=authorization["owner"], authorized_writers=authorization["authorized_writers"]))
            environment = runner._read(req["dependencies"], "environment")
            git = [d["reference"] for d in environment["dependencies"] if d["name"] == "git"]
            runner._require(len(git) == 1, "expected one sealed Git executable")
            expected_names = set(runner.CAPTURE_SIBLINGS) | {
                "result.json",
                "admission.json",
                "spec.json",
                "discovery-command.json",
                "discovery.json",
            }
            runner._require(set(os.listdir(directory_fd)) == expected_names, "unexpected producer file inventory")
            runner._require(terminal["spec"] == protocol.file_reference(destination / "spec.json") and
                            terminal["admission"] == protocol.file_reference(destination / "admission.json"), "terminal references differ")
            wrapper = runner._json(destination / "discovery-command.json")
            runner._require(wrapper["capture_identity"] == observed["capture_identity"], "discovery wrapper producer differs")
            siblings = [protocol.file_reference(destination / name) for name in runner.CAPTURE_SIBLINGS]
            runner._same_directory(destination, directory_fd)
            for ref in (auth_ref, authorization["candidate"], authorization["request"], authorization["source_authorization"],
                        authorization["allocation"], authorization["controller"]):
                protocol.validate_record("reference", ref)
            sealed_at = runner._utc()
            runner._require(sealed_at <= authorization["end"], "authorization expired before manifest seal")
            return evidence.write(
                "capture-custody.json",
                dict(
                    schema="bac-root-p1-capture-custody-v1",
                    authority=authorization["owner"],
                    capture_directory=str(destination),
                    candidate=authorization["candidate"],
                    request=authorization["request"],
                    tools=req["tools"],
                    dependencies=req["dependencies"],
                    git=git[0],
                    spec=terminal["spec"],
                    admission=terminal["admission"],
                    terminal=observed["terminal"],
                    siblings=siblings,
                    capture_identity=observed["capture_identity"],
                    publication=publication,
                    namespace=dict(**common, evidence=lease),
                    sealed_at=sealed_at,
                ),
            )
        except BaseException as exc:
            evidence.write(
                "controller-failure.json", dict(at=runner._utc(), authorization=auth_ref, error=type(exc).__name__, reason=str(exc))
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "request", "capture_directory", "evidence_directory"):
        parser.add_argument(name, type=runner._canonical_path)
    parser.add_argument("--authorization", required=True, type=runner._canonical_path)
    parser.add_argument("--authorization-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(control(args.candidate, args.request, args.capture_directory, args.evidence_directory,
                             args.authorization, args.authorization_sha256), sort_keys=True))
