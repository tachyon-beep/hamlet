"""Point-in-time Windows GPU occupancy diagnostic for a selected WSL guest GPU."""

import argparse
import csv
import json
import re
import subprocess
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

WINDOWS_SMI = Path("/mnt/c/Windows/System32/nvidia-smi.exe")
GPU_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
UNPROVED = "exclusivity-unproved"


def utc():
    return datetime.now(UTC).isoformat(timespec="microseconds")


def rows(output, width):
    parsed = []
    for row in csv.reader(output.splitlines(), strict=True):
        if len(row) != width or any(not field.strip() for field in row):
            raise ValueError("unexpected NVIDIA CSV row")
        parsed.append([field.strip() for field in row])
    return parsed


def classify(guest, selected, inventory, compute):
    if not GPU_UUID.fullmatch(selected):
        raise ValueError("expected a full GPU UUID")
    guest_rows = rows(guest, 6)
    host_rows = rows(inventory, 4)
    if not guest_rows or not host_rows:
        raise ValueError("empty device inventory")
    inventories = []
    for entries in (guest_rows, host_rows):
        index_set, by_uuid = set(), {}
        for index, gpu, model, *_ in entries:
            if not re.fullmatch(r"0|[1-9][0-9]*", index) or not GPU_UUID.fullmatch(gpu) or index in index_set or gpu in by_uuid:
                raise ValueError("invalid or duplicate GPU inventory identity")
            index_set.add(index)
            by_uuid[gpu] = model
        inventories.append(by_uuid)
    guest_devices, host_devices = inventories
    if selected not in guest_devices or selected not in host_devices or guest_devices[selected] != host_devices[selected]:
        raise ValueError("selected GPU identity disagrees across host and guest")
    unique_pids = set()
    matching_rows = 0
    compute_rows = rows(compute, 2)
    for gpu, pid in compute_rows:
        if gpu not in host_devices or not re.fullmatch(r"[1-9][0-9]*", pid):
            raise ValueError("unusable host compute row")
        if gpu == selected:
            unique_pids.add(pid)
            matching_rows += 1
    return dict(
        status="occupied" if unique_pids else UNPROVED,
        selected_rows=matching_rows,
        selected_distinct_pids=len(unique_pids),
        host_compute_rows=len(compute_rows),
    )


def run_query(arguments, *, retain_output):
    record = dict(argv=[str(WINDOWS_SMI), *arguments], started=utc())
    try:
        run = subprocess.run(record["argv"], capture_output=True, timeout=20, check=False)
        record.update(
            exit_code=run.returncode,
            stdout_sha256=sha256(run.stdout).hexdigest(),
            stderr_sha256=sha256(run.stderr).hexdigest(),
            stdout_bytes=len(run.stdout),
            stderr_bytes=len(run.stderr),
        )
        output = run.stdout.decode("utf-8-sig")
        if retain_output:
            record["output"] = output
        if run.returncode or run.stderr.strip():
            record["error"] = "driver query failed or emitted a diagnostic"
    except (OSError, UnicodeError, subprocess.TimeoutExpired) as exc:
        output = ""
        record["error"] = type(exc).__name__
    record["ended"] = utc()
    return record, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guest_inventory", type=Path, help="retained six-column WSL driver inventory")
    parser.add_argument("gpu_uuid")
    args = parser.parse_args()
    report = dict(schema="bac-windows-gpu-occupancy-diagnostic-v1", started=utc(), selected_gpu=args.gpu_uuid, status=UNPROVED, queries={})
    try:
        guest = args.guest_inventory.read_bytes()
        report.update(
            guest_inventory=str(args.guest_inventory.resolve()),
            guest_inventory_sha256=sha256(guest).hexdigest(),
            diagnostic_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        exe = WINDOWS_SMI.read_bytes()
        report["executable"] = dict(path=str(WINDOWS_SMI), bytes=len(exe), sha256=sha256(exe).hexdigest())
        outputs = {}
        for name, arguments in [
            ("version", ["--version"]),
            ("inventory", ["--query-gpu=index,uuid,name,driver_version", "--format=csv,noheader,nounits"]),
            ("compute", ["--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"]),
        ]:
            report["queries"][name], outputs[name] = run_query(arguments, retain_output=name != "compute")
        if sha256(WINDOWS_SMI.read_bytes()).hexdigest() != report["executable"]["sha256"]:
            raise ValueError("driver executable changed during observation")
        if any("error" in query for query in report["queries"].values()):
            raise ValueError("driver observations incomplete")
        if not re.search(r"^NVIDIA-SMI version\s*:\s*\d+(?:\.\d+)+\s*$", outputs["version"], re.MULTILINE):
            raise ValueError("driver version unavailable")
        report.update(classify(guest.decode(), args.gpu_uuid, outputs["inventory"], outputs["compute"]))
    except (ValueError, OSError, csv.Error) as exc:
        report["reason"] = str(exc)
    report["ended"] = utc()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
