"""CPU controls for the independent hardware witness checker."""

import hashlib
from pathlib import Path

import pytest
import verify_bac_hardware_v1 as verifier


def inputs(family="flat"):
    devices = [
        {
            "logical_index": i,
            "gpu_uuid": f"GPU-00000000-0000-0000-0000-{i:012x}",
            "mig_uuid": None,
            "physical_parent_uuid": f"GPU-00000000-0000-0000-0000-{i:012x}",
            "isolation": "physical-exclusive",
        }
        for i in (0, 1)
    ]
    identity = {"pid": 16, "start_identity": "123"}
    payload = {
        "schema": verifier.SWITCH_SCHEMA,
        "family": family,
        **identity,
        "owner_sha256": verifier.SWITCH_OWNER_SHA256,
        "physical_uuids": [d["gpu_uuid"] for d in devices],
        "observations": [
            {
                "selected": device,
                "sample_device": f"cuda:{device}",
                "sample_rows": [[float(10 * turn + i), float(10 * turn + i + 1)] for i in (0,2)],
                "enrolled_before": ([], [0], [0, 1])[turn], "enrolled_after_push": ([], [0], [0, 1])[turn],
                "enrolled_after_sample": ([0], [0, 1], [0, 1])[turn],
                "completed_push_devices": [device], "completed_sample_devices": [device],
                "selector": "cuda",
                "storage_device": f"cuda:{device}",
                "start_ns": 1 + turn * 4,
                "end_ns": 3 + turn * 4,
                "rows": [[float(10 * turn + i), float(10 * turn + i + 1)] for i in range(0, 8, 2)],
            }
            for turn, device in enumerate((0, 1, 0))
        ],
    }
    if family in ("sequence", "sequence-per"):
        for step in payload["observations"]:
            step["sample_rows"] = [step["rows"][:2]]
    return payload, identity, devices


def test_pinned_owner_source():
    owner = Path(verifier.__file__).with_name("owner_cuda_unindexed_switch.py")
    assert hashlib.sha256(owner.read_bytes()).hexdigest() == verifier.SWITCH_OWNER_SHA256


@pytest.mark.parametrize("family", verifier.SWITCH_FAMILIES)
def test_switch_witness(family):
    payload, identity, devices = inputs(family)
    verifier.validate_cuda_switch_observation(
        payload, verifier.SWITCH_CASES[verifier.SWITCH_FAMILIES.index(family)], identity, verifier.switch_physical_uuids(devices)
    )


@pytest.mark.parametrize(
    "fault",
    (
        "wrong-owner",
        "source",
        "pid",
        "birth",
        "swapped",
        "duplicate",
        "mig",
        "shared",
        "no-return",
        "indexed",
        "same-device",
        "cpu-data",
        "stale-rows",
        "boolean",
        "overlap",
    ),
)
def test_altered_witness_rejected(fault):
    payload, identity, devices = inputs()
    if fault == "wrong-owner":
        payload["family"] = "per"
    elif fault == "source":
        payload["owner_sha256"] = "0" * 64
    elif fault == "pid":
        payload["pid"] += 1
    elif fault == "birth":
        payload["start_identity"] = "new"
    elif fault == "swapped":
        payload["physical_uuids"].reverse()
    elif fault == "duplicate":
        devices[1].update(gpu_uuid=devices[0]["gpu_uuid"], physical_parent_uuid=devices[0]["gpu_uuid"])
        payload["physical_uuids"][1] = devices[0]["gpu_uuid"]
    elif fault == "mig":
        devices[1]["mig_uuid"] = "MIG-1"
    elif fault == "shared":
        devices[0]["isolation"] = "shared-parent-exclusive"
    elif fault == "no-return":
        payload["observations"].pop()
    elif fault == "indexed":
        payload["observations"][1]["selector"] = "cuda:1"
    elif fault == "same-device":
        payload["observations"][1]["storage_device"] = "cuda:0"
    elif fault == "cpu-data":
        payload["observations"][1]["storage_device"] = "cpu"
    elif fault == "stale-rows":
        payload["observations"][1]["rows"] = payload["observations"][0]["rows"]
    elif fault == "boolean":
        payload["observations"][0]["rows"][0][0] = False
    elif fault == "overlap":
        payload["observations"][1]["start_ns"] = payload["observations"][0]["end_ns"]
    with pytest.raises(ValueError):
        verifier.validate_cuda_switch_observation(payload, verifier.SWITCH_CASES[0], identity, verifier.switch_physical_uuids(devices))


@pytest.mark.parametrize(
    "fault",
    (
        "none",
        "missing-per",
        "missing-sequence",
        "missing-sequence-per",
        "duplicate",
        "wrong-report",
        "duplicate-interval",
        "partial-overlap",
        "swapped-order",
        "reused-ordinal",
        "outside-call",
        "wrong-window-case",
        "wrong-window-process",
        "wrong-end-process",
        "two-controllers",
        "wrong-source",
        "late-payload",
        "role-policy",
        "cpu-only",
        "missing-property",
        "missing-import",
    ),
)
def test_switch_transport_and_trial_contract(tmp_path, fault):
    check_serial_transport(tmp_path, fault, "cuda-unindexed-switch")


def check_serial_transport(tmp_path, fault, kind):
    import json
    from types import SimpleNamespace

    import bac_hardware_identity_v1 as plugin
    import prepare_cuda_switch_contract as preparation
    import run_bac_hardware_v1 as runner

    def put(name, payload):
        return plugin._write(tmp_path, name, payload)

    cross = kind == "cuda-cross-device"
    validator_id, owner_path, _, _, cases, _ = verifier.CUDA_OWNER_DUTIES[kind]
    if cross:
        physical = json.loads(Path(__file__).with_name("fixtures").joinpath("cuda_cross_device/physical.json").read_bytes())
    blob = put("fixture.json", {})
    role = dict(
        id="controller",
        role="controller",
        count=1,
        replacement_limit=0,
        observer="work",
        intra_op=1,
        inter_op=1,
        debug=True,
        torch_policy="work",
        cuda_policy="real-work",
        peak_cpu_slots=2,
        cpu_reservation_basis="accepted-case-contract",
        cpu_reservation_evidence=blob,
    )
    declaration = tmp_path / "declaration"
    registration = preparation.prepare(declaration, role, "synthetic protocol registration test", kind=kind)
    obligation = json.loads((declaration / "obligation.json").read_text())
    contract = verifier.load(obligation["contract"], "case-contract")
    registry = verifier.load(registration)
    entry = registry["validators"][0]
    source_root = tmp_path / "candidate"
    pinned_owner = source_root / owner_path
    pinned_owner.parent.mkdir(parents=True)
    pinned_owner.write_bytes(Path(verifier.__file__).with_name(Path(owner_path).name).read_bytes())
    for name in (
        "training/replay_buffer",
        "training/prioritized_replay_buffer",
        "training/replay_contract",
        "training/sequential_replay_buffer",
        "config/bac_options",
        "exploration/rng_custody",
        "training/state",
    ):
        module = source_root / "src" / "townlet" / (name + ".py")
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text("# module fixture " + name)
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    _, _, devices = inputs()
    job = dict(
        id="switch",
        profile="cuda",
        roles=[role],
        xdist_workers=0,
        prerequisites=[registration],
        timing_contract=[],
        obligations=[obligation],
        devices=devices,
        cwd=str(source_root),
        output=str(outputs),
    )
    tools = {"verifier": verifier.ref(verifier.__file__), "protocol": verifier.ref(verifier.protocol.__file__)}
    runner.Custody.check_prerequisites(object.__new__(runner.Custody), job, tools)
    assert verifier.validator_inventory(job, tools) == {validator_id: entry}
    process_id = plugin._identity()
    owner = verifier.ref(Path(job["cwd"]) / owner_path)
    modules = ["torch", "numpy"]
    if cross:
        modules.extend(("torch.utils._python_dispatch", "torch.utils._pytree", "random", "pickle", "contextlib", "threading", "dis"))
    environment = {"dependencies": [{"name": name, "reference": blob} for name in modules]}
    imports = verifier.cuda_switch_imports(Path(job["cwd"]), environment, owner_path)
    source_files = [r["reference"] for r in imports if r["name"].startswith("townlet.")]
    source = plugin._write(
        tmp_path,
        "source.json",
        {
            "schema": plugin.protocol.SCHEMA,
            "kind": "source-witness",
            "candidate": blob,
            "source_freeze": blob,
            "head": "a" * 40,
            "tree": "b" * 40,
            "inventory": [blob if fault == "wrong-source" else owner, *(source_files[1:] if fault == "missing-product" else source_files)],
            "at": plugin._utc(),
            "process_identity": process_id,
        },
        "source-witness",
    )
    start = put(
        "start.json",
        {
            "phase": "start",
            "role": "controller",
            "process_id": "controller",
            "monotonic_ns": 0,
            "identity": process_id,
            "source_witness": source,
        },
    )
    physical_declaration = tmp_path / "physical-declaration"
    preparation.prepare(physical_declaration, role, "preparation control", source_root=source_root, environment=environment, kind=kind)
    assert json.loads((physical_declaration / "required-imports.json").read_text()) == [dict(row, phases=["end"]) for row in imports]
    if fault == "none":
        good_bytes = pinned_owner.read_bytes()
        pinned_owner.write_bytes(good_bytes + b"# different owner")
        rejected = tmp_path / "rejected"
        with pytest.raises(ValueError, match="pinned"):
            preparation.prepare(rejected, role, "preparation control", source_root=source_root, environment=environment, kind=kind)
        assert not rejected.exists()
        pinned_owner.write_bytes(good_bytes)
    end = put(
        "end.json",
        {
            "phase": "end",
            "role": "controller",
            "process_id": "controller",
            "identity": {**process_id, "pid": -1} if fault == "wrong-end-process" else process_id,
            "monotonic_ns": 4 if fault == "late-payload" else 20 * len(cases) + 20,
            "torch_observation": "work",
            "cuda_observation": "initialized",
            "imports": imports[1:] if fault == "missing-import" else [r for r in imports if r["name"] != fault.removeprefix("omit-")],
        },
    )
    process_refs = [start, end]
    other_identity = dict(process_id, pid=process_id["pid"] + 1)
    if fault == "two-controllers":
        other_start = put("other-start.json", dict(verifier.load(start), process_id="other", identity=other_identity))
        other_end = put("other-end.json", dict(verifier.load(end), process_id="other", identity=other_identity))
        process_refs.extend((other_start, other_end))
    state = dict(start=start, spec=dict(attempt_id="trial"), context=dict(spec=blob), job=job, switch_windows={})
    result = dict(outcomes=[], inventory=[], exit_code=0, signal=0)
    for n, case in enumerate(cases):
        family = verifier.CROSS_CASE_MODES[case][2] if cross else verifier.SWITCH_FAMILIES[n]
        if fault == "missing-" + family:
            continue
        if cross:
            payload = physical[case.split("::")[1]]
            # This synthetic transport assigns its own producer, physical devices, process and time window.
            payload["owner_sha256"] = owner["sha256"]
            payload["physical_uuids"] = [device["gpu_uuid"] for device in devices]
        else:
            payload, _, _ = inputs(family)
        # Execute in a different order from the obligation and the inventory filenames.
        ordinal = (len(cases) - n - 1) if cross else (2, 0, 3, 1)[n]
        offset = 20 * ordinal + 3
        if n == 3 and fault == "duplicate-interval":
            offset = 20 * (len(cases) - 2) + 3 if cross else 3
        if n == 3 and fault == "partial-overlap":
            offset = 20 * (len(cases) - 2) + 10 if cross else 10
        producer = other_start if fault == "two-controllers" and n == 3 else start
        identity = other_identity if producer != start else process_id
        state["start"] = producer
        window = dict(case_id=case, process=producer, ordinal=ordinal, start_ns=offset, end_ns=offset + 14)
        if cross:
            payload.update(start_ns=offset + 1, end_ns=offset + 11)
            payload["call_history"].update(thread=identity["pid"], start_ns=offset + 2, end_ns=offset + 10)
        else:
            for step in payload["observations"]:
                step["start_ns"] += offset
                step["end_ns"] += offset
        if n == 3:
            if fault == "swapped-order":
                window["ordinal"] = 3
            if fault == "reused-ordinal":
                window["ordinal"] = 0
            if fault == "outside-call":
                window["start_ns"] += 2
            if fault == "wrong-window-case":
                window["case_id"] = "other"
            if fault == "wrong-window-process":
                window["process"] = blob
        if n == 2 and fault == "swapped-order":
            window["ordinal"] = 1
        state["switch_windows"][case] = window
        payload.update(pid=identity["pid"], start_identity=identity["start_identity"], family=family)
        report = put(
            f"report-{n}.json",
            {"case_id": ("foreign" if fault == "wrong-report" else case), "phase": "call", "outcome": "passed", "process": producer},
        )
        properties = (
            []
            if fault == "missing-property"
            else [("bac_cuda_cross_device_v4" if cross else "bac_cuda_unindexed_switch_v1", json.dumps(payload))]
        )
        plugin._emit_cuda_switch_record(
            state, SimpleNamespace(when="call", outcome="passed", nodeid=case, user_properties=properties), report
        )
        result["outcomes"].append({"case_id": case, "evidence": [report]})
    result["inventory"] = [verifier.ref(path) for path in sorted(outputs.iterdir())]
    evidence = [r for r in result["inventory"] if r["path"].endswith("-evidence.json")]
    if fault == "duplicate":
        evidence.append(evidence[0])
    if fault == "foreign-obligation":
        item = verifier.load(evidence[0])
        item["obligation_id"] = "foreign-duty"
        evidence[0] = put("foreign-obligation.json", item)
    if fault == "role-policy":
        role["cuda_policy"] = "no-initialize"
    if fault == "cpu-only":
        job["profile"] = "cpu"
    args = (
        obligation,
        contract,
        evidence,
        entry,
        result,
        {verifier.key(r): verifier.load(r) for r in process_refs},
        blob,
        job,
        process_id,
        plugin._utc(),
        [],
    )
    args += (environment,)
    if fault.startswith("omit-") or fault in (
        "missing-product",
        "foreign-obligation",
        "wrong-report",
        "duplicate-interval",
        "partial-overlap",
        "swapped-order",
        "reused-ordinal",
        "outside-call",
        "wrong-window-case",
        "wrong-window-process",
        "wrong-end-process",
        "two-controllers",
        "wrong-source",
        "late-payload",
        "role-policy",
        "cpu-only",
        "missing-import",
    ):
        with pytest.raises(ValueError):
            verifier.cuda_switch_validation(*args)
    else:
        receipt = verifier.cuda_switch_validation(*args)
        assert receipt["verdict"] == ("satisfied" if fault == "none" else "unsatisfied")
        assert bool(receipt["reasons"]) == (fault != "none")

@pytest.mark.parametrize("family", ["sequence", "sequence-per"])
@pytest.mark.parametrize(
    "fault", ["reversed", "noncontiguous", "flat-shape", "wrong-family", "wrong-membership", "extra-sync", "wrong-sample-device"]
)
def test_recurrent_window_and_custody_refusals(family, fault):
    payload, identity, devices = inputs(family)
    row = payload["observations"][1]
    if fault == "reversed":
        row["sample_rows"][0].reverse()
    elif fault == "noncontiguous":
        row["sample_rows"] = [[row["rows"][0], row["rows"][2]]]
    elif fault == "flat-shape":
        row["sample_rows"] = row["sample_rows"][0]
    elif fault == "wrong-family":
        payload["family"] = "sequence" if family == "sequence-per" else "sequence-per"
    elif fault == "wrong-membership":
        row["enrolled_after_push"] = [0, 1]
    elif fault == "extra-sync":
        row["completed_sample_devices"] = [0, 1]
    elif fault == "wrong-sample-device":
        row["sample_device"] = "cuda:0"
    case = verifier.SWITCH_CASES[verifier.SWITCH_FAMILIES.index(family)]
    with pytest.raises(ValueError):
        verifier.validate_cuda_switch_observation(payload, case, identity, verifier.switch_physical_uuids(devices))


def test_switch_call_hook_observes_actual_order_and_boundaries(monkeypatch):
    from types import SimpleNamespace

    import bac_hardware_identity_v1 as plugin

    ids = ["second", "first"]
    state = {"start": {"source": "fixture"}, "job": {"obligations": [
        {"kind": "cuda-unindexed-switch", "required_cases": ids},
    ]}, "switch_windows": {}}
    monkeypatch.setattr(plugin, "_STATE", state)
    monkeypatch.setattr(plugin, "current_process_context", lambda: {"active": True})
    ticks = iter((10, 30, 45, 60))
    monkeypatch.setattr(plugin.time, "monotonic_ns", lambda: next(ticks))
    for name in ("first", "unrelated", "second"):
        call = plugin.pytest_runtest_call(SimpleNamespace(nodeid=name))
        next(call)
        with pytest.raises(StopIteration):
            next(call)
    assert state["switch_windows"] == {
        "first": dict(case_id="first", process=state["start"], ordinal=0, start_ns=10, end_ns=30),
        "second": dict(case_id="second", process=state["start"], ordinal=1, start_ns=45, end_ns=60),
    }
