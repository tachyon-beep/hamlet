"""CPU semantic and transport controls; fixture payloads came from a two-GPU diagnostic."""
import json
from pathlib import Path

import pytest
import verify_bac_hardware_v1 as verifier
from test_cuda_unindexed_switch import check_serial_transport


@pytest.fixture
def recorded_observations(monkeypatch):
    # Replay the original diagnostic under its observed owner pin. Production retains the current source pin.
    monkeypatch.setattr(verifier, "CROSS_OWNER_SHA256", "1e5a7344a35edb662c0d36b0189e0910d9c2b173fcba2e6d3a7c3e50470406d4")
    data = (Path(__file__).parent / "fixtures/cuda_cross_device/physical.json").read_bytes()
    return lambda: json.loads(data)


@pytest.mark.parametrize("case", verifier.CROSS_CASE_MODES)
def test_physical_owner_observation(case, recorded_observations):
    payload = recorded_observations()[case.split("::")[1]]
    verifier.validate_cuda_cross_observation(payload, case, payload, payload["physical_uuids"])


@pytest.mark.parametrize("field,replacement", [
    ("schema", "unknown"), ("pid", True), ("start_identity", "foreign"), ("owner_sha256", "unreviewed"),
    ("operation", "stale"), ("family", "per"), ("selector_mode", "unindexed"), ("prepare_selector", "cuda"),
    ("install_selector", "cuda:1"), ("original_token_current", 1), ("issued_revision", False),
    ("validated_revision", 1), ("start_ns", -1), ("end_ns", 1), ("staged", None), ("live_before", {}),
    ("installed", None), ("physical_uuids", []), ("active_source", {}), ("wire_source", {}),
    ("prepare_current", True), ("install_current", False), ("install_completions", [0]),
    ("enrolled_at_entry", [1]), ("completions", [["parent", 1]]),
])
def test_reject_forged_install_observation(field, replacement, recorded_observations):
    case = next(iter(verifier.CROSS_CASE_MODES))
    payload = recorded_observations()[case.split("::")[1]]
    identity = {k: payload[k] for k in ("pid", "start_identity")}
    physical = payload["physical_uuids"]
    payload[field] = replacement
    with pytest.raises(ValueError):
        verifier.validate_cuda_cross_observation(payload, case, identity, physical)


@pytest.mark.parametrize("case", verifier.CROSS_CASE_MODES)
def test_missing_evidence_or_relabelled_phase_is_rejected(case, recorded_observations):
    original = recorded_observations()[case.split("::")[1]]
    for field in original:
        modified = dict(original)
        del modified[field]
        with pytest.raises(ValueError):
            verifier.validate_cuda_cross_observation(modified, case, original, original["physical_uuids"])
    for other in verifier.CROSS_CASE_MODES:
        if other != case:
            with pytest.raises(ValueError):
                verifier.validate_cuda_cross_observation(original, other, original, original["physical_uuids"])


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "duplicate",
        "missing-sequence-per",
        "wrong-report",
        "missing-property",
        "role-policy",
        "cpu-only",
        "duplicate-interval",
        "partial-overlap",
        "wrong-window-case",
        "wrong-window-process",
        "wrong-end-process",
        "two-controllers",
        "wrong-source",
        "missing-product",
        "missing-import",
        "outside-call",
        "foreign-obligation",
        "omit-torch.utils._python_dispatch",
        "omit-torch.utils._pytree",
        "omit-random",
        "omit-pickle",
        "omit-contextlib",
        "omit-threading",
        "omit-dis",
    ],
)
def test_cross_device_complete_serial_transport(tmp_path, fault):
    check_serial_transport(tmp_path, fault, "cuda-cross-device")


@pytest.mark.parametrize("operation,selector,family,field,replacement", [
    ("stale", "unindexed", "per", "refusal", "geometry mismatch"),
    ("stale", "explicit", "sequence", "completions", [["prepare", 0], ["prepare", 1], ["install", 1], ["parent", 0], ["parent", 1]]),
    ("install", "explicit", "sequence-per", "installed", {"device": "cuda:1", "rows": []}),
    ("undeclared", "explicit", "flat", "completions", [["parent", 1]]),
    ("undeclared", "unindexed", "sequence", "completions", [["prepare", 1]]),
    ("undeclared", "unindexed", "sequence-per", "rng_equal", False),
    ("undeclared", "unindexed", "per", "refusal", "Prepared replay destination changed"),
])
def test_refusal_and_parent_trace_are_independent(operation, selector, family, field, replacement, recorded_observations):
    case = next(case for case, mode in verifier.CROSS_CASE_MODES.items() if mode == (operation, selector, family))
    payload = recorded_observations()[case.split("::")[1]]
    payload[field] = replacement
    with pytest.raises(ValueError):
        verifier.validate_cuda_cross_observation(payload, case, payload, payload["physical_uuids"])


def test_active_transport_and_installed_rows_are_checked_independently(recorded_observations):
    case = next(iter(verifier.CROSS_CASE_MODES))
    for field in ("active_source", "wire_source", "staged", "installed"):
        payload = recorded_observations()[case.split("::")[1]]
        payload[field]["rows"][2][1] += 1.0
        with pytest.raises(ValueError):
            verifier.validate_cuda_cross_observation(payload, case, payload, payload["physical_uuids"])


def test_interleaved_hardware_duties_keep_their_own_serial_call_order(monkeypatch):
    from types import SimpleNamespace

    import bac_hardware_identity_v1 as plugin

    cross = list(verifier.CROSS_CASE_MODES)
    switch = verifier.SWITCH_CASES
    obligations = [{"kind": "cuda-cross-device", "required_cases": cross}, {"kind": "cuda-unindexed-switch", "required_cases": switch}]
    windows = {}
    state = {"start": "process", "job": {"obligations": obligations}, "switch_windows": windows}
    monkeypatch.setattr(plugin, "_STATE", state)
    monkeypatch.setattr(plugin, "current_process_context", lambda: {"active": True})
    for node in (cross[-1], switch[1], cross[0], switch[0]):
        hook = plugin.pytest_runtest_call(SimpleNamespace(nodeid=node))
        next(hook)
        with pytest.raises(StopIteration):
            next(hook)
    assert [r["ordinal"] for r in windows.values()] == [0, 0, 1, 1]
    assert all(a["end_ns"] < b["start_ns"] for a, b in zip(list(windows.values()), list(windows.values())[1:]))


@pytest.mark.parametrize("start,process", [(8, "controller"), (9, "controller"), (12, "other")])
def test_cross_duty_windows_reject_overlapping_boundaries_and_separate_controllers(start, process):
    windows = [dict(start_ns=1, end_ns=9, process="controller"), dict(start_ns=start, end_ns=14, process=process)]
    with pytest.raises(ValueError):
        verifier.check_serial_owner_windows(windows)


def test_cross_duty_windows_accept_shuffled_serial_intervals():
    verifier.check_serial_owner_windows(
        [dict(start_ns=9, end_ns=12, process="controller"), dict(start_ns=2, end_ns=7, process="controller")]
    )


@pytest.mark.parametrize("fault", [
    "late-same-device", "factory-destination", "factory-output", "foreign-input", "empty-dispatch", "no-transfer", "no-clones",
    "parent-instead-of-inner", "membership-added", "membership-retired", "member-device", "generation", "owner-swap",
    "python", "numpy", "torch_cpu", "cuda0", "cuda1", "missing-dispatch",
])
def test_reject_spurious_or_uncovered_work_and_boundary_changes(fault, recorded_observations):
    case = next(k for k,v in verifier.CROSS_CASE_MODES.items() if v == ("install", "unindexed", "flat"))
    payload = recorded_observations()[case.split("::")[1]]
    trace = payload["events"]
    insert = next(i for i, event in enumerate(trace) if event[0] == "parent")
    if fault == "late-same-device":
        trace.insert(insert, ["install","dispatch","aten.empty.memory_format",[],[1],[1]])
    elif fault in ("factory-destination","factory-output","foreign-input","empty-dispatch"):
        indexes = {
            "factory-destination": [[], [0], []],
            "factory-output": [[], [], [0]],
            "foreign-input": [[0], [], []],
            "empty-dispatch": [[], [], []],
        }[fault]
        trace.insert(insert-1, ["install","dispatch","aten.example.default",*indexes])
    elif fault == "no-transfer":
        for row in trace:
            if row[1:3] == ["dispatch", "aten._to_copy.default"]:
                row[2] = "aten.detach.default"
    elif fault == "no-clones":
        for row in trace:
            if row[:3] == ["install", "dispatch", "aten.clone.default"]:
                row[2] = "aten.detach.default"
    elif fault == "missing-dispatch":
        payload["events"] = [row for row in trace if row[1] == "sync"]
    elif fault == "parent-instead-of-inner":
        trace[insert-1][0] = "parent"
    else:
        state = payload["boundaries"]["installed"]
        if fault == "membership-added":
            state["members"].append([max(r[0] for r in state["members"]) + 1, []])
        elif fault == "membership-retired":
            state["members"] = [r for r in state["members"] if r[0] == state["participant"]]
        elif fault == "member-device":
            next(r for r in state["members"] if r[0] == state["participant"])[1] = [1]
        elif fault == "generation":
            state["generation"] += 1
        elif fault == "owner-swap":
            state["participant"] = next(r[0] for r in state["members"] if r[0] != state["participant"])
        elif fault.startswith("cuda"):
            state["rng"]["torch_cuda"][int(fault[-1])] = "0" * 64
        else:
            state["rng"][fault] = "0" * 64
    with pytest.raises(ValueError):
        verifier.validate_cuda_cross_observation(payload, case, payload, payload["physical_uuids"])


@pytest.mark.parametrize("field,value", [
    ("calls", 0), ("calls", True), ("refusal_calls", 0), ("refusal_calls", 10**12),
    ("thread", 0), ("start_ns", 0), ("end_ns", 10**21), ("violations", [["worker", "prepare", 3]]),
])
def test_reject_unobserved_or_foreign_refusal_history(field, value, recorded_observations):
    case = next(k for k, modes in verifier.CROSS_CASE_MODES.items() if modes == ("undeclared", "unindexed", "sequence"))
    payload = recorded_observations()[case.split("::")[1]]
    payload["call_history"][field] = value
    with pytest.raises(ValueError):
        verifier.validate_cuda_cross_observation(payload, case, payload, payload["physical_uuids"])
