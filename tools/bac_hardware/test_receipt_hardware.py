"""Check the aggregate disposition against device evidence and the whole job outcome."""
import pytest
import verify_bac_hardware_v1 as verifier


@pytest.mark.parametrize(
    "outcome,device,common,expected_hardware,expected_custody",
    [
        ("successful", "satisfied", "satisfied", "satisfied", "satisfied"),
        ("successful", None, "satisfied", "unrun", "satisfied"),
        ("successful", "unrun", "satisfied", "unrun", "unsatisfied"),
        ("completed-failed", "unsatisfied", "satisfied", "unsatisfied", "unsatisfied"),
        ("successful", "satisfied", "unrun", "unsatisfied", "unsatisfied"),
        ("completed-failed", "satisfied", "satisfied", "unsatisfied", "unsatisfied"),
    ],
)
def test_job_hardware_disposition(outcome, device, common, expected_hardware, expected_custody):
    job = {"id": "trial", "obligations": [{"id": "common", "kind": "source-freeze", "evidence_class": "cpu"}]}
    obligations = [{"id": "common", "disposition": common}]
    if device is not None:
        job["obligations"].append({"id": "device", "kind": "cuda-unindexed-switch", "evidence_class": "real-cuda"})
        obligations.append({"id": "device", "disposition": device})
    component = verifier.components({}, job, outcome, obligations, [])
    receipt = verifier.record_receipt({"attempt_id": "trial-1"}, job, {}, {}, {}, component, obligations, [], [])
    assert receipt["hardware"] == expected_hardware
    assert receipt["custody"] == expected_custody
