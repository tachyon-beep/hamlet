"""Protocol fixtures for the serial pytest controller's observation transport."""

from types import SimpleNamespace

import bac_hardware_identity_v1 as identity
import pytest


@pytest.fixture
def session(tmp_path, monkeypatch):
    output = tmp_path / "job"
    output.mkdir()
    blob = identity._write(tmp_path, "input.json", {})
    schema = identity._write(tmp_path, "witness.json", {"schema": "bac-hardware-common-observation-v1"})
    role = dict(
        id="controller",
        role="controller",
        count=1,
        replacement_limit=0,
        observer="uninitialized",
        intra_op=1,
        inter_op=1,
        debug=True,
        torch_policy="observe-loaded",
        cuda_policy="no-initialize",
        peak_cpu_slots=1,
        cpu_reservation_basis="measured-bound",
        cpu_reservation_evidence=blob,
    )
    cases = ["fixture.py::test_job"]
    kinds = ["process-custody", "source-freeze", "required-cases"]
    obligations = []
    for kind in kinds:
        contract = dict(
            schema=identity.protocol.SCHEMA,
            kind="case-contract",
            obligation_kind=kind,
            required_cases=cases,
            witness_schema=schema,
            validator=blob,
            roles=[role],
            evidence_class="cpu",
            minimum_devices=0,
        )
        ref = identity._write(tmp_path, f"{kind}.json", contract, "case-contract")
        obligations.append(
            dict(id=kind, kind=kind, contract=ref, validator=blob, required_cases=cases, evidence_class="cpu", minimum_devices=0)
        )
    entry = dict(
        id="p4-common-v1",
        validator=blob,
        contracts=[o["contract"] for o in obligations],
        witness_schemas=[schema],
        kinds=kinds,
        evidence_classes=["cpu"],
    )
    register = identity._write(tmp_path, "validators.json", dict(schema="bac-hardware-validator-inventory-v1", validators=[entry]))
    job = dict(id="serial", xdist_workers=0, roles=[role], prerequisites=[register], obligations=obligations, output=str(output))
    spec = dict(candidate=blob, source_freeze=blob, attempt_id="trial", tools=[dict(name="verifier", reference=blob)])
    sources, processes = [], []
    for phase in ("start", "end"):
        source = dict(
            schema=identity.protocol.SCHEMA,
            kind="source-witness",
            candidate=blob,
            source_freeze=blob,
            head="a" * 40,
            tree="b" * 40,
            inventory=[blob],
            at=identity._utc(),
            process_identity=identity._identity(),
        )
        sources.append(identity._write(output, f"source-{phase}.json", source, "source-witness"))
        absent = dict(state="unavailable", value=None, reason="fixture observation absent")
        process = dict(
            schema=identity.protocol.SCHEMA,
            kind="process",
            attempt_id="trial",
            job_id="serial",
            spec=blob,
            process_id="controller",
            role_id="controller",
            role="controller",
            phase=phase,
            identity=identity._identity(),
            parent_identity=[],
            replacement_of=[],
            interpreter=blob,
            argv=["python"],
            cwd=str(tmp_path),
            imports=[],
            source_witness=sources[-1],
            environment={},
            devices=[],
            torch_observation="not-loaded",
            cuda_observation="uninitialized",
            at=identity._utc(),
            monotonic_ns=len(processes) + 1,
            elapsed_ns=absent if phase == "start" else dict(state="measured", value=1, reason=""),
            **{key: dict(absent, provenance=blob) for key in ("intra_op", "inter_op", "debug")},
        )
        processes.append(identity._write(output, f"process-{phase}.json", process, "process"))
    state = dict(job=job, spec=spec, context=dict(spec=blob, command=blob, worker_identity=None), start=processes[0], emitted_reports={})
    monkeypatch.setattr(identity, "_STATE", state)
    identity.pytest_collection_finish(SimpleNamespace(items=[SimpleNamespace(nodeid=cases[0])]))
    return state, processes, sources


@pytest.mark.parametrize("outcome", ["passed", "failed", "missing-call"])
def test_serial_completion_keeps_case_observations(session, outcome):
    state, processes, sources = session
    case = state["job"]["obligations"][0]["required_cases"][0]
    for phase in ("setup", "call", "teardown"):
        if phase == "call" and outcome == "missing-call":
            continue
        actual = outcome if phase == "call" else "passed"
        identity.pytest_runtest_logreport(
            SimpleNamespace(nodeid=case, when=phase, outcome=actual, longrepr="assertion failed" if actual == "failed" else None)
        )
    result = identity._load(identity._completion(processes[1]), "job-evidence")
    assert result["outcomes"][0]["call"] == ("not-run" if outcome == "missing-call" else outcome)
    if outcome == "missing-call":
        assert result["obligation_records"] == []
        return
    assert len(result["obligation_records"]) == 3
    for ref in result["obligation_records"]:
        observation = identity._load(ref, "obligation-evidence")
        assert observation["producer_process"] == processes[0]
        assert observation["related_attempts"] == []
        payload = identity._load(observation["payload"])
        assert all(r in payload["reports"] for r in result["outcomes"][0]["evidence"])
        assert all(r in payload["processes"] for r in processes)
        assert all(r in payload["source_witnesses"] for r in sources)
        assert observation["payload"] in result["inventory"] and ref in result["inventory"]


def test_different_verifier_does_not_emit(session):
    state, processes, _ = session
    state["spec"]["tools"][0]["reference"] = processes[0]
    with pytest.raises(ValueError, match="sealed verifier"):
        identity._completion(processes[1])
