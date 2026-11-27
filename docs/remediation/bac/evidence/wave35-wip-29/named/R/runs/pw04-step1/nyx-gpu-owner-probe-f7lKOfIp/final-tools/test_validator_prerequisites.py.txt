"""P2 accepts the fixed P4/P5 validator declarations as job prerequisites."""

import json
from pathlib import Path

import pytest
import run_bac_hardware_v1 as runner


def write(path, record):
    path.write_text(json.dumps(record))
    return runner.file_reference(path)


def declared_job(directory, validator_id):
    tools = {
        "protocol": runner.file_reference(Path(runner.protocol.__file__)),
        "verifier": runner.file_reference(Path(runner.__file__).with_name("verify_bac_hardware_v1.py")),
    }
    witness = write(directory / "schema.json", {"schema": "bac-hardware-common-observation-v1"})
    role = dict(
        id="controller",
        role="controller",
        count=1,
        replacement_limit=0,
        observer="work",
        intra_op=1,
        inter_op=1,
        debug=False,
        torch_policy="work",
        cuda_policy="forbidden",
        peak_cpu_slots=1,
        cpu_reservation_basis="accepted-case-contract",
        cpu_reservation_evidence=witness,
    )
    validator = (
        tools["verifier"]
        if validator_id == "p4-common-v1"
        else runner.file_reference(Path(runner.__file__).with_name("verify_bac_hardware_children_v1.py"))
    )
    kind = "source-freeze" if validator_id == "p4-common-v1" else "phase-pair"
    contract = dict(
        schema=runner.protocol.SCHEMA,
        kind="case-contract",
        obligation_kind=kind,
        witness_schema=witness,
        required_cases=["test_case"],
        validator=validator,
        roles=[role],
        evidence_class="cpu",
        minimum_devices=0,
    )
    reference = write(directory / "contract.json", contract)
    entry = dict(
        id=validator_id,
        kinds=sorted(runner.VALIDATOR_KINDS[validator_id]),
        validator=validator,
        dependencies=[tools["protocol"]],
        contracts=[reference],
        witness_schemas=[witness],
        evidence_classes=["cpu", "cpu-standin"],
    )
    inventory = dict(schema="bac-hardware-validator-inventory-v1", authority="unit test", validators=[entry])
    obligation = dict(
        id="case", kind=kind, contract=reference, required_cases=["test_case"], validator=validator, evidence_class="cpu", minimum_devices=0
    )
    job = dict(roles=[role], obligations=[obligation], prerequisites=[], timing_contract=[])
    return job, tools, inventory


def check(job, tools):
    runner.Custody.check_prerequisites(object.__new__(runner.Custody), job, tools)


@pytest.mark.parametrize("name", ["p4-common-v1", "p5-strict-v1"])
def test_recognizes_sealed_validator_inventory(tmp_path, name):
    job, tools, inventory = declared_job(tmp_path, name)
    job["prerequisites"] = [write(tmp_path / "inventory.json", inventory)]
    check(job, tools)


@pytest.mark.parametrize("field", ["validator", "dependencies", "contracts", "witness_schemas"])
def test_requires_matching_validator_pins(tmp_path, field):
    job, tools, inventory = declared_job(tmp_path, "p4-common-v1")
    inventory["validators"][0][field] = tools["protocol"] if field == "validator" else [tools["verifier"]]
    job["prerequisites"] = [write(tmp_path / "inventory.json", inventory)]
    with pytest.raises(ValueError, match="binding|mismatch"):
        check(job, tools)


def test_validator_inventory_cannot_satisfy_timing_receipt(tmp_path):
    job, tools, inventory = declared_job(tmp_path, "p4-common-v1")
    ref = write(tmp_path / "inventory.json", inventory)
    job["prerequisites"] = job["timing_contract"] = [ref]
    with pytest.raises(ValueError, match="receipt"):
        check(job, tools)


def test_only_one_inventory(tmp_path):
    job, tools, inventory = declared_job(tmp_path, "p4-common-v1")
    job["prerequisites"] = [write(tmp_path / "one.json", inventory), write(tmp_path / "two.json", inventory)]
    with pytest.raises(ValueError, match="duplicate validator inventory"):
        check(job, tools)
