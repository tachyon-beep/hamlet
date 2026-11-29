"""Check isolated initialization group declarations and refusal of unbound runs."""

import json
from pathlib import Path
from types import SimpleNamespace

import bac_hardware_protocol_v1 as protocol
import owner_cuda_fresh_init as owner
import prepare_cuda_fresh_contract as declaration
import pytest


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    root = tmp_path / "candidate"
    tools = root / "tools" / "bac_hardware"
    tools.mkdir(parents=True)
    source = Path(protocol.__file__).resolve()
    for name in ("bac_hardware_protocol_v1.py", "verify_bac_hardware_v1.py"):
        (tools / name).write_bytes(source.with_name(name).read_bytes())
    for name in ("owner_cuda_fresh_init.py", "child_cuda_fresh_init.py"):
        (tools / name).write_bytes(Path(owner.__file__).with_name(name).read_bytes())
    monkeypatch.setattr(protocol, "__file__", str(tools / source.name))
    reservation = protocol.file_reference(tools / source.name)
    common = dict(
        replacement_limit=0,
        observer="work",
        intra_op=1,
        inter_op=1,
        debug=True,
        torch_policy="work",
        cuda_policy="real-work",
        peak_cpu_slots=4,
        cpu_reservation_basis="measured-bound",
        cpu_reservation_evidence=reservation,
    )
    controller = dict(id="controller", role="controller", count=1, **common)
    child = dict(id="fresh-child", role="work-child", count=2, **common)
    origins = []
    for name in ("torch", "numpy"):
        path = tmp_path / name
        path.write_text(name)
        origins.append(dict(name=name, reference=protocol.file_reference(path)))
    return controller, child, root, dict(dependencies=origins)


@pytest.mark.parametrize("group", list(declaration.GROUPS))
def test_each_fixture_produces_a_complete_two_case_group(group, inputs, tmp_path):
    controller, child, root, environment = inputs
    out = tmp_path / "declarations"
    ref = declaration.prepare(out, group, controller, child, "unit fixture", root, environment)
    contract = json.loads((out / "case-contract.json").read_text())
    obligation = json.loads((out / "obligation.json").read_text())
    inventory = json.loads(Path(ref["path"]).read_text())["validators"]
    ids = contract["required_cases"]
    assert ids == obligation["required_cases"] == declaration.GROUPS[group] and len(set(ids)) == 2
    assert ids[0].endswith("-fresh]" if group == "core-cuda1" else "-store]")
    assert ids[1].endswith("-already-initialized]" if group == "core-cuda1" else "-prepare]")
    assert contract["roles"] == [controller, child]
    assert contract["minimum_devices"] == 2 and contract["evidence_class"] == "real-cuda"
    assert inventory[0]["contracts"] == [obligation["contract"]]
    assert inventory[0]["witness_schemas"] == [contract["witness_schema"]]


def test_all_declared_fixture_cases_match_the_unique_collection():
    ids = [case for group in declaration.GROUPS.values() for case in group]
    assert len(declaration.GROUPS) == 13 and len(ids) == len(set(ids)) == 26
    assert ids == [f"{owner.NODE}[{tag}]" for tag in owner.CASES]


@pytest.mark.parametrize(
    "change", [{"count": 1}, {"count": 26}, {"replacement_limit": 1}, {"role": "worker"}, {"inter_op": 5}, {"id": "controller"}]
)
def test_refuse_nonmatching_child_role_before_any_declaration(change, inputs, tmp_path):
    controller, child, root, environment = inputs
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        declaration.prepare(out, "core-cuda1", controller, dict(child, **change), "unit fixture", root, environment)
    assert not out.exists()


def test_unbound_owner_never_launches_a_qualification_child(monkeypatch):
    monkeypatch.setattr(owner.identity, "current_process_context", lambda: None)
    monkeypatch.setattr(owner.subprocess, "Popen", lambda *a, **k: pytest.fail("child escaped owner launch"))
    with pytest.raises(AssertionError, match="active hardware process ledger"):
        owner.test_cuda_fresh_init("core-cuda1-fresh", SimpleNamespace())


@pytest.mark.parametrize("family", ["flat", "per", "sequence", "sequence-per"])
def test_every_semantic_batch_field_rejects_an_independent_value_change(family):
    import dataclasses

    import numpy as np
    import torch
    from child_cuda_fresh_init import _request, _sequence_request, build, store
    from replay_cuda_observations import sample_record

    target = torch.device("cpu")
    owner = build(family, target)
    store(family, owner)
    request = _sequence_request() if family.startswith("sequence") else _request(family)
    sample = owner.sample_batch(request, lineage=None)
    sample_record(family, sample, target)
    for field in dataclasses.fields(sample):
        if field.name == "sampling":
            continue
        old = getattr(sample, field.name)
        if old is None:
            new = torch.ones(1)
        elif old.dtype == torch.bool:
            new = ~old
        else:
            new = old + 999
        object.__setattr__(sample, field.name, new)
        with pytest.raises(AssertionError):
            sample_record(family, sample, target)
        object.__setattr__(sample, field.name, old)
    receipt = sample.sampling
    for field in dataclasses.fields(receipt):
        old = getattr(receipt, field.name)
        new = old + 999 if isinstance(old, (np.ndarray, int)) else "invalid"
        object.__setattr__(receipt, field.name, new)
        with pytest.raises(AssertionError):
            sample_record(family, sample, target)
        object.__setattr__(receipt, field.name, old)
