"""Outer native RNG state must be owned and validated before publication.

These component controls do not replace the fresh DemoRunner continuation proof.
"""

import copy
import importlib
import random

import pytest
import torch

from tests.test_townlet.helpers.checkpoint_publication import episode_publication
from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import compiled as compiled
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import make_parent
from townlet.exploration.rng_custody import process_rng_domain


def test_schema_validation_requires_no_domain_operation_or_rng_change():
    module = importlib.import_module("townlet.training.native_rng")
    payload = {"schema": "native-rng-v2", "python": random.getstate(), "torch_cpu": torch.get_rng_state().clone(), "torch_cuda": {}}
    domain = process_rng_domain()
    before = domain.status()
    state = torch.get_rng_state().clone()
    module.validate_native_rng_payload(payload, cuda_devices=())
    assert domain.status() == before
    assert torch.equal(torch.get_rng_state(), state)
    payload["torch_cpu"] = payload["torch_cpu"].long()
    with pytest.raises(ValueError):
        module.validate_native_rng_payload(payload, cuda_devices=())
    assert domain.status() == before


def native_owner():
    module = importlib.import_module("townlet.training.native_rng")
    return module.NativeRNGState(cuda_devices=())


def test_capture_preserves_ambient_stream_and_returns_owned_portable_state():
    owner = native_owner()
    before = torch.get_rng_state().clone()
    payload = owner.capture()
    assert torch.equal(torch.get_rng_state(), before)
    assert set(payload) == {"schema", "python", "torch_cpu", "torch_cuda"}
    assert payload["schema"] == "native-rng-v2"
    assert payload["torch_cuda"] == {}
    assert torch.equal(payload["torch_cpu"], before)
    payload["torch_cpu"].zero_()
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(owner.capture()["torch_cpu"], before)


def test_validation_owns_bytes_and_does_not_rewind_the_process():
    owner = native_owner()
    incoming = owner.capture()
    torch.rand(7)
    current = torch.get_rng_state().clone()
    validated = owner.validate_payload(incoming)
    assert torch.equal(torch.get_rng_state(), current)
    expected = incoming["torch_cpu"].clone()
    incoming["torch_cpu"].zero_()
    assert torch.equal(validated["torch_cpu"], expected)


@pytest.mark.parametrize("damage", ["schema", "extra", "dtype", "shape", "state", "devices", "bool_device"])
def test_bad_state_refuses_before_any_global_generator_changes(damage):
    owner = native_owner()
    incoming = owner.capture()
    if damage == "schema":
        incoming["schema"] = "unknown"
    elif damage == "extra":
        incoming["unexpected"] = 1
    elif damage == "dtype":
        incoming["torch_cpu"] = incoming["torch_cpu"].long()
    elif damage == "shape":
        incoming["torch_cpu"] = incoming["torch_cpu"].reshape(1, -1)
    elif damage == "state":
        incoming["torch_cpu"] = torch.zeros(3, dtype=torch.uint8)
    elif damage == "devices":
        incoming["torch_cuda"] = {0: incoming["torch_cpu"].clone()}
    else:
        incoming["torch_cuda"] = {False: incoming["torch_cpu"].clone()}
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        owner.validate_payload(incoming)
    assert torch.equal(torch.get_rng_state(), before)


def test_arbitrary_parent_cannot_turn_valid_bytes_into_restore_authority():
    owner = native_owner()
    payload = owner.capture()
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        owner.prepare(payload, parent=object(), parent_plan=object())
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize("devices", [(True,), (-1,), (1, 0), (0, 0), [0]])
def test_device_inventory_is_exact_before_runtime_initialization(devices):
    module = importlib.import_module("townlet.training.native_rng")
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        module.NativeRNGState(cuda_devices=devices)
    assert torch.equal(torch.get_rng_state(), before)


def native_plan(compiled):
    source = make_parent(compiled)
    checkpoint = source.population.get_checkpoint_state()
    target = make_parent(compiled)
    target.bind()
    plan = target.population.prepare_native_checkpoint_data(checkpoint, mode="initial")
    return target, plan


def test_real_parent_can_stage_without_rewinding_but_cannot_install_outside_finalizer(compiled):
    owner = native_owner()
    payload = owner.capture()
    target, plan = native_plan(compiled)
    before = torch.get_rng_state().clone()
    prepared = owner.prepare(payload, parent=target.population, parent_plan=plan)
    assert torch.equal(torch.get_rng_state(), before)
    with pytest.raises((ValueError, RuntimeError)):
        owner.install(prepared=prepared, parent_plan=plan, attempt=object(), restored=object())
    assert torch.equal(torch.get_rng_state(), before)
    with pytest.raises(TypeError):
        copy.copy(prepared)


def test_staged_data_cannot_be_reassociated_with_another_real_parent_plan(compiled):
    owner = native_owner()
    target, plan = native_plan(compiled)
    prepared = owner.prepare(owner.capture(), parent=target.population, parent_plan=plan)
    other, other_plan = native_plan(compiled)
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        owner.install(prepared=prepared, parent_plan=other_plan, attempt=object(), restored=object())
    assert torch.equal(torch.get_rng_state(), before)
    assert other.population is not target.population


@pytest.mark.parametrize("method", ["clone", "is_contiguous"])
@pytest.mark.parametrize("route", ["schema", "owned"])
def test_plain_tensor_instance_override_is_refused_without_running_callback(method, route):
    module = importlib.import_module("townlet.training.native_rng")
    owner = native_owner()
    payload = owner.capture()
    tensor = payload["torch_cpu"]
    calls = []

    def overridden():
        calls.append(method)
        if method == "clone":
            return tensor
        return True

    setattr(tensor, method, overridden)
    assert type(tensor) is torch.Tensor
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        if route == "schema":
            module.validate_native_rng_payload(payload, cuda_devices=())
        else:
            owner.validate_payload(payload)
    assert calls == []
    assert torch.equal(torch.get_rng_state(), before)


def _run_native_setter_fault(pack, directory, cut):
    from unittest.mock import patch

    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.runner import DemoRunner
    from townlet.training.native_rng import NativeRNGState

    kwargs = dict(
        config_dir=pack,
        db_path=directory / "run.db",
        checkpoint_dir=directory / "checkpoints",
        world_roster=WorldRosterDeclaration(("fault-a", "fault-b")),
        level_name="L0_0_minimal",
        max_episodes=1,
    )
    with DemoRunner(**kwargs) as source:
        source.run()
    assert episode_publication(directory, 1).is_file()

    original_install = NativeRNGState.install
    original_python = random.setstate
    original_torch = torch.set_rng_state
    writes = []
    fault = RuntimeError("injected native RNG setter failure after write")

    def python_setter(state):
        original_python(state)
        assert random.getstate() == state
        writes.append("python")
        if cut == "python":
            raise fault

    def torch_setter(state):
        original_torch(state)
        assert torch.equal(torch.get_rng_state(), state)
        writes.append("torch")
        raise fault

    def install(owner, **arguments):
        with patch.object(random, "setstate", python_setter), patch.object(torch, "set_rng_state", torch_setter):
            return original_install(owner, **arguments)

    domain = process_rng_domain()
    assert not domain.status()[2]
    with patch.object(NativeRNGState, "install", install), DemoRunner(**kwargs) as receiver:
        with pytest.raises(RuntimeError) as failed:
            receiver.run()
        chain = failed.value
        while chain is not None and chain is not fault:
            chain = chain.__cause__
        assert chain is fault
        assert receiver.boundary_release is None
    assert writes == (["python"] if cut == "python" else ["python", "torch"])
    assert domain.status()[2]
    with pytest.raises(RuntimeError, match="poisoned") as refused:
        with domain.admission(lineage=None):
            pytest.fail("A poisoned RNG domain admitted new work")
    assert refused.value.__cause__ is fault


@pytest.mark.parametrize("cut", ["python", "torch"])
def test_native_restore_setter_failure_quarantines_real_receiver(tmp_path, cut):
    import multiprocessing
    import shutil
    from pathlib import Path

    import yaml

    pack = tmp_path / "pack"
    shutil.copytree(
        Path(__file__).resolve().parents[4] / "configs/test/bac_remediation/feedforward", pack, ignore=shutil.ignore_patterns(".compiled")
    )
    level_dir = pack / "levels/L0_0_minimal"
    document = read_level_documents(level_dir)
    document["run"]["identity"]["worlds"] = 2
    document["learner"]["replay"].update(capacity=64, batch_size=2, min_size=2)
    document["run"]["identity"]["episodes"] = 1
    document["curriculum"]["episode"]["time_limit"] = 3
    document["learner"]["update"]["train_frequency"] = 1
    document["run"]["envelope"]["checkpoint_interval"] = 1
    write_level_documents(level_dir, document)
    drive_path = level_dir / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["intrinsic"]["rnd_config"]["predictor_batch_size"] = 2
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    before = process_rng_domain().status()
    child = multiprocessing.get_context("spawn").Process(target=_run_native_setter_fault, args=(pack, tmp_path / "run", cut))
    child.start()
    try:
        child.join(timeout=120)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.kill()
            child.join()
    assert process_rng_domain().status() == before
