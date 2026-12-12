"""Selected publications from trained shared/private adaptive RND include native NumPy state."""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copytree, ignore_patterns

import numpy as np
import pytest
import torch
import yaml

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.helpers.config_builder import mutate_level_documents
from tests.test_townlet.regressions.fixtures.replay_config import with_sequences
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.training.transfer import TransferArtifact

LEVEL = "L0_transfer"


def _update(path, edit):
    payload = yaml.safe_load(path.read_text())
    edit(payload)
    path.write_text(yaml.safe_dump(payload))


def _publish(root, scope):
    pack = copytree(Path("configs/test/token_transfer_a"), root / "provider", ignore=ignore_patterns(".compiled"))
    level = pack / "levels" / LEVEL

    def brain_update(document):
        brain = document["brain"]
        brain["memory"] = {"type": "lstm", "dropout": 0.0, "hidden_size": 8, "num_layers": 1}

    def training_update(config):
        training = config["learner"]
        config["curriculum"]["episode"]["time_limit"] = 3
        training["update"]["train_frequency"] = 1
        training["replay"].update(batch_size=2, min_size=2)
        with_sequences(training, length=1, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")

    _update(pack / "brain.yaml", brain_update)
    mutate_level_documents(level, training_update)
    _update(
        level / "drive.yaml",
        lambda doc: doc["drive"].update(
            intrinsic=declare_intrinsic("adaptive_rnd", scope=scope, base_weight=0.2, initial_weight=0.2).model_dump()
        ),
    )
    runner = DemoRunner(
        pack, root / "run.db", root / "checkpoints", world_roster=WorldRosterDeclaration(("w0",)), level_name=LEVEL, max_episodes=2
    )
    captured = []
    stamp = DemoRunner._stamp_capture

    def observe(owner, checkpoint):
        result = stamp(owner, checkpoint)
        captured.append(checkpoint["population_state"])
        return result

    with pytest.MonkeyPatch.context() as record:
        record.setattr(DemoRunner, "_stamp_capture", observe)
        runner.run()
    path = max((root / "checkpoints").rglob("*.pt"))
    return runner, path, scope, captured[-1]


@pytest.fixture(scope="module", params=["shared", "per_world"])
def selected(request, tmp_path_factory):
    return _publish(tmp_path_factory.mktemp(f"rnd-{request.param}"), request.param)


def _artifact(runner, path):
    return TransferArtifact(
        path,
        source_db=runner.db_path,
        source_run_id=read_training_run(runner.db_path).run_id,
        source_universe=runner.compiled,
        source_level=runner.level_name,
    )


def test_trained_native_rnd_checkpoint_transfers_only_learned_parameters(selected):
    runner, path, scope, population = selected
    assert population["clock_ledger"]["optimizer_updates"] > 0
    bank = population["exploration_state"]["bank"]
    if scope == "per_world":
        world = bank["worlds"][0]["backend"]
        for stream in world["rng"]["components"].values():
            rng = stream["numpy_legacy"][1]
            assert type(rng) is np.ndarray and rng.dtype == np.uint32 and rng.ndim == 1
        rnd = world["backend"]["rnd_state"]
    else:
        rnd = bank["shared_backend"]["native"]["rnd_state"]
    assert all(type(rnd[key]) is np.float32 for key in ("reward_rms_mean", "reward_rms_var"))
    artifact = _artifact(runner, path)
    assert artifact.provenance.publication_digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert artifact.provenance.next_episode == 2
    expected = dict(runner.population.q_network.named_parameters())
    assert artifact._parameters.keys() == expected.keys()
    # A transfer artifact is CPU-resident by contract (transfer.py refuses non-CPU tensors);
    # the trained network lives on the run's device. Bitwise equality is unchanged.
    assert all(value.device.type == "cpu" for value in artifact._parameters.values())
    assert all(torch.equal(value, expected[key].detach().cpu()) for key, value in artifact._parameters.items())


def test_concurrent_native_loads_preserve_process_registrations(selected, monkeypatch):
    from townlet.training import transfer

    runner, path, _, _ = selected
    before = frozenset(torch.serialization.get_safe_globals())

    def parent_registry_change(*args, **kwargs):
        pytest.fail("transfer changed the shared torch registry in the training process")

    for name in ("add_safe_globals", "clear_safe_globals", "safe_globals"):
        monkeypatch.setattr(torch.serialization, name, parent_registry_change)
    start = threading.Barrier(2)
    run = transfer.subprocess.run

    def overlap(*args, **kwargs):
        start.wait(timeout=15)
        return run(*args, **kwargs)

    monkeypatch.setattr(transfer.subprocess, "run", overlap)
    with ThreadPoolExecutor(2) as pool:
        results = [pool.submit(_artifact, runner, path) for _ in range(2)]
        assert len({future.result().provenance.parameter_digest for future in results}) == 1
    assert frozenset(torch.serialization.get_safe_globals()) == before


def test_selected_numeric_dtype_outside_native_contract_refuses(tmp_path, monkeypatch):
    stamp = DemoRunner._stamp_capture

    def unsupported(owner, checkpoint):
        stamp(owner, checkpoint)
        rms = checkpoint["population_state"]["exploration_state"]["bank"]["shared_backend"]["native"]["rnd_state"]
        rms["reward_rms_mean"] = np.float64(rms["reward_rms_mean"])

    monkeypatch.setattr(DemoRunner, "_stamp_capture", unsupported)
    runner, path, _, _ = _publish(tmp_path, "shared")
    with pytest.raises(ValueError, match="restricted checkpoint decoding failed"):
        _artifact(runner, path)


def test_native_tree_contract_handles_supported_containers_and_exact_leaves():
    from collections import OrderedDict

    from townlet.training.transfer import _validate_native_tree

    state = OrderedDict(weights=torch.ones(2), indices=np.arange(4, dtype=np.uint32))
    state._metadata = {"": {"version": 1}}
    _validate_native_tree({"state": state, "other": [state, (None, False, 1, 1.5, "label", b"native", np.float32(2))]})


@pytest.mark.parametrize(
    "value",
    [range(3), complex(1, 2), torch.nn.Parameter(torch.ones(2)), np.int32(1), torch.ones(2).to_sparse(), np.zeros((2, 2), dtype=np.uint32)],
)
def test_native_tree_refuses_values_outside_current_source_contract(value):
    from townlet.training.transfer import _validate_native_tree

    with pytest.raises(ValueError, match="unsupported native"):
        _validate_native_tree({"state": [value]})
