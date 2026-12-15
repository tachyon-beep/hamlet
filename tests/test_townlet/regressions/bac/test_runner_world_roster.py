"""Real runner construction must preserve the compiled run world identities."""

import json
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from townlet.config.world_roster import WorldRosterDeclaration, canonical_bytes
from townlet.demo.run_identity import run_identity_path
from townlet.demo.runner import DemoRunner


@pytest.fixture
def runner_inputs(tmp_path):
    root = Path(__file__).resolve().parents[4]
    pack = tmp_path / "pack"
    shutil.copytree(root / "configs/test/bac_remediation/feedforward", pack, ignore=shutil.ignore_patterns(".compiled"))
    training_path = pack / "levels/L0_0_minimal/run.yaml"
    doc = yaml.safe_load(training_path.read_text())
    doc["run"]["identity"]["worlds"] = 2
    training_path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return dict(
        config_dir=pack,
        db_path=tmp_path / "run.db",
        checkpoint_dir=tmp_path / "checkpoints",
        max_episodes=2,
        level_name="L0_0_minimal",
    )


def test_training_uses_the_compiled_worlds_in_the_run_and_checkpoint_on_resume(runner_inputs):
    runner_inputs["max_episodes"] = 1
    expected = WorldRosterDeclaration(("w0", "w1"))
    with DemoRunner(**runner_inputs) as runner:
        assert runner.world_roster is runner.level.run.identity.world_roster
        assert runner.world_roster == expected
        manifest = run_identity_path(runner.db_path)
        assert not manifest.exists()
        runner.run()
        assert runner.env.world_ids == expected.world_ids
        original = manifest.read_bytes()
        assert json.loads(original) == {
            "schema": "training-run-v1",
            "run_id": runner.training_run.run_id,
            "world_roster": expected.to_dict(),
        }
        assert runner._last_native_checkpoint["native_boundary"]["world_state"]["world_roster"] == expected.to_dict()

    runner_inputs["max_episodes"] = 2
    with DemoRunner(**runner_inputs) as resumed:
        resumed.run()
        assert resumed.current_episode == 2
        assert resumed.env.world_ids == expected.world_ids
        assert manifest.read_bytes() == original


@pytest.mark.parametrize("damage", ["missing", "order", "count", "extra", "schema"])
def test_runner_refuses_invalid_or_mismatched_run_before_rng_or_storage_mutation(runner_inputs, damage):
    with DemoRunner(**runner_inputs) as runner:
        assert not runner.db_path.exists()
        runner.run()
    manifest = run_identity_path(runner_inputs["db_path"])
    payload = json.loads(manifest.read_bytes())
    if damage == "missing":
        manifest.unlink()
    elif damage == "count":
        declaration = runner_inputs["config_dir"] / "levels/L0_0_minimal/run.yaml"
        document = yaml.safe_load(declaration.read_text())
        document["run"]["identity"]["worlds"] = 3
        declaration.write_text(yaml.safe_dump(document, sort_keys=False))
    else:
        if damage == "order":
            payload["world_roster"]["world_ids"].reverse()
        elif damage == "extra":
            payload["invented"] = True
        else:
            payload["schema"] = "obsolete"
        manifest.write_bytes(canonical_bytes(payload) + b"\n")
    database = runner_inputs["db_path"].read_bytes()
    before = torch.get_rng_state().clone()
    reason = "world roster differs" if damage in ("count", "order") else "invalid or missing training run declaration"
    with DemoRunner(**runner_inputs) as reopened, pytest.raises(ValueError, match=reason):
        reopened.run()
    assert torch.equal(before, torch.get_rng_state())
    assert runner_inputs["db_path"].read_bytes() == database


def test_runner_refuses_a_roster_override_before_creating_run_files(runner_inputs):
    runner_inputs["world_roster"] = WorldRosterDeclaration(("declared-B", "declared-A"))
    before = torch.get_rng_state().clone()
    with pytest.raises(TypeError, match="world_roster"):
        DemoRunner(**runner_inputs)
    assert torch.equal(before, torch.get_rng_state())
    assert not runner_inputs["db_path"].exists()
    assert not runner_inputs["checkpoint_dir"].exists()
    assert not (run_identity_path(runner_inputs["db_path"])).exists()
