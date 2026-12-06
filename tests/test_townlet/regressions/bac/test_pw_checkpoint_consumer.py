"""Staged scope preparation through actual runtime and checkpoint owners."""

import shutil
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.helpers.checkpoint_publication import copy_episode_publication, episode_publication
from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.bac.test_intrinsic_composition import compiled as compiled
from tests.test_townlet.regressions.bac.test_intrinsic_composition import equal, make_parent
from tests.test_townlet.regressions.bac.test_intrinsic_composition import temporal_compiled as temporal_compiled
from townlet.config.exploration_policy import ExplorationRuntime, resolve_exploration_policy
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.training import checkpoint_utils


def _target(rig: Any, *, accepted: Any) -> Any:
    bank = rig.runtime._bank
    return checkpoint_utils.ScopedCuriosityRestoreTarget(
        descriptor=bank.descriptor,
        runtime=rig.runtime,
        curiosity_owner=bank,
        accepted=accepted,
        parent_restore=None,
        validate_parent_restore=None,
    )


def _prepare(payload: dict[str, Any], target: Any, *, mode: Any) -> Any:
    return checkpoint_utils.prepare_scoped_curiosity_payload(
        payload,
        target_descriptor=target,
        load_mode=mode,
    )


def test_staged_consumer_preserves_current_shared_native_roundtrip(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/test/bac_remediation/feedforward"), pack, ignore=shutil.ignore_patterns(".compiled"))
    level_dir = pack / "levels/L0_0_minimal"
    document = read_level_documents(level_dir)
    document["run"]["identity"]["worlds"] = 2
    document["learner"]["replay"].update(capacity=64, batch_size=5, min_size=5)
    document["run"]["identity"]["episodes"] = 3
    document["curriculum"]["episode"]["time_limit"] = 3
    document["learner"]["update"]["train_frequency"] = 1
    document["run"]["envelope"]["checkpoint_interval"] = 1
    write_level_documents(level_dir, document)
    drive_path = level_dir / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["intrinsic"]["rnd_config"]["predictor_batch_size"] = 5
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    roster = WorldRosterDeclaration(("staged-consumer-a", "staged-consumer-b"))

    def run(directory: Path) -> None:
        with DemoRunner(
            config_dir=pack,
            db_path=directory / "run.db",
            checkpoint_dir=directory / "checkpoints",
            world_roster=roster,
            level_name="L0_0_minimal",
            max_episodes=3,
        ) as runner:
            runner.run()

    def read(directory: Path, episode: int) -> dict[str, Any]:
        return checkpoint_utils.load_verified_demo_checkpoint(episode_publication(directory, episode))

    original = tmp_path / "original"
    run(original)
    saved = read(original, 2)
    expected = read(original, 3)
    resumed = tmp_path / "resumed"
    copy_episode_publication(original, resumed, 2)
    run(resumed)
    actual = read(resumed, 3)
    for key in (
        "native_boundary",
        "population_state",
        "curriculum_state",
        "vfs_persistent_state",
        "completed_live_agent_steps",
    ):
        equal(actual[key], expected[key])
    saved_population, active_population = saved["population_state"], actual["population_state"]
    assert saved_population["exploration_state"]["bank"]["descriptor"]["scope"] == "shared"
    assert active_population["training_step_counter"] > saved_population["training_step_counter"] > 0
    assert active_population["replay_buffer"]["size"] > saved_population["replay_buffer"]["size"] > 0


def test_scoped_payload_preparation_validates_before_install(compiled: Any) -> None:
    rig = make_parent(compiled, "icm", "per_world")
    other = make_parent(compiled, "icm", "per_world")
    shared = make_parent(compiled, "icm", "shared")
    rig.enter()
    before = rig.runtime.checkpoint_state()
    target = _target(rig, accepted=rig.record.accepted)
    mismatched = replace(target, descriptor=replace(target.descriptor, observation_dim=target.descriptor.observation_dim + 1))
    wrong_owner = replace(target, curiosity_owner=other.runtime._bank)
    for untrusted in (mismatched, wrong_owner, target.descriptor):
        with pytest.raises(ValueError):
            _prepare(before, untrusted, mode="live_episode")
    malformed_identity = deepcopy(before)
    malformed_identity["bank"]["worlds"][-1]["world_id"] = "unlisted-world"
    with pytest.raises(ValueError, match="world IDs"):
        _prepare(malformed_identity, target, mode="live_episode")
    shared_state = shared.runtime.checkpoint_state()
    with pytest.raises(ValueError):
        _prepare(shared_state, target, mode="live_episode")
    for mode in ("initial", "unknown"):
        with pytest.raises(ValueError):
            _prepare(before, target, mode=mode)
    equal(rig.runtime.checkpoint_state(), before)
    copied = deepcopy(before)
    prepared = _prepare(copied, target, mode="live_episode")
    assert isinstance(prepared, checkpoint_utils.CuriosityRestoreCandidate)
    copied["bank"]["worlds"].clear()
    with pytest.raises(ValueError):
        other.runtime.install_restore(prepared=prepared)
    rig.runtime.install_restore(prepared=prepared)
    with pytest.raises(ValueError):
        rig.runtime.install_restore(prepared=prepared)
    equal(rig.runtime.checkpoint_state(), before)


@pytest.mark.parametrize("defect", ("optimizer", "tail"))
def test_staged_consumer_refuses_malformed_last_world_atomically(compiled: Any, temporal_compiled: Any, defect: str) -> None:
    selected = temporal_compiled.get_level(temporal_compiled.metadata.primary_level)
    drive = declare_intrinsic("icm", scope="per_world", base_weight=0.25)
    paced = resolve_exploration_policy(
        drive,
        behaviour=selected.learner.behaviour,
        worlds=selected.run.identity.worlds,
        max_episode_length=selected.curriculum.curriculum.episode.time_limit,
    )
    rig = make_parent(temporal_compiled, "icm", "per_world", selected_policy=paced)
    rig.enter()
    for _ in range(3):
        rig.population.step_population(rig.env)
    before = rig.runtime.checkpoint_state()
    target = _target(rig, accepted=rig.record.accepted)
    corrupted = deepcopy(before)
    last_world = corrupted["bank"]["worlds"][-1]["backend"]["backend"]
    moments = last_world["optimizer"]["state"]
    assert moments and last_world["pending"]
    if defect == "optimizer":
        next(iter(moments.values()))["exp_avg"].fill_(float("nan"))
    else:
        last_world["pending"][-1]["successor"] = torch.full_like(last_world["pending"][-1]["successor"], float("nan"))
    with pytest.raises(ValueError):
        _prepare(corrupted, target, mode="live_episode")
    equal(rig.runtime.checkpoint_state(), before)
    prepared = _prepare(before, target, mode="live_episode")
    rig.runtime.install_restore(prepared=prepared)
    equal(rig.runtime.checkpoint_state(), before)
    rig.population.step_population(rig.env)


@pytest.mark.parametrize("kind", ("mock", "subclass"))
def test_staged_consumer_rejects_spoofed_receiver_before_dispatch(compiled: Any, kind: str) -> None:
    class RuntimeStandIn(ExplorationRuntime):
        def validate_restore_receiver(self, **kwargs: Any) -> None:
            pytest.fail("spoofed receiver reached validation")

        def prepare_restore(self, **kwargs: Any) -> Any:
            pytest.fail("spoofed receiver reached preparation")

    rig = make_parent(compiled, "icm", "per_world")
    target = _target(rig, accepted=None)
    state = rig.runtime.checkpoint_state()
    if kind == "mock":
        impostor = Mock(spec=ExplorationRuntime)
    else:
        impostor = object.__new__(RuntimeStandIn)
    with pytest.raises(ValueError, match="actual exploration runtime"):
        _prepare(state, replace(target, runtime=impostor), mode="initial")
    if kind == "mock":
        assert impostor.mock_calls == []
    equal(rig.runtime.checkpoint_state(), state)


@pytest.mark.parametrize("kind", ("mock", "unregistered"))
def test_staged_consumer_rejects_fake_prepared_result(compiled: Any, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    rig = make_parent(compiled, "icm", "per_world")
    old = rig.runtime.checkpoint_state()
    target = _target(rig, accepted=None)
    prepared = checkpoint_utils.CuriosityRestoreCandidate()
    if kind == "mock":
        prepared = Mock(spec=type(prepared))
    monkeypatch.setattr(rig.runtime, "prepare_restore", Mock(return_value=prepared))
    with pytest.raises(ValueError, match="actual prepared|foreign or consumed"):
        _prepare(old, target, mode="initial")
    equal(rig.runtime.checkpoint_state(), old)


def test_staged_consumer_retains_native_candidate_custody(compiled: Any) -> None:
    rig = make_parent(compiled, "icm", "per_world")
    other = make_parent(compiled, "icm", "per_world")
    state = rig.runtime.checkpoint_state()
    target = _target(rig, accepted=None)
    prepared = _prepare(state, target, mode="initial")
    with pytest.raises(ValueError, match="foreign or consumed"):
        other.runtime.install_restore(prepared=prepared)
    equal(rig.runtime.checkpoint_state(), state)
    with pytest.raises(ValueError, match="foreign or consumed|stale"):
        rig.runtime.install_restore(prepared=prepared)
    fresh = _prepare(state, target, mode="initial")
    rig.runtime.install_restore(prepared=fresh)
    equal(rig.runtime.checkpoint_state(), state)
