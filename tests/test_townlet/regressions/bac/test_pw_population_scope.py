"""Private population binding, eligible service and completed ordinary native restore."""

import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.curiosity import declare_intrinsic
from tests.test_townlet.helpers.checkpoint_publication import copy_episode_publication, episode_publication
from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.bac.test_intrinsic_composition import equal
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.exploration.rnd import RNDExploration
from townlet.population.vectorized import VectorizedPopulation
from townlet.training import checkpoint_utils

IDS = ("w0", "w1")


def _pack(directory: Path, episodes: int) -> Path:
    pack = directory / "pack"
    shutil.copytree(Path("configs/test/bac_remediation/feedforward"), pack, ignore=shutil.ignore_patterns(".compiled"))
    level_dir = pack / "levels/L0_0_minimal"
    document = read_level_documents(level_dir)
    document["run"]["identity"]["worlds"] = 2
    document["learner"]["replay"].update(capacity=128, batch_size=4, min_size=4)
    document["run"]["identity"]["episodes"] = episodes
    document["level"]["episode"]["time_limit"] = 3
    document["learner"]["update"]["train_frequency"] = 1
    document["run"]["envelope"]["checkpoint_interval"] = 1 if episodes == 3 else episodes
    write_level_documents(level_dir, document)
    drive_path = level_dir / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["intrinsic"] = declare_intrinsic(
        "adaptive_rnd",
        scope="per_world",
        initial_weight=0.8,
        predictor_batch_size=4,
        survival_window=10,
        min_survival_fraction=0.8,
        decay_rate=0.5,
        threshold=100.0,
        min_weight=0.01,
    ).model_dump()
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    return pack


def _run(pack: Path, directory: Path, episodes: int) -> Any:
    with DemoRunner(
        config_dir=pack,
        db_path=directory / "run.db",
        checkpoint_dir=directory / "checkpoints",
        level_name="L0_0_minimal",
        max_episodes=episodes,
    ) as runner:
        runner.run()
        return runner.population.exploration


def _checkpoint(directory: Path, episode: int) -> dict[str, Any]:
    payload = checkpoint_utils.load_verified_demo_checkpoint(episode_publication(directory, episode))
    # The runner trains on CUDA device 0 when one is visible, and its native RNG then owns that device.
    cuda_devices = (0,) if torch.cuda.is_available() else ()
    checkpoint_utils.validate_demo_native_boundary(payload, cuda_devices=cuda_devices)
    return payload


def _mixed_survival(monkeypatch: pytest.MonkeyPatch) -> None:
    original = VectorizedHamletEnv._reset_world_state

    def reset(env: VectorizedHamletEnv) -> torch.Tensor:
        original(env)
        # Named initial condition, before reset/accepted-reading publication.
        row = env.world_ids.index(IDS[0])
        env.vfs_registry.agent_state()[row, env.vfs_registry.agent_state_columns["health"]] = 0.001
        return env._get_observations()

    monkeypatch.setattr(VectorizedHamletEnv, "_reset_world_state", reset)


def test_real_population_uses_stable_world_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    episodes = 11
    pack = _pack(tmp_path, episodes)
    _mixed_survival(monkeypatch)
    original = VectorizedPopulation.step_population
    weights: dict[tuple[str, ...], list[dict[str, float]]] = {}
    populations = []

    def observe(pop: VectorizedPopulation, env: VectorizedHamletEnv) -> Any:
        state = original(pop, env)
        ids = tuple(env.world_ids)
        assert state.info["intrinsic_transition"].stamp.world_ids == ids
        if bool(state.info["active_on_entry"].all()):
            if ids not in weights:
                populations.append(pop)
                weights[ids] = []
            values = state.info["reward_components"]["runtime_intrinsic_scale"]
            weights[ids].append(dict(zip(ids, values.tolist(), strict=True)))
        return state

    monkeypatch.setattr(VectorizedPopulation, "step_population", observe)
    for index, ids in enumerate((IDS, IDS[::-1])):
        directory = tmp_path / f"population-{index}"
        # Exercise a lane permutation below the training launcher. Production
        # launches always use the order derived from the declared world count.
        with monkeypatch.context() as binding:
            if ids != IDS:
                binding.setattr(DemoRunner, "world_roster", WorldRosterDeclaration(ids))
            _run(pack, directory, episodes)
        checkpoint = _checkpoint(directory, episodes)
        bank = checkpoint["population_state"]["exploration_state"]["bank"]
        assert tuple(bank["descriptor"]["world_ids"]) == ids
        worlds = {world["world_id"]: world for world in bank["worlds"]}
        assert set(worlds) == set(IDS)
        for wid, steps in zip(IDS, (1, 3), strict=True):
            world = worlds[wid]
            assert world["cursor"]["cumulative_service_position"] == episodes * steps
            assert world["backend"]["backend"]["survival_history"] == [steps] * 10
        assert len(weights[ids]) == episodes
        assert weights[ids][0][IDS[0]] == weights[ids][0][IDS[1]]
        assert weights[ids][-1][IDS[0]] > weights[ids][-1][IDS[1]] > 0
    assert len(populations) == 2 and populations[0] is not populations[1]
    assert weights[IDS] == weights[IDS[::-1]]


def test_inactive_world_gets_no_curiosity_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = _pack(tmp_path, 1)
    _mixed_survival(monkeypatch)
    reward = RNDExploration.compute_intrinsic_rewards
    service = RNDExploration.admit_and_service_at
    step = VectorizedPopulation.step_population
    raw_calls = []
    service_calls = []
    entries = []
    owners_by_world = {}

    def observe_reward(owner: Any, observations: torch.Tensor, **kwargs: Any) -> Any:
        assert kwargs["update_stats"] is True
        raw_calls.append((owner, observations.clone()))
        return reward(owner, observations, **kwargs)

    def observe_service(owner: Any, observations: torch.Tensor, **kwargs: Any) -> Any:
        service_calls.append((owner, observations.clone()))
        return service(owner, observations, **kwargs)

    def observe_step(pop: VectorizedPopulation, env: VectorizedHamletEnv) -> Any:
        raw_calls.clear()
        service_calls.clear()
        state = step(pop, env)
        mask = state.info["active_on_entry"]
        entries.append(mask.tolist())
        context = state.info["intrinsic_transition"].context
        assert len(raw_calls) == len(service_calls) == int(mask.sum())
        assert [id(v[0]) for v in raw_calls] == [id(v[0]) for v in service_calls]
        assert len({id(v[0]) for v in raw_calls}) == len(raw_calls)
        active_ids = [wid for wid, eligible in zip(env.world_ids, mask.tolist(), strict=True) if eligible]
        for wid, (owner, _) in zip(active_ids, raw_calls, strict=True):
            assert owners_by_world.setdefault(wid, owner) is owner
        equal(torch.cat([v[1] for v in raw_calls]), context.successor[mask])
        equal(torch.cat([v[1] for v in service_calls]), context.predecessor[mask])
        replay = pop.replay_buffer.serialize()
        size = int(mask.sum())
        assert replay["size"] == sum(sum(row) for row in entries)
        for name in ("intrinsic", "extrinsic", "shaping", "composition"):
            component = state.info["reward_components"][name]
            assert not bool(component[~mask].any())
        # Serialized replay is host-side; the step state lives on the training device.
        equal(replay["rewards"][-size:], state.rewards[mask].cpu())
        equal(replay["dones"][-size:], state.dones[mask].cpu())
        equal(replay["next_action_masks"][-size:], state.info["successor_action_masks"][mask].cpu())
        return state

    monkeypatch.setattr(RNDExploration, "compute_intrinsic_rewards", observe_reward)
    monkeypatch.setattr(RNDExploration, "admit_and_service_at", observe_service)
    monkeypatch.setattr(VectorizedPopulation, "step_population", observe_step)
    _run(pack, tmp_path / "mixed", 1)
    assert entries == [[True, True], [False, True], [False, True]]


@pytest.mark.parametrize("foreign_owner", (False, True), ids=("native", "wrong-owner"))
def test_private_ordinary_runner_checkpoint_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, foreign_owner: bool) -> None:
    pack = _pack(tmp_path, 3)
    original, resumed = tmp_path / "original", tmp_path / "resumed"
    source_runtime = _run(pack, original, 3)
    saved, expected = _checkpoint(original, 2), _checkpoint(original, 3)
    copy_episode_publication(original, resumed, 2)
    adapter = checkpoint_utils.prepare_scoped_curiosity_payload
    calls = []

    def observe(payload: Any, *, target_descriptor: Any, load_mode: str) -> Any:
        target = target_descriptor
        attempt, overlay = target.runtime._world_restore_context
        assert attempt is not None and overlay.operation == "prepare"
        assert target.parent_restore is overlay.prepared and target.validate_parent_restore is not None
        assert target.accepted is None and target.curiosity_owner is target.runtime._bank
        assert target.descriptor.scope == "per_world" and tuple(target.descriptor.world_ids) == IDS
        calls.append(load_mode)
        if foreign_owner:
            target = replace(target, curiosity_owner=source_runtime._bank)
        return adapter(payload, target_descriptor=target, load_mode=load_mode)

    monkeypatch.setattr(checkpoint_utils, "prepare_scoped_curiosity_payload", observe)
    if foreign_owner:
        with pytest.raises(ValueError, match="actual BANK owner"):
            _run(pack, resumed, 3)
        with pytest.raises(AssertionError, match="No publication for episode 3"):
            episode_publication(resumed, 3)
    else:
        _run(pack, resumed, 3)
        actual = _checkpoint(resumed, 3)
        for key in (
            "native_boundary",
            "population_state",
            "curriculum_state",
            "vfs_persistent_state",
            "vfs_random_state",
            "completed_live_agent_steps",
        ):
            equal(actual[key], expected[key])
        before, after = saved["population_state"], actual["population_state"]
        assert after["training_step_counter"] > before["training_step_counter"] > 0
        assert any(not torch.equal(value, after["q_network"][name]) for name, value in before["q_network"].items())
        assert before["replay_buffer"]["size"] == 12 and after["replay_buffer"]["size"] == 18
        for key in ("observations", "actions", "rewards", "next_observations", "next_action_masks", "legality_recorded"):
            equal(before["replay_buffer"][key], after["replay_buffer"][key][:12])
        assert bool(after["replay_buffer"]["legality_recorded"].all())
        for old, new in zip(before["exploration_state"]["bank"]["worlds"], after["exploration_state"]["bank"]["worlds"], strict=True):
            assert old["world_id"] == new["world_id"]
            old_native, new_native = (row["backend"]["backend"]["rnd_state"] for row in (old, new))
            assert old_native["predictor_service"]["optimizer_updates"] < new_native["predictor_service"]["optimizer_updates"]
            assert any(
                not torch.equal(value, new_native["predictor_network"][name]) for name, value in old_native["predictor_network"].items()
            )
            assert new_native["optimizer"]["state"]
    assert calls == ["completed_boundary"]


def test_completed_private_bank_cannot_claim_initialization_by_changing_phase(tmp_path: Path) -> None:
    pack = _pack(tmp_path, 2)
    original = tmp_path / "ordinary"
    runtime = _run(pack, original, 2)
    state = _checkpoint(original, 2)["population_state"]["exploration_state"]
    before = runtime.checkpoint_state()
    assert state["bank"]["bank_phase"] == "completed_boundary"
    state["bank"]["bank_phase"] = "unknown"
    with pytest.raises(ValueError, match="world boundary"):
        VectorizedPopulation.native_exploration_restore_mode(state=state, boundary_mode="initial")
    with pytest.raises(ValueError, match="world boundary"):
        VectorizedPopulation.native_exploration_restore_mode(state=state, boundary_mode="completed_boundary")
    equal(runtime.checkpoint_state(), before)
