"""The declared rank must survive the compiler, the actor and the published reading."""

import logging
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.checkpoint_publication import (
    assert_checkpoint_equal,
    assert_trainable_transfer,
    train_to_boundary,
    transfer_encoder,
)
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from townlet.demo.runner import DemoRunner
from townlet.universe.authoring import compile_result
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

LEVEL = "L0_test"


def _space(tmp_path: Path, rank: int, *, continuous: bool, edge: int = 2, polar: tuple[int, int] | None = None) -> Path:
    pack = shutil.copytree("configs/test/gridnd_4d_pack", tmp_path / "world", ignore=shutil.ignore_patterns(".compiled"))
    folder = pack / "levels" / LEVEL
    if continuous:
        movement = {"dimensions": rank, "movement_delta": 0.5, "interaction_radius": 0.2, "distance_metric": "euclidean"}
        if polar is not None:
            movement["action_discretization"] = {"num_directions": polar[0], "num_magnitudes": polar[1]}
        with edit(pack / "stratum.yaml") as data:
            data["stratum"]["substrate"] = {"type": "continuousnd" if rank >= 4 else "continuous", "continuous": movement}
        geometry = {"bounds": [[0.0, 10.0] for _ in range(rank)], "boundary": "clamp"}
        spawn = {"type": "fixed", "at": [4] * rank}
    else:
        with edit(pack / "stratum.yaml") as data:
            data["stratum"]["substrate"]["gridnd"]["rank"] = rank
        geometry = {
            "axes": [{"size": edge if i == 0 else 2, "boundary": "clamp"} for i in range(rank)],
            "blocked": [],
            "max_structure_regions": 0,
            "structure_disclosure": "whole_region",
        }
        spawn = {"type": "random", "zone": None, "avoid_affordances": True}
    with edit(folder / "level.yaml") as data:
        data["level"]["enabled_affordances"] = ["EAT", "SLEEP"]
    placement = {"resample": "every_episode", "affordances": {name: {"type": "random", "zone": None} for name in ("EAT", "SLEEP")}}
    arena = {**geometry, "zones": {}, "placement": placement, "spawn": spawn}
    (folder / "arena.yaml").write_text(yaml.safe_dump({"arena": arena}, sort_keys=False))
    return pack


@pytest.mark.parametrize("rank", [4, 8, 9, 100, 150])
@pytest.mark.parametrize("continuous", [False, True], ids=["grid", "continuous"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))])
def test_last_axis_arrives_at_the_brain_after_reload(tmp_path, rank, continuous, device):
    pack = _space(tmp_path, rank, continuous=continuous)
    result = compile_result(pack, cache="read_write")
    assert result.universe is not None, result.diagnostics
    cached = compile_result(pack, cache="read")
    assert cached.universe is not None and cached.diagnostics == result.diagnostics
    (estimate,) = (d for d in result.diagnostics if d.code == "RESOURCE_ESTIMATE")
    assert f"{2*rank+2} actions including {rank*2} moves over {rank} axes" in estimate.message
    if rank > 8:
        assert any(d.code == "RESOURCE_WARNING" and d.severity == "warning" for d in result.diagnostics)

    reference = None
    for universe in (result.universe, cached.universe, CompiledUniverse.from_dict(result.universe.to_dict())):
        level = universe.get_level(LEVEL)
        spec = level.token_spec
        self_row = spec.compact_layout().get_type("self")
        target_row = spec.compact_layout().get_type("affordance")
        assert self_row is not None and target_row is not None
        assert f"egocentric_{rank - 1}" in target_row.dynamic_features
        assert f"velocity_{rank - 1}" in self_row.dynamic_features
        env = create_world_environment(universe, level=LEVEL, worlds=("alpha",), device=device)
        first, step = start_manual_episode(env)
        before = env.positions.clone()
        direction = "POS" if continuous or before[0, -1] == 0 else "NEG"
        action = env.action_ids[f"DIM{rank - 1}_{direction}"]
        assert env.get_action_masks()[0, action]
        assert env.action_space.actions[action].delta[-1] == (1 if direction == "POS" else -1)
        assert f"Movement table uses {env._movement_deltas.nbytes} bytes" in estimate.message
        response = step(torch.tensor([action], device=env.device))
        assert torch.equal(before[:, :-1], env.positions[:, :-1])
        assert abs(float(env.positions[0, -1] - before[0, -1])) == (0.5 if continuous else 1.0)
        index = self_row.start + self_row.dynamic_features.index(f"position_{rank - 1}")
        assert first[0, index] != response.observations[0, index]
        assert response.observations[0, index].item() == pytest.approx(float(env.positions[0, -1]) / (10 if continuous else 1))
        state = (first, response.observations, env.positions, env.affordance_positions, env.get_action_masks())
        if reference is None:
            reference = tuple(t.clone() for t in state)
        assert all(torch.equal(current, expected) for current, expected in zip(state, reference, strict=True))


@pytest.mark.parametrize("edge", [1250, 1251, 100_000_000])
def test_empty_grid_area_is_not_a_tensor_size(tmp_path, edge):
    pack = _space(tmp_path, 4, continuous=False, edge=edge)
    world = UniverseCompiler().compile(pack)
    env = create_world_environment(world, level=LEVEL, worlds=("x",), device="cpu")
    start_manual_episode(env)
    slots = world.get_level(LEVEL).token_spec.census["affordance"]
    assert env.positions.shape == (1, 4) and env.affordance_positions.shape == (1, slots, 4)
    targets = [env.affordance_layout[name][0] for name in ("EAT", "SLEEP")]
    assert all(0 <= pos[0] < edge for pos in [env.positions[0], *targets])
    assert len({tuple(pos.tolist()) for pos in [env.positions[0], *targets]}) == 3


def test_large_polar_movement_reports_its_cost_twice_before_opening_outputs(tmp_path, caplog):
    pack = _space(tmp_path, 2, continuous=True, polar=(64, 7))
    result = compile_result(pack, cache="off")
    assert result.universe is not None, result.diagnostics
    (notice,) = (d for d in result.diagnostics if d.code == "RESOURCE_WARNING")
    assert "386 actions require 772 movement entries" in notice.message
    caplog.set_level(logging.WARNING, logger="townlet.demo.runner")
    with DemoRunner(
        config_dir=pack, level_name=LEVEL, db_path=tmp_path / "run.db", checkpoint_dir=tmp_path / "saves", max_episodes=1
    ) as runner:
        preflight = []
        runner.on_outputs_preflight = lambda: preflight.extend(caplog.messages)
        runner.run()
        assert any(notice.message in message for message in preflight)
        assert runner.population is not None and runner.population.action_dim == 386


def test_expansion_refuses_before_constructing_an_impossible_movement_table(tmp_path, monkeypatch):
    from townlet.substrate.continuous import Continuous2DSubstrate

    pack = _space(tmp_path, 2, continuous=True, polar=(10**9, 3))
    monkeypatch.setattr(Continuous2DSubstrate, "get_default_actions", lambda self: pytest.fail("materialised the menu"))
    result = compile_result(pack, cache="off")
    assert result.universe is None
    issue = next(d for d in result.diagnostics if "Movement table" in d.message)
    assert "2000000002 × 2 = 4000000004" in issue.message and "tensor budget" in issue.message
    assert "stratum.yaml:" in issue.location


def test_hundred_axis_placement_restores_exactly_and_the_matching_brain_stays_trainable(tmp_path):
    pack = _space(tmp_path, 100, continuous=False)
    with edit(pack / "brain.yaml") as data:
        data["brain"]["encoder"] = transfer_encoder()
    with edit(pack / "levels" / LEVEL / "run.yaml") as data:
        data["run"]["identity"].update(episodes=2, worlds=2)
        data["run"]["envelope"]["checkpoint_interval"] = 1
    with edit(pack / "levels" / LEVEL / "learner.yaml") as data:
        data["learner"]["replay"].update(capacity=64, min_size=4, batch_size=4)
    donor = tmp_path / "split"
    _, first = train_to_boundary(pack, LEVEL, donor, 1)
    path, split = train_to_boundary(pack, LEVEL, donor, 2)
    _, whole = train_to_boundary(pack, LEVEL, tmp_path / "whole", 2)
    for owner in ("population_state", "vfs_persistent_state", "vfs_random_state"):
        assert_checkpoint_equal(split[owner], whole[owner], owner)
    n = first["population_state"]["replay_buffer"]["size"]
    replay = split["population_state"]["replay_buffer"]
    assert n == 20 and replay["size"] == 40
    assert not torch.equal(replay["observations"][:2], replay["observations"][n : n + 2])
    assert_trainable_transfer(pack, LEVEL, tmp_path / "receiver", donor, path, split)
