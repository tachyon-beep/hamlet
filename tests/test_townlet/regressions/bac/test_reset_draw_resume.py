"""An interrupted and resumed run replays the uninterrupted one bit for bit.

Exploration noise and each world's affordance layout and spawn cell are
pure functions of run seed and world episode identity, so a checkpoint carries no
cursor for them and a resume cannot shift them. A real run with epsilon decaying
from 1.0, randomized affordances and learning on is cut at an episode boundary and
resumed from its checkpoint directory; every later tick and the final weights match
the run that was never cut. A viewer loaded from the cut's checkpoint serves the
same layouts and spawn cells training goes on to produce for those episodes.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.fixtures.replay_config import with_priority, with_sequences
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv

WORLDS = ("w0", "w1")
LEVEL = "L0_test"
CAP = 5
EPISODES = 8
CUT = 4


def _pack(root: Path, mode: str) -> Path:
    pack = root / "pack"
    shutil.copytree(Path("configs/test/episode_lanes"), pack, ignore=shutil.ignore_patterns(".compiled"))
    level_dir = pack / "levels" / LEVEL
    document = read_level_documents(level_dir)
    assert yaml.safe_load((level_dir / "arena.yaml").read_text())["arena"]["spawn"]["avoid_affordances"] is True
    document["learner"]["algorithm"]["target_sync_updates"] = 3
    document["run"]["identity"]["worlds"] = len(WORLDS)
    document["learner"]["replay"].update(min_size=4, batch_size=2)
    document["run"]["identity"]["episodes"] = EPISODES
    document["level"]["episode"]["time_limit"] = CAP
    document["learner"]["update"]["train_frequency"] = 2
    document["learner"]["behaviour"].update(start=1.0, end=0.05, decay=0.8)
    if mode == "recurrent-per":
        with_sequences(document["learner"], length=3, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")
        with_priority(document["learner"], alpha=0.6, beta=0.4, annealing=False, sampling_mode="successive_without_replacement")
    write_level_documents(level_dir, document)
    brain_path = pack / "brain.yaml"
    brain = yaml.safe_load(brain_path.read_text())["brain"]
    if mode == "recurrent-per":
        brain.update(
            {
                "reward": "reward",
                "encoder": {
                    "type": "token_set",
                    "row_encoder": {"mode": "interaction_mlp", "hidden_width": 16},
                    "token_embed_dim": 16,
                    "aggregator": {"type": "mean"},
                    "slot_identity": "learned",
                    "item_join": "coordinates",
                },
                "memory": {"type": "lstm", "hidden_size": 16, "num_layers": 1, "dropout": 0.0},
                "head": {"type": "q", "hidden": [16], "activation": "relu", "layer_norm": True, "dropout": 0.0},
            }
        )
    brain_path.write_text(yaml.safe_dump({"brain": brain}, sort_keys=False))
    return pack


def _run(root: Path, mode: str, monkeypatch: pytest.MonkeyPatch, *, stop_after: int | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run (or resume) under `root`; return this process's recorded ticks and the final learner state."""
    pack = root / "pack"
    if not pack.exists():
        _pack(root, mode)
    ticks: list[dict[str, Any]] = []
    step = VectorizedHamletEnv.step

    def recorded(self: Any, actions: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        entry = {
            "episode_start": not bool(self.step_counts.any()),
            "actions": actions.clone(),
            "positions": self.positions.clone(),
            "layout": self.affordance_positions.clone(),
        }
        result = step(self, actions, *args, **kwargs)
        entry["observations"], entry["rewards"] = result[0].clone(), result[1].clone()
        ticks.append(entry)
        return result

    monkeypatch.setattr(VectorizedHamletEnv, "step", recorded)
    with DemoRunner(
        config_dir=pack,
        db_path=root / "run.db",
        checkpoint_dir=root / "checkpoints",
        level_name=LEVEL,
        max_episodes=EPISODES,
    ) as runner:
        if stop_after is not None:
            complete = runner._complete_training_episode

            def stop() -> Any:
                result = complete()
                if runner.population.clock_ledger.completed_batch_episodes == stop_after:
                    runner.should_shutdown = True
                return result

            monkeypatch.setattr(runner, "_complete_training_episode", stop)
        runner.run()
        population = runner.population
        final = {
            "updates": population.training_step_counter,
            "epsilon": float(population.exploration.epsilon),
            "online": {key: value.detach().cpu().clone() for key, value in population.q_network.state_dict().items()},
            "target": {key: value.detach().cpu().clone() for key, value in population.target_network.state_dict().items()},
        }
    monkeypatch.undo()
    return ticks, final


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    return torch.equal(left, right) if isinstance(left, torch.Tensor) else bool(left == right)


@pytest.mark.parametrize("mode", ["feedforward-uniform", "recurrent-per"])
def test_resumed_run_replays_selection_layout_and_spawn_bit_for_bit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    whole, uncut = _run(tmp_path / "whole", mode, monkeypatch, stop_after=None)
    head, at_cut = _run(tmp_path / "cut", mode, monkeypatch, stop_after=CUT)
    tail, resumed = _run(tmp_path / "cut", mode, monkeypatch, stop_after=None)

    # Episodes end early when exploration picks the lane-ending action, so ticks are counted, not assumed.
    starts = [tick for tick in whole if tick["episode_start"]]
    assert len(starts) == EPISODES and sum(tick["episode_start"] for tick in head) == CUT
    assert sum(tick["episode_start"] for tick in tail) == EPISODES - CUT and len(head) + len(tail) == len(whole)
    # The run is a real test of the draws: it learns, explores at 0 < epsilon < 1, and its resets move things.
    assert 0 < at_cut["updates"] < uncut["updates"] and 0.05 < uncut["epsilon"] < at_cut["epsilon"] < 1.0
    assert len({tuple(tick["positions"].flatten().tolist()) for tick in starts}) > 1
    assert len({tuple(tick["layout"].flatten().tolist()) for tick in starts}) > 1
    assert any(not torch.equal(tick["actions"], whole[0]["actions"]) for tick in whole)

    for index, (expected, actual) in enumerate(zip(whole, head + tail, strict=True)):
        assert _same(expected, actual), f"tick {index} differs (the cut was after tick {len(head) - 1})"
    assert resumed["updates"] == uncut["updates"] and resumed["epsilon"] == uncut["epsilon"]
    assert _same(resumed["online"], uncut["online"]) and _same(resumed["target"], uncut["target"])


def test_viewer_episodes_reproduce_the_layouts_and_spawns_training_produces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mode = "feedforward-uniform"
    whole, _ = _run(tmp_path / "whole", mode, monkeypatch, stop_after=None)
    _run(tmp_path / "cut", mode, monkeypatch, stop_after=CUT)
    starts = [tick for tick in whole if tick["episode_start"]]

    root = tmp_path / "cut"
    server = LiveInferenceServer(
        root / "checkpoints",
        config_dir=root / "pack",
        level_name=LEVEL,
        world_roster=WorldRosterDeclaration(WORLDS),
        source_run_id=read_training_run(root / "run.db").run_id,
    )
    monkeypatch.setattr(server, "_broadcast_to_clients", AsyncMock())
    server._initialize_components()
    assert asyncio.run(server._check_and_load_checkpoint())
    env = server.env
    assert env is not None

    served = []
    for expected in starts[CUT:]:
        torch.rand(3)  # the viewer process's own stream is not an input
        env.begin_viewer_episode()
        served.append(env.affordance_positions.clone())
        assert _same(served[-1], expected["layout"]), "the viewer serves the map training draws for each world episode"
        assert torch.equal(env.positions, expected["positions"]), "each world spawns where training spawns it in that episode"
        message = server._state_update_message(
            0.0,
            env.action_ids["WAIT"],
            torch.zeros(env.action_dim),
            0.0,
            terminal_id=None,
            completion_reason=None,
            action_masks=env.get_action_masks()[0].tolist(),
            entry_hour=None,
        )
        shown = {aff["type"]: [aff["x"], aff["y"]] for aff in message["grid"]["affordances"]}
        assert not torch.equal(expected["layout"][0], expected["layout"][1])
        assert shown == {name: expected["layout"][0, slot].tolist() for name, slot in env.affordance_slots.items()}
        env.end_viewer_episode()
    assert len(served) == EPISODES - CUT > 1 and not _same(served[0], served[1])

    # Past the last trained episode the viewer keeps moving: no constant map.
    env.begin_viewer_episode()
    assert not any(_same(env.affordance_positions, layout) for layout in served)


def test_world_lifetime_layout_is_rederived_after_checkpoint(tmp_path, monkeypatch):
    from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
    from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
    from townlet.environment import arena_placement
    from townlet.universe.compiler import UniverseCompiler

    mode = "feedforward-uniform"
    for root in ("whole", "cut"):
        pack = _pack(tmp_path / root, mode)
        with edit(pack / "levels" / LEVEL / "arena.yaml") as doc:
            arena = doc["arena"]
            arena["zones"] = {"home": {"box": [[0, 0], [3, 3]]}}
            arena["placement"]["resample"] = "never"
            arena["placement"]["affordances"]["EAT"] = {"type": "random", "zone": "home"}
            arena["placement"]["affordances"]["SLEEP"] = {"type": "fixed", "at": [0, 0]}

    lifetime_draws = []
    uniforms = arena_placement._uniforms

    def record_draw(context, *, draws, device, world_lifetime, counter):
        if world_lifetime:
            lifetime_draws.append(context.world_ids)
        return uniforms(context, draws=draws, device=device, world_lifetime=world_lifetime, counter=counter)

    with monkeypatch.context() as probe:
        probe.setattr(arena_placement, "_uniforms", record_draw)
        whole, _ = _run(tmp_path / "whole", mode, monkeypatch, stop_after=None)
    # Construction and every reset derive the layout from (seed, world ID); none reuses a lane's row.
    assert lifetime_draws and all(ids == WORLDS for ids in lifetime_draws)

    head, _ = _run(tmp_path / "cut", mode, monkeypatch, stop_after=CUT)
    tail, _ = _run(tmp_path / "cut", mode, monkeypatch, stop_after=None)
    starts = [tick for tick in whole if tick["episode_start"]]
    assert len(starts) == EPISODES and sum(tick["episode_start"] for tick in tail) == EPISODES - CUT
    assert len(whole) == len(head + tail)
    assert all(_same(left, right) for left, right in zip(whole, head + tail, strict=True))

    layout = starts[0]["layout"]
    assert all(torch.equal(tick["layout"], layout) for tick in starts)
    assert not torch.equal(layout[0], layout[1])
    for lane in range(len(WORLDS)):
        assert len({tuple(tick["positions"][lane].tolist()) for tick in starts}) > 1

    universe = UniverseCompiler().compile(tmp_path / "whole" / "pack", use_cache=False)
    solo, _ = start_vector_action_episode(universe, level=LEVEL, worlds=(WORLDS[1],))
    # The solo helper builds its world on CPU; training ran on the run's device. The layout is a
    # pure function of (seed, world ID), so it must match bitwise across devices.
    assert torch.equal(layout[1].cpu(), solo.affordance_positions[0])
