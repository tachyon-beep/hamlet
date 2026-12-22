"""Policy play shows the lesson its policy is on, and every message says which one that is."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers.command_pack import edit_yaml
from tests.test_townlet.helpers.practice import LEVEL, LEVEL_FILES, copy_counters
from tests.test_townlet.helpers.viewer_client import play_episode
from tests.test_townlet.integration.test_practice_training import _play
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.policy_evaluation import evaluate_policy
from townlet.demo.runner import DemoRunner


@pytest.fixture
def pack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack = copy_counters(tmp_path)
    edit_yaml(pack / LEVEL_FILES / "run.yaml", lambda doc: doc["run"]["identity"].update(worlds=10, episodes=60))
    return pack


def _train(pack: Path, root: Path, episodes: int) -> DemoRunner:
    with DemoRunner(pack, root / "metrics.db", root / "models", level_name=LEVEL, max_episodes=episodes) as runner:
        runner.run()
    return runner


def _played(server: LiveInferenceServer) -> tuple[set[int], set[int]]:
    """The stages one episode's messages name, and the settings its worlds held."""
    settings = []
    step = server.env.step_viewer_episode

    def observe(actions: torch.Tensor) -> Any:
        settings.extend(server.env.vfs_registry.get("open_counter", reader="engine").tolist())
        return step(actions)

    server.env.step_viewer_episode = observe
    try:
        messages = play_episode(server)
    finally:
        del server.env.step_viewer_episode
    assert [messages[0]["type"], messages[-1]["type"]] == ["episode_start", "episode_end"] and len(messages) > 2
    named = {messages[0]["curriculum_stage"], messages[-1]["curriculum_stage"]}
    named |= {agent["curriculum_stage"] for message in (messages[0], messages[-1]) for agent in message["telemetry"]["agents"]}
    # A decision names its stage as the author does.
    named |= {("near", "far").index(message["decision"]["stage"]) for message in messages if message["type"] == "state_update"}
    return named, set(settings)


@pytest.mark.parametrize(("initial", "index"), [("near", 0), ("far", 1)])
def test_a_fresh_policy_plays_the_declared_initial_stage(pack: Path, tmp_path: Path, initial: str, index: int) -> None:
    edit_yaml(pack / LEVEL_FILES / "practice.yaml", lambda doc: doc["practice"].update(initial=initial))
    roster = WorldRosterDeclaration(tuple(f"w{lane}" for lane in range(10)))
    server = LiveInferenceServer(tmp_path, LEVEL, config_dir=pack, world_roster=roster, source_run_id="fresh")
    server._initialize_components()
    assert _played(server) == ({index}, {index})


def test_a_loaded_checkpoint_plays_the_stage_it_was_saved_on(pack: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _play(monkeypatch, 8, 3)
    root = tmp_path / "run"
    runner = _train(pack, root, 1)
    server = LiveInferenceServer(
        runner.checkpoint_dir, LEVEL, config_dir=pack, world_roster=runner.world_roster, source_run_id=runner.training_run.run_id
    )
    server._initialize_components()
    assert asyncio.run(server._check_and_load_checkpoint())
    assert _played(server) == ({1}, {1})
    # The next save went back to near. The viewer follows it when it loads that save.
    checkpoint = Path(runner.result.checkpoint["path"])
    _train(pack, root, 2)
    assert _played(server) == ({1}, {1})
    assert asyncio.run(server._check_and_load_checkpoint())
    assert _played(server) == ({0}, {0})

    # An evaluation plays the stage it names, not the one the save was on.
    for stage, index in (("near", 0), ("far", 1)):
        report = evaluate_policy(
            config=pack, level=LEVEL, checkpoint=checkpoint, episodes=1, overrides={"episode_cap": 3}, practice_stage=stage
        )
        assert {world["curriculum_stage"] for world in report["worlds"]} == {index}
