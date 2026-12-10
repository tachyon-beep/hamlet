"""A real run publishes every BAC telemetry family, on its step axis, and none of the deleted tags."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util.tensor_util import make_ndarray

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner

REPO = Path(__file__).resolve().parents[4]
LEVEL = "L0_0_minimal"
ROSTER = WorldRosterDeclaration(("world-a", "world-b"))
EPISODES = 4


def _run(tmp_path: Path, monkeypatch) -> tuple[DemoRunner, EventAccumulator, list]:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack = tmp_path / "pack"
    shutil.copytree(REPO / "configs/test/bac_remediation/feedforward", pack, ignore=shutil.ignore_patterns(".compiled"))
    level = pack / "levels" / LEVEL
    config = read_level_documents(level)
    config["run"]["identity"]["worlds"] = 2
    config["curriculum"]["episode"]["time_limit"] = 12
    config["learner"]["replay"].update(min_size=8, batch_size=8)
    config["learner"]["update"]["train_frequency"] = 1
    config["learner"]["algorithm"]["target_sync_updates"] = 5
    write_level_documents(level, config)
    native = []
    with DemoRunner(pack, tmp_path / "run.db", tmp_path / "models", max_episodes=EPISODES, level_name=LEVEL, world_roster=ROSTER) as runner:
        original = runner._publish_episode_telemetry

        def observe(prefix, *, participating):
            native.append((prefix.clocks, tuple(prefix.native_outcomes)))
            return original(prefix, participating=participating)

        monkeypatch.setattr(runner, "_publish_episode_telemetry", observe)
        runner.run()
    events = EventAccumulator(str(runner.tb_logger.log_dir), size_guidance={"scalars": 0, "tensors": 0}).Reload()
    return runner, events, native


def _points(events: EventAccumulator, tag: str) -> dict[int, float]:
    return {event.step: make_ndarray(event.tensor_proto).item() for event in events.Tensors(tag)}


def test_every_family_lands_on_its_axis_and_no_deleted_tag_remains(tmp_path, monkeypatch):
    runner, events, native = _run(tmp_path, monkeypatch)
    tags = set(events.Tags()["tensors"]) | set(events.Tags()["scalars"]) | set(events.Tags()["histograms"])
    assert len(native) == EPISODES
    families = ("Learner/", "Brain/Grad_Norm/", "Brain/Weight_Norm/", "Replay/", "Drive/Extrinsic/", "Drive/Shaping/", "Drive/Fire_Rate/")
    for family in families:
        assert any(tag.startswith(family) for tag in tags), family
    assert {"Curiosity/Predictor_Updates_Count", "Curiosity/RND/Novelty_RMS", "Curiosity/Adaptive/Gate_Open_Frac"} <= tags
    for removed in ("Training/TD_Error", "Training/Loss", "Rewards/", "Network/", "Gradients/", "Weights/"):
        assert not any(removed in tag for tag in tags if not tag.startswith("Training/Effective_Settings")), removed
    # Learner/* on the cumulative optimizer-update clock, only for episodes that updated.
    updates = [clocks.optimizer_updates for clocks, _ in native]
    assert sorted(_points(events, "Learner/Updates_Count")) == sorted({u for u, previous in zip(updates, [0, *updates]) if u > previous})
    predictor = [clocks.predictor_consumed_minibatches for clocks, _ in native]
    assert set(_points(events, "Curiosity/Predictor_Updates_Count")) <= set(predictor)
    # Drive/* on the batch episode.
    assert set(_points(events, "Drive/Extrinsic/alive")) == set(range(EPISODES))
    # Policy entropy per lane equals the native outcome it came from.
    for episode, (_, outcomes) in enumerate(native):
        for event in outcomes:
            agent = runner.population.agent_ids[event.outcome.agent_idx]
            assert _points(events, f"{agent}/Episode/Policy_Entropy")[episode] == event.policy_entropy


def test_drive_term_sums_reconcile_with_the_episode_reward_components(tmp_path, monkeypatch):
    runner, events, _ = _run(tmp_path, monkeypatch)
    agents = runner.population.agent_ids
    shaping_terms = [tag for tag in events.Tags()["tensors"] if tag.startswith("Drive/Shaping/")]
    for episode in range(EPISODES):
        extrinsic = sum(_points(events, f"{agent}/Episode/Extrinsic_Reward")[episode] for agent in agents) / len(agents)
        shaping = sum(_points(events, f"{agent}/Episode/Shaping_Reward")[episode] for agent in agents) / len(agents)
        assert _points(events, "Drive/Extrinsic/alive")[episode] == pytest.approx(extrinsic, rel=1e-5)
        assert sum(_points(events, tag)[episode] for tag in shaping_terms) == pytest.approx(shaping, rel=1e-5, abs=1e-6)
