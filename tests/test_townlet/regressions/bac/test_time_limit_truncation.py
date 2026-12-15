"""Reaching ``max_steps_per_episode`` truncates an episode; it is not a terminal and pays nothing.

A real two-world run in which world 0 survives to the cap and world 1 dies on the
cap tick. The cap tick's reward is the declared drive and nothing else, the stored
transition of the survivor is non-terminal with its real successor and legal-action
mask (so the Q-target bootstraps), the coincident death is still terminal, and the
episode still ends for accounting with its own reason.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.fixtures.replay_config import with_priority, with_sequences
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.sequential_replay_buffer import SequentialReplayBuffer

WORLDS = ("survivor", "casualty")
LEVEL = "L0_test"
CAP = 5


def _pack(root: Path, mode: str) -> Path:
    pack = root / "pack"
    shutil.copytree(Path("configs/test/episode_lanes"), pack, ignore=shutil.ignore_patterns(".compiled"))
    level_dir = pack / "levels" / LEVEL
    document = read_level_documents(level_dir)
    document["run"]["identity"]["worlds"] = len(WORLDS)
    document["curriculum"]["episode"]["time_limit"] = CAP
    if mode == "per":
        with_priority(document["learner"], alpha=0.6, beta=0.4, annealing=False, sampling_mode="successive_without_replacement")
    elif mode == "recurrent":
        with_sequences(document["learner"], length=2, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")
    write_level_documents(level_dir, document)
    brain_path = pack / "brain.yaml"
    brain = yaml.safe_load(brain_path.read_text())["brain"]
    if mode == "recurrent":
        brain.update(
            {
                "encoder": {
                    "type": "token_set",
                    # The pack's energy and health are twins, so a token_set brain needs slot identity.
                    "row_encoder": {"mode": "interaction_mlp", "hidden_width": 16},
                    "token_embed_dim": 16,
                    "aggregator": {"type": "mean"},
                    "slot_identity": "learned",
                },
                "memory": {"type": "lstm", "hidden_size": 16, "num_layers": 1, "dropout": 0.0},
                "head": {"type": "q", "hidden": [16], "activation": "relu", "layer_norm": True, "dropout": 0.0},
            }
        )
    brain_path.write_text(yaml.safe_dump({"brain": brain}, sort_keys=False))
    return pack


@pytest.mark.parametrize("mode", ["flat", "per", "recurrent"])
def test_episode_cap_is_a_truncation_with_the_declared_reward(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    ticks: list[dict[str, Any]] = []
    endings: list[tuple[int, str, int]] = []
    select = VectorizedPopulation._select_eligible
    step = VectorizedHamletEnv.step
    finalize = VectorizedPopulation._finalize_episode

    def scheduled(self: Any, values: Any, state: Any, masks: Any, eligible: Any) -> torch.Tensor:
        actions = select(self, values, state, masks, eligible).clone()
        ids = self.env.action_ids
        actions[0] = ids["WAIT"]
        # The casualty dies on the very tick the cap is reached, in the first episode only.
        actions[1] = ids["END_LANE"] if len(ticks) == CAP - 1 else ids["WAIT"]
        return actions

    def recorded(self: Any, actions: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        observations, rewards, dones, info = step(self, actions, *args, **kwargs)
        ticks.append(
            {
                "rewards": rewards.clone(),
                "dones": dones.clone(),
                "observations": observations.clone(),
                "masks": info["successor_action_masks"].clone(),
                "meters": {
                    name: self.vfs_registry.agent_state()[:, index].clone() for name, index in self.vfs_registry.agent_state_columns.items()
                },
                "components": {name: value.clone() for name, value in info["reward_components"].items()},
            }
        )
        return observations, rewards, dones, info

    def finalized(self: Any, agent_idx: int, reason: str) -> Any:
        completion = finalize(self, agent_idx, reason)
        if completion is not None:
            endings.append((completion.agent_idx, completion.reason, completion.survival_time))
        return completion

    monkeypatch.setattr(VectorizedPopulation, "_select_eligible", scheduled)
    monkeypatch.setattr(VectorizedHamletEnv, "step", recorded)
    monkeypatch.setattr(VectorizedPopulation, "_finalize_episode", finalized)
    with DemoRunner(
        config_dir=_pack(tmp_path, mode),
        db_path=tmp_path / "run.db",
        checkpoint_dir=tmp_path / "checkpoints",
        world_roster=WorldRosterDeclaration(WORLDS),
        level_name=LEVEL,
        max_episodes=2,
    ) as runner:
        runner.run()
        replay = runner.population.replay_buffer
        stage_info = [runner.curriculum.get_stage_info(lane) for lane in range(len(WORLDS))]

    # Both episodes ran exactly to the cap and ended there, each lane once, with its own reason.
    assert len(ticks) == 2 * CAP
    assert endings == [(1, "authored_terminal", CAP), (0, "cap", CAP), (0, "cap", CAP), (1, "cap", CAP)]

    cap_tick = ticks[CAP - 1]
    components = cap_tick["components"]
    # The declared drive, by hand: base 0.01 plus 0.5 * energy plus 0.5 * health. No engine bonus.
    declared = 0.01 + 0.5 * float(cap_tick["meters"]["energy"][0]) + 0.5 * float(cap_tick["meters"]["health"][0])
    assert float(components["extrinsic"][0]) == pytest.approx(declared, rel=1e-6, abs=1e-7)
    assert float(cap_tick["rewards"][0]) == pytest.approx(
        declared + sum(float(components[name][0]) for name in ("intrinsic", "shaping", "composition")), rel=1e-6, abs=1e-7
    )
    # ENV ends a world only for a declared terminal condition.
    assert cap_tick["dones"].tolist() == [False, True]
    assert cap_tick["masks"][0].any() and not ticks[2 * CAP - 1]["dones"].any()

    if isinstance(replay, SequentialReplayBuffer):
        # One stored episode per lane per batch episode: no sequence can span a cap into the lane's next episode.
        assert [len(episode["actions"]) for episode in replay.episodes] == [CAP] * 4
        survivor, casualty = next(
            (left, right)
            for left in replay.episodes
            for right in replay.episodes
            if torch.equal(left["next_observations"][-1].cpu(), cap_tick["observations"][0].cpu())
            and torch.equal(right["next_observations"][-1].cpu(), cap_tick["observations"][1].cpu())
        )
        assert not survivor["dones"].any()
        assert torch.equal(survivor["next_action_masks"][-1].cpu(), cap_tick["masks"][0].cpu())
        assert casualty["dones"].tolist() == [False] * (CAP - 1) + [True]
        assert sum(int(episode["dones"].sum()) for episode in replay.episodes) == 1
    else:
        # Rows are admitted in lane order each tick: the cap tick of the first episode is rows 8 and 9.
        assert len(replay) == 4 * CAP
        row = 2 * (CAP - 1)
        assert replay.dones[: 4 * CAP].bool().tolist() == [False] * (row + 1) + [True] + [False] * (2 * CAP)
        assert torch.equal(replay.next_observations[row].cpu(), cap_tick["observations"][0].cpu())
        assert torch.equal(replay.next_action_masks[row].cpu(), cap_tick["masks"][0].cpu())
        assert replay.next_action_masks[row].any()

    # A lane that reaches the cap is a full-survival outcome for the curriculum.
    for info in stage_info:
        assert info["completion_reason"] == "cap"
        assert info["survival_rate"] == 1.0
        assert info["success"] == 0.0


def test_a_budget_spent_on_the_cap_tick_still_ends_the_lanes_at_the_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    endings: list[tuple[int, str, int]] = []
    select = VectorizedPopulation._select_eligible
    finalize = VectorizedPopulation._finalize_episode

    def waiting(self: Any, values: Any, state: Any, masks: Any, eligible: Any) -> torch.Tensor:
        return torch.full_like(select(self, values, state, masks, eligible), self.env.action_ids["WAIT"])

    def finalized(self: Any, agent_idx: int, reason: str) -> Any:
        completion = finalize(self, agent_idx, reason)
        if completion is not None:
            endings.append((completion.agent_idx, completion.reason, completion.survival_time))
        return completion

    monkeypatch.setattr(VectorizedPopulation, "_select_eligible", waiting)
    monkeypatch.setattr(VectorizedPopulation, "_finalize_episode", finalized)
    with DemoRunner(
        config_dir=_pack(tmp_path, "flat"),
        db_path=tmp_path / "run.db",
        checkpoint_dir=tmp_path / "checkpoints",
        world_roster=WorldRosterDeclaration(WORLDS),
        level_name=LEVEL,
        max_episodes=2,
        max_environment_steps=len(WORLDS) * CAP,
    ) as runner:
        runner.run()
        assert runner.environment_step_budget_reached

    # The whole planned horizon was survived: a full-survival outcome, not an external truncation.
    assert endings == [(0, "cap", CAP), (1, "cap", CAP)]


def test_a_shutdown_requested_on_the_cap_tick_still_ends_the_lanes_at_the_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    endings: list[tuple[int, str, int]] = []
    selections: list[int] = []
    holder: dict[str, DemoRunner] = {}
    select = VectorizedPopulation._select_eligible
    finalize = VectorizedPopulation._finalize_episode

    def waiting(self: Any, values: Any, state: Any, masks: Any, eligible: Any) -> torch.Tensor:
        selections.append(len(selections))
        if len(selections) == CAP:
            holder["runner"].should_shutdown = True  # lands while the last planned step is being taken
        return torch.full_like(select(self, values, state, masks, eligible), self.env.action_ids["WAIT"])

    def finalized(self: Any, agent_idx: int, reason: str) -> Any:
        completion = finalize(self, agent_idx, reason)
        if completion is not None:
            endings.append((completion.agent_idx, completion.reason, completion.survival_time))
        return completion

    monkeypatch.setattr(VectorizedPopulation, "_select_eligible", waiting)
    monkeypatch.setattr(VectorizedPopulation, "_finalize_episode", finalized)
    with DemoRunner(
        config_dir=_pack(tmp_path, "flat"),
        db_path=tmp_path / "run.db",
        checkpoint_dir=tmp_path / "checkpoints",
        world_roster=WorldRosterDeclaration(WORLDS),
        level_name=LEVEL,
        max_episodes=3,
    ) as runner:
        holder["runner"] = runner
        runner.run()

    # The shutdown stopped the run after one episode, and that episode was survived in full.
    assert len(selections) == CAP
    assert endings == [(0, "cap", CAP), (1, "cap", CAP)]
