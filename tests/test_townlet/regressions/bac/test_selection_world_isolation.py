"""S1 world-0 differential over epsilon-greedy selection on a real multi-world run.

Two runs differ only in world 0's action at one tick (it ends its lane early in
one of them). Worlds 1..N-1 must stay bitwise identical for as long as S1 can
promise it:

* with no optimizer update, for the whole run, across an episode boundary;
* with learning at epsilon 1, for the whole run, across an episode boundary: no
  selection reads the Q-network, and the reset's layout, spawn and initial-value
  draws are functions of world identity, not of the stream replay sampling advances;
* with learning at 0 < epsilon < 1, only until the first optimizer update that
  could sample world 0's divergent transition. The Q-network is one learner
  shared by every world, so from that update on greedy choices legitimately move.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import DemoRunner
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.population.vectorized import VectorizedPopulation

WORLDS = ("w0", "w1", "w2")
LEVEL = "L0_test"
DIVERGENCE_TICK = 3
EPISODE_CAP = 12
NEVER_LEARNS = 100000


def _pack(root: Path, *, epsilon: float, min_size: int, zoned: bool) -> Path:
    pack = root / "pack"
    shutil.copytree(Path("configs/test/episode_lanes"), pack, ignore=shutil.ignore_patterns(".compiled"))
    level_dir = pack / "levels" / LEVEL
    document = read_level_documents(level_dir)
    document["run"]["identity"]["worlds"] = len(WORLDS)
    document["curriculum"]["episode"]["time_limit"] = EPISODE_CAP
    document["learner"]["update"]["train_frequency"] = 1
    document["learner"]["behaviour"].update(start=epsilon, end=epsilon)
    document["learner"]["replay"].update(batch_size=4, min_size=min_size)
    write_level_documents(level_dir, document)
    if zoned:
        with edit(level_dir / "arena.yaml") as doc:
            arena = doc["arena"]
            arena["zones"] = {"home": {"box": [[0, 0], [3, 3]]}}
            arena["placement"]["affordances"]["EAT"] = {"type": "random", "zone": "home"}
            arena["placement"]["affordances"]["SLEEP"] = {"type": "fixed", "at": [0, 0]}
            arena["spawn"]["zone"] = "home"
    drive_path = level_dir / "drive.yaml"
    drive = yaml.safe_load(drive_path.read_text())
    drive["drive"]["intrinsic"]["scope"] = "per_world"
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
    return pack


def _run(
    root: Path, monkeypatch: pytest.MonkeyPatch, *, epsilon: float, min_size: int, end_world_0: bool, zoned: bool
) -> list[dict[str, Any]]:
    """Two batch episodes; world 0's action is forced, the others' are the selector's own."""
    pack = _pack(root, epsilon=epsilon, min_size=min_size, zoned=zoned)
    ticks: list[dict[str, Any]] = []
    pending: dict[str, Any] = {}
    select = VectorizedPopulation._select_eligible
    step = VectorizedHamletEnv.step

    def forced_select(self: Any, values: Any, state: Any, masks: Any, eligible: Any) -> torch.Tensor:
        actions = select(self, values, state, masks, eligible).clone()
        ids = self.env.action_ids
        # END_LANE is the lifecycle witness; only world 0 may take it, and only in one run.
        actions[actions == ids["END_LANE"]] = ids["WAIT"]
        actions[0] = ids["END_LANE"] if end_world_0 and len(ticks) == DIVERGENCE_TICK else ids["WAIT"]
        pending["optimizer_updates"] = self.clock_ledger.optimizer_updates
        return actions

    def recorded_step(self: Any, actions: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        observations, rewards, dones, info = step(self, actions, *args, **kwargs)
        ticks.append(
            {
                "optimizer_updates": pending["optimizer_updates"],
                "active": info["active_on_entry"].clone(),
                "actions": actions.clone(),
                "rewards": rewards.clone(),
                "dones": dones.clone(),
                "observations": observations.clone(),
                "meters": self.vfs_registry.agent_state().clone(),
                "positions": self.positions.clone(),
                "layout": self.affordance_positions.clone(),
            }
        )
        return observations, rewards, dones, info

    monkeypatch.setattr(VectorizedPopulation, "_select_eligible", forced_select)
    monkeypatch.setattr(VectorizedHamletEnv, "step", recorded_step)
    with DemoRunner(
        config_dir=pack,
        db_path=root / "run.db",
        checkpoint_dir=root / "checkpoints",
        world_roster=WorldRosterDeclaration(WORLDS),
        level_name=LEVEL,
        max_episodes=2,
    ) as runner:
        runner.run()
    monkeypatch.undo()
    return ticks


@pytest.mark.parametrize(
    ("epsilon", "min_size", "guarantee", "zoned"),
    # Replay admits three rows a tick while world 0 lives: 24 defers the first update past the divergence.
    [
        pytest.param(0.5, NEVER_LEARNS, "run", False, id="no-learning"),
        pytest.param(1.0, 4, "run", False, id="learning-epsilon-1-across-reset"),
        pytest.param(0.5, NEVER_LEARNS, "run", True, id="zoned-mixed-across-reset"),
        pytest.param(0.5, 24, "until-update", False, id="learning-shared-q-prefix"),
    ],
)
def test_world_0_action_leaves_other_worlds_bitwise_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, epsilon: float, min_size: int, guarantee: str, zoned: bool
) -> None:
    base = _run(tmp_path / "base", monkeypatch, epsilon=epsilon, min_size=min_size, end_world_0=False, zoned=zoned)
    changed = _run(tmp_path / "changed", monkeypatch, epsilon=epsilon, min_size=min_size, end_world_0=True, zoned=zoned)

    # The differential is real: world 0 ended early in one run only, the others played on.
    assert bool(changed[DIVERGENCE_TICK]["dones"][0]) and not bool(base[DIVERGENCE_TICK]["dones"][0])
    assert not bool(changed[DIVERGENCE_TICK + 1]["active"][0]) and bool(base[DIVERGENCE_TICK + 1]["active"][0])
    assert bool(changed[DIVERGENCE_TICK + 1]["active"][1:].all())
    assert len(base) == len(changed) > EPISODE_CAP
    clean_updates = base[DIVERGENCE_TICK]["optimizer_updates"]
    if min_size == NEVER_LEARNS:
        assert base[-1]["optimizer_updates"] == 0
    else:
        assert base[EPISODE_CAP - 1]["optimizer_updates"] > clean_updates

    if guarantee == "run":
        ticks = len(base)
    else:
        # World 0's divergent transition reaches replay at the divergence tick, so a
        # selection is shared-learner-free while neither run has updated since then.
        ticks = next(
            tick
            for tick in range(DIVERGENCE_TICK + 1, len(base))
            if {base[tick]["optimizer_updates"], changed[tick]["optimizer_updates"]} != {clean_updates}
        )
        assert DIVERGENCE_TICK + 2 < ticks < EPISODE_CAP
    for tick in range(ticks):
        for key in ("actions", "rewards", "dones", "observations", "meters", "positions", "layout"):
            assert torch.equal(base[tick][key][1:], changed[tick][key][1:]), f"worlds 1..N-1 diverged in {key} at tick {tick}"
