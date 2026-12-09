"""Pinning tests for hamlet-88acec4bb5 — dead agents stop transacting (WS-1 sibling 3b).

The INTERACT path builds its mask from the action-id range only
(``interact_mask = (actions == INTERACT) & substrate_mask``); nothing on it
consults ``env.dones``, so a dead agent is charged the interaction debit and
completes interactions on both the instant and multi-tick paths.  These tests
pin the fix: a dead agent is neither charged nor allowed to complete or
progress an interaction, while the tracking side-effects that fire on *intent*
keep their trigger condition (T4).

T3 drives ``_execute_actions`` directly rather than ``env.step`` on purpose:
passive depletion runs with an all-ones active mask, so through a full step a
dead agent's meters move by the passive tick regardless of this fix, and the
"dead delta == 0" assertion is exact only at the executor boundary.  The
debit, the recording, and the progress advance — the whole defect surface —
all live inside ``_execute_actions``.

Every meter assertion is a delta or an exclusion, never an absolute literal.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_affordances
from tests.test_townlet.regressions.fixtures.episode_lanes import include_end_lane_action
from townlet.universe.compiler import UniverseCompiler

PACK = Path("configs/default_curriculum")
LEVEL = "L1_full_observability"
L3_LEVEL = "L3_temporal_mechanics"


def _terminal_pack(target: Path) -> Path:
    shutil.copytree(PACK, target, ignore=shutil.ignore_patterns(".compiled"))
    include_end_lane_action(target, LEVEL, L3_LEVEL)
    return target


@pytest.fixture(scope="module")
def universe(tmp_path_factory):
    target = _terminal_pack(tmp_path_factory.mktemp("dead_agent_instant") / "pack")
    return UniverseCompiler().compile(target, primary_level=LEVEL, use_cache=False)


@pytest.fixture(scope="module")
def multi_tick_universe(tmp_path_factory):
    """L3 with SLEEP rewritten to a 3-tick multi-tick interaction (zero per-tick cost)."""
    target = _terminal_pack(tmp_path_factory.mktemp("dead_agent_multi_tick") / "pack")
    affordances = target / "levels" / L3_LEVEL / "affordances.yaml"
    document = yaml.safe_load(affordances.read_text())
    sleep = next(entry for entry in document["affordances"]["affordances"] if entry["name"] == "SLEEP")
    assert sleep["interaction_type"] == "instant", "SLEEP interaction fixture has drifted"
    sleep["interaction_type"] = "multi_tick"
    sleep["duration_ticks"] = 3
    sleep["costs"] = {}
    sleep["costs_per_tick"] = {"energy": 0.0}
    sleep["interactions"]["on_completion"] = sleep["interactions"]["on_start"]
    sleep["interactions"]["on_start"] = []
    affordances.write_text(yaml.safe_dump(document, sort_keys=False))
    return UniverseCompiler().compile(target, primary_level=L3_LEVEL, use_cache=False)


def _env_with_one_dead_agent(universe, *, level: str, affordance: str):
    env, step = start_vector_action_episode(universe, level=level, worlds=("live", "terminal"))
    walk_to_affordances(env, step, (affordance, affordance))
    step(torch.tensor([env.action_ids["WAIT"], env.action_ids["END_LANE"]]))
    assert env.dones.tolist() == [False, True]
    return env, step


def test_a_dead_agent_is_not_charged_the_interaction_cost(universe):
    env, _ = _env_with_one_dead_agent(universe, level=LEVEL, affordance="WORK")
    energy = env.meter_name_to_index["energy"]
    before = env.vfs_registry.agent_state()[:, energy].clone()
    env._action_executor._execute_actions(torch.full((2,), env.action_ids["INTERACT"], dtype=torch.long))
    after = env.vfs_registry.agent_state()[:, energy]
    assert after[0].item() < before[0].item(), "vacuity: live agent was not charged"
    assert after[1].item() == pytest.approx(before[1].item()), "dead agent was charged the interaction cost"


def test_a_dead_agent_does_not_complete_an_instant_interaction(universe):
    env, step = _env_with_one_dead_agent(universe, level=LEVEL, affordance="WORK")
    money = env.meter_name_to_index["money"]
    before = env.vfs_registry.agent_state()[1, money].item()
    info = step(torch.full((2,), env.action_ids["INTERACT"], dtype=torch.long)).info
    assert info["successful_interactions"].get(0) == "WORK", "vacuity: live agent did not interact"
    assert 1 not in info["successful_interactions"], "dead agent completed an interaction"
    assert env.vfs_registry.agent_state()[1, money].item() == pytest.approx(before), "dead agent was paid"
    assert env._action_executor.completed_slot.tolist() == [env.affordance_slots["WORK"], -1], "dead agent recorded a completion"


def test_a_dead_agent_makes_no_multi_tick_progress_and_pays_nothing(multi_tick_universe):
    env, _ = _env_with_one_dead_agent(multi_tick_universe, level=L3_LEVEL, affordance="SLEEP")
    energy = env.meter_name_to_index["energy"]
    before = env.vfs_registry.agent_state()[:, energy].clone()
    interact = torch.full((2,), env.action_ids["INTERACT"], dtype=torch.long)
    progress_after_first_tick = None
    for tick in range(3):
        recorded = env._action_executor._execute_actions(interact)
        assert 0 in recorded, f"vacuity: live agent not recorded at tick {tick}"
        assert 1 not in recorded, f"dead agent recorded an interaction at tick {tick}"
        if tick == 0:
            progress_after_first_tick = int(env.interaction_progress[0].item())
    assert progress_after_first_tick is not None and progress_after_first_tick >= 1, "vacuity: live agent made no multi-tick progress"
    delta_dead = env.vfs_registry.agent_state()[1, energy].item() - before[1].item()
    assert delta_dead == pytest.approx(0.0), "dead agent paid for a multi-tick interaction"
    assert env.interaction_progress[1].item() == 0, "dead agent made multi-tick progress"


def test_interact_intent_still_dispatches_interaction_handling_on_the_action_tick(universe, monkeypatch):
    env, step = _env_with_one_dead_agent(universe, level=LEVEL, affordance="WORK")
    handle = env._handle_interactions
    calls = []

    def record_handling(interact_mask):
        successes = handle(interact_mask)
        calls.append((env.global_tick, successes.copy()))
        return successes

    monkeypatch.setattr(env, "_handle_interactions", record_handling)
    wait = env.action_ids["WAIT"]
    interact = env.action_ids["INTERACT"]
    start_tick = env.global_tick

    info = step(torch.tensor([interact, wait], dtype=torch.long)).info
    assert info["successful_interactions"] == {0: "WORK"}
    assert env._action_executor.completed_slot.tolist() == [env.affordance_slots["WORK"], -1]
    assert calls == [(start_tick, {0: "WORK"})]

    info = step(torch.tensor([wait, interact], dtype=torch.long)).info
    assert info["successful_interactions"] == {}
    assert env._action_executor.completed_slot.tolist() == [-1, -1]
    assert calls == [(start_tick, {0: "WORK"}), (start_tick + 1, {})]

    step(torch.tensor([wait, wait], dtype=torch.long))
    assert calls == [(start_tick, {0: "WORK"}), (start_tick + 1, {})]
