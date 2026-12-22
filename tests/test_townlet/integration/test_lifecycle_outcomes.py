"""Appearance rules, effect counters and interrupted work agree when one pack uses them together.

World ``worker`` drops two attempts at a three-tick job and finishes the third. Its timer effect
creates a coin that departs at once, which starts the coin rule's replacement clock. World ``idler``
leaves the same rule's divisor at zero and never gives the rule anything to replace.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers.command_pack import (
    LEVEL,
    compile_pack,
    edit_yaml,
    effect,
    member,
    modify,
    shorten_run,
    spawn,
    write_command_pack,
)
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.demo.runner import DemoRunner
from townlet.environment.interaction import interaction_record
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.population.vectorized import VectorizedPopulation
from townlet.universe.compiled import CompiledUniverse

JOB = "energy_station"
WORK, WAIT = "INTERACT", "WAIT"
PLANS = {
    "worker": (WORK, WORK, "START", WORK, WORK, WAIT, WORK, WORK, WORK, WAIT, WAIT, WAIT),
    "idler": ("BREAK", WORK, WORK, WORK, WAIT, WORK, WAIT, WAIT, WAIT, WAIT, WAIT, WAIT),
}
TICKS = len(PLANS["worker"])
#: (effort ticks, interruptions, completions) over the plan.
TOTALS = {"worker": (7, 2, 1), "idler": (4, 1, 1)}
MEMBERS = [member("divisor", 1.0), member("wages"), member("aged", 0, type="int")]


def _pack(root: Path) -> Path:
    flash = {"spawn_item": "coin", "position": "target", "quantity": 1, "do": [{"remove_item": "item"}]}
    timer = effect(
        "timer",
        duration=4,
        on_tick=[modify("aged", "elapsed_ticks"), {"if": "elapsed_ticks == 1", "then": [flash], "else": []}],
    )
    pack = write_command_pack(root, {"START": [spawn("timer")], "BREAK": [modify("divisor", "0.0")]}, members=MEMBERS, effects=[timer])
    level = pack / "levels" / LEVEL

    def rules(document: Any) -> None:
        shared = {"placement": {"mode": "random"}, "when": None}
        document["items_appearance"]["items"] = [
            {"item_type": "apple", "spawn_count": 2, "schedule": {"type": "periodic", "period": 2}, "max_total": 5, **shared},
            {
                "item_type": "medkit",
                "spawn_count": 1,
                "schedule": {"type": "normal", "mean": 2.0, "std_dev": 1.0},
                "max_total": None,
                **shared,
            },
            {
                "item_type": "coin",
                "spawn_count": 0,
                "schedule": {"type": "poisson", "rate": 0.7},
                "max_total": None,
                **shared,
                "when": "1.0 / divisor > 0.5",
            },
        ]

    def catalog(document: Any) -> None:
        durations = {"apple": 1, "medkit": 2}
        for item in document["items"]["item_types"]:
            item.update(duration=durations.get(item["id"]), cooldown=None)

    def job(document: Any) -> None:
        (offer,) = document["affordances"]["affordances"]
        offer.update(
            interaction_type="multi_tick",
            duration_ticks=3,
            interactions={"on_start": [], "per_tick": [], "on_completion": [modify("wages", "wages + 1.0")]},
        )

    wage = {"id": "wage", "kind": "step", "eligibility": "live", "weight": "1.0", "when": f'completed("{JOB}")', "value": "5.0"}
    edit_yaml(level / "items.yaml", rules)
    edit_yaml(pack / "items.yaml", catalog)
    edit_yaml(level / "affordances.yaml", job)
    edit_yaml(level / "drive.yaml", lambda document: document["drive"]["extrinsic"].append(wage))
    edit_yaml(level / "arena.yaml", lambda document: document["arena"].update(spawn={"type": "fixed", "at": [1, 1]}))
    return pack


def _world(env: VectorizedHamletEnv, lane: int) -> dict[str, Any]:
    """Everything one world owns that these rules move, free of its row in the batch."""
    manager, worlds = env.item_manager, len(env.world_ids)
    state = manager.worlds[lane]
    return {
        "items": [(i.item_type, i.position, i.spawn_tick, i.instance_id // worlds) for i in manager.items_in_world(lane)],
        "timers": dict(state.respawn_timers),
        "successes": dict(state.rule_spawn_counts),
        "stream": manager.world_rngs[lane].get_state().tolist(),
        "effects": [(e.effect_id, e.elapsed_ticks, e.duration_remaining) for e in env.effect_manager.effects_in_world(lane)],
        "members": [env.vfs_registry.get(row["id"], reader="engine")[lane].item() for row in MEMBERS],
        "progress": env.interaction_progress[lane].item(),
    }


def _play(universe: CompiledUniverse, *worlds: str) -> dict[str, list[dict[str, Any]]]:
    """Each world's history under its own plan."""
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=worlds)
    history: dict[str, list[dict[str, Any]]] = {name: [] for name in worlds}
    for tick in range(TICKS):
        result = step(torch.tensor([env.action_ids[PLANS[name][tick]] for name in worlds]))
        for lane, name in enumerate(worlds):
            history[name].append(
                {
                    **_world(env, lane),
                    "observation": result.observations[lane].tolist(),
                    "reward": result.rewards[lane].item(),
                    "interaction": interaction_record(result.info["interaction"], lane),
                }
            )
    return history


def _count(facts: list[dict[str, Any]]) -> tuple[int, int, int]:
    return (
        sum(fact["resolved"] == JOB for fact in facts),
        sum(fact["interrupted"] == JOB for fact in facts),
        sum(fact["completed"] for fact in facts),
    )


@pytest.mark.parametrize("name", PLANS)
def test_a_world_plays_the_same_alone_reordered_and_reloaded(tmp_path: Path, name: str) -> None:
    fresh = compile_pack(_pack(tmp_path))
    fresh.save_to_cache(tmp_path / "saved.msgpack")
    loaded = CompiledUniverse.load_from_cache(tmp_path / "saved.msgpack")
    alone = _play(fresh, name)[name]
    for universe in (fresh, loaded):
        for lanes in (("worker", "idler"), ("idler", "worker")):
            beside = _play(universe, *lanes)[name]
            assert [tick for tick in range(TICKS) if beside[tick] != alone[tick]] == []

    # The run must exercise what it compares.
    assert _count([tick["interaction"] for tick in alone]) == TOTALS[name]
    assert [tick["reward"] >= 5.0 for tick in alone].count(True) == 1
    # Five apples in all: two at the start, then one per request until the rule is spent.
    assert alone[-1]["successes"]["rule_0_apple"] == 5 and "apple" not in alone[-1]["timers"]
    assert alone[-1]["successes"]["rule_1_medkit"] > 1
    replaced = alone[-1]["successes"]["rule_2_coin"]
    if name == "worker":
        assert [tick["members"][2] for tick in alone[2:6]] == [0, 1, 2, 3] and replaced > 0
    else:
        assert alone[-1]["members"][0] == 0.0 and replaced == 0


def test_a_resumed_run_makes_the_same_choices_and_payments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second episode follows the plans whether or not the run stopped and resumed at the save before it."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    plans = tuple(PLANS.values())
    seen: list[dict[str, Any]] = []
    step = VectorizedPopulation.step_population

    def choose(population, values, state, masks, eligible):
        env = population.env
        assert all(bool(masks[lane, env.action_ids[plan[env.global_tick]]]) for lane, plan in enumerate(plans))
        return torch.tensor([env.action_ids[plan[env.global_tick]] for plan in plans], device=values.device)

    def observe(population, env):
        result = step(population, env)
        seen.append(
            {
                "values": torch.stack([torch.as_tensor(row) for row in result.info["q_values"]]).tolist(),
                "rewards": result.rewards.tolist(),
                "observations": result.observations.tolist(),
                "interactions": [interaction_record(result.info["interaction"], lane) for lane in range(len(plans))],
                "worlds": [_world(env, lane) for lane in range(len(plans))],
            }
        )
        return result

    monkeypatch.setattr(VectorizedPopulation, "_select_eligible", choose)
    monkeypatch.setattr(VectorizedPopulation, "step_population", observe)

    def train(pack: Path, episodes: int) -> tuple[list[dict[str, Any]], tuple[Any, ...], dict[str, torch.Tensor]]:
        seen.clear()
        with DemoRunner(pack, pack.parent / "metrics.db", pack.parent / "models", level_name=LEVEL, max_episodes=episodes) as runner:
            runner.run()
            weights = {name: value.clone() for name, value in runner.population.q_network.state_dict().items()}
            return seen.copy(), runner._last_offer_counts, weights

    def pack(name: str) -> Path:
        written = _pack(tmp_path / name)
        shorten_run(written, worlds=len(plans), time_limit=TICKS)
        return written

    whole, whole_counts, whole_weights = train(pack("whole"), 2)
    split = pack("split")
    first, _, first_weights = train(split, 1)
    second, counts, weights = train(split, 2)
    assert len(first) == len(second) == TICKS
    assert [tick for tick, (left, right) in enumerate(zip(whole, first + second, strict=True)) if left != right] == []
    assert [offers[JOB] for offers in counts] == list(TOTALS.values()) and counts == whole_counts
    assert Counter(reward >= 5.0 for tick in second for reward in tick["rewards"])[True] == len(plans)
    assert all(torch.equal(value, weights[name]) for name, value in whole_weights.items())
    assert any(not torch.equal(value, weights[name]) for name, value in first_weights.items())
