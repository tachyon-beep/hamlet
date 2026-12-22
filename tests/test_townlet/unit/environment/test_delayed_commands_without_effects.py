"""A ``delay`` runs whether or not the pack defines an effect.

The scheduler of delayed blocks and its runner belong to the environment. In a pack that
defines no effect, a custom action's, an affordance's and an item's commands can delay a
block; it runs at its due tick, repeats under one seed, never moves another world, and is
discarded at the episode boundary (a checkpoint is taken only at a completed boundary, so
pending work never crosses one).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.execution_limits import declare_no_effects
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, step_named_actions
from townlet.universe.behavior_check import check
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

CONFIGS = Path(__file__).resolve().parents[4] / "configs"
SOURCE = CONFIGS / "test" / "token_transfer_a"
LEVEL = "L0_transfer"
LATE = ("later", "rested", "scratch")


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text())


def _dump(path: Path, payload: Any) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _variable(variable_id: str) -> dict:
    return {
        "id": variable_id,
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": 0.0,
    }


def _delayed(target: str, ticks: int) -> list[dict]:
    """A block ``ticks`` ahead that counts one and adds one draw, so its run is visible and seeded."""
    return [
        {
            "delay": str(ticks),
            "do": [
                {"sample": "uniform", "params": {"min": 0.0, "max": 1.0}, "store_in": "scratch"},
                {"modify": target, "value": f"{target} + 1.0 + scratch"},
            ],
        }
    ]


def _temporal(pack: Path) -> None:
    stratum = _yaml(pack / "stratum.yaml")
    stratum["stratum"]["temporal_support"] = "enabled"
    _dump(pack / "stratum.yaml", stratum)


@pytest.fixture(scope="module")
def pack(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``token_transfer_a`` (no effect defined, temporal support, two worlds): ``LATER``
    delays a block two ticks and ``BED`` one tick; every agent spawns on ``BED``."""
    pack = tmp_path_factory.mktemp("delays") / "pack"
    shutil.copytree(SOURCE, pack, ignore=shutil.ignore_patterns(".compiled"))
    assert _yaml(pack / "effects.yaml")["effects"]["effect_definitions"] == []
    _temporal(pack)
    variables = _yaml(pack / "groups.yaml")
    agent_members(variables).extend(_variable(name) for name in LATE)
    _dump(pack / "groups.yaml", variables)
    actions = _yaml(pack / "actions.yaml")
    actions["actions"]["custom_actions"].append(
        {"name": "LATER", "when": "true", "description": "Delay", "writes": [], "source_affordance": None, "commands": _delayed("later", 2)}
    )
    _dump(pack / "actions.yaml", actions)
    level = pack / "levels" / LEVEL
    level_doc = _yaml(level / "level.yaml")
    level_doc["level"]["enabled_actions"] = {"custom": ["WAIT", "LATER"]}
    _dump(level / "level.yaml", level_doc)
    affordances = _yaml(level / "affordances.yaml")
    bed = next(entry for entry in affordances["affordances"]["affordances"] if entry["name"] == "BED")
    bed["interactions"]["on_start"] = _delayed("rested", 1)
    _dump(level / "affordances.yaml", affordances)
    arena = _yaml(level / "arena.yaml")
    arena["arena"]["spawn"] = {"type": "fixed", "at": arena["arena"]["placement"]["affordances"]["BED"]["at"]}
    _dump(level / "arena.yaml", arena)
    run = _yaml(level / "run.yaml")
    run["run"]["identity"]["worlds"] = 2
    _dump(level / "run.yaml", run)
    return pack


@pytest.fixture(scope="module")
def universe(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def test_check_replays_pending_expressions_with_draw_sites(pack: Path, tmp_path: Path) -> None:
    variant = shutil.copytree(pack, tmp_path / "delayed", ignore=shutil.ignore_patterns(".compiled"))
    path = variant / "actions.yaml"
    actions = _yaml(path)
    later = next(action for action in actions["actions"]["custom_actions"] if action["name"] == "LATER")
    later["commands"][0]["do"][-1]["value"] = "later + 1.0 + uniform()"
    _dump(path, actions)
    compiled = UniverseCompiler().compile(variant, write_cache=False)
    assert check(compiled, level_name=LEVEL, ticks=2, seed=14).sampled_ticks == 2


def _run(universe: CompiledUniverse, plan: list[tuple[str, ...]]) -> list[dict[str, torch.Tensor]]:
    """Step ``plan`` (one action per world per tick); the delayed variables and observations after every step."""
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=tuple(f"late-{i}" for i in range(len(plan[0]))))
    assert env.effect_manager.catalog.effects == {}
    trace = []
    for names in plan:
        result = step(torch.tensor([env.action_ids[name] for name in names], dtype=torch.long))
        row = {name: env.vfs_registry.get(name, reader="engine").clone() for name in LATE}
        row["obs"] = result.observations.clone()
        trace.append(row)
    return trace


def test_a_delay_runs_at_its_due_tick_without_effects(universe: CompiledUniverse) -> None:
    """World 0 delays from ``LATER`` (two ticks), world 1 from ``BED`` (one tick)."""
    trace = _run(universe, [("LATER", "INTERACT"), ("WAIT", "WAIT"), ("WAIT", "WAIT"), ("WAIT", "WAIT")])
    counts = [(int(row["later"][0]), int(row["rested"][1])) for row in trace]
    assert counts[0] == (0, 0)
    assert counts[-1] == (1, 1)
    assert counts.index((1, 1)) <= 2
    assert int(trace[-1]["later"][1]) == 0 and int(trace[-1]["rested"][0]) == 0


def test_the_same_seed_runs_the_same_delayed_trace(universe: CompiledUniverse) -> None:
    plan = [("LATER", "INTERACT"), ("INTERACT", "LATER"), ("WAIT", "WAIT"), ("WAIT", "WAIT")]
    first, second = _run(universe, plan), _run(universe, plan)
    for tick, (a, b) in enumerate(zip(first, second, strict=True)):
        for key in a:
            assert torch.equal(a[key], b[key]), (tick, key)


def test_unrelated_delayed_job_does_not_advance_the_retained_site(tmp_path, pack, universe):
    edited = shutil.copytree(pack, tmp_path / "edited", ignore=shutil.ignore_patterns(".compiled"))
    actions = _yaml(edited / "actions.yaml")
    later = next(action for action in actions["actions"]["custom_actions"] if action["name"] == "LATER")
    later["commands"].insert(0, {"delay": "2", "do": [{"let": "unused", "value": "uniform()"}]})
    _dump(edited / "actions.yaml", actions)
    candidate = UniverseCompiler().compile(edited, use_cache=False)
    plan = [("LATER", "INTERACT"), ("LATER", "WAIT"), ("WAIT", "WAIT"), ("WAIT", "WAIT")]
    reference = _run(universe, plan)
    measured = _run(candidate, plan)
    for tick, (initial, changed) in enumerate(zip(reference, measured, strict=True)):
        for name in LATE:
            assert torch.equal(initial[name], changed[name]), (tick, name)
    assert measured[1]["later"][0].item() == 0 and measured[2]["later"][0].item() > 1
    assert measured[2]["scratch"][0].item() != measured[3]["scratch"][0].item()


def test_world0s_delays_leave_every_other_world_bitwise_equal(universe: CompiledUniverse) -> None:
    """Worlds 1 and 2 delay on every tick; only world 0's actions differ between the runs."""
    others = [("LATER", "INTERACT"), ("INTERACT", "LATER"), ("LATER", "LATER"), ("INTERACT", "INTERACT"), ("WAIT", "WAIT")]
    quiet = _run(universe, [("WAIT", *pair) for pair in others])
    loud = _run(universe, [(world0, *pair) for world0, pair in zip(("LATER", "INTERACT", "LATER", "WAIT", "WAIT"), others, strict=True)])
    assert not torch.equal(quiet[-1]["later"][0], loud[-1]["later"][0])
    for tick, (a, b) in enumerate(zip(quiet, loud, strict=True)):
        for key in a:
            assert torch.equal(a[key][1:], b[key][1:]), (tick, key)


def test_a_delay_pending_at_the_episode_boundary_is_discarded(pack: Path) -> None:
    """A block scheduled in the episode's last tick and due in the next episode never runs:
    the next episode starts with no pending work, whether or not the run is restored from
    the boundary's checkpoint."""
    worlds = ("edge-0", "edge-1")
    source = build_authored_parent(pack, worlds, level_name=LEVEL)
    source.enter()
    assert source.env.effect_manager.catalog.effects == {}
    step_named_actions(source, ("LATER", "INTERACT"))
    assert source.env.delayed_commands.scheduler.pending
    source.complete()
    transport = source.completed_transport()

    def next_episode(parent) -> list[tuple[float, float]]:
        parent.enter(batch=1)
        assert not parent.env.delayed_commands.scheduler.pending
        rows = []
        for _ in range(4):
            step_named_actions(parent, ("WAIT", "WAIT"))
            rows.append(
                (
                    float(parent.env.vfs_registry.get("later", reader="engine")[0]),
                    float(parent.env.vfs_registry.get("rested", reader="engine")[1]),
                )
            )
        return rows

    uninterrupted = next_episode(source)
    target = build_authored_parent(pack, worlds, level_name=LEVEL)
    target.restore_completed(transport)
    assert next_episode(target) == uninterrupted == [(0.0, 0.0)] * 4


def test_an_item_command_delays_without_effects(tmp_path: Path) -> None:
    """``items_smoke`` without its effects: a coin dropped on the actor and picked
    up delays a block from its ``take``, which runs a tick later in that world only."""
    pack = tmp_path / "items"
    shutil.copytree(CONFIGS / "test" / "items_smoke", pack, ignore=shutil.ignore_patterns(".compiled"))
    declare_no_effects(pack)
    _temporal(pack)
    variables = _yaml(pack / "groups.yaml")
    agent_members(variables).extend(_variable(name) for name in ("scratch", "found"))
    _dump(pack / "groups.yaml", variables)
    items = _yaml(pack / "items.yaml")
    coin = next(entry for entry in items["items"]["item_types"] if entry["id"] == "coin")
    coin["programs"]["take"] += _delayed("found", 1)
    _dump(pack / "items.yaml", items)
    actions = _yaml(pack / "actions.yaml")
    actions["actions"]["custom_actions"].append(
        {
            "name": "DROP_COIN",
            "when": "true",
            "description": "Drop a coin here",
            "writes": [],
            "source_affordance": None,
            "commands": [{"spawn_item": "coin", "position": "target", "quantity": 1, "do": []}],
        }
    )
    _dump(pack / "actions.yaml", actions)
    level = "L0_smoke"
    appearance = _yaml(pack / "levels" / level / "items.yaml")
    for entry in appearance["items_appearance"]["items"]:
        entry["spawn_count"] = 0  # the only item on the floor is the dropped coin
    _dump(pack / "levels" / level / "items.yaml", appearance)
    level_doc = _yaml(pack / "levels" / level / "level.yaml")
    level_doc["level"]["enabled_actions"] = {"custom": ["WAIT", "DROP_COIN"]}
    _dump(pack / "levels" / level / "level.yaml", level_doc)
    universe = UniverseCompiler().compile(pack, use_cache=False)
    env, step = start_vector_action_episode(universe, level=level, worlds=("coin-0", "coin-1"))
    assert env.effect_manager.catalog.effects == {}
    found = []
    for names in (("DROP_COIN", "WAIT"), ("GET", "WAIT"), ("WAIT", "WAIT"), ("WAIT", "WAIT")):
        step(torch.tensor([env.action_ids[name] for name in names], dtype=torch.long))
        found.append([int(value) for value in env.vfs_registry.get("found", reader="engine").tolist()])
    assert found[1] == [0, 0]
    assert found[-1] == [1, 0]
