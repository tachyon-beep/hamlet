"""A phase commit holds only the rows its writes fired in to a meter's bounds (S1).

When a phase writes a meter, the committed meter is clamped to its declared bounds. The
clamp used to run over the whole column whenever the write fired in *any* world, so a world
that did not write was clamped too. That changes its state whenever its meter is out of
bounds at the commit. Every engine step now commits its own worlds (an item list, an
interaction, the effects tick), so no shipped writer leaves a meter out of bounds there; the
test injects one: world 1 uses an apple, and its energy is set to ``1.3`` after the item list
has run and committed. If world 0 writes energy in the same tick, a whole-column clamp holds
world 1's ``1.3`` at ``1.0`` before passive depletion (ending at ``0.99``); if world 0 waits,
it depletes to ``1.29`` and ends at ``1.0``.

The world-0 differential: two runs that differ only in world 0's actions leave worlds
1..N-1 bitwise identical. ``PING`` covers the action-write commit and ``FLAG`` (arming a
transition rule for its own world) the rule commit.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import append_rules
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_positions
from townlet.determinism import seed_all
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

ITEMS_SMOKE = Path(__file__).resolve().parents[4] / "configs" / "test" / "items_smoke"
LEVEL = "L0_smoke"
N = 4
USER = 1  # the world that pushes its energy over the bound with an apple


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text())


def _dump(path: Path, payload: Any) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _action_write(variable_id: str, expression: str, phase: str) -> dict[str, Any]:
    return {
        "variable_id": variable_id,
        "expression": expression,
        "condition": None,
        "composition": "overwrite",
        "phase": phase,
        "priority": 0,
        "clamp": None,
        "telemetry_label": variable_id,
    }


@pytest.fixture(scope="module")
def universe(tmp_path_factory: pytest.TempPathFactory) -> CompiledUniverse:
    """items_smoke plus ``PING`` (an action write ``energy := energy``) and ``FLAG``
    (sets its world's ``flag``, which arms a rule ``energy := energy`` in that world)."""
    pack = tmp_path_factory.mktemp("commit_clamp") / "pack"
    shutil.copytree(ITEMS_SMOKE, pack, ignore=shutil.ignore_patterns(".compiled"))
    actions = _yaml(pack / "actions.yaml")
    actions["actions"]["custom_actions"] += [
        {
            "name": "PING",
            "when": "true",
            "description": "Rewrite its own energy unchanged",
            "writes": [_action_write("energy", "energy", "after_interactions")],
            "source_affordance": None,
            "commands": [],
        },
        {
            "name": "FLAG",
            "when": "true",
            "description": "Arm the energy rule in its own world",
            "writes": [_action_write("flag", "1.0", "after_movement")],
            "source_affordance": None,
            "commands": [],
        },
    ]
    _dump(pack / "actions.yaml", actions)
    variables = _yaml(pack / "groups.yaml")
    agent_members(variables).append(
        {
            "id": "flag",
            "type": "scalar",
            "lifetime": "episode",
            "expression": None,
            "readable_by": ["engine", "agent"],
            "writable_by": ["engine"],
            "exposed_to": [],
            "bounds": None,
            "initial_value": 0.0,
        }
    )
    _dump(pack / "groups.yaml", variables)
    rule_write = {"variable_id": "energy", "expression": "energy", "composition": "overwrite", "condition": None}
    rule_write.update({"clamp": None, "phase": None, "priority": None, "telemetry_label": None})
    # PING's write and this rule both store energy in after_interactions: each authors a
    # priority, or the pair refuses as order-dependent.
    rule = {"id": "flagged_energy", "phase": "after_interactions", "condition": "flag > 0.5", "priority": 0, "writes": [rule_write]}
    append_rules(pack, [rule])
    level_doc = _yaml(pack / "levels" / LEVEL / "level.yaml")
    level_doc["level"]["enabled_actions"] = {"custom": ["WAIT", "PING", "FLAG"]}
    _dump(pack / "levels" / LEVEL / "level.yaml", level_doc)
    return UniverseCompiler().compile(pack, use_cache=False)


def _snapshot(env, world: int, obs: torch.Tensor, rewards: torch.Tensor) -> dict[str, Any]:
    return {
        "obs": obs[world].clone(),
        "reward": rewards[world].clone(),
        "meters": env.vfs_registry.agent_state()[world].clone(),
        "done": bool(env.dones[world]),
        "position": env.positions[world].clone(),
        "registry": {
            name: env.vfs_registry.get(name, reader="engine")[world].clone()
            for name in env.vfs_registry.variables
            if env.vfs_registry.get(name, reader="engine").dim() > 0
        },
        "items": sorted((item.item_type, tuple(item.position)) for item in env.item_manager.items_in_world(world)),
        "held": env.item_manager.collections.slots("bag", owner_group=None)[world],
    }


def _run(universe: CompiledUniverse, world0_action: str) -> tuple[list[list[dict[str, Any]]], float]:
    """World ``USER`` walks onto an apple, takes it and uses it; world 0 plays ``world0_action``
    throughout. Returns every world's snapshot per step and ``USER``'s energy before the use."""
    seed_all(7)
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=tuple(f"clamp-world-{i}" for i in range(N)))
    apple = next(item for item in env.item_manager.worlds[USER].active.values() if item.item_type == "apple")
    targets = env.positions.clone()
    targets[USER] = torch.tensor(apple.position)
    walk_to_positions(env, step, targets)

    ids = env.action_ids
    energy = env.vfs_registry.agent_state_columns["energy"]
    script = ["GET", "USE_SLOT_0", "WAIT", "WAIT", "WAIT"]
    trace: list[list[dict[str, Any]]] = []
    overshoot = float("nan")
    execute = env._action_executor.move
    injecting = [False]

    def move_then_overshoot(actions: torch.Tensor, selections: tuple) -> None:
        execute(actions, selections)
        if injecting[0]:
            env.vfs_registry.agent_state()[USER, energy] = 1.3

    for tick, user_action in enumerate(script):
        actions = torch.full((N,), ids["WAIT"], dtype=torch.long)
        actions[0] = ids[world0_action]
        actions[USER] = ids[user_action]
        assert bool(env.get_action_masks()[torch.arange(N), actions].all()), (tick, actions)
        injecting[0] = user_action == "USE_SLOT_0"
        if injecting[0]:
            assert env.item_manager.collections.contains(USER, "bag", apple, owner=None)
        with patch.object(env._action_executor, "move", move_then_overshoot):
            result = step(actions)
        if injecting[0]:
            overshoot = 1.3
        trace.append([_snapshot(env, world, result.observations, result.rewards) for world in range(N)])
    return trace, overshoot


def _assert_equal(a: Any, b: Any, where: str) -> None:
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape, where
        same = torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))  # bit for bit
        assert same, f"{where}: {a.reshape(-1)[(a != b).reshape(-1)].tolist()} against {b.reshape(-1)[(a != b).reshape(-1)].tolist()}"
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for key in a:
            _assert_equal(a[key], b[key], f"{where}.{key}")
    else:
        assert a == b, where


@pytest.mark.parametrize("writer", ["PING", "FLAG"])
def test_world0s_meter_write_never_clamps_another_worlds_row(universe: CompiledUniverse, writer: str) -> None:
    quiet, overshoot = _run(universe, "WAIT")
    loud, _ = _run(universe, writer)

    # The trigger was reached: world USER's energy stood over its bound when the phases ran.
    assert overshoot > 1.0 + 0.01
    for step, (a, b) in enumerate(zip(quiet, loud, strict=True)):
        for world in range(1, N):
            _assert_equal(a[world], b[world], f"step {step} world {world}")
    # World 0 did write: its rule or action ran there and changed nothing else.
    if writer == "FLAG":
        assert float(loud[-1][0]["registry"]["flag"]) == 1.0
    # The writing world's own row is still held at its commit (see test_compiled_reference_edge_cases.py).
