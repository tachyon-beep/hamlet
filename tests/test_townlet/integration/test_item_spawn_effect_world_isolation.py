"""An item interaction spawns an agent effect on the acting agent, in its own world only (S1).

`target: "target"` is the acting agent in an item interaction. With three worlds and world 1
using its apple, the effect lands on world 1's agent; worlds 0 and 2 end bitwise identical to a
run where world 1 never used the apple (the world-0-style differential, on world 1). The wrong
spelling, `target: "self"`, refuses at compile: tests/test_townlet/unit/universe/test_command_entity_bindings.py.
"""

from __future__ import annotations

import shutil

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_positions
from townlet.universe.compiler import UniverseCompiler

LEVEL = "L0_smoke"
WORLDS = ("a", "b", "c")
USER = 1


@pytest.fixture(scope="module")
def universe(tmp_path_factory):
    pack = tmp_path_factory.mktemp("item-spawn-isolation") / "pack"
    shutil.copytree("configs/test/items_smoke", pack, ignore=shutil.ignore_patterns(".compiled"))
    effects = pack / "effects.yaml"
    payload = yaml.safe_load(effects.read_text())
    payload["effects"]["effect_definitions"].append(
        {
            "id": "food_poisoning",
            "scope": "agent",
            "duration": 5,
            "reapply_policy": "renew",
            "observable": True,
            "subject_disclosure": None,
            "on_spawn": [],
            "on_tick": [{"modify": "health", "value": "health - 0.01"}],
            "on_despawn": [],
            "on_interrupt": [],
        }
    )
    payload["effects"]["max_active_effects"]["agent"] = 4
    effects.write_text(yaml.safe_dump(payload, sort_keys=False))
    items = pack / "items.yaml"
    payload = yaml.safe_load(items.read_text())
    apple = next(item for item in payload["items"]["item_types"] if item["id"] == "apple")
    apple["programs"]["use"].append({"spawn_effect": "food_poisoning", "target": "target", "intensity": 1.0})
    items.write_text(yaml.safe_dump(payload, sort_keys=False))
    return UniverseCompiler().compile(pack, use_cache=False)


def _run(universe, *, use: bool):
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=WORLDS)
    apple = next(item for item in env.item_manager.worlds[USER].active.values() if item.item_type == "apple")
    targets = env.positions.clone()
    targets[USER] = torch.tensor(apple.position)
    walk_to_positions(env, step, targets)

    def act(name: str) -> torch.Tensor:
        actions = torch.full((len(WORLDS),), env.action_ids["WAIT"])
        actions[USER] = env.action_ids[name]
        return actions

    step(act("GET"))
    step(act("USE_SLOT_0" if use else "WAIT"))
    observations = [step(act("WAIT")).observations for _ in range(3)]
    return env, apple, torch.stack(observations)


def test_spawned_effect_lands_on_the_acting_agent_in_its_world_only(universe):
    env, apple, _ = _run(universe, use=True)

    assert apple.vfs_index != USER  # the item's arena row is not the agent's row: `self` would have named the wrong entity
    assert [(effect.effect_id, effect.target_entity_id) for effect in env.effect_manager.effects_in_world(USER)] == [
        ("food_poisoning", USER)
    ]
    assert not env.effect_manager.effects_in_world(0)
    assert not env.effect_manager.effects_in_world(2)


def test_other_worlds_are_bitwise_identical_to_a_run_without_the_use(universe):
    used, _, used_observations = _run(universe, use=True)
    control, _, control_observations = _run(universe, use=False)

    others = [0, 2]
    assert torch.equal(used.vfs_registry.agent_state()[others], control.vfs_registry.agent_state()[others])
    assert torch.equal(used.positions[others], control.positions[others])
    assert torch.equal(used_observations[:, others], control_observations[:, others])
    health = used.vfs_registry.agent_state_columns["health"]
    assert used.vfs_registry.agent_state()[USER, health] < control.vfs_registry.agent_state()[USER, health]
