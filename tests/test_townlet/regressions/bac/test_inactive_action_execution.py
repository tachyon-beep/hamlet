"""Completed action slots are transport, not permission to change a world."""

from pathlib import Path

import pytest
import torch
import yaml
from test_successor_producer import _write, _write_pack

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiler import UniverseCompiler


def _step(env: VectorizedHamletEnv, advance, names: list[str]) -> tuple:
    actions = torch.tensor([env.action_space.get_action_by_name(name).id for name in names])
    active = ~env.dones
    selected_legal = env.get_action_masks().gather(1, actions.unsqueeze(1)).squeeze(1)
    assert selected_legal[active].all()  # Only completed transport slots bypass legality.
    result = advance(actions)
    observations, dones, info = result.observations, result.dones, result.info
    assert torch.equal(observations, env._get_observations())
    assert torch.equal(info["successor_action_masks"], env.get_action_masks())
    assert not info["successor_action_masks"][dones].any()
    assert info["successor_action_masks"][~dones].any(dim=1).all()
    return observations, result.rewards, dones, info


def test_authored_terminal_drop_preserves_inventory(tmp_path: Path) -> None:
    pack = _write_pack(tmp_path, only_get=False, terminal=True, lifespan=5)
    universe = UniverseCompiler().compile(pack, primary_level="L0", use_cache=False)
    env, advance = start_vector_action_episode(universe, level="L0", worlds=("left", "right"))
    _step(env, advance, ["GET", "GET"])
    _, _, dones, terminal = _step(env, advance, ["WAIT", "WAIT"])
    assert dones.tolist() == [True, False]
    assert terminal["newly_terminal"].tolist() == [True, False]
    assert env.item_inventory is not None
    inventory = env.item_inventory.slots.clone()
    assert (inventory != -1).all()
    _, rewards, _, info = _step(env, advance, ["DROP_SLOT_0", "WAIT"])
    assert info["active_on_entry"].tolist() == [False, True]
    assert info["step_counts"].tolist() == [2, 3]
    assert rewards[0] == 0
    assert not info["newly_terminal"].any()
    assert torch.equal(env.item_inventory.slots, inventory)


def _environment(tmp_path: Path, *, spatial: bool, exclusive: bool, terminal: bool):
    pack = _write_pack(tmp_path, only_get=False, terminal=False, lifespan=6)
    items = yaml.safe_load((pack / "items.yaml").read_text())
    token = items["items"]["item_types"][0]
    token["exclusive"] = exclusive
    effect = [{"modify": "bar.money", "value": "bar.money + 1.0"}]
    token["interactions"]["on_use"] = effect
    token["interactions"]["inventory_commands"] = [{"name": "POLISH", "effects": effect}]
    token["interactions"]["local_commands"] = [{"name": "TOUCH", "effects": effect}]
    _write(pack / "items.yaml", items)
    level = pack / "levels" / "L0"
    documents = read_level_documents(level)
    documents["run"]["identity"]["worlds"] = 4
    write_level_documents(level, documents)
    if spatial:
        stratum = yaml.safe_load((pack / "stratum.yaml").read_text())
        stratum["stratum"]["substrate"] = {
            "type": "grid",
            "grid": {
                "topology": "square",
                "distance_metric": "manhattan",
                "diagonals": False,
            },
        }
        _write(pack / "stratum.yaml", stratum)
        _write(
            level / "arena.yaml",
            {
                "arena": {
                    "blocked": [],
                    "axes": [{"size": 8, "boundary": "clamp"}] * 2,
                    "zones": {},
                    "placement": {
                        "resample": "every_episode",
                        "affordances": {name: {"type": "random", "zone": None} for name in documents["curriculum"]["enabled_affordances"]},
                    },
                    "spawn": {"type": "random", "zone": None, "avoid_affordances": True},
                }
            },
        )
        bars_path = pack / "levels" / "L0" / "bars.yaml"
        bars = yaml.safe_load(bars_path.read_text())
        bars["bars"]["meters"][1]["depletion"]["move"] = 0.1
        _write(bars_path, bars)
    if terminal:
        _write(
            pack / "rules.yaml",
            {
                "rules": {
                    "version": "1.0",
                    "rules": [
                        {
                            "id": "authored_early_death",
                            "phase": "after_effects",
                            "condition": "(agent_id < 2) and (tick >= 1)",
                            "writes": [
                                {
                                    "variable_id": "bar.energy",
                                    "expression": "0.0",
                                    "composition": "overwrite",
                                    "condition": None,
                                    "clamp": None,
                                    "effect": None,
                                }
                            ],
                        }
                    ],
                }
            },
        )
    universe = UniverseCompiler().compile(pack, primary_level="L0", use_cache=False)
    return start_vector_action_episode(universe, level="L0", worlds=("first", "second", "third", "fourth"))


def _snapshot(env: VectorizedHamletEnv, rows: slice) -> tuple:
    assert env.item_inventory is not None
    assert env.item_manager is not None
    indices = range(*rows.indices(env.num_agents))
    items = tuple(
        (world, item.instance_id, tuple(item.position), env.item_manager.holder_of(item))
        for world in indices
        for item in env.item_manager.items_in_world(world)
    )
    tensors = (env._get_observations(), env.vfs_registry.agent_state(), env.positions, env._velocity, env.item_inventory.slots)
    return tuple(value[rows].clone() for value in tensors), items


def _assert_snapshot(env: VectorizedHamletEnv, rows: slice, expected: tuple) -> None:
    tensors, items = _snapshot(env, rows)
    for actual, before in zip(tensors, expected[0], strict=True):
        assert torch.equal(actual, before)
    assert items == expected[1]


def _item_action(env: VectorizedHamletEnv, name: str) -> str:
    if name not in {"POLISH", "TOUCH"}:
        return name
    assert env.item_handler is not None
    matches = [action for action in env.item_handler.custom_action_specs if name in action]
    assert len(matches) == 1
    return matches[0]


@pytest.mark.parametrize("exclusive", [True, False], ids=["exclusive", "shared"])
@pytest.mark.parametrize("name", ["WAIT", "GET", "DROP_SLOT_0", "USE_SLOT_0", "POLISH", "TOUCH"])
def test_inactive_item_intent_freezes_world_and_live_actions_work(tmp_path: Path, exclusive: bool, name: str) -> None:
    env, advance = _environment(tmp_path, spatial=False, exclusive=exclusive, terminal=True)
    action = _item_action(env, name)
    initial = "WAIT" if name in {"GET", "TOUCH"} else "GET"
    _step(env, advance, [initial] * 4)
    _, _, dones, terminal = _step(env, advance, ["WAIT"] * 4)
    assert dones.tolist() == [True, True, False, False]
    assert terminal["active_on_entry"].all()
    assert terminal["newly_terminal"].tolist() == [True, True, False, False]
    frozen = _snapshot(env, slice(0, 2))
    historical = terminal["successor_action_masks"].clone()
    assert env.item_inventory is not None
    _, rewards, _, info = _step(env, advance, [action] * 4)
    assert info["active_on_entry"].tolist() == [False, False, True, True]
    assert info["step_counts"].tolist() == [2, 2, 3, 3]
    assert not info["newly_terminal"].any()
    assert not rewards[:2].any()
    _assert_snapshot(env, slice(0, 2), frozen)
    if name in {"USE_SLOT_0", "POLISH", "TOUCH"}:
        assert env.vfs_registry.agent_state()[2:, env.meter_name_to_index["money"]].tolist() == [1.0, 1.0]
    if name == "GET":
        assert (env.item_inventory.slots[2:] != -1).all()
    if name == "DROP_SLOT_0":
        assert (env.item_inventory.slots[2:] == -1).all()
    for _ in range(3):
        _, _, _, info = _step(env, advance, [action, action, "WAIT", "WAIT"])
        _assert_snapshot(env, slice(0, 2), frozen)
    # Passing the six-step cap ends no world: the live rows keep stepping.
    assert not info["newly_terminal"].any()
    assert info["step_counts"].tolist() == [2, 2, 6, 6]
    assert env.dones.tolist() == [True, True, False, False]
    assert torch.equal(terminal["successor_action_masks"], historical)


def _movement_names(env: VectorizedHamletEnv) -> list[str]:
    names = []
    for row in range(env.num_agents):
        for action in env.action_space.actions:
            if action.id >= env.action_space.substrate_action_count:
                continue
            delta = env._movement_deltas[action.id]
            position = env.positions[row] + delta
            if delta.ne(0).any() and ((position >= 0) & (position < 8)).all():
                names.append(action.name)
                break
    assert len(names) == env.num_agents
    return names


@pytest.mark.parametrize("inactive_move", [True, False], ids=["move", "wait"])
def test_movement_and_velocity_freeze_after_eligible_final_action(tmp_path: Path, inactive_move: bool) -> None:
    env, advance = _environment(tmp_path, spatial=True, exclusive=True, terminal=True)
    _step(env, advance, ["WAIT"] * 4)
    before = env.positions.clone()
    _, _, _, info = _step(env, advance, _movement_names(env))
    assert env.positions.ne(before).any(dim=1).all()
    assert info["active_on_entry"].all()
    assert info["newly_terminal"][:2].all()
    assert env._velocity[:2].ne(0).any(dim=1).all()
    frozen = _snapshot(env, slice(0, 2))
    live_before = env.positions[2:].clone()
    health_before = env.vfs_registry.agent_state()[:, env.meter_name_to_index["health"]].clone()
    following = _movement_names(env)
    if not inactive_move:
        following[:2] = ["WAIT", "WAIT"]
    _, _, _, info = _step(env, advance, following)
    assert not info["newly_terminal"].any()
    assert env.positions[2:].ne(live_before).any(dim=1).all()
    torch.testing.assert_close(env.vfs_registry.agent_state()[2:, env.meter_name_to_index["health"]], health_before[2:] - 0.1)
    _assert_snapshot(env, slice(0, 2), frozen)


@pytest.mark.parametrize("name", ["GET", "DROP_SLOT_0", "USE_SLOT_0", "POLISH", "TOUCH"])
def test_terminal_causing_item_action_executes_once(tmp_path: Path, name: str) -> None:
    env, advance = _environment(tmp_path, spatial=False, exclusive=True, terminal=True)
    action = _item_action(env, name)
    _step(env, advance, ["WAIT" if name in {"GET", "TOUCH"} else "GET"] * 4)
    _, _, _, info = _step(env, advance, [action] * 4)
    assert info["active_on_entry"].all()
    assert info["newly_terminal"].tolist() == [True, True, False, False]
    assert env.item_inventory is not None
    if name == "GET":
        assert (env.item_inventory.slots != -1).all()
    elif name == "DROP_SLOT_0":
        assert (env.item_inventory.slots == -1).all()
    else:
        assert env.vfs_registry.agent_state()[:, env.meter_name_to_index["money"]].tolist() == [1.0] * 4
    frozen = _snapshot(env, slice(0, 2))
    _step(env, advance, [action, action, "WAIT", "WAIT"])
    _assert_snapshot(env, slice(0, 2), frozen)
