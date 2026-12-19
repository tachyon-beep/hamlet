"""Compiled legality is a pure pre-action read of each independent world."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.viewer_world import ViewerWorld
from townlet.universe.behavior_check import _bitwise, _world_state
from townlet.universe.compiler import UniverseCompiler

PACK = Path("configs/test/legality_trade")
LEVEL = "L0_trade"


@pytest.fixture
def universe():
    return _compile(PACK)


def _compile(pack):
    return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


def _world(universe):
    ids = ("trade-0", "trade-1", "trade-2")
    env = ViewerWorld.from_universe(
        universe,
        level_name=LEVEL,
        num_agents=len(ids),
        device="cpu",
        world_roster=WorldRosterDeclaration(ids),
        training_seed=42,
        lane_world_ids=ids,
    )
    env.begin_viewer_episode()
    return env


def _set(env, name, values):
    env.vfs_registry.set_engine_value(name, torch.tensor(values, dtype=torch.float32))


def _read(env, name):
    return env.vfs_registry.get(name, reader="engine").tolist()


def test_masks_are_pure_and_use_the_acting_world(universe):
    env = _world(universe)
    _set(env, "gold", [10, 10, 12])
    _set(env, "price", [10, 11, 9])
    _set(env, "stock", [1, 0, 1])
    env.positions[2] = torch.tensor([0, 0])

    before = _world_state(env)
    masks = env.get_action_masks()
    assert torch.equal(masks, env.get_action_masks())
    assert _world_state(env) == before
    assert masks[:, env.action_ids["BUY"]].tolist() == [True, False, True]
    assert masks[:, env.action_ids["SELL"]].tolist() == [True, False, True]
    assert masks[:, env.action_ids["INTERACT"]].tolist() == [True, False, False]


def test_illegal_buy_is_refused_at_ingress_and_does_not_write_in_physics(universe):
    env = _world(universe)
    _set(env, "gold", [5, 10, 5])
    buy = torch.full((3,), env.action_ids["BUY"])
    with pytest.raises(ValueError, match="unavailable"):
        env.step_viewer_episode(buy)
    assert _read(env, "gold") == [5, 10, 5]
    assert _read(env, "stock") == [0, 0, 0]

    env._advance_physics(buy, ~env.dones, env._physical_reward)
    assert _read(env, "gold") == [5, 0, 5]
    assert _read(env, "stock") == [0, 1, 0]


def test_executor_uses_pre_action_availability_and_existing_closed_path(universe):
    env = _world(universe)
    _set(env, "stock", [1, 0, 1])
    env.positions[2] = torch.tensor([0, 0])
    interact = torch.full((3,), env.action_ids["INTERACT"])

    env._advance_physics(interact, ~env.dones, env._physical_reward)

    # An unavailable INTERACT is illegal, and an illegal action writes nothing: it does not
    # run SHOP's +2, register an interaction, or pay INTERACT's 0.5 cost.
    assert env._action_executor.completed_slot.tolist() == [env.affordance_slots["SHOP"], -1, -1]
    assert env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["fuel"]].tolist() == [5.5, 4.0, 4.0]


def test_opening_hours_and_predicate_both_gate_availability(tmp_path):
    pack = tmp_path / "trade"
    shutil.copytree(PACK, pack)
    settings_path = pack / "levels" / LEVEL / "level.yaml"
    settings_path.write_text(
        settings_path.read_text().replace("active_temporal: false\n  day_length: null", "active_temporal: true\n  day_length: 24")
    )
    affordances = settings_path.with_name("affordances.yaml")
    gate = "stock >= 1 and fuel >= 4"
    assert affordances.read_text().count(gate) == 1
    affordances.write_text(affordances.read_text().replace(gate, f"time_in_window(tick, 0, 1) and {gate}"))
    env = _world(_compile(pack))
    _set(env, "stock", [1, 0, 1])
    interact_id = env.action_ids["INTERACT"]
    before = _world_state(env)
    assert env.get_action_masks()[:, interact_id].tolist() == [True, False, True]
    assert _world_state(env) == before
    env.step_viewer_episode(torch.full((3,), env.action_ids["HOLD"]))
    assert env.time_of_day == 1
    assert not env.get_action_masks()[:, interact_id].any()

    env._advance_physics(torch.full((3,), interact_id), ~env.dones, env._physical_reward)
    assert env._action_executor.completed_slot.tolist() == [-1, -1, -1]
    # Closed is illegal: no world pays INTERACT's cost.
    assert env.vfs_registry.agent_state()[:, env.vfs_registry.agent_state_columns["fuel"]].tolist() == [4.0, 4.0, 4.0]


def test_done_lane_interact_never_reads_availability_after_tick_reset(tmp_path):
    pack = tmp_path / "trade"
    shutil.copytree(PACK, pack)
    variables = pack / "groups.yaml"
    document = yaml.safe_load(variables.read_text())
    stock = next(var for var in agent_members(document) if var["id"] == "stock")
    stock["lifetime"] = "tick"
    variables.write_text(yaml.safe_dump(document, sort_keys=False))
    affordances = pack / "levels" / LEVEL / "affordances.yaml"
    affordances.write_text(affordances.read_text().replace("stock >= 1 and fuel >= 4", "phase_sin(1.0, stock) >= -1.0"))
    actions = pack / "actions.yaml"
    document = yaml.safe_load(actions.read_text())
    hold = next(action for action in document["actions"]["custom_actions"] if action["name"] == "HOLD")
    hold["writes"] = [
        {
            "variable_id": "stock",
            "expression": "1.0",
            "condition": None,
            "composition": "overwrite",
            "phase": "after_interactions",
            "priority": 0,
            "clamp": None,
            "telemetry_label": "restore_stock",
        }
    ]
    actions.write_text(yaml.safe_dump(document, sort_keys=False))
    universe = _compile(pack)

    def advance(transport):
        env = _world(universe)
        _set(env, "stock", [1, 1, 1])
        env.dones[0] = True
        actions = torch.tensor([env.action_ids[name] for name in (transport, "HOLD", "HOLD")])
        env._advance_physics(actions, ~env.dones, env._physical_reward)
        return _world_state(env)

    assert advance("INTERACT") == advance("HOLD")


def test_world_zero_legality_differential(universe):
    control, changed = _world(universe), _world(universe)
    _set(changed, "gold", [10, 5, 5])
    masks = [env.get_action_masks() for env in (control, changed)]
    assert not masks[0][0, control.action_ids["BUY"]]
    assert masks[1][0, changed.action_ids["BUY"]]
    assert _bitwise(masks[0][1:]) == _bitwise(masks[1][1:])

    def step(env, first):
        actions = torch.tensor([env.action_ids[first], env.action_ids["HOLD"], env.action_ids["HOLD"]])
        obs, rewards, dones, info = env.step_viewer_episode(actions)
        state = env._participation_state()
        return (
            obs[1:],
            rewards[1:],
            dones[1:],
            info["successor_action_masks"][1:],
            {owner: {name: rows[1:] for name, rows in state[owner].items()} for owner in ("tensors", "vfs")},
            state["affordance_positions"][1:],
            state["last_interaction"][1:],
        )

    assert _bitwise(step(control, "HOLD")) == _bitwise(step(changed, "BUY"))


def test_mask_and_step_agree_on_a_tick_keyed_action_predicate(tmp_path):
    """A legal action's writes run and an illegal one's do not, on the same tick the mask was read."""
    pack = tmp_path / "trade"
    shutil.copytree(PACK, pack)
    actions = pack / "actions.yaml"
    actions.write_text(actions.read_text().replace('when: "gold >= price"', 'when: "tick % 3 != 1"'))
    env = _world(_compile(pack))
    buy = torch.full((3,), env.action_ids["BUY"])
    _set(env, "price", [1, 1, 1])
    seen = set()
    for _ in range(24):
        _set(env, "gold", [100, 100, 100])
        _set(env, "stock", [0, 0, 0])
        legal = env.get_action_masks()[:, env.action_ids["BUY"]].tolist()
        env._advance_physics(buy, ~env.dones, env._physical_reward)
        ran = [s == 1.0 for s in _read(env, "stock")]
        assert ran == legal
        seen.update(legal)
    assert seen == {True, False}


def test_mask_and_step_agree_on_a_drawn_affordance_predicate(tmp_path):
    """available_when may draw; the mask and the executor read the same draw on the same tick."""
    pack = tmp_path / "trade"
    shutil.copytree(PACK, pack)
    affordances = pack / "levels/L0_trade/affordances.yaml"
    text = affordances.read_text()
    assert text.count('available_when: "stock >= 1 and fuel >= 4"') == 1
    affordances.write_text(text.replace('"stock >= 1 and fuel >= 4"', '"uniform(0.0, 1.0) < 0.5"'))
    env = _world(_compile(pack))
    interact = torch.full((3,), env.action_ids["INTERACT"])
    seen = set()
    for _ in range(24):
        legal = env.get_action_masks()[:, env.action_ids["INTERACT"]].tolist()
        env._advance_physics(interact, ~env.dones, env._physical_reward)
        ran = [slot >= 0 for slot in env._action_executor.completed_slot.tolist()]
        assert ran == legal
        seen.update(legal)
    assert seen == {True, False}


def test_successor_masks_are_the_next_decisions_masks(tmp_path):
    """The successor mask stored for bootstrapping is exactly the mask the next decision reads.

    The step cap is the caller's truncation and leaves the world live, so a truncated transition
    bootstraps from this same successor mask.
    """
    pack = tmp_path / "trade"
    shutil.copytree(PACK, pack)
    actions = pack / "actions.yaml"
    actions.write_text(actions.read_text().replace('when: "gold >= price"', 'when: "tick % 3 != 1"'))
    env = _world(_compile(pack))
    hold = torch.full((3,), env.action_ids["HOLD"])
    successor = None
    seen = set()
    for _ in range(14):
        masks = env.get_action_masks()
        if successor is not None:
            assert torch.equal(successor, masks)
        seen.update(masks[:, env.action_ids["BUY"]].tolist())
        successor = env.step_viewer_episode(hold)[3]["successor_action_masks"]
    assert seen == {True, False}
