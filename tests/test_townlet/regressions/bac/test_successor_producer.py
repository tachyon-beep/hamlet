"""Authored producer proofs: legality belongs to the committed successor."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.config_builder import read_level_documents, write_level_documents
from tests.test_townlet.helpers.meter_variables import keep_pack_meters
from tests.test_townlet.regressions.fixtures.episode_lanes import build_authored_parent, controlled_action_schedule
from townlet.training.replay_contract import validate_successor_masks


def _write(path: Path, value: dict) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False))


def _write_pack(tmp_path: Path, *, only_get: bool, terminal: bool, lifespan: int) -> Path:
    """Compile real item pickup and lane death, without injecting runtime state."""
    torch.set_num_threads(1)
    source = Path(__file__).resolve().parents[4] / "configs" / "aspatial_test"
    pack = tmp_path / "successor_pack"
    shutil.copytree(source, pack)
    actions = yaml.safe_load((pack / "actions.yaml").read_text())
    actions["actions"]["custom_actions"].append(
        {
            "name": "DISABLED",
            "description": "Global disabled control",
            "when": "true",
            "source_affordance": None,
            "writes": [],
            "commands": [],
        }
    )
    _write(pack / "actions.yaml", actions)
    _write(
        pack / "items.yaml",
        {
            "items": {
                "version": "1.0",
                "max_items_per_agent": 1,
                "max_items_in_world": 1,
                "item_types": [
                    {
                        "id": "token",
                        "name": "Token",
                        "icon": "T",
                        "exclusive": True,
                        "vfs_profile": "default_item",
                        "description": "Pickup legality witness",
                        "duration": None,
                        "cooldown": None,
                        "interactions": {"local_commands": [], "inventory_commands": [], "on_pickup": [], "on_use": [], "on_drop": []},
                    }
                ],
            }
        },
    )
    _write(
        pack / "variables.yaml",
        keep_pack_meters(
            pack,
            {
                "variables": {
                    "version": "1.0",
                    "traits": {},
                    "item_profiles": ["default_item"],
                    "declarations": [
                        {
                            "id": "quality",
                            "scope": "item",
                            "profile": "default_item",
                            "type": "scalar",
                            "lifetime": "episode",
                            "expression": None,
                            "semantic_type": "custom",
                            "exposed_to": [],
                            "readable_by": ["engine", "agent"],
                            "writable_by": ["engine"],
                            "bounds": None,
                            "initial_value": 1.0,
                        }
                    ],
                }
            },
        ),
    )
    level = pack / "levels" / "L0"
    _write(
        level / "items.yaml",
        {
            "items_appearance": {
                "version": "1.0",
                "items": [
                    {
                        "item_type": "token",
                        "spawn_count": 1,
                        "placement": {"mode": "random"},
                        "max_total": None,
                        "when": None,
                        "schedule": None,
                    }
                ],
            }
        },
    )
    documents = read_level_documents(level)
    documents["run"]["identity"]["worlds"] = 2
    documents["level"]["episode"]["time_limit"] = lifespan
    documents["level"]["enabled_actions"] = {"custom": ["GET" if only_get else "WAIT"]}
    if only_get:
        del documents["evaluation"]["baselines"]["wait"]
    write_level_documents(level, documents)
    if terminal:
        _write(
            pack / "rules.yaml",
            {
                "rules": {
                    "version": "1.0",
                    "rules": [
                        {
                            "id": "authored_lane_death",
                            "priority": None,
                            "phase": "after_effects",
                            "condition": "tick >= where(agent_id == 0, 1.0, 3.0)",
                            "writes": [
                                {
                                    "variable_id": "energy",
                                    "expression": "0.0",
                                    "composition": "overwrite",
                                    "condition": None,
                                    "clamp": None,
                                    "phase": None,
                                    "priority": None,
                                    "telemetry_label": None,
                                }
                            ],
                        }
                    ],
                }
            },
        )
    return pack


def _parent(tmp_path, *, only_get, terminal, lifespan):
    pack = _write_pack(tmp_path, only_get=only_get, terminal=terminal, lifespan=lifespan)
    rig = build_authored_parent(pack, ("left", "right"), level_name="L0")
    rig.enter()
    return rig


def _successor(rig, name: str) -> tuple:
    env = rig.env
    with controlled_action_schedule(rig.runtime, env, [(name,) * env.num_agents]):
        state = rig.population.step_population(env)
    observations, rewards, dones, info = state.observations, state.rewards, state.dones, state.info
    masks = info["successor_action_masks"]
    assert masks.dtype == torch.bool
    assert masks.shape == (env.num_agents, env.action_dim)
    assert torch.equal(observations, env._get_observations())
    assert torch.equal(masks, env.get_action_masks())
    assert not masks[:, env.action_space.get_action_by_name("DISABLED").id].any()
    validate_successor_masks(masks, dones, action_dim=env.action_dim)
    return observations, rewards, dones.clone(), info


def test_mask_belongs_to_returned_successor(tmp_path: Path) -> None:
    rig = _parent(tmp_path, only_get=False, terminal=False, lifespan=6)
    env = rig.env
    get_id = env.action_space.get_action_by_name("GET").id
    assert env.get_action_masks()[:, get_id].all()

    _, _, dones, pickup = _successor(rig, "GET")
    assert not dones.any()
    captured = pickup["successor_action_masks"].clone()
    assert not captured[:, get_id].any()  # Actual pickup filled the inventory.
    assert env.item_inventory is not None
    assert (env.item_inventory.slots != -1).all()

    _, _, _, dropped = _successor(rig, "DROP_SLOT_0")
    assert dropped["successor_action_masks"][:, get_id].all()
    assert torch.equal(pickup["successor_action_masks"], captured)
    dropped["successor_action_masks"].zero_()  # Caller owns its snapshot.
    assert env.get_action_masks()[:, get_id].all()
    assert torch.equal(pickup["successor_action_masks"], captured)
    rig.complete()
    rig.enter(batch=1)
    assert torch.equal(pickup["successor_action_masks"], captured)


def test_terminal_and_inactive_rows_are_valid_empty_successors(tmp_path: Path) -> None:
    rig = _parent(tmp_path, only_get=False, terminal=True, lifespan=5)
    env = rig.env
    _successor(rig, "WAIT")
    _, _, dones, terminal = _successor(rig, "WAIT")
    assert dones.tolist() == [True, False]
    assert terminal["active_on_entry"].tolist() == [True, True]
    assert terminal["newly_terminal"].tolist() == [True, False]
    assert not terminal["successor_action_masks"][0].any()
    assert terminal["successor_action_masks"][1].any()
    historical = terminal["successor_action_masks"].clone()
    _, rewards, _, following = _successor(rig, "WAIT")
    assert following["active_on_entry"].tolist() == [False, True]
    assert following["step_counts"].tolist() == [2, 3]
    assert rewards[0] == 0
    assert not following["newly_terminal"].any()
    assert torch.equal(terminal["successor_action_masks"], historical)
    _, _, dones, final = _successor(rig, "WAIT")
    assert dones.all()
    assert not final["successor_action_masks"].any()
    before_tick = env.global_tick
    with pytest.raises(RuntimeError, match="episode is complete"):
        _successor(rig, "WAIT")
    assert env.global_tick == before_tick
    rig.complete()
    rig.enter(batch=1)
    assert torch.equal(terminal["successor_action_masks"], historical)


def test_external_cap_keeps_real_selectable_nonterminal_successor(tmp_path: Path) -> None:
    rig = _parent(tmp_path, only_get=False, terminal=False, lifespan=10)
    # The runner stops collecting after two ticks; the environment ends nothing.
    _successor(rig, "WAIT")
    _, _, dones, capped = _successor(rig, "WAIT")
    assert not dones.any()
    assert not capped["newly_terminal"].any()
    assert capped["successor_action_masks"].any(dim=1).all()
    snapshot = capped["successor_action_masks"].clone()
    rig.complete()
    rig.enter(batch=1)
    assert torch.equal(capped["successor_action_masks"], snapshot)


def test_truly_live_empty_successor_has_located_diagnostic(tmp_path: Path) -> None:
    rig = _parent(tmp_path, only_get=True, terminal=False, lifespan=10)
    env = rig.env
    assert env.get_action_masks().sum(dim=1).tolist() == [1, 1]
    with pytest.raises(ValueError, match=r"nonterminal successor.*no legal action") as error:
        _successor(rig, "GET")
    message = str(error.value)
    assert str(env.config_pack_path) in message
    assert "L0" in message
    assert "tick=1" in message
    assert "[0, 1]" in message
    assert not env.dones.any()
    assert not env.get_action_masks().any()  # No fabricated rescue action.
