"""Expiry purges collection references. A done world's items and schedules stay frozen."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.item_episode import place_agents_at_origin, place_start_item_at_origin
from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.utils.builders import make_vectorized_env_from_pack
from townlet.determinism import seed_all

ITEMS_SMOKE = Path(__file__).resolve().parents[4] / "configs" / "test" / "items_smoke"
LEVEL = "L0_smoke"


def _env(num_agents: int):
    seed_all(5)
    env = make_vectorized_env_from_pack(ITEMS_SMOKE, level_name=LEVEL, num_agents=num_agents, device=torch.device("cpu"))
    seed_all(5)
    start_manual_episode(env)
    return env


def _medkit_episode(tmp_path, monkeypatch, duration):
    pack = tmp_path / "pack"
    shutil.copytree(ITEMS_SMOKE, pack, ignore=shutil.ignore_patterns(".compiled"))
    place_start_item_at_origin(pack, LEVEL, "medkit")
    catalog = pack / "items.yaml"
    document = yaml.safe_load(catalog.read_text())
    medkit = next(item for item in document["items"]["item_types"] if item["id"] == "medkit")
    medkit["duration"] = duration
    # A held item can end one world's episode without touching the other lane.
    medkit["programs"]["use"].append({"modify": "energy", "value": "0.0"})
    catalog.write_text(yaml.safe_dump(document, sort_keys=False))
    env = make_vectorized_env_from_pack(pack, level_name=LEVEL, num_agents=2, device="cpu")
    place_agents_at_origin(env, monkeypatch)
    _, step = start_manual_episode(env)
    return env, step


def _action(env, name: str) -> int:
    return env.action_space.get_action_by_name(name).id


def test_the_manager_owns_the_projected_collection_from_reset() -> None:
    env = _env(2)
    manager = env.item_manager
    assert manager.catalog.projection == "bag"
    assert manager.collections.counts("bag", group=None, owner_group=None).tolist() == [0, 0]
    assert manager.collections.capacities("bag", owner_group=None).tolist() == [3, 3]


def test_an_item_that_expires_while_held_leaves_its_slot_and_using_the_slot_is_harmless(tmp_path, monkeypatch) -> None:
    env, step = _medkit_episode(tmp_path, monkeypatch, duration=2)
    (medkit,) = env.item_manager.items_in_world(1)
    wait = _action(env, "WAIT")
    step(torch.tensor([wait, _action(env, "GET")]))
    slot = env.item_manager.projected_slot(medkit)
    assert slot is not None
    step(torch.tensor([wait, wait]))
    assert medkit.duration_remaining == 0
    step(torch.tensor([wait, wait]))
    assert medkit.instance_id not in env.item_manager.live_items
    assert env.item_manager.collections.get(1, "bag", slot, owner=None) is None
    assert not env.item_manager.collections.contains(1, "bag", medkit, owner=None)

    use = _action(env, f"USE_SLOT_{slot}")
    assert not env.get_action_masks()[1, use]
    with pytest.raises(ValueError, match="manual actions must be legal"):
        step(torch.tensor([wait, use]))
    assert not env.item_handler.execute(f"USE_SLOT_{slot}", world=1, current_tick=env.global_tick)
    assert not env.item_manager.collections.items(1, "bag", owner=None)
    step(torch.tensor([wait, wait]))


def test_a_done_worlds_items_neither_age_nor_expire(tmp_path, monkeypatch) -> None:
    env, step = _medkit_episode(tmp_path, monkeypatch, duration=4)
    (frozen,) = env.item_manager.items_in_world(0)
    (ticking,) = env.item_manager.items_in_world(1)
    get, wait = _action(env, "GET"), _action(env, "WAIT")
    step(torch.tensor([get, get]))
    assert env.item_manager.collections.get(0, "bag", 0, owner=None) is frozen
    assert env.item_manager.collections.get(1, "bag", 0, owner=None) is ticking
    death = step(torch.tensor([_action(env, "USE_SLOT_0"), wait]))
    assert death.dones.tolist() == [True, False]
    remaining = frozen.duration_remaining
    assert remaining > 0
    for _ in range(3):
        step(torch.tensor([wait, wait]))
    assert frozen.instance_id in env.item_manager.live_items and frozen.duration_remaining == remaining
    assert ticking.instance_id not in env.item_manager.live_items


def test_a_done_worlds_respawn_timers_do_not_fire() -> None:
    env = _env(2)
    live = torch.tensor([False, True])
    manager = env.item_manager
    for world in (0, 1):
        for item in list(manager.items_in_world(world)):
            manager.despawn_item(item.instance_id, current_tick=0)
    timers = {world: dict(manager.worlds[world].respawn_timers) for world in (0, 1)}
    assert timers[0] and timers[0] == timers[1]  # the pack's periodic rules armed both worlds alike

    due = max(timers[0].values())
    manager.process_respawns(due, live=live)
    assert manager.worlds[0].respawn_timers == timers[0]
    assert list(manager.items_in_world(0)) == []
    assert manager.worlds[1].respawn_timers != timers[1]
