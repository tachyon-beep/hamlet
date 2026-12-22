"""Group limits count live instances in one world, independently of free arena rows."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.utils.builders import item_world_context, make_vectorized_env_from_pack
from townlet.items.manager import FreeRows, ItemManager


def _environment():
    return make_vectorized_env_from_pack(Path("configs/test/items_smoke"), level_name="L0_smoke", num_agents=2, device="cpu")


@pytest.mark.parametrize("unplace", [True, False])
def test_held_and_ground_items_count_once_per_group_per_world(unplace: bool, monkeypatch) -> None:
    env = _environment()
    manager: ItemManager = env.item_manager
    coin = next(t for t in manager.catalog.item_types if t.id == "coin")
    monkeypatch.setattr(coin, "capacity", 2)
    first = manager.spawn_item(0, "coin", (0, 0), 0)
    assert first is not None and manager.collections.add(0, "bag", first, slot=None, owner=None)
    if unplace:
        assert manager.unplace(first.instance_id) is first
    second = manager.spawn_item(0, "coin", (1, 0), 0)
    assert second is not None
    world = manager.worlds[0]
    assert world.free_rows and len(world.active) < manager.catalog.max_items_in_world
    before = (world.free_rows.copy(), world.next_instance_ordinal)
    assert manager.spawn_item(0, "coin", (2, 0), 0) is None
    assert (world.free_rows, world.next_instance_ordinal) == before
    assert manager.capacity_refusals() == {(0, "coin"): 1}
    assert manager.spawn_item(1, "coin", (2, 0), 0) is not None
    assert manager.spawn_item(0, "apple", (2, 0), 0) is not None
    manager.despawn_item(first.instance_id, 1)
    replacement = manager.spawn_item(0, "coin", (3, 0), 1)
    assert replacement is not None and replacement.vfs_index == first.vfs_index
    manager.reset_state(item_world_context(2, episode=1))
    assert manager.capacity_refusals() == {}
    fresh = manager.spawn_item(0, "coin", (0, 0), 0)
    assert fresh is not None and fresh.instance_id == 0 and fresh.vfs_index == 0


def test_initial_spawn_and_step_report_count_each_group_refusal(monkeypatch) -> None:
    env = _environment()
    manager: ItemManager = env.item_manager
    apple = next(t for t in manager.catalog.item_types if t.id == "apple")
    monkeypatch.setattr(apple, "capacity", 2)  # This level asks for three apples in each world.
    _, step = start_manual_episode(env)
    assert manager.capacity_refusals() == {(0, "apple"): 1, (1, "apple"): 1}
    wait = torch.tensor([env.action_ids["WAIT"]] * 2)
    assert step(wait).info["item_group_capacity_refusals"] == ()
    manager.worlds[1].respawn_timers["apple"] = 0
    result = step(wait)
    # One replacement asks for one candidate, although the level starts with three. World 1 alone is refused.
    assert result.info["item_group_capacity_refusals"] == ({"world": 1, "group": "apple", "count": 1},)
    assert manager.capacity_refusals() == {(0, "apple"): 1, (1, "apple"): 2}


def test_get_matches_only_eligible_programs_in_a_narrow_collection(tmp_path: Path) -> None:
    pack = tmp_path / "coins_only"
    shutil.copytree("configs/test/items_smoke", pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "groups.yaml"
    groups = yaml.safe_load(path.read_text())
    next(member for member in agent_members(groups) if member["id"] == "bag")["holds"] = ["coin"]
    path.write_text(yaml.safe_dump(groups, sort_keys=False))
    path = pack / "items.yaml"
    items = yaml.safe_load(path.read_text())
    for item in items["items"]["item_types"]:
        if item["id"] != "coin":
            del item["programs"]["take"], item["programs"]["release"]
    path.write_text(yaml.safe_dump(items, sort_keys=False))
    env = make_vectorized_env_from_pack(pack, level_name="L0_smoke", num_agents=2, device="cpu")
    manager: ItemManager = env.item_manager
    start_manual_episode(env)
    apple = next(item for item in manager.items_in_world(1) if item.item_type == "apple")
    position = torch.tensor(apple.position, dtype=env.positions.dtype)
    env.positions[1] = position
    get = env.action_ids["GET"]
    assert not env._build_action_masks()[1, get]
    assert not manager.collections.add(1, "bag", apple, slot=None, owner=None)
    assert not env.item_handler.execute("GET", world=1, current_tick=0)
    assert manager.collections.count(1, "bag", group=None, owner=None) == 0
    assert manager.worlds[1].active[apple.instance_id] is apple
    # A disallowed group must not hide an eligible item on the same cell.
    coin = manager.spawn_item(1, "coin", position, 0)
    assert coin is not None
    assert env._build_action_masks()[1, get]
    assert env.item_handler.execute("GET", world=1, current_tick=0)
    assert manager.collections.get(1, "bag", 0, owner=None) is coin
    assert not env._build_action_masks()[1, get]


def test_rows_are_reused_lowest_first() -> None:
    rows = FreeRows(4, 8)
    assert [rows.take_lowest() for _ in range(3)] == [4, 5, 6]
    saved = rows.copy()
    rows.add(6)
    rows.add(4)
    assert rows == {4, 6, 7} and len(rows) == 3 and list(rows) == [4, 6, 7] and 5 not in rows
    assert [rows.take_lowest() for _ in range(3)] == [4, 6, 7] and not rows
    assert saved == {7}
