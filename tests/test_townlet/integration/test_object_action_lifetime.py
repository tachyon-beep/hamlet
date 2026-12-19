"""Object actions select at entry. Their commands see the live objects at each operation."""

from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

LIBRARY = Path("examples/collections")


def _watchlist() -> dict:
    return yaml.safe_load((LIBRARY / "watchlist/meal.yaml").read_text())


def _groups() -> dict:
    return yaml.safe_load((LIBRARY / "base/groups.yaml").read_text())


def _episode(tmp_path: Path, policy: dict, *, capacity: int, groups: dict | None = None):
    pack = copytree("configs/reference/lunchbox", tmp_path / "watchlist", ignore=ignore_patterns(".compiled"))
    copytree(LIBRARY / "base/levels", pack / "levels", dirs_exist_ok=True)
    copytree(LIBRARY / "watchlist/levels", pack / "levels", dirs_exist_ok=True)
    if groups is None:
        groups = _groups()
    groups["groups"]["groups"][0]["capacity"] = capacity
    policy["items"].update(arena_capacity=capacity, max_items_in_world=capacity)
    (pack / "groups.yaml").write_text(yaml.safe_dump(groups, sort_keys=False))
    (pack / "meal.yaml").write_text(yaml.safe_dump(policy, sort_keys=False))
    compiled = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    universe = CompiledUniverse.from_dict(compiled.to_dict())
    return start_named_action_episode(universe, level="L0", worlds=("w0",))


def test_legal_collection_action_keeps_its_selection_across_tick_reset(tmp_path: Path) -> None:
    policy = _watchlist()
    reading = next(member for member in agent_members(policy) if member["id"] == "last_reading")
    reading["lifetime"] = "tick"
    forget = next(action for action in policy["items"]["actions"] if action["name"] == "FORGET")
    forget["where"] = "last_reading == 1.0"
    env, act = _episode(tmp_path, policy, capacity=1)
    act("MARK")
    assert not env.get_action_masks()[0, env.action_ids["FORGET"]]
    act("REPORT")
    assert env.get_action_masks()[0, env.action_ids["FORGET"]]
    act("FORGET")
    assert env.item_manager.collections.items(0, "watch", owner=None) == ()


def test_tick_reset_cannot_redirect_a_ground_action_to_a_different_item(tmp_path: Path) -> None:
    policy = _watchlist()
    reading = next(member for member in agent_members(policy) if member["id"] == "last_reading")
    reading.update(lifetime="tick", initial_value=0.0)
    eat = next(action for action in policy["items"]["actions"] if action["name"] == "EAT")
    eat["where"] = "item.servings == last_reading"
    programs = policy["items"]["item_types"][0]["programs"]
    programs["mark"].extend(
        [
            {"modify": "last_reading", "value": "item.servings"},
            {"spawn_item": "lunchbox", "position": "self", "quantity": 1, "do": [{"modify": "item.servings", "value": "0.0"}]},
        ]
    )
    programs["eat"] = [{"remove_item": "item"}]
    env, act = _episode(tmp_path, policy, capacity=2)
    act("MARK")
    full, empty = env.item_manager.items_in_world(0)
    assert env.item_manager.collections.items(0, "watch", owner=None) == (full,)
    # The entry reading is 1. Resetting it to 0 would make the empty box match instead.
    assert env.get_action_masks()[0, env.action_ids["EAT"]]
    act("EAT")
    assert env.item_manager.items_in_world(0) == [empty]


def _destination(policy: dict, row: int) -> None:
    agent_members(policy).append(
        dict(
            id="destination",
            type="int",
            lifetime="episode",
            expression=None,
            initial_value=row,
            bounds=None,
            readable_by=["engine"],
            writable_by=["engine"],
            exposed_to=[],
        )
    )


def _item_effect(groups: dict, name: str, *, on_spawn: list[dict], on_tick: list[dict]) -> None:
    effect = dict(
        id=name,
        scope="item",
        duration=2,
        reapply_policy="renew",
        observable=True,
        on_spawn=on_spawn,
        on_tick=on_tick,
        on_despawn=[],
        on_interrupt=[],
    )
    groups["effects"]["max_active_effects"]["item"] = 1
    groups["effects"]["effect_definitions"].append(effect)


def test_dynamic_item_effect_cannot_wait_in_a_vacant_row_for_a_future_occupant(tmp_path: Path) -> None:
    policy, groups = _watchlist(), _groups()
    _destination(policy, 1)
    _item_effect(groups, "wilt", on_spawn=[], on_tick=[{"modify": "item.servings", "value": "0.0"}])
    policy["items"]["item_types"][0]["programs"]["mark"] = [
        {"spawn_effect": "wilt", "target": "destination", "intensity": 1.0},
        {"spawn_item": "lunchbox", "position": "self", "quantity": 1, "do": []},
    ]
    env, act = _episode(tmp_path, policy, capacity=2, groups=groups)
    assert env.item_manager.item_at_row(1) is None
    with pytest.raises(ValueError, match=r"(?i)item.*\b1\b"):
        act("MARK")


def test_each_spawn_uses_the_position_after_the_previous_body(tmp_path: Path) -> None:
    policy = _watchlist()
    move = {"for_each": "all_agents", "do": [{"place": "item", "position": "target"}]}
    policy["items"]["item_types"][0]["programs"]["forget"] = [
        {"spawn_item": "lunchbox", "position": "self", "quantity": 2, "do": [{"for_each": "watch", "do": [move]}]}
    ]
    env, act = _episode(tmp_path, policy, capacity=3)
    act("MARK")
    act("RIGHT")
    act("FORGET")
    owner, first, second = env.item_manager.items_in_world(0)
    assert owner.position == (1, 0)
    assert first.position == (0, 0)
    assert second.position == (1, 0)


def test_a_spawn_body_removing_the_origin_stops_later_attempts(tmp_path: Path) -> None:
    policy = _watchlist()
    remove = {"for_each": "watch", "do": [{"remove_item": "item"}]}
    policy["items"]["item_types"][0]["programs"]["forget"] = [
        {"spawn_item": "lunchbox", "position": "self", "quantity": 2, "do": [remove, {"modify": "energy", "value": "energy + 1.0"}]}
    ]
    env, act = _episode(tmp_path, policy, capacity=2)
    act("MARK")
    (owner,) = env.item_manager.items_in_world(0)
    act("FORGET")
    assert env.item_manager.item_at_row(owner.vfs_index) is None
    assert env.vfs_registry.get("energy", reader="engine").item() == 1


def _sealed_watchlist() -> tuple[dict, dict, dict]:
    policy, groups = _watchlist(), _groups()
    groups["groups"]["groups"][0]["members"][0]["writable_by"] = []
    programs = policy["items"]["item_types"][0]["programs"]
    programs["eat"] = []
    return policy, groups, programs


@pytest.mark.parametrize("refused_sibling", [False, True])
def test_denied_effect_loop_sees_earlier_insert_and_rolls_back_admission(tmp_path: Path, refused_sibling: bool) -> None:
    policy, groups, programs = _sealed_watchlist()
    programs["mark"] = [{"spawn_effect": "charge", "target": "self", "intensity": 1.0}]
    commands = [{"modify": "energy", "value": "uniform()"}]
    if refused_sibling:
        # The parent already occupies the only effect slot. Its refused child belongs to this admission.
        _item_effect(groups, "sibling", on_spawn=[], on_tick=[])
        commands.append({"spawn_effect": "sibling", "target": "self", "intensity": 1.0})
    commands.extend(
        [
            {"insert": "item", "into": "watch", "slot": 0},
            {"for_each": "watch", "do": [{"modify": "item.servings", "value": "0.0"}]},
        ]
    )
    _item_effect(groups, "charge", on_spawn=commands, on_tick=[])
    env, act = _episode(tmp_path, policy, capacity=1, groups=groups)
    rng = env.command_streams.world_rng(0, env.device)
    before = rng.get_state()
    with pytest.raises(PermissionError, match="lunchbox.servings"):
        act("MARK")
    assert env.effect_manager.get_all_active_effects() == []
    assert env.effect_manager.spawn_refusals == []
    assert env.item_manager.collections.items(0, "watch", owner=None) == ()
    assert env.vfs_registry.get("energy", reader="engine").item() == 0
    assert torch.equal(rng.get_state(), before)


def test_denied_loop_in_spawn_body_preserves_only_the_commands_before_effect_admission(tmp_path: Path) -> None:
    policy, groups, programs = _sealed_watchlist()
    programs["mark"].extend([{"unplace": "item"}, {"spawn_effect": "nourished", "target": "target", "intensity": 1.0}])
    denied = {"for_each": "watch", "do": [{"modify": "item.servings", "value": "0.0"}]}
    groups["effects"]["effect_definitions"][0]["on_spawn"] = [
        {"modify": "energy", "value": "energy + 1.0"},
        {"spawn_item": "lunchbox", "position": "random", "quantity": 1, "do": [denied]},
    ]
    env, act = _episode(tmp_path, policy, capacity=2, groups=groups)
    manager = env.item_manager
    (original,) = manager.items_in_world(0)
    before = manager.world_rngs[0].get_state()
    with pytest.raises(PermissionError, match="lunchbox.servings"):
        act("MARK")
    assert manager.collections.items(0, "watch", owner=None) == (original,)
    assert manager.spatial_origin(original) is None
    assert manager.items_in_world(0) == [original]
    assert env.effect_manager.get_all_active_effects() == []
    assert env.vfs_registry.get("energy", reader="engine").item() == 0
    assert torch.equal(manager.world_rngs[0].get_state(), before)


def test_denied_dynamic_effect_target_restores_its_world_command_stream(tmp_path: Path) -> None:
    policy, groups, programs = _sealed_watchlist()
    _destination(policy, 0)
    _item_effect(groups, "wilt", on_spawn=[{"modify": "item.servings", "value": "0.0"}], on_tick=[])
    programs["mark"] = [{"spawn_effect": "wilt", "target": "where(uniform() > -1.0, destination, 1)", "intensity": 1.0}]
    env, act = _episode(tmp_path, policy, capacity=2, groups=groups)
    rng = env.command_streams.world_rng(0, env.device)
    before = rng.get_state()
    with pytest.raises(PermissionError, match="lunchbox.servings"):
        act("MARK")
    assert torch.equal(rng.get_state(), before)
