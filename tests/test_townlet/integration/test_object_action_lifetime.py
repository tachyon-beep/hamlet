"""Object actions select at entry. Their commands see the live objects at each operation."""

from dataclasses import replace
from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_named_action_episode, start_vector_action_episode
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

LIBRARY = Path("examples/collections")


def _watchlist() -> dict:
    return yaml.safe_load((LIBRARY / "watchlist/meal.yaml").read_text())


def _groups() -> dict:
    return yaml.safe_load((LIBRARY / "base/groups.yaml").read_text())


def _episode(tmp_path: Path, policy: dict, *, capacity: int, groups: dict | None = None, delays=False, worlds=("w0",), vector=False):
    pack = copytree("configs/reference/lunchbox", tmp_path / "watchlist", ignore=ignore_patterns(".compiled"))
    copytree(LIBRARY / "base/levels", pack / "levels", dirs_exist_ok=True)
    copytree(LIBRARY / "watchlist/levels", pack / "levels", dirs_exist_ok=True)
    if groups is None:
        groups = _groups()
    groups["groups"]["groups"][0]["capacity"] = capacity
    policy["items"].update(arena_capacity=capacity, max_items_in_world=capacity)
    (pack / "groups.yaml").write_text(yaml.safe_dump(groups, sort_keys=False))
    (pack / "meal.yaml").write_text(yaml.safe_dump(policy, sort_keys=False))
    if delays:
        path = pack / "world.yaml"
        world = yaml.safe_load(path.read_text())
        world["stratum"]["temporal_support"] = "enabled"
        path.write_text(yaml.safe_dump(world))
    compiled = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    universe = CompiledUniverse.from_dict(compiled.to_dict())
    if vector:
        return start_vector_action_episode(universe, level="L0", worlds=worlds)
    return start_named_action_episode(universe, level="L0", worlds=worlds)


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
        subject_disclosure="hidden",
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


def _quiet_watchlist() -> tuple[dict, dict, dict]:
    """The watchlist without its own write to ``servings``."""
    policy, groups = _watchlist(), _groups()
    programs = policy["items"]["item_types"][0]["programs"]
    programs["eat"] = []
    return policy, groups, programs


def _seal_servings(env) -> None:
    """Withdraw the write permission once play has started, which leaves only the runtime check to deny a write.

    The compiler refuses a pack that declares this member sealed and writes it.
    """
    policies = env.vfs_registry._item_access_policies
    key = ("lunchbox", "servings")
    policies[key] = replace(policies[key], writable_by=())


@pytest.mark.parametrize("route", ["loop", "effect"])
def test_a_pack_that_writes_a_sealed_member_through_its_watchlist_is_refused(tmp_path: Path, route: str) -> None:
    policy, groups, programs = _quiet_watchlist()
    groups["groups"]["groups"][0]["members"][0]["writable_by"] = []
    write = {"modify": "item.servings", "value": "0.0"}
    if route == "loop":
        programs["mark"].append({"for_each": "watch", "do": [write]})
    else:
        _item_effect(groups, "wilt", on_spawn=[], on_tick=[write])
        programs["mark"].append({"spawn_effect": "wilt", "target": "self", "intensity": 1.0})
    with pytest.raises(CompilationError, match="lunchbox:servings.*denies engine write.*group 'lunchbox'"):
        _episode(tmp_path, policy, capacity=1, groups=groups)


@pytest.mark.parametrize("refused_sibling", [False, True])
def test_denied_effect_loop_sees_earlier_insert_and_rolls_back_admission(tmp_path: Path, refused_sibling: bool) -> None:
    policy, groups, programs = _quiet_watchlist()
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
    _seal_servings(env)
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
    policy, groups, programs = _quiet_watchlist()
    programs["mark"].extend([{"unplace": "item"}, {"spawn_effect": "nourished", "target": "target", "intensity": 1.0}])
    denied = {"for_each": "watch", "do": [{"modify": "item.servings", "value": "0.0"}]}
    groups["effects"]["effect_definitions"][0]["on_spawn"] = [
        {"modify": "energy", "value": "energy + 1.0"},
        {"spawn_item": "lunchbox", "position": "random", "quantity": 1, "do": [denied]},
    ]
    env, act = _episode(tmp_path, policy, capacity=2, groups=groups)
    _seal_servings(env)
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
    policy, groups, programs = _quiet_watchlist()
    _destination(policy, 0)
    _item_effect(groups, "wilt", on_spawn=[{"modify": "item.servings", "value": "0.0"}], on_tick=[])
    programs["mark"] = [{"spawn_effect": "wilt", "target": "where(uniform() > -1.0, destination, 1)", "intensity": 1.0}]
    env, act = _episode(tmp_path, policy, capacity=2, groups=groups)
    _seal_servings(env)
    rng = env.command_streams.world_rng(0, env.device)
    before = rng.get_state()
    with pytest.raises(PermissionError, match="lunchbox.servings"):
        act("MARK")
    assert torch.equal(rng.get_state(), before)


def _timer():
    policy, groups = _watchlist(), _groups()
    programs = policy["items"]["item_types"][0]["programs"]
    _item_effect(
        groups,
        "timer",
        on_spawn=[{"delay": "3", "do": [{"modify": "item.servings", "value": "item.servings - 0.25"}]}],
        on_tick=[],
    )
    timer = groups["effects"]["effect_definitions"][-1]
    timer.update(duration=6, subject_disclosure="visible", on_interrupt=[{"modify": "item.servings", "value": "item.servings - 0.5"}])
    spawn = {"spawn_effect": "timer", "target": "self", "intensity": 1.0}
    programs["mark"].extend(
        [
            spawn.copy(),
            {"delay": "4", "do": [{"modify": "item.servings", "value": "item.servings - 0.125"}]},
        ]
    )
    programs["report"] = [spawn]
    return policy, groups, programs, timer


def _servings(env, item):
    return env.vfs_registry.read_item("lunchbox", "servings", item.vfs_index, reader="engine")


def test_renew_then_interrupt_preserves_an_independent_delay_on_the_same_item(tmp_path):
    policy, groups, programs, timer = _timer()
    cancel = {"interrupt_effect": "timer", "target": "self", "which": "all", "if_absent": "ignore"}
    programs["forget"] = [cancel]
    # The departing instance is no longer selectable when its own interrupt hook runs.
    timer["on_interrupt"].append(cancel.copy())
    env, act = _episode(tmp_path, policy, groups=groups, capacity=1, delays=True)
    (item,) = env.item_manager.items_in_world(0)
    act("MARK")
    (before,) = env.effect_records_for_lane(0)
    assert before["duration_remaining"] == 5
    act("REPORT")
    (after,) = env.effect_records_for_lane(0)
    assert after["instance"] == before["instance"]
    assert after["duration_remaining"] == 5 and after["elapsed_ticks"] == 2
    assert after["item_instance"] == before["item_instance"] == 0
    act("FORGET")
    assert env.effect_records_for_lane(0) == ()
    assert _servings(env, item) == 0.5
    act("FORGET")
    assert _servings(env, item) == 0.5
    act("WAIT")
    assert _servings(env, item) == 0.375
    assert not env.delayed_commands.scheduler.pending


@pytest.mark.parametrize("worlds", [("left", "right"), ("right", "left")])
def test_expiry_cancels_only_the_original_items_effect_and_delay_across_reuse(tmp_path, worlds):
    policy, groups, programs, timer = _timer()
    policy["items"]["item_types"][0]["duration"] = 4
    timer["on_spawn"][0]["delay"] = "2"
    programs["mark"][-1]["delay"] = "3"
    programs["mark"].append(
        {
            "spawn_item": "lunchbox",
            "position": "self",
            "quantity": 1,
            "do": [{"spawn_effect": "timer", "target": "target", "intensity": 1.0}],
        }
    )
    env, act = _episode(tmp_path, policy, groups=groups, capacity=2, delays=True, worlds=worlds)
    left, right = worlds.index("left"), worlds.index("right")
    manager = env.item_manager
    # The first item in one world entered play three ticks before the others.
    (first,) = manager.items_in_world(left)
    for tick in range(3):
        manager.tick(tick, live=torch.tensor([name == "left" for name in worlds]))
    assert first.duration_remaining == 1
    act("MARK")
    _, other = manager.items_in_world(left)
    right_first, right_other = manager.items_in_world(right)
    assert [entry["item_instance"] for entry in env.effect_records_for_lane(left)] == [0, 1]
    act("WAIT")
    assert manager.item_at_row(first.vfs_index) is None
    assert not manager.collections.items(left, "watch", owner=None)
    replacement = manager.spawn_item(left, "lunchbox", (1, 0), env.global_tick)
    assert replacement.instance_id != first.instance_id
    assert manager.item_at_row(first.vfs_index) is replacement
    assert not manager.collections.add(left, "watch", first, slot=0, owner=None)
    assert [entry["item_instance"] for entry in env.effect_records_for_lane(left)] == [1]
    assert [entry["item_instance"] for entry in env.effect_records_for_lane(right)] == [0, 1]
    act("WAIT")
    assert [_servings(env, item) for item in (replacement, other, right_first, right_other)] == [1.0, 0.75, 0.75, 0.75]
    act("WAIT")
    assert [_servings(env, item) for item in (replacement, other, right_first, right_other)] == [1.0, 0.75, 0.625, 0.75]
    assert not env.delayed_commands.scheduler.pending


def test_an_already_drained_delay_keeps_its_original_generation(tmp_path):
    policy, groups, programs, _ = _timer()
    programs["mark"] = programs["mark"][-1:]
    env, act = _episode(tmp_path, policy, groups=groups, capacity=1, delays=True)
    act("MARK")
    dispatcher = env.delayed_commands
    # The scheduler no longer owns a drained batch, so cancellation cannot find it.
    due = dispatcher.scheduler.advance(4)
    assert len(due) == 1
    manager = env.item_manager
    (first,) = manager.items_in_world(0)
    manager.despawn_item(first.instance_id, env.global_tick)
    replacement = manager.spawn_item(0, "lunchbox", (0, 0), env.global_tick)
    assert first.vfs_index == replacement.vfs_index
    dispatcher._run(due, env.vfs_registry, env.effect_manager, manager, env.positions, env.affordance_layout, env.substrate, None)
    assert _servings(env, replacement) == 1.0


def test_denied_interruption_restores_instance_queue_membership_and_draws(tmp_path):
    policy, groups, programs = _quiet_watchlist()
    _destination(policy, 0)
    _item_effect(groups, "work", on_spawn=[{"delay": "1", "do": [{"modify": "energy", "value": "1.0"}]}], on_tick=[])
    groups["effects"]["effect_definitions"][-1]["on_interrupt"] = [
        {"modify": "energy", "value": "uniform()"},
        {"insert": "item", "into": "watch", "slot": 0},
        {"for_each": "watch", "do": [{"modify": "item.servings", "value": "0.0"}]},
    ]
    programs["mark"] = [{"spawn_effect": "work", "target": "self", "intensity": 1.0}]
    programs["eat"] = [
        {
            "interrupt_effect": "work",
            "target": "where(uniform() > -1.0, destination, 1)",
            "which": "oldest",
            "if_absent": "error",
        }
    ]
    env, act = _episode(tmp_path, policy, capacity=2, groups=groups, delays=True)
    _seal_servings(env)
    act("MARK")
    (subject,) = env.effect_manager.effects_in_world(0)
    pending = env.delayed_commands.scheduler.pending[1].copy()
    rng = env.command_streams.world_rng(0, env.device)
    before = rng.get_state()
    cursor = env.command_streams.cursors[0].copy()
    with pytest.raises(PermissionError, match="lunchbox.servings"):
        act("EAT")
    assert env.effect_manager.effects_in_world(0)[0] is subject
    assert env.delayed_commands.scheduler.pending[1] == pending
    assert not env.item_manager.collections.items(0, "watch", owner=None)
    assert env.vfs_registry.get("energy", reader="engine").item() == 0.0
    assert torch.equal(before, rng.get_state())
    assert env.command_streams.cursors[0] == cursor


@pytest.mark.parametrize(
    "which,value,survivors",
    [
        ("oldest", 0.625, [1]),
        ("newest", 0.75, [0]),
        ("all", 0.5625, []),
    ],
)
def test_interrupt_selects_once_and_runs_hooks_in_creation_order(tmp_path, which, value, survivors):
    policy, groups, programs, timer = _timer()
    timer["reapply_policy"] = "stack"
    groups["effects"]["max_active_effects"]["item"] = 2
    programs["mark"].append({"spawn_effect": "timer", "target": "self", "intensity": 2.0})
    programs["forget"] = [{"interrupt_effect": "timer", "target": "self", "which": which, "if_absent": "error"}]
    timer["on_interrupt"] = [
        {"modify": "item.servings", "value": "item.servings * 0.5 + intensity * 0.125"},
        {"spawn_effect": "timer", "target": "self", "intensity": 3.0},
    ]
    env, act = _episode(tmp_path, policy, capacity=1, groups=groups, delays=True)
    act("MARK")
    act("FORGET")
    (item,) = env.item_manager.items_in_world(0)
    assert _servings(env, item) == value
    records = env.effect_records_for_lane(0)
    assert [record["instance"] for record in records] == survivors + list(range(2, 4 - len(survivors)))
    assert not env.effect_manager.spawn_refusals
    pending = [job.effect_instance for jobs in env.delayed_commands.scheduler.pending.values() for job in jobs]
    assert pending.count(None) == 1
    assert {id_ for id_ in pending if id_ is not None} == {("w0", record["instance"]) for record in records}


def test_required_absent_effect_fails_without_drawing_or_mutating_a_sibling(tmp_path):
    policy, groups, programs, timer = _timer()
    _destination(policy, 0)
    programs["eat"] = [
        {
            "interrupt_effect": "timer",
            "target": "where(uniform() > -1.0, destination, 1)",
            "which": "all",
            "if_absent": "error",
        }
    ]
    env, act = _episode(tmp_path, policy, capacity=2, groups=groups, delays=True)
    rng = env.command_streams.world_rng(0, env.device)
    before = rng.get_state()
    assert not env.command_streams.cursors
    with pytest.raises(ValueError, match="interrupt_effect.*timer.*no live instance"):
        act("EAT")
    assert torch.equal(rng.get_state(), before)
    assert not env.command_streams.cursors


def test_full_collection_preserves_source_and_a_later_retry_is_independent(tmp_path):
    policy = _watchlist()
    agent_members(policy).append(dict(id="locker", type="collection", holds=["lunchbox"], capacity=1))
    programs = policy["items"]["item_types"][0]["programs"]
    programs["report"] = [
        {
            "if": "count(locker) < capacity(locker)",
            "then": [
                {"insert": "item", "into": "locker", "slot": 0},
                {"discard": "item", "from": "watch"},
                {"modify": "energy", "value": "uniform()"},
            ],
            "else": [{"modify": "last_reading", "value": "0.0"}],
        }
    ]
    env, step = _episode(tmp_path, policy, capacity=2, worlds=("left", "right"), vector=True)
    manager = env.item_manager
    first, second = (manager.items_in_world(lane)[0] for lane in (0, 1))
    blocker = manager.spawn_item(0, "lunchbox", (1, 0), env.global_tick)
    assert manager.collections.add(0, "locker", blocker, slot=0, owner=None)
    step(torch.tensor([env.action_ids["MARK"]] * 2))
    before = env.command_streams.world_rng(0, env.device).get_state()
    step(torch.tensor([env.action_ids["REPORT"]] * 2))
    assert manager.collections.items(0, "watch", owner=None) == (first,)
    assert manager.collections.items(0, "locker", owner=None) == (blocker,)
    assert manager.collections.items(1, "watch", owner=None) == ()
    assert manager.collections.items(1, "locker", owner=None) == (second,)
    assert env.vfs_registry.get("last_reading", reader="engine").tolist() == [0.0, -1.0]
    assert env.vfs_registry.get("energy", reader="engine")[0] == 0.0
    assert torch.equal(env.command_streams.world_rng(0, env.device).get_state(), before)
    assert 0 not in env.command_streams.cursors
    peer = env.command_streams.world_rng(1, env.device).get_state()
    assert manager.collections.remove(0, "locker", blocker, owner=None)
    step(torch.tensor([env.action_ids["REPORT"], env.action_ids["WAIT"]]))
    assert manager.collections.items(0, "watch", owner=None) == ()
    assert manager.collections.items(0, "locker", owner=None) == (first,)
    assert manager.collections.items(1, "locker", owner=None) == (second,)
    assert torch.equal(env.command_streams.world_rng(1, env.device).get_state(), peer)
    assert 0 in env.command_streams.cursors


def test_refused_spawn_in_a_full_pool_draws_no_position_or_body(tmp_path):
    policy = _watchlist()
    programs = policy["items"]["item_types"][0]["programs"]
    programs["mark"] = [{"spawn_item": "lunchbox", "quantity": 1, "position": "random", "do": [{"modify": "energy", "value": "uniform()"}]}]
    env, act = _episode(tmp_path, policy, capacity=1)
    placement = env.item_manager.world_rngs[0].get_state()
    act("MARK")
    assert env.item_manager.worlds[0].capacity_refusals["lunchbox"] == 1
    assert torch.equal(env.item_manager.world_rngs[0].get_state(), placement)
    assert not env.command_streams.cursors
    assert env.vfs_registry.get("energy", reader="engine").item() == 0.0


def test_failed_random_placement_keeps_the_next_draw_and_free_row(tmp_path):
    policy = _watchlist()
    programs = policy["items"]["item_types"][0]["programs"]
    programs["mark"] = [{"spawn_item": "lunchbox", "quantity": 1, "position": "random", "do": []}]
    env, act = _episode(tmp_path, policy, capacity=3)
    manager = env.item_manager
    manager.spawn_item(0, "lunchbox", (1, 0), env.global_tick)
    before = manager.world_rngs[0].get_state()
    with pytest.raises(RuntimeError, match="free position"):
        act("MARK")
    assert torch.equal(before, manager.world_rngs[0].get_state())
    assert manager.worlds[0].free_rows == {2}


def test_full_target_inside_effect_restores_source_charge_and_next_draw(tmp_path):
    policy, groups, programs, timer = _timer()
    agent_members(policy).append(dict(id="locker", type="collection", holds=["lunchbox"], capacity=1))
    timer["on_interrupt"] = [
        {"modify": "energy", "value": "uniform()"},
        {"discard": "item", "from": "watch"},
        {"insert": "item", "into": "locker", "slot": 0},
    ]
    programs["forget"] = [{"interrupt_effect": "timer", "target": "self", "which": "all", "if_absent": "error"}]
    env, act = _episode(tmp_path, policy, capacity=2, groups=groups, delays=True)
    act("MARK")
    manager = env.item_manager
    (owner,) = manager.items_in_world(0)
    other = manager.spawn_item(0, "lunchbox", (1, 0), env.global_tick)
    assert manager.collections.add(0, "locker", other, slot=0, owner=None)
    before = env.command_streams.cursors[0].copy()
    timer_record = env.effect_records_for_lane(0)
    with pytest.raises(ValueError, match="cannot insert"):
        act("FORGET")
    assert manager.collections.items(0, "watch", owner=None) == (owner,)
    assert manager.collections.items(0, "locker", owner=None) == (other,)
    assert env.vfs_registry.get("energy", reader="engine").item() == 0.0
    assert env.command_streams.cursors[0] == before
    assert env.effect_records_for_lane(0) == timer_record
    assert set(env.delayed_commands.scheduler.pending) == {3, 4}
