"""The declared bag drives real command pipelines and item lifetime."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.command_namespace import command_compiler
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.item_episode import place_agents_at_origin, place_start_item_at_origin
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from tests.test_townlet.utils.builders import make_vectorized_env_from_pack
from townlet.config.effects_config import CommandConfig
from townlet.effects.context import ExecutionContext
from townlet.effects.parser import CommandParser
from townlet.effects.schema import CommandNode, CommandType
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError


def _environment(tmp_path: Path, *, use: list[dict], temporal: bool = False):
    pack = tmp_path / "pack"
    shutil.copytree(Path("configs/test/items_smoke"), pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "items.yaml"
    data = yaml.safe_load(path.read_text())
    next(t for t in data["items"]["item_types"] if t["id"] == "medkit")["programs"]["use"] = use
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    if temporal:
        stratum = pack / "stratum.yaml"
        data = yaml.safe_load(stratum.read_text())
        data["stratum"]["temporal_support"] = "enabled"
        stratum.write_text(yaml.safe_dump(data, sort_keys=False))
        level = pack / "levels" / "L0_smoke" / "level.yaml"
        data = yaml.safe_load(level.read_text())
        data["level"].update(active_temporal=True, day_length=24)
        level.write_text(yaml.safe_dump(data, sort_keys=False))
    env = make_vectorized_env_from_pack(pack, level_name="L0_smoke", num_agents=2, device="cpu")
    start_manual_episode(env)
    return env


def _carry(env, world: int, kind: str):
    item = env.item_manager.spawn_item(world, kind, (2, 1), current_tick=0)
    assert item is not None and env.item_manager.collections.add(world, "bag", item, slot=None, owner=None)
    assert env.item_manager.attach_item(item.instance_id, index=world, is_item=False) is item
    return item


REMOVE = {"remove_item": "item"}


def _freshness_pack(tmp_path: Path, *, holds: list[str]) -> Path:
    pack = tmp_path / "fruit"
    shutil.copytree(Path("configs/test/items_smoke"), pack, ignore=shutil.ignore_patterns(".compiled"))
    place_start_item_at_origin(pack, "L0_smoke", "apple")
    path = pack / "groups.yaml"
    groups = yaml.safe_load(path.read_text())
    bag = next(member for member in agent_members(groups) if member["id"] == "bag")
    bag["holds"] = holds
    items_path = pack / "items.yaml"
    items = yaml.safe_load(items_path.read_text())
    for provider in items["items"]["item_types"]:
        if provider["id"] not in holds:
            provider["programs"] = {}
    items_path.write_text(yaml.safe_dump(items, sort_keys=False))
    path.write_text(yaml.safe_dump(groups, sort_keys=False))
    path = pack / "actions.yaml"
    actions = yaml.safe_load(path.read_text())
    loop = {"for_each": "bag", "do": [{"modify": "item.freshness", "value": "item.freshness - 1.0"}]}
    actions["actions"]["custom_actions"].append(
        dict(name="RIPEN", description="Ripen the fruit", when="true", writes=[], source_affordance=None, commands=[loop])
    )
    path.write_text(yaml.safe_dump(actions, sort_keys=False))
    path = pack / "levels" / "L0_smoke" / "level.yaml"
    level = yaml.safe_load(path.read_text())
    level["level"]["enabled_actions"]["custom"].append("RIPEN")
    path.write_text(yaml.safe_dump(level, sort_keys=False))
    return pack


@pytest.mark.parametrize("reload", [False, True])
def test_inventory_loop_can_read_and_write_a_member_shared_by_the_allowed_groups(tmp_path: Path, monkeypatch, reload: bool) -> None:
    universe = UniverseCompiler().compile(_freshness_pack(tmp_path, holds=["apple"]), use_cache=False)
    if reload:
        artifact = tmp_path / "fruit.msgpack"
        universe.save_to_cache(artifact)
        universe = CompiledUniverse.load_from_cache(artifact)
    env = create_world_environment(universe, level="L0_smoke", worlds=("untouched", "active"), device="cpu")
    place_agents_at_origin(env, monkeypatch)
    _, step = start_manual_episode(env)
    step(torch.tensor([env.action_ids["GET"], env.action_ids["GET"]]))

    def freshness() -> list[float]:
        return [
            env.vfs_registry.read_item("apple", "freshness", item.vfs_index, reader="engine")
            for world in range(2)
            for item in env.item_manager.collections.items(world, "bag", owner=None)
        ]

    before = freshness()
    assert len(before) == 2
    step(torch.tensor([env.action_ids["WAIT"], env.action_ids["RIPEN"]]))
    assert freshness() == [before[0], before[1] - 1]


def test_inventory_loop_refuses_a_member_absent_from_one_allowed_group(tmp_path: Path) -> None:
    with pytest.raises(CompilationError) as refused:
        UniverseCompiler().compile(_freshness_pack(tmp_path, holds=["apple", "medkit"]), use_cache=False)
    message = str(refused.value)
    assert "actions.yaml:" in message and "item.freshness" in message


def test_a_restricted_bag_does_not_narrow_the_binding_of_an_item_effect(tmp_path: Path) -> None:
    pack = _freshness_pack(tmp_path, holds=["apple"])
    path = pack / "effects.yaml"
    data = yaml.safe_load(path.read_text())
    wear = next(row for row in data["effects"]["effect_definitions"] if row["id"] == "wear_and_tear")
    wear["on_tick"] = [{"modify": "item.condition", "value": "item.freshness"}]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(CompilationError) as refused:
        UniverseCompiler().compile(pack, use_cache=False)
    message = str(refused.value)
    assert "effects.yaml:" in message and "item.freshness" in message
    assert "actions.yaml:" not in message


def test_remove_item_frees_only_the_context_item_and_arms_its_one_respawn(tmp_path: Path) -> None:
    env = _environment(tmp_path, use=[REMOVE])
    other = _carry(env, 0, "medkit")
    item = _carry(env, 1, "medkit")
    assert item.vfs_index != item.instance_id
    assert env.item_handler.execute("USE_SLOT_0", world=1, current_tick=6)
    world = env.item_manager.worlds[1]
    assert item.vfs_index in world.free_rows
    assert item.vfs_index not in world.by_row
    assert item.instance_id not in env.item_manager.live_items
    assert env.vfs_registry.get_item_profile_for_index(item.vfs_index) is None
    assert env.item_manager.collections.get(1, "bag", 0, owner=None) is None
    assert not env.item_manager.collections.contains(1, "bag", item, owner=None)
    assert world.cooldown_until == {"medkit": 56}
    assert world.respawn_timers == {"medkit": 206}
    assert env.item_manager.collections.get(0, "bag", 0, owner=None) is other
    assert env.item_manager.worlds[0].by_row[other.vfs_index] is other and not env.item_manager.is_placed(other)
    assert not env.item_manager.worlds[0].respawn_timers


def test_inventory_loop_in_an_item_pipeline_visits_each_held_instance_of_the_acting_world(tmp_path: Path) -> None:
    env = _environment(tmp_path, use=[{"for_each": "bag", "do": [REMOVE]}])
    other = _carry(env, 0, "coin")
    medkit = _carry(env, 1, "medkit")
    middle = _carry(env, 1, "coin")
    apple = _carry(env, 1, "apple")
    env.item_manager.despawn_item(middle.instance_id, 2)
    assert env.item_handler.execute("USE_SLOT_0", world=1, current_tick=3)
    assert not env.item_manager.collections.items(1, "bag", owner=None)
    assert env.item_manager.collections.count(1, "bag", None, owner=None) == 0
    assert medkit.instance_id not in env.item_manager.live_items
    assert apple.instance_id not in env.item_manager.live_items
    assert env.item_manager.worlds[0].by_row[other.vfs_index] is other and not env.item_manager.is_placed(other)


def test_inventory_iteration_does_not_follow_a_removed_self_into_a_reused_row(tmp_path: Path) -> None:
    loop = {
        "for_each": "bag",
        "do": [
            {
                "if": "item.condition > 10.0",
                "then": [REMOVE],
                "else": [
                    {"spawn_item": "apple", "quantity": 1, "position": "target", "do": []},
                    {"spawn_effect": "wear_and_tear", "target": "self", "intensity": 1.0},
                    {"spawn_item": "apple", "quantity": 1, "position": "self", "do": []},
                    {"delay": "1", "do": [{"modify": "item.condition", "value": "item.condition + 1.0"}]},
                    {"modify": "item.condition", "value": "item.condition - 1.0"},
                ],
            }
        ],
    }
    env = _environment(tmp_path, use=[loop], temporal=True)
    owner = _carry(env, 1, "medkit")
    coin = _carry(env, 1, "coin")
    env.vfs_registry.write_item("coin", "condition", 5.0, coin.vfs_index, writer="engine")
    before = len(env.item_manager.items_in_world(1))
    assert env.item_handler.execute("USE_SLOT_0", world=1, current_tick=3)
    # The second iteration may still act on the coin or spawn at its location.
    # It must never address the new occupant of the owner's row.
    replacement = env.item_manager.item_at_row(owner.vfs_index)
    assert replacement is not None and replacement.item_type == "apple"
    assert len(env.item_manager.items_in_world(1)) == before
    assert owner.vfs_index not in env.effect_manager.item_effects
    assert not env.delayed_commands.scheduler.pending
    assert env.vfs_registry.read_item("coin", "condition", coin.vfs_index, reader="engine") == 4.0


def test_remove_requires_a_bound_item_in_the_same_live_world(tmp_path: Path) -> None:
    env = _environment(tmp_path, use=[REMOVE])
    item = _carry(env, 1, "coin")
    command = CommandNode(type=CommandType.REMOVE_ITEM)
    ctx = ExecutionContext(vfs_registry=env.vfs_registry, item_manager=env.item_manager, self_index=0)
    with pytest.raises(ValueError, match="bound item"):
        env.command_executor.execute(command, ctx)
    foreign = ctx.copy(target_is_item=True, target_index=item.vfs_index)
    with pytest.raises(ValueError, match="world"):
        env.command_executor.execute(command, foreign)
    masked = foreign.copy(self_index=1, write_mask=torch.tensor([True, False]))
    env.command_executor.execute(command, masked)
    assert env.item_manager.collections.get(1, "bag", 0, owner=None) is item


def test_branching_from_an_old_context_does_not_rebind_to_a_reused_item_row(tmp_path: Path) -> None:
    env = _environment(tmp_path, use=[])
    item = _carry(env, 1, "coin")
    context = ExecutionContext(
        vfs_registry=env.vfs_registry, item_manager=env.item_manager, self_index=item.vfs_index, self_is_item=True, target_index=1
    )
    remove = CommandNode(type=CommandType.REMOVE_ITEM)
    env.command_executor.execute(remove, context)
    replacement = _carry(env, 1, "coin")
    assert replacement.vfs_index == item.vfs_index
    env.command_executor.execute(remove, context.copy(write_mask=torch.tensor([True, True])))
    assert env.item_manager.live_items[replacement.instance_id] is replacement


def test_removing_a_delay_owner_cancels_already_due_work_on_other_items(tmp_path: Path) -> None:
    loop = {"for_each": "bag", "do": [{"delay": "1", "do": [REMOVE]}]}
    env = _environment(tmp_path, use=[loop], temporal=True)
    owner = _carry(env, 1, "medkit")
    coin = _carry(env, 1, "coin")
    assert env.item_handler.execute("USE_SLOT_0", world=1, current_tick=0)
    env.delayed_commands.advance(
        1,
        vfs_registry=env.vfs_registry,
        effect_manager=env.effect_manager,
        item_manager=env.item_manager,
        agent_positions=env.positions,
        affordance_layout=env.affordance_layout,
        substrate=env.substrate,
        live=torch.ones(2, dtype=torch.bool),
    )
    assert owner.instance_id not in env.item_manager.live_items
    assert env.item_manager.live_items[coin.instance_id] is coin
    assert not env.delayed_commands.scheduler.pending


def test_a_delayed_inventory_command_cannot_follow_an_arena_row_into_a_new_instance(tmp_path: Path) -> None:
    env = _environment(tmp_path, use=[], temporal=True)
    item = _carry(env, 1, "coin")
    scheduler = env.delayed_commands.scheduler
    context = ExecutionContext(
        vfs_registry=env.vfs_registry,
        target_index=1,
        item_manager=env.item_manager,
        scheduler=scheduler,
    )

    def schedule(ticks, body):
        cfg = CommandConfig.model_validate({"for_each": "bag", "do": [{"delay": str(ticks), "do": body}]})
        command = command_compiler({"item.condition": "float"}, collections=env.item_manager.catalog.collections).compile_command(
            CommandParser().parse_command(cfg)
        )
        env.command_executor.execute(command, context)

    # The first and third jobs are already out of the scheduler when the first
    # removes the coin. The second creates another coin in exactly that row.
    schedule(1, [REMOVE])
    scheduler.schedule(
        [CommandNode(type=CommandType.SPAWN_ITEM, item_type="coin", quantity=1, position=[2, 1])],
        1,
        scope="agent",
        entity_id=1,
        world=1,
    )
    schedule(1, [REMOVE])
    schedule(2, [REMOVE])
    env.delayed_commands.advance(
        1,
        vfs_registry=env.vfs_registry,
        effect_manager=env.effect_manager,
        item_manager=env.item_manager,
        agent_positions=env.positions,
        affordance_layout=env.affordance_layout,
        substrate=env.substrate,
        live=torch.ones(2, dtype=torch.bool),
    )
    replacement = env.item_manager.item_at_row(item.vfs_index)
    assert replacement is not None and replacement.instance_id != item.instance_id
    assert replacement.item_type == "coin"
    assert not scheduler.pending


def test_removing_an_item_during_its_effect_tick_cancels_sibling_ticks_and_expiry_hooks(tmp_path: Path, monkeypatch) -> None:
    env = _environment(tmp_path, use=[])
    item = _carry(env, 1, "coin")
    effects = env.effect_manager
    # The older effect ticks first, so the sibling has not ticked when the item goes.
    removal = effects.spawn_effect("food_decay", item.vfs_index, 1.0, 0, vfs_registry=env.vfs_registry, item_manager=env.item_manager)
    sibling = effects.spawn_effect("wear_and_tear", item.vfs_index, 1.0, 0, vfs_registry=env.vfs_registry, item_manager=env.item_manager)
    definition = effects.catalog.effects["food_decay"]
    monkeypatch.setattr(definition, "on_despawn", definition.on_tick)
    monkeypatch.setattr(definition, "on_tick", [CommandNode(type=CommandType.REMOVE_ITEM)])
    removal.duration_remaining = 1
    effects.tick(env.vfs_registry, current_step=1, item_manager=env.item_manager)
    assert sibling.elapsed_ticks == 0
    assert item.vfs_index not in effects.item_effects
    assert item.instance_id not in env.item_manager.live_items
