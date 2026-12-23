"""A scratch viewer owns an independent live graph, including object references."""

from pathlib import Path

import pytest
import yaml

from tests.test_townlet.helpers.config_builder import copy_config_pack
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.environment.viewer_world import ViewerWorld
from townlet.universe.behavior_check import _restore_branch, _world_state
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler


def _viewer(universe: CompiledUniverse) -> ViewerWorld:
    worlds = ("check",)
    env = ViewerWorld.from_universe(
        universe,
        level_name="L0_smoke",
        num_agents=1,
        device="cpu",
        world_roster=WorldRosterDeclaration(worlds),
        training_seed=42,
        lane_world_ids=worlds,
    )
    env.begin_viewer_episode()
    return env


def test_branch_rebuilds_its_own_pending_capacity(tmp_path: Path) -> None:
    pack = copy_config_pack(Path("configs/test/items_smoke"), tmp_path)
    path = pack / "stratum.yaml"
    document = yaml.safe_load(path.read_text())
    document["stratum"]["temporal_support"] = "enabled"
    path.write_text(yaml.safe_dump(document))
    path = pack / "effects.yaml"
    document = yaml.safe_load(path.read_text())
    document["effects"]["execution_limits"]["max_pending_per_world"] = 1
    path.write_text(yaml.safe_dump(document))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    source, branch = _viewer(universe), _viewer(universe)
    origin = source.delayed_commands.scheduler
    replica = branch.delayed_commands.scheduler
    origin.schedule([], 2, scope="agent", entity_id=0, world=0)
    _restore_branch(source, branch)
    with pytest.raises(RuntimeError, match="max_pending_per_world"):
        replica.schedule([], 2, world=0)
    replica.cancel("agent", 0)
    replica.schedule([], 3, world=0)
    assert list(origin.pending) == [2] and list(replica.pending) == [3]


def test_branch_ticks_its_own_effects_in_the_same_order(tmp_path: Path) -> None:
    pack = copy_config_pack(Path("configs/test/items_smoke"), tmp_path)
    path = pack / "effects.yaml"
    document = yaml.safe_load(path.read_text())
    effects = {effect["id"]: effect for effect in document["effects"]["effect_definitions"]}
    effects["wear_and_tear"]["on_tick"] = [{"modify": "money", "value": "money + 10.0"}]
    effects["food_decay"]["on_tick"] = [{"modify": "money", "value": "(money + 1.0) * 2.0"}]
    path.write_text(yaml.safe_dump(document))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    source, branch = _viewer(universe), _viewer(universe)

    def tick(env: ViewerWorld) -> float:
        env.effect_manager.tick(vfs_registry=env.vfs_registry, current_step=1, item_manager=env.item_manager)
        return env.vfs_registry.get("money", reader="engine").item()

    first, second = source.item_manager.items_in_world(0)[:2]
    for effect, item in (("item_break", first), ("wear_and_tear", second), ("food_decay", first)):
        assert source.effect_manager.spawn_effect(
            effect, item.vfs_index, 1.0, 0, vfs_registry=source.vfs_registry, item_manager=source.item_manager
        )
    _restore_branch(source, branch)
    assert tick(branch) == 22.0
    assert [effect.elapsed_ticks for effect in source.effect_manager.effects_in_world(0)] == [0, 0, 0]
    assert tick(source) == 22.0


def test_branch_restores_references_to_its_own_instances_after_row_reuse(tmp_path: Path) -> None:
    pack = copy_config_pack(Path("configs/test/items_smoke"), tmp_path)
    path = pack / "groups.yaml"
    document = yaml.safe_load(path.read_text())
    groups = {group["name"]: group for group in document["groups"]["groups"]}
    for owner, member in (("medkit", "contents"), ("agent", "watchlist"), ("energy_station", "waiting")):
        groups[owner]["members"].append({"id": member, "type": "collection", "capacity": 2, "holds": ["apple"]})
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    universe = UniverseCompiler().compile(pack, use_cache=False)
    source, branch = _viewer(universe), _viewer(universe)
    manager = source.item_manager
    kit = next(item for item in manager.items_in_world(0) if item.item_type == "medkit")
    food = next(item for item in manager.items_in_world(0) if item.item_type == "apple")
    static = ("watchlist", "bag", "energy_station.waiting")
    for member in static:
        assert manager.collections.add(0, member, food, slot=1, owner=None)
    assert manager.collections.add(0, "item.contents", food, slot=1, owner=kit)
    assert manager.attach_item(food.instance_id, index=kit.vfs_index, is_item=True) is food
    manager.place_item(kit.instance_id, (3, 4))
    before = _world_state(source)
    _restore_branch(source, branch)
    assert before == _world_state(branch)

    replica = branch.item_manager
    copied_kit = replica.item_at_row(kit.vfs_index)
    copied_food = replica.item_at_row(food.vfs_index)
    assert copied_kit is not None and copied_kit is not kit
    assert copied_food is not None and copied_food is not food
    for member in static:
        assert replica.collections.get(0, member, 1, owner=None) is copied_food
    assert replica.collections.get(0, "item.contents", 1, owner=copied_kit) is copied_food

    assert replica.spatial_origin(copied_food) == (3, 4)
    replica.place_item(copied_kit.instance_id, (4, 0))
    assert replica.spatial_origin(copied_food) == (4, 0)
    assert manager.spatial_origin(food) == (3, 4)
    replica.despawn_item(copied_kit.instance_id, 0)
    replacement = replica.spawn_item(0, "coin", (0, 1), 0)
    assert replacement is not None and replacement.vfs_index == kit.vfs_index
    assert replica.spatial_origin(copied_food) is None
    assert _world_state(branch) != before and _world_state(source) == before
    _restore_branch(source, branch)
    assert _world_state(branch) == before
