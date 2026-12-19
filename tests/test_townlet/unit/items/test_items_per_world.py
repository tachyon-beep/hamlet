"""Items are per world (S1: the batch is N independent worlds).

One `ItemManager` used to serve every world: a pickup in world 0 hid an exclusive item
from every world, and spawn positions, capacity, respawn timers and item-scope state were
all shared. Each world now owns its own item lifecycle (`WorldItemState`) and its own block
of the flat item arena (row = world * items_per_world + slot). Also covered here, absorbed
by the same change: items spawn on continuous substrates, a carried item publishes a
token and a state row at its holder's position, and grid-cell placements are checked
against the substrate at compile time.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.declaration_docs import geometry_only_arena
from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet._fixtures.spatial import no_position_reads
from tests.test_townlet.helpers.config_builder import copy_config_pack
from tests.test_townlet.helpers.manual_episode import start_manual_episode
from tests.test_townlet.helpers.meter_registry import meter_registry
from tests.test_townlet.utils.builders import command_streams, item_world_context, make_grid2d_substrate, make_vectorized_env_from_pack
from townlet.config.items_config import (
    GroundSource,
    ItemAppearanceRuleConfig,
    ItemsAppearanceConfig,
    ItemsCatalogConfig,
    ItemTypeConfig,
    ObjectAction,
)
from townlet.effects.context import ExecutionContext
from townlet.effects.executor import CommandExecutor
from townlet.effects.schema import CommandNode, CommandType
from townlet.items.action_handlers import ItemActionHandler
from townlet.substrate.continuous import ContinuousSubstrate
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError, CompilationErrorCollector
from townlet.universe.validation.semantics import validate_item_placements
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.namespace import CommandSymbols, Namespace
from townlet.vfs.profiles import CompiledItemProfile, CompiledVariable
from townlet.vfs.random_draws import VFSWorldContext
from townlet.vfs.registry import VariableRegistry
from townlet.world.expression import ExpressionParser

DEVICE = torch.device("cpu")
ITEMS_SMOKE = Path("configs/test/items_smoke")
LEVEL = "L0_smoke"


# --------------------------------------------------------------------------- fixtures


def _catalog() -> ItemsCatalogConfig:
    return ItemsCatalogConfig(
        collections=(CollectionSpec("agent", "agent", "pouch", 1, ("gem",)),),
        projection="pouch",
        actions=[
            ObjectAction(
                name="GRAB",
                description=None,
                source=GroundSource(type="ground", at="here"),
                where="count(pouch) < capacity(pouch)",
                run="take",
            )
        ],
        version="1.0",
        item_types=[
            ItemTypeConfig(
                capacity=4,
                id="gem",
                name="Gem",
                icon="g",
                item_profile="gem",
                duration=None,
                cooldown=None,
                programs={"take": [{"insert": "item", "into": "pouch", "slot": None}, {"unplace": "item"}]},
            )
        ],
        arena_capacity=4,
        max_items_in_world=3,
    )


def _profile() -> CompiledItemProfile:
    return CompiledItemProfile(
        profile_name="gem",
        variables=[
            CompiledVariable(
                bounds=None,
                readable_by=("engine", "agent"),
                writable_by=("engine",),
                name="shine",
                lifetime="episode",
                type="float",
                ast=None,
                initial_value=1.0,
                result_type="float",
                exposed_to=("agent",),
            )
        ],
    )


def _registry(num_worlds: int, items_per_world: int) -> VariableRegistry:
    return VariableRegistry([], num_worlds, DEVICE, items_per_world=items_per_world, item_profiles={"gem": _profile()})


def _manager(*, num_worlds: int = 2, items_per_world: int = 4, registry: VariableRegistry | None = None, substrate=None, actions=False):
    catalog = _catalog()
    symbols = None
    if actions:
        registry = _registry(num_worlds, items_per_world)
        namespace = Namespace(variables=[], item_profiles={"gem": {"shine": "scalar"}}).with_collections(
            collections=catalog.collections, item_groups=("gem",)
        )
        symbols = CommandSymbols(namespace=namespace, expressions={}, time_enabled=True)
    return make_item_manager(
        catalog=catalog,
        symbols=symbols,
        items_per_world=items_per_world,
        world_context=item_world_context(num_worlds),
        substrate=substrate if substrate is not None else make_grid2d_substrate(width=5, height=5),
        device=DEVICE,
        vfs_registry=registry,
    )


def test_item_streams_use_each_worlds_own_episode_cursor() -> None:
    manager = _manager()
    starting = item_world_context(2, episode=7)
    manager.reset_state(starting)
    before = [rng.initial_seed() for rng in manager.world_rngs]
    changed = VFSWorldContext(training_seed=starting.training_seed, world_ids=starting.world_ids, world_episode_seqs=(7, 9))
    manager.reset_state(changed)
    after = [rng.initial_seed() for rng in manager.world_rngs]
    assert before[0] == after[0]
    assert before[1] != after[1]
    manager.reset_state(starting)
    assert [rng.initial_seed() for rng in manager.world_rngs] == before


def _handler(manager, position: torch.Tensor) -> ItemActionHandler:
    spatial = no_position_reads(manager.num_worlds)
    return ItemActionHandler(
        manager=manager,
        enabled=frozenset(action.name for action in manager.catalog.actions),
        command_executor=CommandExecutor(),
        vfs_registry=manager.vfs_registry,
        effect_manager=None,
        streams=command_streams(manager.num_worlds),
        scheduler=manager.scheduler,
        substrate=manager.substrate,
        agent_positions=lambda: position.expand(manager.num_worlds, -1),
        affordance_layout=spatial["affordance_layout"],
    )


def _appearance(**rule) -> ItemsAppearanceConfig:
    return ItemsAppearanceConfig(
        version="1.0", items=[ItemAppearanceRuleConfig(item_type="gem", **{"schedule": None, "max_total": None, "when": None, **rule})]
    )


def _row_of(env, obs: torch.Tensor, type_name: str, slot_index: int, world: int) -> list[float]:
    for name, slot, start, end in env.token_spec.row_layout():
        if name == type_name and slot == slot_index:
            return obs[world, start:end].tolist()
    raise KeyError((type_name, slot_index))


def _element_row(env, obs: torch.Tensor, filler_ref: str, world: int) -> list[float]:
    element_type = env.token_spec.get_type("variable_element")
    for name, slot, start, end in env.token_spec.row_layout():
        if name == "variable_element" and element_type.slot_bindings[slot].filler_ref == filler_ref:
            return obs[world, start:end].tolist()
    raise KeyError(filler_ref)


def _lane(env, type_name: str, feature: str) -> int:
    layout = next(t for t in env.token_spec.compact_layout().types if t.type_name == type_name)
    return layout.dynamic_features.index(feature)


# --------------------------------------------------------------------------- pickup


def test_unplacing_a_referenced_item_leaves_world_1s_item_on_the_ground() -> None:
    manager = _manager(actions=True)
    gem0 = manager.spawn_item(0, "gem", (2, 2), current_tick=0)
    gem1 = manager.spawn_item(1, "gem", (2, 2), current_tick=0)
    assert gem0 is not None and gem1 is not None
    here = torch.tensor([2, 2])

    assert manager.items_at(0, here) == [gem0]
    handler = _handler(manager, here)
    assert handler.execute("GRAB", world=0, current_tick=0)
    assert manager.projected_slot(gem0) == 0 and manager.spatial_origin(gem0) is None
    assert manager.worlds[0].active == {} and manager.worlds[0].by_row == {gem0.vfs_index: gem0}
    # World 1's own gem is untouched and still on its ground, so world 1's agent can take it.
    assert manager.worlds[1].active == {gem1.instance_id: gem1}
    assert manager.items_at(1, here) == [gem1]
    assert handler.execute("GRAB", world=1, current_tick=0)
    assert manager.collections.contains(1, "pouch", gem1, owner=None) and not manager.collections.contains(1, "pouch", gem0, owner=None)


def test_every_world_spawns_its_own_level_start_items() -> None:
    env = make_vectorized_env_from_pack(ITEMS_SMOKE, level_name=LEVEL, num_agents=3, device=DEVICE)
    start_manual_episode(env)
    per_world = [sorted(item.item_type for item in env.item_manager.items_in_world(world)) for world in range(3)]
    assert per_world[0] == ["apple", "apple", "apple", "medkit"]
    assert per_world[1] == per_world[0] and per_world[2] == per_world[0]
    for world in range(3):
        rows = [item.vfs_index for item in env.item_manager.items_in_world(world)]
        assert all(env.vfs_registry.item_world(row) == world for row in rows)


# --------------------------------------------------------------------------- lifecycle


def test_spawning_capacity_and_arena_rows_are_per_world() -> None:
    manager = _manager(items_per_world=2)
    assert manager.spawn_item(0, "gem", (0, 0), 0) is not None
    assert manager.spawn_item(0, "gem", (1, 0), 0) is not None
    assert manager.spawn_item(0, "gem", (2, 0), 0) is None  # world 0 is at capacity
    second = manager.spawn_item(1, "gem", (0, 0), 0)  # world 1 is not
    assert second is not None
    assert sorted(item.vfs_index for item in manager.items_in_world(0)) == [0, 1]
    assert second.vfs_index == 2  # world 1's block starts at items_per_world


def test_respawn_timers_are_per_world() -> None:
    manager = _manager(items_per_world=2)
    appearance = _appearance(spawn_count=1, placement={"mode": "random"}, schedule={"type": "periodic", "period": 5})
    manager.spawn_initial_items(appearance, current_tick=0)
    assert [len(manager.items_in_world(world)) for world in range(2)] == [1, 1]

    (gem0,) = manager.items_in_world(0)
    manager.despawn_item(gem0.instance_id, current_tick=1)
    assert manager.worlds[0].respawn_timers == {"gem": 6}
    assert manager.worlds[1].respawn_timers == {}

    manager.process_respawns(6, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    assert [len(manager.items_in_world(world)) for world in range(2)] == [1, 1]
    assert manager.worlds[0].rule_spawn_counts == {"rule_0_gem": 2}
    assert manager.worlds[1].rule_spawn_counts == {"rule_0_gem": 1}


def test_cooldowns_are_per_world() -> None:
    catalog = _catalog()
    catalog.item_types[0].cooldown = 10
    manager = make_item_manager(
        catalog=catalog, items_per_world=4, world_context=item_world_context(2), substrate=make_grid2d_substrate(), device=DEVICE
    )
    gem = manager.spawn_item(0, "gem", (0, 0), 0)
    assert gem is not None
    manager.despawn_item(gem.instance_id, current_tick=1)
    assert manager.spawn_item(0, "gem", (0, 0), 2) is None  # world 0 cools down
    assert manager.spawn_item(1, "gem", (0, 0), 2) is not None  # world 1 never despawned one


def test_a_rejected_spawn_predicate_arms_the_timer_only_in_the_rejecting_world() -> None:
    # The predicate reads the energy meter, which is registry state.
    registry, energy = meter_registry({"energy": torch.tensor([0.9, 0.1])}, items_per_world=2, item_profiles={"gem": _profile()})
    manager = _manager(items_per_world=2, registry=registry)
    appearance = _appearance(
        spawn_count=1,
        placement={"mode": "random"},
        schedule={"type": "periodic", "period": 3},
        when="energy > 0.5",
    )
    appearance.items[0].when_ast = ExpressionParser().parse("energy > 0.5")
    manager.spawn_initial_items(appearance, current_tick=0)
    assert [len(manager.items_in_world(world)) for world in range(2)] == [1, 0]
    assert manager.worlds[0].respawn_timers == {}
    assert manager.worlds[1].respawn_timers == {"gem": 3}

    energy["energy"].copy_(torch.tensor([0.1, 0.9]))
    manager.process_respawns(3, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    assert [len(manager.items_in_world(world)) for world in range(2)] == [1, 1]


# --------------------------------------------------------------------------- item-scope state and effects


def test_item_scope_state_is_per_world() -> None:
    registry = _registry(num_worlds=2, items_per_world=4)
    manager = _manager(items_per_world=4, registry=registry)
    gem0 = manager.spawn_item(0, "gem", (0, 0), 0, initial_state={"shine": 0.25})
    gem1 = manager.spawn_item(1, "gem", (0, 0), 0)
    assert gem0 is not None and gem1 is not None
    assert registry.item_vfs is not None and tuple(registry.item_vfs.shape) == (8, 1)
    assert (registry.item_world(gem0.vfs_index), registry.item_world(gem1.vfs_index)) == (0, 1)
    assert registry.read_item("gem", "shine", gem0.vfs_index, reader="engine") == pytest.approx(0.25)
    assert registry.read_item("gem", "shine", gem1.vfs_index, reader="engine") == pytest.approx(1.0)

    manager.despawn_item(gem0.instance_id, current_tick=1)
    assert registry.get_item_profile_for_index(gem0.vfs_index) is None
    assert registry.get_item_profile_for_index(gem1.vfs_index) == "gem"


def test_an_item_write_in_world_0_never_touches_world_1() -> None:
    registry = _registry(num_worlds=2, items_per_world=4)
    manager = _manager(items_per_world=4, registry=registry)
    gem0 = manager.spawn_item(0, "gem", (0, 0), 0)
    gem1 = manager.spawn_item(1, "gem", (0, 0), 0)
    assert gem0 is not None and gem1 is not None
    context = ExecutionContext(vfs_registry=registry, self_index=gem0.vfs_index, self_is_item=True, item_manager=manager)
    assert context.world_row() == 0
    context.set_path("item.shine", torch.tensor(0.5))
    assert registry.read_item("gem", "shine", gem0.vfs_index, reader="engine") == pytest.approx(0.5)
    assert registry.read_item("gem", "shine", gem1.vfs_index, reader="engine") == pytest.approx(1.0)

    # A per-agent condition gates an item's write by the item's own world, not the batch:
    # world 0 masked out skips world 0's item; world 1 live writes world 1's item.
    mask = torch.tensor([False, True])
    context.copy(write_mask=mask).set_path("item.shine", torch.tensor(0.0))
    assert registry.read_item("gem", "shine", gem0.vfs_index, reader="engine") == pytest.approx(0.5)
    context.copy(self_index=gem1.vfs_index, write_mask=mask).set_path("item.shine", torch.tensor(0.0))
    assert registry.read_item("gem", "shine", gem1.vfs_index, reader="engine") == pytest.approx(0.0)


def test_spawn_item_from_an_item_context_lands_in_that_items_world() -> None:
    registry = _registry(num_worlds=2, items_per_world=4)
    manager = _manager(items_per_world=4, registry=registry)
    gem1 = manager.spawn_item(1, "gem", (3, 1), 0)
    assert gem1 is not None
    context = ExecutionContext(vfs_registry=registry, self_index=gem1.vfs_index, self_is_item=True, item_manager=manager)
    CommandExecutor().execute(CommandNode(type=CommandType.SPAWN_ITEM, item_type="gem", position="self", quantity=1), context)
    assert manager.items_in_world(0) == []
    assert [item.position for item in manager.items_in_world(1)] == [(3, 1), (3, 1)]


def test_an_item_effect_in_world_0_never_touches_world_1(tmp_path: Path) -> None:
    env = make_vectorized_env_from_pack(ITEMS_SMOKE, level_name=LEVEL, num_agents=2, device=DEVICE)
    _, step = start_manual_episode(env)
    medkits = [env.item_manager.spawn_item(world, "medkit", (4, 4), current_tick=0) for world in range(2)]
    assert all(medkit is not None for medkit in medkits)
    rows = [medkit.vfs_index for medkit in medkits]
    durability = [env.vfs_registry.read_item("medkit", "condition", row, reader="engine") for row in rows]
    env.effect_manager.spawn_effect(
        "wear_and_tear",
        rows[0],
        1.0,
        env.global_tick,
        vfs_registry=env.vfs_registry,
        item_manager=env.item_manager,
    )
    wait = next(i for i, action in enumerate(env.action_space.actions) if action.name == "WAIT")
    obs = step(torch.tensor([wait, wait])).observations
    after = [env.vfs_registry.read_item("medkit", "condition", row, reader="engine") for row in rows]
    assert after[0] < durability[0]
    assert after[1] == pytest.approx(durability[1])

    # The effect is observable in the item's own world only.
    present = [0.0, 0.0]
    for name, _slot, start, _end in env.token_spec.row_layout():
        if name == "effect":
            for world in range(2):
                present[world] += float(obs[world, start])
    assert present[0] >= 1.0
    assert present[1] == 0.0


# --------------------------------------------------------------------------- carried items in the observation


def _free_cell(env, world: int, preferred: tuple[int, int]) -> tuple[int, int]:
    """Level-start items land on random cells and a pickup takes whichever item is at the
    agent's cell first, so the test item goes on a cell no level-start item occupies."""
    grid = env.item_manager.substrate
    cells = [preferred] + [(x, y) for x in range(grid.width) for y in range(grid.height)]
    return next(cell for cell in cells if env.item_manager.items_at(world, torch.tensor(cell)) == [])


def _carry(env, item_type: str, world: int, position: tuple[int, int], *, keep_placed: bool):
    position = _free_cell(env, world, position)
    item = env.item_manager.spawn_item(world, item_type, position, current_tick=0)
    assert item is not None
    assert env.item_manager.items_at(world, torch.tensor(position)) == [item]
    env.positions[world] = torch.tensor(position, dtype=env.positions.dtype)
    if keep_placed:
        assert env.item_manager.collections.add(world, "bag", item, slot=None, owner=None)
    else:
        assert env.item_handler.execute("GET", world=world, current_tick=0)
    return item


def test_an_attached_projected_item_has_a_token_and_a_state_row_at_its_parent() -> None:
    env = make_vectorized_env_from_pack(ITEMS_SMOKE, level_name=LEVEL, num_agents=2, device=DEVICE)
    start_manual_episode(env)
    medkit = _carry(env, "medkit", world=0, position=(1, 1), keep_placed=False)
    assert not env.item_manager.is_placed(medkit) and env.item_manager.spatial_origin(medkit) == 0
    env.positions[0] = torch.tensor([3, 2], dtype=env.positions.dtype)  # the holder walks off
    obs = env._get_observations()

    slot = medkit.vfs_index  # world 0: slot = row
    row = _row_of(env, obs, "item", slot, world=0)
    assert row[0] == 1.0
    assert row[_lane(env, "item", "carried")] == 1.0
    assert row[_lane(env, "item", "owner_slot_applicable")] == 1.0
    pos0 = _lane(env, "item", "position_0")
    assert row[pos0 : pos0 + 2] == pytest.approx([3 / 4, 2 / 4])  # the holder's cell on the 5x5 grid
    state = _element_row(env, obs, f"medkit.durability[{slot}]", world=0)
    assert state[0] == 1.0
    # The medkit is world 0's alone: world 1's row at that slot is present exactly when
    # world 1 spawned its own item there.
    world1_rows = {item.vfs_index - env.items_per_world for item in env.item_manager.items_in_world(1)}
    assert _row_of(env, obs, "item", slot, world=1)[0] == (1.0 if slot in world1_rows else 0.0)


def test_a_placed_projected_item_keeps_its_physical_position() -> None:
    env = make_vectorized_env_from_pack(ITEMS_SMOKE, level_name=LEVEL, num_agents=2, device=DEVICE)
    start_manual_episode(env)
    coin = _carry(env, "coin", world=1, position=(0, 4), keep_placed=True)
    assert coin.instance_id in env.item_manager.worlds[1].active  # shared: stays on the ground
    env.positions[1] = torch.tensor([4, 0], dtype=env.positions.dtype)
    obs = env._get_observations()

    slot = coin.vfs_index - env.items_per_world
    row = _row_of(env, obs, "item", slot, world=1)
    assert row[0] == 1.0 and row[_lane(env, "item", "carried")] == 0.0
    assert row[_lane(env, "item", "owner_slot_applicable")] == 1.0
    pos0 = _lane(env, "item", "position_0")
    assert row[pos0 : pos0 + 2] == pytest.approx([axis / 4 for axis in coin.position])


def test_projection_alone_publishes_neither_a_detached_item_nor_its_member_rows() -> None:
    env = make_vectorized_env_from_pack(ITEMS_SMOKE, level_name=LEVEL, num_agents=2, device=DEVICE)
    start_manual_episode(env)
    medkit = _carry(env, "medkit", world=1, position=(0, 4), keep_placed=True)
    assert env.item_manager.unplace(medkit.instance_id) is medkit
    assert env.item_manager.projected_slot(medkit) == 0
    obs = env._get_observations()
    slot = medkit.vfs_index - env.items_per_world
    assert _row_of(env, obs, "item", slot, world=1)[0] == 0.0
    assert _element_row(env, obs, f"medkit.durability[{slot}]", world=1)[0] == 0.0


def test_attached_unprojected_item_follows_its_parent_without_collection_metadata() -> None:
    env = make_vectorized_env_from_pack(ITEMS_SMOKE, level_name=LEVEL, num_agents=2, device=DEVICE)
    start_manual_episode(env)
    manager = env.item_manager
    coin = manager.spawn_item(1, "coin", (0, 4), current_tick=0)
    kit = manager.spawn_item(1, "medkit", (1, 3), current_tick=0)
    assert coin is not None and kit is not None
    assert manager.attach_item(coin.instance_id, index=kit.vfs_index, is_item=True) is coin
    slot = coin.vfs_index - env.items_per_world
    pos0 = _lane(env, "item", "position_0")
    row = _row_of(env, env._get_observations(), "item", slot, world=1)
    assert row[0] == 1.0 and row[pos0 : pos0 + 2] == pytest.approx([1 / 4, 3 / 4])
    assert manager.attach_item(kit.instance_id, index=1, is_item=False) is kit
    env.positions[1] = torch.tensor([4, 0], dtype=env.positions.dtype)
    row = _row_of(env, env._get_observations(), "item", slot, world=1)
    assert row[0] == 1.0 and row[pos0 : pos0 + 2] == pytest.approx([1.0, 0.0])
    assert row[_lane(env, "item", "carried")] == 1.0
    assert row[_lane(env, "item", "owner_slot_applicable")] == 0.0


def test_item_owned_loop_attaches_each_bound_item_to_the_original_owner(tmp_path: Path) -> None:
    pack = copy_config_pack(ITEMS_SMOKE, tmp_path)
    groups_path = pack / "groups.yaml"
    groups = yaml.safe_load(groups_path.read_text())
    medkit = next(owner for owner in groups["groups"]["groups"] if owner["name"] == "medkit")
    medkit["members"].append({"id": "contents", "type": "collection", "capacity": 2, "holds": ["coin"]})
    groups_path.write_text(yaml.safe_dump(groups, sort_keys=False))
    items_path = pack / "items.yaml"
    items = yaml.safe_load(items_path.read_text())
    behavior = next(entry for entry in items["items"]["item_types"] if entry["id"] == "medkit")
    behavior["programs"]["use"] = [{"for_each": "item.contents", "do": [{"attach": "item", "to": "self"}]}]
    items_path.write_text(yaml.safe_dump(items, sort_keys=False))
    env = make_vectorized_env_from_pack(pack, level_name=LEVEL, num_agents=2, device=DEVICE)
    start_manual_episode(env)
    manager = env.item_manager
    kit = manager.spawn_item(1, "medkit", (3, 4), current_tick=0)
    assert kit is not None and manager.collections.add(1, "bag", kit, slot=0, owner=None)
    children = [manager.spawn_item(1, "coin", (index, 0), current_tick=0) for index in range(2)]
    for child in children:
        assert child is not None and manager.collections.add(1, "item.contents", child, slot=None, owner=kit)
    assert env.item_handler.execute("USE_SLOT_0", world=1, current_tick=0)
    assert manager.collections.items(1, "item.contents", owner=kit) == tuple(children)
    assert all(not manager.is_placed(child) and manager.spatial_origin(child) == (3, 4) for child in children)
    manager.place_item(kit.instance_id, (0, 2))
    assert all(manager.spatial_origin(child) == (0, 2) for child in children)


# --------------------------------------------------------------------------- substrates


def _continuous() -> ContinuousSubstrate:
    return ContinuousSubstrate(
        dimensions=2,
        bounds=[(0.0, 10.0), (0.0, 10.0)],
        boundary="clamp",
        movement_delta=0.5,
        interaction_radius=0.75,
        distance_metric="euclidean",
    )


def test_items_spawn_and_are_picked_up_on_a_continuous_substrate() -> None:
    manager = _manager(substrate=_continuous(), items_per_world=4, actions=True)
    manager.spawn_initial_items(_appearance(spawn_count=3, placement={"mode": "random"}), current_tick=0)
    for world in range(2):
        items = manager.items_in_world(world)
        assert len(items) == 3
        for item in items:
            assert all(isinstance(c, float) and 0.0 <= c <= 10.0 for c in item.position)

    target = manager.items_in_world(0)[0]
    near = torch.tensor(target.position) + torch.tensor([0.3, 0.3])  # inside the interaction radius
    assert target in manager.items_at(0, near)
    assert _handler(manager, near).execute("GRAB", world=0, current_tick=0)
    assert manager.collections.count(0, "pouch", group=None, owner=None) == 1


def _pack_with_apple_placement(tmp_path: Path, placement: dict) -> Path:
    pack = copy_config_pack(ITEMS_SMOKE, tmp_path, name="items_placement")
    items_path = pack / "levels" / LEVEL / "items.yaml"
    data = yaml.safe_load(items_path.read_text())["items_appearance"]
    for rule in data["items"]:
        if rule["item_type"] == "apple":
            rule["placement"] = placement
            rule["spawn_count"] = 1
            if placement["mode"] == "scripted":  # the script is a scripted rule's only spawn list and timing
                rule["spawn_count"] = 0
                rule["schedule"] = None
    items_path.write_text(yaml.safe_dump({"items_appearance": data}, sort_keys=False))
    return pack


@pytest.mark.parametrize(
    "placement",
    [
        {"mode": "fixed", "fixed_positions": [[1, 1, 1]]},  # rank 3 on a 2-D grid
        {"mode": "fixed", "fixed_positions": [[5, 0]]},  # off the 5x5 grid
        {"mode": "scripted", "script": [{"tick": 0, "position": [0, 9]}]},
    ],
)
def test_a_placement_cell_that_is_not_a_grid_cell_refuses_at_compile(tmp_path: Path, placement: dict) -> None:
    with pytest.raises(CompilationError, match="ITEM-PLACEMENT-SUBSTRATE"):
        UniverseCompiler().compile(_pack_with_apple_placement(tmp_path, placement))


def test_a_fixed_cell_inside_the_grid_compiles_and_spawns_there_in_every_world(tmp_path: Path) -> None:
    pack = _pack_with_apple_placement(tmp_path, {"mode": "fixed", "fixed_positions": [[4, 3]]})
    env = make_vectorized_env_from_pack(pack, level_name=LEVEL, num_agents=2, device=DEVICE)
    start_manual_episode(env)
    for world in range(2):
        apples = [item.position for item in env.item_manager.items_in_world(world) if item.item_type == "apple"]
        assert apples == [(4, 3)]


@pytest.mark.parametrize("substrate_type", ["continuous", "continuousnd", "aspatial"])
@pytest.mark.parametrize("mode", ["fixed", "grid", "scripted"])
def test_a_grid_cell_placement_on_a_non_grid_substrate_refuses(substrate_type: str, mode: str) -> None:
    """fixed / grid / scripted name grid cells; only `random` (the substrate's own
    position initialization) places items on continuous and aspatial substrates."""
    placement = {
        "fixed": {"mode": "fixed", "fixed_positions": [(0, 0)]},
        "grid": {"mode": "grid", "grid_spacing": 1},
        "scripted": {"mode": "scripted", "script": [{"tick": 0, "position": (0, 0)}]},
    }[mode]
    appearance = _appearance(spawn_count=0 if mode == "scripted" else 1, placement=placement)
    substrate = SimpleNamespace(type=substrate_type)
    arena = None
    if substrate_type != "aspatial":
        rank = 4 if substrate_type == "continuousnd" else 2
        arena = geometry_only_arena(bounds=[(0, 5)] * rank, boundary="clamp")
    raw = SimpleNamespace(
        stratum=SimpleNamespace(stratum=SimpleNamespace(substrate=substrate)),
        levels={LEVEL: SimpleNamespace(arena=arena, items_appearance=appearance)},
    )
    errors = CompilationErrorCollector(stage="test")
    validate_item_placements(raw, Path("pack"), None, errors)
    with pytest.raises(CompilationError, match="ITEM-PLACEMENT-SUBSTRATE"):
        errors.check_and_raise()

    random_only = _appearance(spawn_count=1, placement={"mode": "random"})
    raw.levels[LEVEL].items_appearance = random_only
    errors = CompilationErrorCollector(stage="test")
    validate_item_placements(raw, Path("pack"), None, errors)
    errors.check_and_raise()


@pytest.mark.parametrize(("mode", "reachable"), [("wrap", True), ("clamp", False)])
def test_continuous_item_pickup_at_seam_is_world_local(mode, reachable):
    space = ContinuousSubstrate(
        dimensions=2, bounds=[(-5, 5), (0, 8)], boundary=mode, movement_delta=0.25, interaction_radius=0.5, distance_metric="euclidean"
    )
    manager = _manager(substrate=space, actions=True)
    item = manager.spawn_item(0, "gem", (-4.75, 1.0), current_tick=0)
    assert item is not None
    position = torch.tensor([4.75, 1.0])
    assert manager.items_at(1, position) == []
    candidates = manager.items_at(0, position)
    assert candidates == ([item] if reachable else [])
    handler = _handler(manager, position)
    assert not handler.execute("GRAB", world=1, current_tick=0)
    assert handler.execute("GRAB", world=0, current_tick=0) == reachable
    assert manager.collections.get(0, "pouch", 0, owner=None) is (item if reachable else None)
