"""Integration tests for Items system in VectorizedHamletEnv."""

import shutil
from pathlib import Path

import torch
import yaml

from tests.test_townlet.helpers.config_builder import drop_meter_tick_drain
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode, walk_to_positions
from tests.test_townlet.helpers.meter_variables import declared_meters
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.declarations import DeclarationStore


def _episode(universe, count=1):
    return start_vector_action_episode(universe, level="L0_smoke", worlds=tuple(f"item-{i}" for i in range(count)))


def _approach_item(env, step, item_type):
    item = next(item for item in env.item_manager.items_in_world(0) if item.item_type == item_type)
    walk_to_positions(env, step, torch.tensor([item.position], device=env.device))
    return item


def test_items_smoke_pack_compiles_required_declarations():
    """The shipped item pack supplies complete scoped declarations and a usable catalog."""
    config_dir = Path("configs/test/items_smoke")
    declarations = DeclarationStore.discover(config_dir)
    for family in ("experiment", "stratum", "environment", "actions", "brain", "variables", "items"):
        assert declarations.raw_decl(family, None) is not None, f"Missing pack-scope {family} declaration"
    for family in ("curriculum", "affordances", "learner", "run", "evaluation", "drive", "items_appearance", "rules", "terminals"):
        assert declarations.raw_decl(family, "L0_smoke") is not None, f"Missing L0_smoke {family} declaration"

    universe = UniverseCompiler().compile(config_dir, primary_level="L0_smoke", use_cache=False)
    assert universe.items_catalog is not None
    assert {item.id for item in universe.items_catalog.item_types} == {"apple", "medkit", "coin"}
    env, _ = _episode(universe)
    observation = env._get_observations()
    assert torch.isfinite(observation).all()
    assert env.item_manager is not None
    assert env.item_manager.catalog is universe.get_level("L0_smoke").interactions.items
    assert {item.item_type for item in env.item_manager.items_in_world(0)} == {"apple", "medkit"}


def test_items_catalog_has_three_item_types():
    """items.yaml defines apple, medkit, coin."""
    import yaml

    config_path = Path("configs/test/items_smoke/items.yaml")
    with open(config_path) as f:
        data = yaml.safe_load(f)

    item_types = data["items"]["item_types"]
    item_ids = [item["id"] for item in item_types]

    assert len(item_ids) == 3, f"Expected 3 item types, got {len(item_ids)}"
    assert "apple" in item_ids, "apple item type missing"
    assert "medkit" in item_ids, "medkit item type missing"
    assert "coin" in item_ids, "coin item type missing"


def test_items_catalog_validates_with_schema():
    """items.yaml validates against ItemsCatalogConfig schema."""
    import yaml

    from townlet.config.items_config import ItemsCatalogConfig

    config_path = Path("configs/test/items_smoke/items.yaml")
    with open(config_path) as f:
        data = yaml.safe_load(f)

    # Should not raise ValidationError
    catalog = ItemsCatalogConfig(**data["items"])

    assert catalog.max_items_per_agent == 3
    assert catalog.max_items_in_world == 10
    assert len(catalog.item_types) == 3


def test_item_actions_are_auto_registered():
    """Item actions are auto-added to the action space when items are enabled."""
    compiler = UniverseCompiler()
    universe = compiler.compile(Path("configs/test/items_smoke"), primary_level="L0_smoke", use_cache=False)

    env, step = _episode(universe, 1)

    action_names = {a.name for a in env.action_space.actions}

    assert "GET" in action_names, "GET action missing from auto-registered actions"
    for slot_idx in range(universe.items_catalog.max_items_per_agent):
        assert f"USE_SLOT_{slot_idx}" in action_names, f"USE_SLOT_{slot_idx} action missing"
        assert f"DROP_SLOT_{slot_idx}" in action_names, f"DROP_SLOT_{slot_idx} action missing"


def test_env_with_items_initializes():
    """Environment with ItemManager and InventoryState initializes correctly."""
    compiler = UniverseCompiler()
    universe = compiler.compile(Path("configs/test/items_smoke"), primary_level="L0_smoke", use_cache=False)

    env, step = _episode(universe, 4)

    # Verify Items components exist
    assert env.item_manager is not None, "ItemManager not initialized"
    assert env.item_inventory is not None, "InventoryState not initialized"
    assert env.item_handler is not None, "ItemActionHandler not initialized"

    # Verify inventory shape
    assert env.item_inventory.slots.shape == (4, 3), f"Expected (4, 3), got {env.item_inventory.slots.shape}"
    assert torch.all(env.item_inventory.slots == -1), "Inventory should start empty"


def test_get_action_picks_up_item(tmp_path):
    """GET picks up a spawned coin and applies its money effect."""
    pack = tmp_path / "coin-pack"
    shutil.copytree(Path("configs/test/items_smoke"), pack)
    path = pack / "levels/L0_smoke/items.yaml"
    data = yaml.safe_load(path.read_text())
    next(row for row in data["items_appearance"]["items"] if row["item_type"] == "coin")["spawn_count"] = 1
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    universe = UniverseCompiler().compile(pack, primary_level="L0_smoke", use_cache=False)
    env, step = _episode(universe)
    item = _approach_item(env, step, "coin")

    # Record initial money
    money_idx = env.vfs_registry.agent_state_columns["money"]
    initial_money = env.vfs_registry.agent_state()[0, money_idx].item()

    # Execute GET action
    get_action = env.action_space.get_action_by_name("GET")
    actions = torch.tensor([get_action.id], dtype=torch.long)
    step(actions)

    # Verify item picked up
    assert env.item_inventory.count_items(0) == 1
    assert item.instance_id not in env.item_manager.worlds[0].active

    # Verify on_pickup Effects executed: money increased by 0.1
    final_money = env.vfs_registry.agent_state()[0, money_idx].item()
    money_increase = final_money - initial_money
    assert money_increase > 0.09, f"Expected ~0.1 increase, got {money_increase}"
    assert money_increase < 0.11, f"Expected ~0.1 increase, got {money_increase}"


def test_use_slot_action_executes_effects(tmp_path: Path):
    """USE_SLOT_N executes on_use Effects (apple increases energy)."""
    # Energy starts mid-range: the item's list commits clamped, so +0.3 from a near-full
    # energy would saturate at 1.0 and show no net increase.
    pack = tmp_path / "items_smoke"
    shutil.copytree(Path("configs/test/items_smoke"), pack, ignore=shutil.ignore_patterns(".compiled"))
    variables = yaml.safe_load((pack / "variables.yaml").read_text())
    (energy,) = [declaration for declaration in variables["variables"]["declarations"] if declaration["id"] == "energy"]
    energy["initial_value"] = 0.5
    (pack / "variables.yaml").write_text(yaml.safe_dump(variables, sort_keys=False))
    universe = UniverseCompiler().compile(pack, primary_level="L0_smoke", use_cache=False)

    env, step = _episode(universe, 1)

    _approach_item(env, step, "apple")
    get_action = env.action_space.get_action_by_name("GET")
    step(torch.tensor([get_action.id]))

    # Record initial energy
    energy_idx = env.vfs_registry.agent_state_columns["energy"]
    initial_energy = env.vfs_registry.agent_state()[0, energy_idx].item()

    # Use apple (on_use: energy +0.3)
    use_action = env.action_space.get_action_by_name("USE_SLOT_0")
    step(torch.tensor([use_action.id]))

    # Verify energy increased (accounting for meter decay during step)
    # Apple adds +0.3, but energy also decays during the step
    # Net result should be positive (item effect > decay)
    final_energy = env.vfs_registry.agent_state()[0, energy_idx].item()
    energy_increase = final_energy - initial_energy

    assert energy_increase > 0.25, f"Expected the apple's +0.3 less one step's decay, got {energy_increase}"


def test_drop_slot_action_spawns_item_in_world():
    """DROP_SLOT_N spawns item back into world at agent position."""
    compiler = UniverseCompiler()
    universe = compiler.compile(Path("configs/test/items_smoke"), primary_level="L0_smoke", use_cache=False)

    env, step = _episode(universe, 1)

    apple_instance_id = _approach_item(env, step, "apple").instance_id
    get_action = env.action_space.get_action_by_name("GET")
    step(torch.tensor([get_action.id]))

    # Verify in inventory
    assert env.item_inventory.count_items(0) == 1

    # Move to (4, 4) and drop
    walk_to_positions(env, step, torch.tensor([[4, 4]], device=env.device))
    drop_action = env.action_space.get_action_by_name("DROP_SLOT_0")
    step(torch.tensor([drop_action.id]))

    # Verify removed from inventory
    assert env.item_inventory.count_items(0) == 0

    # Verify OUR apple is in active_items at (4, 4)
    # (There may be other items at (4, 4) from random initial spawn)
    assert apple_instance_id in env.item_manager.worlds[0].active, "Dropped item not in active_items"
    dropped_apple = env.item_manager.worlds[0].active[apple_instance_id]
    assert dropped_apple.position == (4, 4), f"Dropped item at {dropped_apple.position}, expected (4, 4)"
    assert dropped_apple.item_type == "apple"


def test_automatic_item_spawning_at_reset():
    """Items spawn automatically at reset based on ItemsAppearanceConfig."""
    compiler = UniverseCompiler()
    universe = compiler.compile(Path("configs/test/items_smoke"), primary_level="L0_smoke", use_cache=False)

    env, step = _episode(universe, 1)

    # Reset should spawn items according to levels/L0_smoke/items.yaml
    # - 3 apples
    # - 1 medkit
    # (coin appearance present but spawn_count=0 for this fixture)

    # Count items by type
    active_items = list(env.item_manager.worlds[0].active.values())
    apple_count = sum(1 for item in active_items if item.item_type == "apple")
    medkit_count = sum(1 for item in active_items if item.item_type == "medkit")

    # Verify correct spawn counts
    assert apple_count == 3, f"Expected 3 apples, got {apple_count}"
    assert medkit_count == 1, f"Expected 1 medkit, got {medkit_count}"

    # Verify total item count
    assert len(active_items) == 4, f"Expected 4 items total (3 apples + 1 medkit), got {len(active_items)}"

    # Verify positions are within grid bounds (7x7 grid for items_smoke)
    for item in active_items:
        x, y = item.position
        assert 0 <= x < 7, f"Item x position {x} out of bounds"
        assert 0 <= y < 7, f"Item y position {y} out of bounds"


def test_periodic_item_respawning(tmp_path):
    """A medkit expires in a live world and respawns after its configured period."""
    pack = tmp_path / "long-lived-world"
    shutil.copytree(Path("configs/test/items_smoke"), pack)
    level = pack / "levels/L0_smoke"
    training = yaml.safe_load((level / "curriculum.yaml").read_text())
    training["curriculum"]["episode"]["time_limit"] = 400
    (level / "curriculum.yaml").write_text(yaml.safe_dump(training, sort_keys=False))
    for meter in declared_meters(pack):
        drop_meter_tick_drain(level, meter)
    universe = UniverseCompiler().compile(pack, primary_level="L0_smoke", use_cache=False)
    env, step = _episode(universe)

    # Verify initial spawn (should have 1 medkit from appearance config)
    initial_medkits = [i for i in env.item_manager.worlds[0].active.values() if i.item_type == "medkit"]
    assert len(initial_medkits) == 1, f"Expected 1 medkit at spawn, got {len(initial_medkits)}"

    # Wait for medkit to expire in the world (duration=100 ticks)
    # Item spawned at tick 0, ticks down each step, expires at tick 101
    # Then respawn_timer = despawn_tick + schedule period = 101 + 200 = 301
    wait_action = env.action_space.get_action_by_name("WAIT")
    for _ in range(101):  # Wait for item to expire
        step(torch.tensor([wait_action.id]))

    # Verify medkit despawned after duration expired
    remaining_medkits = [i for i in env.item_manager.worlds[0].active.values() if i.item_type == "medkit"]
    assert len(remaining_medkits) == 0, "Medkit should have despawned after duration expired"

    # Verify respawn timer is set correctly (should be at tick 101 + 200 = 301)
    assert "medkit" in env.item_manager.worlds[0].respawn_timers, "Respawn timer should be set for medkit"

    # Step until respawn_timer expires (200 more ticks to reach tick 301)
    for _ in range(200):
        step(torch.tensor([wait_action.id]))

    # Verify medkit respawned after the schedule period elapsed
    respawned_medkits = [i for i in env.item_manager.worlds[0].active.values() if i.item_type == "medkit"]
    assert len(respawned_medkits) == 1, f"Expected 1 medkit to respawn after the schedule period, got {len(respawned_medkits)}"
