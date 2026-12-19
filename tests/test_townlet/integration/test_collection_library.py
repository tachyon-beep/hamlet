"""Exercise the exact YAML overlays an author copies from examples/collections."""

from pathlib import Path
from shutil import copyfile, copytree, ignore_patterns

import torch

from tests.test_townlet.helpers.manual_episode import start_named_action_episode, start_vector_action_episode
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

LIBRARY = Path("examples/collections")


def _pack(tmp_path: Path, variant: str) -> Path:
    pack = copytree("configs/reference/lunchbox", tmp_path / variant, ignore=ignore_patterns(".compiled"))
    copytree(LIBRARY / "base", pack, dirs_exist_ok=True)
    if variant != "base":
        copytree(LIBRARY / variant, pack, dirs_exist_ok=True)
    return pack


def _episode(pack: Path):
    compiled = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    universe = CompiledUniverse.from_dict(compiled.to_dict())
    return start_named_action_episode(universe, level="L0", worlds=("w0",))


def _legal(env) -> set[str]:
    mask = env.get_action_masks()[0]
    return {name for name, action in env.action_ids.items() if mask[action]}


def test_base_has_only_a_local_meal_and_no_implicit_collection(tmp_path: Path) -> None:
    env, act = _episode(_pack(tmp_path, "base"))
    assert not env.item_manager.collections.specs
    assert {"GET", "PACK", "DROP", "MARK", "REPORT"}.isdisjoint(env.action_ids)
    assert _legal(env) == {"EAT", "WAIT", "RIGHT"}
    act("RIGHT")
    assert _legal(env) == {"WAIT", "LEFT"}
    act("LEFT")
    act("EAT")
    assert "EAT" not in _legal(env)
    for _ in range(3):
        act("WAIT")
    assert env.vfs_registry.get("energy", reader="engine").item() == 3


def test_inventory_allows_a_meal_away_from_the_original_cell_and_drop_here(tmp_path: Path) -> None:
    env, act = _episode(_pack(tmp_path, "inventory"))
    manager = env.item_manager
    (box,) = manager.items_in_world(0)
    assert _legal(env) == {"PACK", "RIGHT", "WAIT"}
    act("PACK")
    assert manager.collections.get(0, "satchel", 0, owner=None) is box
    act("RIGHT")
    assert _legal(env) == {"EAT", "DROP", "WAIT", "LEFT"}
    act("EAT")
    assert "EAT" not in _legal(env)
    act("DROP")
    assert _legal(env) == {"PACK", "WAIT", "LEFT"}
    assert manager.collections.get(0, "satchel", 0, owner=None) is None
    assert manager.is_placed(box) and tuple(box.position) == (1, 0)


def test_watchlist_reports_changes_remotely_without_moving_the_box(tmp_path: Path) -> None:
    env, act = _episode(_pack(tmp_path, "watchlist"))
    manager = env.item_manager
    (box,) = manager.items_in_world(0)
    assert _legal(env) == {"MARK", "EAT", "RIGHT", "WAIT"}
    act("MARK")
    assert manager.collections.get(0, "watch", 0, owner=None) is box
    moved = act("RIGHT")
    assert _legal(env) == {"REPORT", "FORGET", "WAIT", "LEFT"}
    assert manager.is_placed(box) and tuple(box.position) == (0, 0)
    layout = env.token_spec.compact_layout().get_type("item")
    row = moved.observations[0, layout.start : layout.end].view(layout.capacity, layout.compact_row_width)[box.vfs_index]
    assert row[layout.dynamic_features.index("owner_slot_applicable")] == 1
    assert row[layout.dynamic_features.index("egocentric_0")] == -1
    assert row[layout.dynamic_features.index("carried")] == 0
    act("REPORT")
    assert env.vfs_registry.get("last_reading", reader="engine").item() == 1
    assert "REPORT" not in _legal(env)
    act("LEFT")
    act("EAT")
    act("RIGHT")
    assert env.vfs_registry.get("last_reading", reader="engine").item() == 1
    assert "REPORT" in _legal(env)
    act("REPORT")
    assert env.vfs_registry.get("last_reading", reader="engine").item() == 0
    act("FORGET")
    assert manager.collections.get(0, "watch", 0, owner=None) is None
    assert env.vfs_registry.get("last_reading", reader="engine").item() == -1
    assert _legal(env) == {"WAIT", "LEFT"}


def test_editing_the_name_and_drop_predicate_changes_the_same_yaml_only(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "inventory")
    policy = pack / "meal.yaml"
    source = policy.read_text().replace("satchel", "kit")
    policy.write_text(source.replace("where: 'true'", "where: 'item.servings == 0.0'"))
    env, act = _episode(pack)
    act("PACK")
    assert env.item_manager.collections.get(0, "kit", 0, owner=None) is not None
    assert "DROP" not in _legal(env)
    act("EAT")
    assert "DROP" in _legal(env)
    act("DROP")
    assert env.item_manager.collections.get(0, "kit", 0, owner=None) is None


def test_copying_the_base_back_removes_the_optional_policy(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "inventory")
    UniverseCompiler().compile(pack)
    for filename in ("meal.yaml", "levels/L0/actions.yaml"):
        copyfile(LIBRARY / "base" / filename, pack / filename)
    universe = UniverseCompiler().compile(pack)
    env, act = start_named_action_episode(universe, level="L0", worlds=("w0",))
    assert not env.item_manager.collections.specs
    assert {"PACK", "DROP"}.isdisjoint(env.action_ids)
    assert "EAT" in _legal(env)
    act("RIGHT")
    assert "EAT" not in _legal(env)


def test_ageing_changes_only_current_members_of_the_actors_collection(tmp_path: Path) -> None:
    pack = _pack(tmp_path, "inventory")
    copytree(LIBRARY / "ageing", pack, dirs_exist_ok=True)
    compiled = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    env, step = start_vector_action_episode(CompiledUniverse.from_dict(compiled.to_dict()), level="L0", worlds=("active", "control"))
    ids = env.action_ids
    store = env.item_manager.collections
    first, second, ground = env.item_manager.items_in_world(0)
    controls = env.item_manager.items_in_world(1)

    def age_left(item):
        return env.vfs_registry.read_item(item.item_type, "freshness", item.vfs_index, reader="engine")

    for op in ("PACK", "PACK"):
        step(torch.tensor([ids[op], ids["WAIT"]]))
    assert store.items(0, "satchel", owner=None) == (first, second)
    assert [age_left(item) for item in (first, second, ground)] == [1, 2, 3]
    assert not env.get_action_masks()[0, ids["PACK"]]
    step(torch.tensor([ids["DROP"], ids["WAIT"]]))
    assert [age_left(item) for item in (first, second, ground)] == [1, 1, 3]
    step(torch.tensor([ids["WAIT"], ids["WAIT"]]))
    assert store.items(0, "satchel", owner=None) == ()
    assert env.item_manager.item_at_row(second.vfs_index) is None
    assert env.get_action_masks()[0, ids["PACK"]]
    assert [age_left(item) for item in (first, ground)] == [1, 3]
    assert [age_left(item) for item in controls] == [3, 3, 3]
    assert store.items(1, "satchel", owner=None) == ()
