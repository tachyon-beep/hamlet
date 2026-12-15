from pathlib import Path

import torch

from tests.test_townlet._fixtures.declaration_docs import yaml_document
from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.config.items_config import (
    ItemAppearanceRuleConfig,
    ItemsAppearanceConfig,
    ItemsCatalogConfig,
)


def _appearance(items):
    return ItemsAppearanceConfig(version="1.0", items=items)


def test_random_placement_can_share_a_cell_with_existing_items_and_its_own_batch() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=1, height=1),
        items_per_world=3,
        device="cpu",
    )
    assert manager.spawn_item(0, "coin", position=(0, 0), current_tick=0) is not None
    rule = ItemAppearanceRuleConfig(
        item_type="apple", spawn_count=2, placement={"mode": "random"}, schedule=None, max_total=None, when=None
    )
    manager.spawn_initial_items(_appearance([rule]), current_tick=0)

    active = manager.worlds[0].active.values()
    assert sorted(item.item_type for item in active) == ["apple", "apple", "coin"]
    assert {item.position for item in active} == {(0, 0)}


def test_fixed_placement_spawns_at_given_positions() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    appearance = _appearance(
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=2,
                placement={"mode": "fixed", "fixed_positions": [(0, 0), (1, 1), (10, 10)]},
                max_total=None,
                when=None,
                schedule=None,
            )
        ]
    )
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=5, height=5),
        items_per_world=5,
        device="cpu",
    )
    manager.spawn_initial_items(appearance, current_tick=0)
    positions = {item.position for item in manager.worlds[0].active.values()}
    assert (0, 0) in positions and (1, 1) in positions
    assert (10, 10) not in positions  # OOB skipped


def test_grid_placement_respects_spacing_and_count() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    appearance = _appearance(
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=3,
                placement={"mode": "grid", "grid_spacing": 2},
                max_total=None,
                when=None,
                schedule=None,
            )
        ]
    )
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=5, height=5),
        items_per_world=5,
        device="cpu",
    )
    manager.spawn_initial_items(appearance, current_tick=0)
    positions = [item.position for item in manager.worlds[0].active.values()]
    assert len(positions) == 3
    assert positions[0] == (0, 0)
    assert positions[1] == (0, 2)
    assert positions[2] == (0, 4)


def test_scripted_initial_spawns_only_matching_tick() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    script = [{"tick": 1, "position": (0, 0)}, {"tick": 2, "position": (1, 1)}]
    appearance = _appearance(
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=0,
                placement={"mode": "scripted", "script": script},
                max_total=None,
                when=None,
                schedule=None,
            )
        ]
    )
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
    )
    manager.spawn_initial_items(appearance, current_tick=0)
    assert len(manager.worlds[0].active) == 0

    manager.spawn_initial_items(appearance, current_tick=1)
    assert len(manager.worlds[0].active) == 1
    assert next(iter(manager.worlds[0].active.values())).position == (0, 0)


def test_time_window_gates_initial_spawn() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    appearance = _appearance(
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=1,
                max_total=None,
                when=None,
                schedule={"type": "time_window", "start_tick": 5, "end_tick": 10},
                placement={"mode": "random"},
            )
        ]
    )
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
    )
    manager.spawn_initial_items(appearance, current_tick=0)
    assert len(manager.worlds[0].active) == 0
    manager.spawn_initial_items(appearance, current_tick=6)
    assert len(manager.worlds[0].active) == 1


def test_poisson_respawn_probabilistic_gate() -> None:
    torch.manual_seed(0)
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    appearance = _appearance(
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=1,
                max_total=None,
                when=None,
                schedule={"type": "poisson", "rate": 10.0},
                placement={"mode": "random"},
            )
        ]
    )
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
    )
    manager.set_appearance_config(appearance)
    manager.worlds[0].respawn_timers["apple"] = 0
    manager.process_respawns(current_tick=0, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    assert len(manager.worlds[0].active) == 1


def test_normal_respawn_samples_future_tick() -> None:
    torch.manual_seed(0)
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    appearance = _appearance(
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=1,
                max_total=None,
                when=None,
                schedule={"type": "normal", "mean": 1.0, "std_dev": 0.01},
                placement={"mode": "random"},
            )
        ]
    )
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
    )
    manager.set_appearance_config(appearance)
    apple = manager.spawn_item(0, "apple", (0, 0), current_tick=0)
    assert apple is not None
    # The despawn arms the timer at the despawn tick plus a drawn delay (round(N(1, 0.01)) = 1).
    manager.despawn_item(apple.instance_id, current_tick=0)
    manager.process_respawns(current_tick=0, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    assert len(manager.worlds[0].active) == 0
    manager.process_respawns(current_tick=1, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    assert len(manager.worlds[0].active) == 1


def test_max_total_caps_spawns() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    appearance = _appearance(
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=3,
                max_total=1,
                placement={"mode": "fixed", "fixed_positions": [(0, 0), (1, 1), (2, 2)]},
                when=None,
                schedule=None,
            )
        ]
    )
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
    )
    manager.spawn_initial_items(appearance, current_tick=0)
    assert len(manager.worlds[0].active) == 1


def test_time_window_respawn_stops_after_end() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    appearance = _appearance(
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=1,
                max_total=None,
                when=None,
                schedule={"type": "time_window", "start_tick": 1, "end_tick": 2},
                placement={"mode": "random"},
            )
        ]
    )
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
    )
    manager.set_appearance_config(appearance)
    manager.worlds[0].respawn_timers["apple"] = 0
    manager.process_respawns(current_tick=0, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    # before window
    assert len(manager.worlds[0].active) == 0
    manager.process_respawns(current_tick=1, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    assert len(manager.worlds[0].active) == 1
    # after window should clear timer and not spawn more
    manager.process_respawns(current_tick=3, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    assert len(manager.worlds[0].active) == 1


def test_scripted_respawn_consumes_events_by_tick() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    script = [{"tick": 1, "position": (0, 0)}, {"tick": 2, "position": (1, 1)}]
    appearance = _appearance(
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=0,
                placement={"mode": "scripted", "script": script},
                max_total=None,
                when=None,
                schedule=None,
            )
        ]
    )
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
    )
    manager.set_appearance_config(appearance)
    manager.process_respawns(current_tick=1, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    assert len(manager.worlds[0].active) == 1
    assert next(iter(manager.worlds[0].active.values())).position == (0, 0)
    manager.process_respawns(current_tick=2, live=torch.ones(manager.num_worlds, dtype=torch.bool))
    positions = {item.position for item in manager.worlds[0].active.values()}
    assert (1, 1) in positions


def test_fixed_placement_skips_occupied_cells() -> None:
    catalog = ItemsCatalogConfig.model_validate(yaml_document(Path("configs/test/items_smoke/items.yaml"))["items"])
    appearance = _appearance(
        items=[
            ItemAppearanceRuleConfig(
                item_type="apple",
                spawn_count=2,
                placement={"mode": "fixed", "fixed_positions": [(0, 0), (0, 0), (1, 1)]},
                max_total=None,
                when=None,
                schedule=None,
            )
        ]
    )
    manager = make_item_manager(
        catalog=catalog,
        world_context=item_world_context(1),
        substrate=make_grid2d_substrate(width=3, height=3),
        items_per_world=5,
        device="cpu",
    )
    # Occupy (0,0)
    manager.spawn_item(0, "apple", position=(0, 0), current_tick=0)
    manager.spawn_initial_items(appearance, current_tick=0)
    positions = {item.position for item in manager.worlds[0].active.values()}
    assert positions == {(0, 0), (1, 1)}
