"""Every spawn mode spawns over a fixed horizon (#93).

Scripted events after tick 0 never fired (no timer was armed for later script ticks), a
`normal` schedule spawned nothing at all (its tick-0 gate refused the level-start batch and
nothing was armed), the same gate dropped a `poisson` rule's level-start batch with
probability e^-rate, and a `normal` respawn timer was an absolute sample of the delay,
so a respawn armed late in an episode fired at once.

The loop below is the environment's: `spawn_initial_items` at tick 0, then at every later
tick `tick()` (age and expire) and `process_respawns()`. No test seeds a respawn timer by
hand. Payloads are plain dicts, as an author writes them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet._fixtures.declaration_docs import yaml_document
from tests.test_townlet._fixtures.lifecycle_programs import make_item_manager
from tests.test_townlet.utils.builders import item_world_context, make_grid2d_substrate
from townlet.config.items_config import ItemsAppearanceConfig, ItemsCatalogConfig

CATALOG = Path("configs/test/items_smoke/items.yaml")
WORLDS = 3


def _catalog(**durations: int | None) -> ItemsCatalogConfig:
    document = yaml_document(CATALOG)["items"]
    for item in document["item_types"]:
        item["cooldown"] = None
        if item["id"] in durations:
            item["duration"] = durations[item["id"]]
    return ItemsCatalogConfig.model_validate(document)


def _manager(catalog: ItemsCatalogConfig, *, worlds: int = WORLDS):
    return make_item_manager(
        catalog=catalog,
        world_context=item_world_context(worlds),
        substrate=make_grid2d_substrate(width=5, height=5),
        items_per_world=10,
        device="cpu",
    )


def _appearance(*rules: dict[str, Any]) -> ItemsAppearanceConfig:
    return ItemsAppearanceConfig.model_validate({"version": "1.0", "items": list(rules)})


def _spawned(manager, world: int) -> int:
    return sum(manager.worlds[world].rule_spawn_counts.values())


def _run(manager, appearance: ItemsAppearanceConfig, horizon: int, *, before_tick=None) -> list[list[int]]:
    """Drive the environment's item loop over ticks 0..horizon; return each world's cumulative spawn count per tick."""
    live = torch.ones(manager.num_worlds, dtype=torch.bool)
    manager.spawn_initial_items(appearance, current_tick=0)
    history = [[_spawned(manager, world) for world in range(manager.num_worlds)]]
    for tick in range(1, horizon + 1):
        if before_tick is not None:
            before_tick(manager, tick)
        manager.tick(tick, live=live)
        manager.process_respawns(tick, live=live)
        history.append([_spawned(manager, world) for world in range(manager.num_worlds)])
    return history


def test_unknown_item_refuses_before_installing_rules_or_spawning() -> None:
    manager = _manager(_catalog())
    appearance = _appearance(
        *(
            {
                "item_type": name,
                "spawn_count": 1,
                "placement": {"mode": "random"},
                "max_total": None,
                "when": None,
                "schedule": {"type": "periodic", "period": 4},
            }
            for name in ("apple", "missing_item")
        )
    )
    with pytest.raises(ValueError, match="missing_item.*catalog"):
        manager.spawn_initial_items(appearance, current_tick=0)
    assert manager.appearance_config is None
    assert not manager.live_items


# ----------------------------------------------------------------------------- scripted


def test_scripted_events_after_tick_zero_fire() -> None:
    manager = _manager(_catalog())
    script = [{"tick": 0, "position": [0, 0]}, {"tick": 5, "position": [1, 1]}, {"tick": 10, "position": [2, 2]}]
    appearance = _appearance(
        {
            "item_type": "apple",
            "spawn_count": 0,
            "placement": {"mode": "scripted", "script": script},
            "max_total": None,
            "when": None,
            "schedule": None,
        }
    )
    history = _run(manager, appearance, horizon=15)
    for world in range(WORLDS):
        assert [history[tick][world] for tick in (0, 4, 5, 9, 10, 15)] == [1, 1, 2, 2, 3, 3]
        assert sorted(item.position for item in manager.items_in_world(world)) == [(0, 0), (1, 1), (2, 2)]


def test_scripted_events_fire_in_tick_order_whatever_the_authored_order() -> None:
    manager = _manager(_catalog())
    script = [{"tick": 10, "position": [2, 2]}, {"tick": 0, "position": [0, 0]}, {"tick": 5, "position": [1, 1]}]
    appearance = _appearance(
        {
            "item_type": "apple",
            "spawn_count": 0,
            "placement": {"mode": "scripted", "script": script},
            "max_total": None,
            "when": None,
            "schedule": None,
        }
    )
    history = _run(manager, appearance, horizon=15)
    assert [history[tick][0] for tick in (0, 5, 10, 15)] == [1, 2, 3, 3]


def test_a_despawn_between_script_ticks_does_not_displace_the_script() -> None:
    """A scripted apple expires at tick 2; its despawn arms nothing, and the events at ticks 5
    and 10 still fire, once each."""
    manager = _manager(_catalog(apple=2))
    script = [{"tick": 0, "position": [0, 0]}, {"tick": 5, "position": [1, 1]}, {"tick": 10, "position": [2, 2]}]
    appearance = _appearance(
        {
            "item_type": "apple",
            "spawn_count": 0,
            "placement": {"mode": "scripted", "script": script},
            "max_total": None,
            "when": None,
            "schedule": None,
        }
    )
    history = _run(manager, appearance, horizon=15)
    for world in range(WORLDS):
        assert [history[tick][world] for tick in (0, 4, 5, 9, 10, 15)] == [1, 1, 2, 2, 3, 3]


# ----------------------------------------------------------------------------- normal


def test_a_normal_schedule_spawns_at_level_start_and_keeps_respawning() -> None:
    """duration 3 and a delay of round(N(5, 1)) clamped to >= 1: each cycle is a despawn
    at age 3, then the delay, so between 4 and 3 + 5 + 5σ ticks. Over 70 ticks every world
    spawns its level-start apple and then at least 70 // 13 more."""
    manager = _manager(_catalog(apple=3))
    appearance = _appearance(
        {
            "item_type": "apple",
            "spawn_count": 1,
            "placement": {"mode": "random"},
            "max_total": None,
            "when": None,
            "schedule": {"type": "normal", "mean": 5.0, "std_dev": 1.0},
        }
    )
    history = _run(manager, appearance, horizon=70)
    assert history[0] == [1] * WORLDS
    for world in range(WORLDS):
        assert 1 + 70 // 13 <= history[-1][world] <= 1 + 70 // 4, history[-1]


def test_a_normal_respawn_is_armed_relative_to_the_despawn_tick() -> None:
    manager = _manager(_catalog())
    appearance = _appearance(
        {
            "item_type": "apple",
            "spawn_count": 1,
            "placement": {"mode": "random"},
            "max_total": None,
            "when": None,
            "schedule": {"type": "normal", "mean": 5.0, "std_dev": 0.01},
        }
    )
    live = torch.ones(WORLDS, dtype=torch.bool)
    manager.set_appearance_config(appearance)
    apple = manager.spawn_item(0, "apple", (0, 0), current_tick=0)
    assert apple is not None
    manager.despawn_item(apple.instance_id, current_tick=50)
    assert manager.worlds[0].respawn_timers == {"apple": 55}
    for tick in range(51, 55):
        manager.process_respawns(tick, live=live)
        assert manager.items_in_world(0) == [], tick
    manager.process_respawns(55, live=live)
    assert len(manager.items_in_world(0)) == 1


# ----------------------------------------------------------------------------- poisson / periodic


def test_a_poisson_rules_level_start_batch_is_not_a_draw() -> None:
    """rate 0.05 admits a tick with probability 0.049: the level-start batch must not hang on it."""
    manager = _manager(_catalog(), worlds=8)
    appearance = _appearance(
        {
            "item_type": "apple",
            "spawn_count": 2,
            "placement": {"mode": "random"},
            "max_total": None,
            "when": None,
            "schedule": {"type": "poisson", "rate": 0.05},
        }
    )
    manager.spawn_initial_items(appearance, current_tick=0)
    assert [len(manager.items_in_world(world)) for world in range(8)] == [2] * 8


def test_a_poisson_schedule_keeps_respawning() -> None:
    manager = _manager(_catalog(apple=2))
    appearance = _appearance(
        {
            "item_type": "apple",
            "spawn_count": 1,
            "placement": {"mode": "random"},
            "max_total": None,
            "when": None,
            "schedule": {"type": "poisson", "rate": 2.0},
        }
    )
    history = _run(manager, appearance, horizon=40)
    # rate 2 admits a tick with probability 0.86; a cycle is 2 ticks of life plus the wait.
    for world in range(WORLDS):
        assert history[0][world] == 1
        assert history[-1][world] >= 8, history[-1]


def test_a_periodic_respawn_is_armed_from_the_despawn_tick() -> None:
    """duration 3, period 4: spawned at t, expired and despawned at t + 4 (the tick after
    its third aging), respawned at t + 8. Ticks 0, 8, 16, 24 over a 30-tick horizon."""
    manager = _manager(_catalog(apple=3))
    appearance = _appearance(
        {
            "item_type": "apple",
            "spawn_count": 1,
            "placement": {"mode": "random"},
            "max_total": None,
            "when": None,
            "schedule": {"type": "periodic", "period": 4},
        }
    )
    history = _run(manager, appearance, horizon=30)
    for world in range(WORLDS):
        increments = [tick for tick in range(1, 31) if history[tick][world] > history[tick - 1][world]]
        assert increments == [8, 16, 24], increments


# ----------------------------------------------------------------------------- S1


def _world_snapshot(manager, world: int) -> tuple[Any, ...]:
    state = manager.worlds[world]
    items = sorted((item.item_type, item.position, item.vfs_index, item.spawn_tick) for item in manager.items_in_world(world))
    return (
        manager.world_rngs[world].get_state().tolist(),
        items,
        dict(state.respawn_timers),
        dict(state.rule_spawn_counts),
        sorted(state.pending_initial_rules),
    )


def test_spawn_draws_are_world_local() -> None:
    """World-0 differential: run B despawns world 0's items on extra ticks, which makes world 0
    draw extra normal delays, poisson gates and random positions. Worlds 1..N-1 end bitwise
    identical (instance ids are a global counter and are not compared)."""
    rules = (
        {
            "item_type": "apple",
            "spawn_count": 2,
            "placement": {"mode": "random"},
            "max_total": None,
            "when": None,
            "schedule": {"type": "normal", "mean": 3.0, "std_dev": 2.0},
        },
        {
            "item_type": "medkit",
            "spawn_count": 1,
            "placement": {"mode": "random"},
            "max_total": None,
            "when": None,
            "schedule": {"type": "poisson", "rate": 0.4},
        },
        {
            "item_type": "coin",
            "spawn_count": 0,
            "placement": {"mode": "scripted", "script": [{"tick": t, "position": [t % 5, 0]} for t in (0, 6, 12, 18)]},
            "max_total": None,
            "when": None,
            "schedule": None,
        },
    )

    def disturb_world_zero(manager, tick: int) -> None:
        if tick % 3 == 0:
            for item in manager.items_in_world(0):
                manager.despawn_item(item.instance_id, current_tick=tick)

    runs = []
    for disturb in (None, disturb_world_zero):
        manager = _manager(_catalog(apple=4, medkit=3))
        _run(manager, _appearance(*rules), horizon=30, before_tick=disturb)
        runs.append(manager)
    base, disturbed = runs
    assert _world_snapshot(base, 0) != _world_snapshot(disturbed, 0)  # the disturbance bites
    for world in range(1, WORLDS):
        assert _world_snapshot(base, world) == _world_snapshot(disturbed, world), world


# ----------------------------------------------------------------------------- rulings (2026-12-10)


def test_every_due_script_event_fires_one_item() -> None:
    """No per-tick cap: three events on tick 4 place three items (spawn_count is 0 on a scripted rule)."""
    manager = _manager(_catalog())
    script = [{"tick": 4, "position": [0, 0]}, {"tick": 4, "position": [1, 1]}, {"tick": 4, "position": [2, 2]}]
    appearance = _appearance(
        {
            "item_type": "apple",
            "spawn_count": 0,
            "placement": {"mode": "scripted", "script": script},
            "max_total": None,
            "when": None,
            "schedule": None,
        }
    )
    history = _run(manager, appearance, horizon=6)
    for world in range(WORLDS):
        assert [history[tick][world] for tick in (3, 4, 6)] == [0, 3, 3]


def test_an_open_ended_time_window_spawns_from_its_start_and_keeps_respawning() -> None:
    """start 5, end null: the level-start batch waits for tick 5, and respawns never stop."""
    manager = _manager(_catalog(apple=3))
    appearance = _appearance(
        {
            "item_type": "apple",
            "spawn_count": 1,
            "placement": {"mode": "random"},
            "max_total": None,
            "when": None,
            "schedule": {"type": "time_window", "start_tick": 5, "end_tick": None},
        }
    )
    history = _run(manager, appearance, horizon=120)
    for world in range(WORLDS):
        assert [history[tick][world] for tick in (0, 4, 5)] == [0, 0, 1]
        assert history[120][world] > history[100][world], [row[world] for row in history[100:]]
