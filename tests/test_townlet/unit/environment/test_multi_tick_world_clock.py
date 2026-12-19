"""A multi-tick interaction's command lists run on the world clock.

Every command list reads one clock, the world's tick: a custom action's, an item's, an instant
interaction's, and each ``per_tick`` and ``on_completion`` list of a multi-tick interaction. A
``delay`` is measured from the tick its command runs, and ``spawn_item`` checks an item type's
cooldown against that tick. The interaction's own progress is not a clock.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_named_action_episode
from townlet.universe.compiler import UniverseCompiler

CONFIGS = Path(__file__).resolve().parents[4] / "configs"
SOURCE = CONFIGS / "test" / "items_smoke"
LEVEL = "L0_smoke"
STATION = "energy_station"
DURATION = 3
COUNTERS = ("scheduled_at", "ran_at", "runs")


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text())


def _dump(path: Path, payload: Any) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _variable(variable_id: str) -> dict:
    return {
        "id": variable_id,
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": 0.0,
    }


def _pack(root: Path, *, stage: str, commands: list[dict], medkit: dict | None = None) -> Path:
    """``items_smoke`` with temporal mechanics, where ``energy_station`` is a three-tick
    interaction whose ``stage`` list is ``commands``; the agent spawns on the station."""
    pack = root / "pack"
    shutil.copytree(SOURCE, pack, ignore=shutil.ignore_patterns(".compiled"))
    stratum = _yaml(pack / "stratum.yaml")
    stratum["stratum"]["temporal_support"] = "enabled"
    _dump(pack / "stratum.yaml", stratum)

    variables = _yaml(pack / "variables.yaml")
    groups = _yaml(pack / "groups.yaml")
    agent_members(groups).extend(_variable(name) for name in COUNTERS)
    _dump(pack / "groups.yaml", groups)
    variables["variables"]["declarations"].append(
        {
            "id": "day_phase",
            "readable_by": ["engine", "agent"],
            "writable_by": ["engine"],
            "type": "scalar",
            "lifetime": "episode",
            "semantic_type": "temporal",
            "exposed_to": ["agent"],
            "expression": "tick",
            "normalization": {"kind": "cyclical_sin_cos", "period": 24},
            "initial_value": 0.0,
            "bounds": None,
        }
    )
    _dump(pack / "variables.yaml", variables)

    level = pack / "levels" / LEVEL
    level_doc = _yaml(level / "level.yaml")
    level_doc["level"]["active_temporal"] = True
    level_doc["level"]["day_length"] = {"period_of": "day_phase"}
    _dump(level / "level.yaml", level_doc)

    affordances = _yaml(level / "affordances.yaml")
    (station,) = affordances["affordances"]["affordances"]
    station["interaction_type"] = "multi_tick"
    station["duration_ticks"] = DURATION
    station["interactions"] = {"on_start": [], "per_tick": [], "on_completion": []}
    station["interactions"][stage] = commands
    _dump(level / "affordances.yaml", affordances)

    arena = _yaml(level / "arena.yaml")
    arena["arena"]["spawn"] = {"type": "fixed", "at": arena["arena"]["placement"]["affordances"][STATION]["at"]}
    _dump(level / "arena.yaml", arena)

    appearance = _yaml(level / "items.yaml")
    for entry in appearance["items_appearance"]["items"]:
        entry["spawn_count"] = 1 if entry["item_type"] == "medkit" and medkit is not None else 0
    _dump(level / "items.yaml", appearance)
    if medkit is not None:
        items = _yaml(pack / "items.yaml")
        (kit,) = (item for item in items["items"]["item_types"] if item["id"] == "medkit")
        kit.update(medkit)
        _dump(pack / "items.yaml", items)
    return pack


def _start(pack: Path):
    universe = UniverseCompiler().compile(pack, use_cache=False)
    return start_named_action_episode(universe, level=LEVEL, worlds=("clock-0",))


def _read(env, name: str) -> float:
    return float(env.vfs_registry.get(name, reader="engine")[0].item())


@pytest.mark.parametrize("delay", [0, 2])
@pytest.mark.parametrize(("stage", "firings"), [("per_tick", DURATION), ("on_completion", 1)])
def test_a_multi_tick_delay_counts_from_the_tick_its_command_runs(tmp_path: Path, stage: str, firings: int, delay: int) -> None:
    """Each firing schedules a block ``delay`` ticks ahead of the world tick it runs at; every
    block runs, and the last runs ``delay`` ticks after the last firing. ``tick`` inside the list
    reads the world clock, not the interaction's progress."""
    commands = [
        {"modify": "scheduled_at", "value": "tick"},
        {"delay": str(delay), "do": [{"modify": "ran_at", "value": "tick"}, {"modify": "runs", "value": "runs + 1"}]},
    ]
    env, step = _start(_pack(tmp_path, stage=stage, commands=commands))
    waits = 4
    for _ in range(waits):
        step("WAIT")
    for _ in range(DURATION):
        step("INTERACT")
    last_firing = waits + DURATION - 1
    assert _read(env, "scheduled_at") == float(last_firing)
    for _ in range(delay + 1):
        step("WAIT")

    assert _read(env, "runs") == float(firings)
    assert _read(env, "ran_at") == float(last_firing + delay)
    assert env.delayed_commands.scheduler.pending == {}


def test_a_multi_tick_spawn_checks_the_cooldown_at_the_world_tick(tmp_path: Path) -> None:
    """A medkit that expires at world tick ``d`` with cooldown 3 blocks a spawn until ``d + 3``.
    A per-tick ``spawn_item`` at ``d + 2``, ``d + 3`` and ``d + 4`` is refused once, then spawns
    twice, each stamped with the world tick it ran at.

    Item lifetimes advance with the clock at the end of a step, so the medkit that is gone
    after a step expired at the tick that step advanced to."""
    commands = [{"spawn_item": "medkit", "position": "target", "quantity": 1, "do": []}]
    env, step = _start(_pack(tmp_path, stage="per_tick", commands=commands, medkit={"duration": 2, "cooldown": 3}))

    def medkits() -> list[int]:
        return sorted(item.spawn_tick for item in env.item_manager.items_in_world(0) if item.item_type == "medkit")

    assert medkits() == [0]
    expired_at = None
    for _ in range(10):
        step("WAIT")
        if not medkits():
            expired_at = env.global_tick
            break
    assert expired_at is not None
    step("WAIT")
    step("WAIT")
    assert env.global_tick == expired_at + 2
    for _ in range(DURATION):
        step("INTERACT")

    assert medkits() == [expired_at + 3, expired_at + 4]
    assert torch.equal(env.dones, torch.zeros_like(env.dones))
