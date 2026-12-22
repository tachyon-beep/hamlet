"""Derive packs whose custom actions bind an affordance row, and resume them with their worlds in another order."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import yaml

from tests.test_townlet.helpers.group_declarations import append_members
from tests.test_townlet.regressions.fixtures.episode_lanes import LEVEL_NAME, build_compiled_parent, copy_authored_config
from tests.test_townlet.regressions.fixtures.training_parent import ParentFixture
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.universe.compiled import CompiledUniverse


def member(name: str, kind: str, initial: Any, *, lifetime: str = "persistent", **shape: Any) -> dict[str, Any]:
    """An unbounded, engine-only member."""
    return {
        "id": name,
        "type": kind,
        "lifetime": lifetime,
        "initial_value": initial,
        "expression": None,
        "bounds": None,
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
        **shape,
    }


def bound_write(variable: str, expression: str, **changes: Any) -> dict[str, Any]:
    """An unconditional overwrite at the access phase, with any field replaced."""
    write = {
        "variable_id": variable,
        "expression": expression,
        "condition": None,
        "composition": "overwrite",
        "phase": "resolve_affordance_access_and_occupancy",
        "priority": 0,
        "clamp": None,
        "telemetry_label": f"write_{variable}",
    }
    assert changes.keys() <= write.keys()
    return write | changes


def bound_action(name: str, source: str, writes: list[dict[str, Any]]) -> dict[str, Any]:
    return {"name": name, "description": name, "when": "true", "source_affordance": source, "commands": [], "writes": writes}


def source_bound_pack(
    destination: Path,
    *,
    offer_members: Iterable[dict[str, Any]],
    worker_members: Iterable[dict[str, Any]],
    actions: list[dict[str, Any]],
    enabled: bool = True,
) -> Path:
    """The two-world episode-lanes pack plus these members on every offer and worker, and these actions."""
    pack = copy_authored_config(destination, lifespan=40, num_agents=2)
    append_members(pack, [{**row, "scope": "affordance"} for row in offer_members] + [{**row, "scope": "agent"} for row in worker_members])
    path = pack / "actions.yaml"
    document = yaml.safe_load(path.read_text())
    document["actions"]["custom_actions"].extend(actions)
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    if enabled:
        path = pack / "levels" / LEVEL_NAME / "level.yaml"
        document = yaml.safe_load(path.read_text())
        document["level"]["enabled_actions"]["custom"].extend(action["name"] for action in actions)
        path.write_text(yaml.safe_dump(document, sort_keys=False))
    return pack


def reloaded(universe: CompiledUniverse, path: Path) -> CompiledUniverse:
    universe.save_to_cache(path)
    return CompiledUniverse.load_from_cache(path)


def resume_from_file(compiled: CompiledUniverse, saved: Path, *, lanes: tuple[str, ...], roster: WorldRosterDeclaration) -> ParentFixture:
    """Restore a saved completed boundary with the named worlds in these batch rows."""
    target = build_compiled_parent(compiled, lanes, world_roster=roster, level_name=LEVEL_NAME)
    target.restore_completed(torch.load(saved, weights_only=False))
    return target


def offer_row(universe: CompiledUniverse, name: str) -> int:
    return universe.level_summary(LEVEL_NAME).affordance_id_to_index[name]
