"""Packs whose custom actions run the command lists under test, copied from ``configs/test/items_smoke``."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.effects.context import ExecutionContext
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

SOURCE = Path(__file__).resolve().parents[3] / "configs" / "test" / "items_smoke"
LEVEL = "L0_smoke"


def edit_yaml(path: Path, change: Callable[[Any], None]) -> None:
    """Apply ``change`` to one document of a copied pack."""
    document = yaml.safe_load(path.read_text())
    change(document)
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def member(name: str, initial: Any = 0.0, **changes: Any) -> dict[str, Any]:
    """An unbounded, unobserved member that commands can write."""
    return {
        "id": name,
        "type": "scalar",
        "lifetime": "episode",
        "expression": None,
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": initial,
        **changes,
    }


def effect(
    name: str,
    *,
    scope: str = "agent",
    policy: str = "renew",
    duration: int | str = 5,
    on_spawn: Sequence[dict] = (),
    on_tick: Sequence[dict] = (),
    on_interrupt: Sequence[dict] = (),
) -> dict[str, Any]:
    return {
        "id": name,
        "scope": scope,
        "duration": duration,
        "reapply_policy": policy,
        "observable": False,
        "subject_disclosure": None,
        "on_spawn": list(on_spawn),
        "on_tick": list(on_tick),
        "on_despawn": [],
        "on_interrupt": list(on_interrupt),
    }


def modify(path: str, value: str) -> dict[str, str]:
    return {"modify": path, "value": value}


def spawn(name: str, target: str = "target", intensity: float = 1.0) -> dict[str, Any]:
    return {"spawn_effect": name, "target": target, "intensity": intensity}


def interrupt(name: str, target: str = "target", which: str = "all", if_absent: str = "ignore") -> dict[str, str]:
    return {"interrupt_effect": name, "target": target, "which": which, "if_absent": if_absent}


def run_all(*commands: dict[str, Any]) -> dict[str, Any]:
    """One command that runs ``commands`` in order, so an ordered list can be a parallel branch."""
    return {"if": "true", "then": list(commands), "else": []}


def write_command_pack(
    root: Path,
    actions: Mapping[str, Sequence[dict[str, Any]]],
    *,
    members: Sequence[dict[str, Any]] = (),
    item_members: Sequence[dict[str, Any]] = (),
    effects: Sequence[dict[str, Any]] = (),
) -> Path:
    """Copy the smoke pack and declare each of ``actions`` as an always legal custom action.

    ``members`` belong to the agent and ``item_members`` to every item group. The pack keeps time,
    so its commands can delay.
    """
    pack = root / "pack"
    shutil.copytree(SOURCE, pack, ignore=shutil.ignore_patterns(".compiled"))

    def groups(document):
        agent_members(document).extend(members)
        for group in document["groups"]["groups"]:
            if group["kind"] == "item":
                group["members"].extend(item_members)

    def catalog(document):
        document["effects"]["effect_definitions"].extend(effects)
        document["effects"]["max_active_effects"].update({"global": 4, "agent": 4})

    def vocabulary(document):
        document["actions"]["custom_actions"].extend(
            {"name": name, "when": "true", "description": name, "writes": [], "source_affordance": None, "commands": list(commands)}
            for name, commands in actions.items()
        )

    edit_yaml(pack / "groups.yaml", groups)
    edit_yaml(pack / "effects.yaml", catalog)
    edit_yaml(pack / "actions.yaml", vocabulary)
    edit_yaml(pack / "stratum.yaml", lambda document: document["stratum"].update(temporal_support="enabled"))
    edit_yaml(
        pack / "levels" / LEVEL / "level.yaml", lambda document: document["level"].update(enabled_actions={"custom": ["WAIT", *actions]})
    )
    return pack


def shorten_run(pack: Path, *, worlds: int, time_limit: int) -> None:
    """Cut the level's run to episodes of ``time_limit`` ticks that train at once and are saved each time."""
    level = pack / "levels" / LEVEL

    def run(document: Any) -> None:
        document["run"]["identity"]["worlds"] = worlds
        document["run"]["envelope"]["checkpoint_interval"] = 1

    edit_yaml(level / "run.yaml", run)
    edit_yaml(level / "level.yaml", lambda document: document["level"]["episode"].update(time_limit=time_limit))
    edit_yaml(level / "learner.yaml", lambda document: document["learner"]["replay"].update(batch_size=2, min_size=2))


def compile_pack(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


class CommandRun:
    """One world per lane, each taking its own named action on every tick."""

    def __init__(self, universe: CompiledUniverse, worlds: int) -> None:
        self.env: VectorizedHamletEnv
        self.env, self._step = start_vector_action_episode(universe, level=LEVEL, worlds=tuple(f"lane-{row}" for row in range(worlds)))

    def step(self, *names: str) -> CommandRun:
        self._step(torch.tensor([self.env.action_ids[name] for name in names], dtype=torch.long))
        return self

    def read(self, *names: str) -> list[tuple[float, ...]]:
        """The named members, one row per world."""
        columns = [self.env.vfs_registry.get(name, reader="engine").tolist() for name in names]
        return list(zip(*columns, strict=True))

    def items(self, world: int, *names: str) -> list[tuple[int, int, tuple[float, ...]]]:
        """Each live item of ``world`` in creation order: its instance, its arena row and the named members."""
        registry, manager = self.env.vfs_registry, self.env.item_manager
        found = []
        for item in sorted(manager.live_items.values(), key=lambda item: item.instance_id):
            if manager.world_of(item) == world:
                state = ExecutionContext(vfs_registry=registry).read_item_state(item.vfs_index)
                found.append((item.instance_id, item.vfs_index, tuple(state[name].item() for name in names)))
        return found

    def charged(self, world: int) -> int:
        """The command work this world was charged on the latest tick."""
        scheduler = self.env.delayed_commands.scheduler
        if scheduler._work_tick.get(world) != scheduler.current_tick:
            return 0
        return scheduler._work_by_world[world]
