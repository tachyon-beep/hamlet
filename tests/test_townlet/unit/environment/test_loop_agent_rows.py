"""An agent row expression as a ``for_each`` source, authored in a pack and run beside another world.

A loop element that is not a named collection's is an agent row of the whole batch. Each world
may bind only its own agent, whatever the author's expression evaluates to.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import append_members
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

ITEMS = Path(__file__).resolve().parents[4] / "configs" / "test" / "items_smoke"
LEVEL = "L0_smoke"


def _member(member_id: str, member_type: str, initial_value: float | None) -> dict[str, Any]:
    return {
        "id": member_id,
        "scope": "agent",
        "type": member_type,
        "lifetime": "episode",
        "expression": None,
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
        "bounds": None,
        "initial_value": initial_value,
    }


def _universe(tmp_path: Path, source: str, *, member: dict[str, Any] | None = None, bind: str | None = None) -> CompiledUniverse:
    """items_smoke with the agent variable ``visits`` (0.0) and the custom action ``VISIT``.

    VISIT writes ``bind`` to ``member`` before movement, then its commands add 1 to ``visits``
    for each element of ``source``.
    """
    pack = tmp_path / "pack"
    shutil.copytree(ITEMS, pack, ignore=shutil.ignore_patterns(".compiled"))
    append_members(pack, [_member("visits", "scalar", 0.0), *([] if member is None else [member])])
    writes = []
    if member is not None:
        writes.append(
            {
                "variable_id": member["id"],
                "expression": bind,
                "condition": None,
                "composition": "overwrite",
                "phase": "before_movement",
                "priority": 0,
                "clamp": None,
                "telemetry_label": "bind_source",
            }
        )
    path = pack / "actions.yaml"
    actions = yaml.safe_load(path.read_text())
    actions["actions"]["custom_actions"].append(
        {
            "name": "VISIT",
            "when": "true",
            "description": "Visit each element of the source",
            "source_affordance": None,
            "writes": writes,
            "commands": [{"for_each": source, "do": [{"modify": "visits", "value": "visits + 1"}]}],
        }
    )
    path.write_text(yaml.safe_dump(actions, sort_keys=False))
    path = pack / "levels" / LEVEL / "level.yaml"
    level = yaml.safe_load(path.read_text())
    level["level"]["enabled_actions"] = {"custom": ["WAIT", "VISIT"]}
    path.write_text(yaml.safe_dump(level, sort_keys=False))
    return UniverseCompiler().compile(pack, use_cache=False)


def _start(universe: CompiledUniverse, worlds: int):
    env, step = start_vector_action_episode(universe, level=LEVEL, worlds=tuple(f"visit-{i}" for i in range(worlds)))

    def act(*names: str) -> None:
        step(torch.tensor([env.action_ids[name] for name in names], dtype=torch.long))

    def visits() -> list[float]:
        return env.vfs_registry.get("visits", reader="engine").tolist()

    return act, visits


def test_an_agent_ref_loop_visits_only_each_worlds_own_agent(tmp_path: Path) -> None:
    act, visits = _start(_universe(tmp_path, "who", member=_member("who", "agent_ref", None), bind="agent_id"), 2)
    act("VISIT", "VISIT")
    assert visits() == [1.0, 1.0]
    act("WAIT", "VISIT")
    assert visits() == [1.0, 2.0]
    act("VISIT", "WAIT")
    assert visits() == [2.0, 2.0]


@pytest.mark.parametrize("acting", [0, 1])
def test_a_number_naming_the_other_worlds_agent_is_refused_before_the_loop_writes(tmp_path: Path, acting: int) -> None:
    universe = _universe(tmp_path, "row", member=_member("row", "scalar", 0.0), bind="1.0 - agent_id")
    act, visits = _start(universe, 2)
    names = ["WAIT", "WAIT"]
    names[acting] = "VISIT"
    with pytest.raises(ValueError, match=f"in world {1 - acting}, but this pipeline runs in world {acting}: worlds are independent"):
        act(*names)
    assert visits() == [0.0, 0.0]


def test_a_literal_agent_row_runs_alone_and_is_refused_beside_another_world(tmp_path: Path) -> None:
    universe = _universe(tmp_path, "0")
    act, visits = _start(universe, 1)
    act("VISIT")
    assert visits() == [1.0]
    act, visits = _start(universe, 2)
    with pytest.raises(ValueError, match="in world 0, but this pipeline runs in world 1: worlds are independent"):
        act("WAIT", "VISIT")
    assert visits() == [0.0, 0.0]
