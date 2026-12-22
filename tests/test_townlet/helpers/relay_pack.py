"""A pack whose ``RELAY`` action starts a job that schedules its own successor in the same tick."""

import json
from pathlib import Path
from typing import Any

import yaml

from tests.test_townlet.helpers.execution_limits import STARTING_LIMITS
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.regressions.fixtures.episode_lanes import LEVEL_NAME, copy_authored_config

#: Deliveries, spawns, conditions, writes and delays: each link of the relay costs five.
LINK_WORK = 5


def edit_yaml(path: Path, change: Any) -> None:
    document = yaml.safe_load(path.read_text())
    change(document)
    # Through JSON, so a list used twice is written twice and each command has its own line.
    path.write_text(yaml.safe_dump(json.loads(json.dumps(document)), sort_keys=False))


def line_of(path: Path, text: str) -> str:
    """The ``name:line`` of the only line that holds ``text``."""
    (number,) = [number for number, line in enumerate(path.read_text().splitlines(), start=1) if text in line]
    return f"{path.name}:{number}"


def agent_effect(effect_id: str, policy: str, **hooks: list[dict]) -> dict:
    empty: dict[str, list[dict]] = {"on_spawn": [], "on_tick": [], "on_despawn": [], "on_interrupt": []}
    assert hooks.keys() <= empty.keys()
    settings = {
        "id": effect_id,
        "scope": "agent",
        "duration": 50,
        "reapply_policy": policy,
        "observable": False,
        "subject_disclosure": None,
    }
    return settings | empty | hooks


def spawn(effect_id: str, target: str = "self") -> dict:
    return {"spawn_effect": effect_id, "target": target, "intensity": 1.0}


def relay_pack(destination: Path, *, links: int, worlds: int = 2, horizon: int = 20, **limits: int) -> Path:
    """``RELAY`` starts a relay of ``links`` deliveries, one pending at a time, all due in the tick that starts it.

    ``ORDINARY`` writes a random reading at once and another after a zero-tick delay. Every
    limit but ``limits`` has its starting value, apart from a cascade depth that lets the relay
    finish: each successor carries its predecessor's depth.
    """
    pack = copy_authored_config(destination, lifespan=horizon, num_agents=worlds)

    def declare_state(document: dict) -> None:
        agent_members(document).extend(
            {
                "id": name,
                "type": "scalar",
                "lifetime": "episode",
                "expression": None,
                "readable_by": ["engine"],
                "writable_by": ["engine"],
                "exposed_to": [],
                "bounds": None,
                "initial_value": 0.0,
            }
            for name in ("links", "reading")
        )

    successor = {"delay": "0", "do": [{"modify": "links", "value": "links + 1"}, spawn("relay")]}
    link = [{"if": f"links < {links}", "then": [successor], "else": []}]

    def declare_effects(document: dict) -> None:
        document["effects"].update(
            execution_limits=STARTING_LIMITS | {"max_cascade_depth": 5_000} | limits,
            max_active_effects={"global": 0, "agent": 1, "item": 0, "affordance": 0},
            effect_definitions=[agent_effect("relay", "merge", on_spawn=link, on_interrupt=link)],
        )

    draw = {"modify": "reading", "value": "reading + uniform(0.0, 1.0)"}
    programs = {"RELAY": [spawn("relay", "target")], "ORDINARY": [draw, {"delay": "0", "do": [draw]}]}

    def declare_actions(document: dict) -> None:
        document["actions"]["custom_actions"].extend(
            {"name": name, "source_affordance": None, "writes": [], "when": "true", "description": name.lower(), "commands": commands}
            for name, commands in programs.items()
        )

    edit_yaml(pack / "groups.yaml", declare_state)
    edit_yaml(pack / "effects.yaml", declare_effects)
    edit_yaml(pack / "actions.yaml", declare_actions)
    edit_yaml(
        pack / "levels" / LEVEL_NAME / "level.yaml",
        lambda document: document["level"]["enabled_actions"]["custom"].extend(programs),
    )
    return pack
