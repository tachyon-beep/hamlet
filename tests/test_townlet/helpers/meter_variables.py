"""Edit a meter's declaration in a copied pack.

A meter is a bounded agent variable: its initial value, bounds and normalization live on its
declaration in the pack's ``variables``; its dynamics are ``rules`` and its lethal bounds are
``terminals``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from townlet.vfs.schema import VariableScope


def edit_meter_variable(pack: Path, name: str, **fields: Any) -> None:
    """Update the declaration of variable ``name`` in ``pack/variables.yaml`` with ``fields``."""
    path = pack / "variables.yaml"
    document = yaml.safe_load(path.read_text())
    declaration = next(d for d in document["variables"]["declarations"] if d["id"] == name)
    declaration.update(fields)
    if fields.get("exposed_to") == []:
        del declaration["semantic_type"]
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def declared_meters(pack: Path) -> tuple[str, ...]:
    """The meters ``pack/variables.yaml`` declares: its bounded agent-scope scalars, in order."""
    declarations = yaml.safe_load((pack / "variables.yaml").read_text())["variables"]["declarations"]
    return tuple(d["id"] for d in declarations if d.get("scope") == "agent" and d.get("type") == "scalar" and d.get("bounds") is not None)


def keep_pack_meters(pack: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """``payload`` (a ``variables`` document) with the pack's meters ahead of its declarations.

    A test that replaces the pack's ``variables`` with its own roster keeps the pack's meters:
    every bounded variable the pack declares that ``payload`` does not.
    """
    current = yaml.safe_load((pack / "variables.yaml").read_text())["variables"]["declarations"]
    root = payload["variables"]
    declared = {declaration["id"] for declaration in root["declarations"]}
    meters = [d for d in current if d.get("bounds") is not None and d["id"] not in declared]
    return {**payload, "variables": {**root, "declarations": [*meters, *root["declarations"]]}}


def keep_pack_meters_text(pack: Path, text: str) -> str:
    """``keep_pack_meters`` over a ``variables`` document written as YAML text."""
    return yaml.safe_dump(keep_pack_meters(pack, yaml.safe_load(text)), sort_keys=False)


def tick_drain(level: Any, meter: str) -> float:
    """The net amount ``meter``'s authored ``tick`` rule removes each tick (drain minus recovery).

    Reads the level's effective ``rules``: the rule writes ``meter`` as literal ``additive_delta``
    writes (``-p`` or ``(-p)``, and ``r``); a meter with no tick rule drains 0.
    """
    writes = [
        write
        for rule in (level.rules.rules if level.rules is not None else ())
        if rule.phase == "tick"
        for write in rule.writes
        if write.variable_id == meter
    ]
    total = 0.0
    for write in writes:
        match = re.fullmatch(r"\(?(-?[0-9.e+-]+)\)?", write.expression)
        if match is None or write.composition != "additive_delta":
            raise ValueError(f"tick rule on {meter!r} is not a literal delta: {write.expression!r}")
        total += float(match.group(1))
    return -total


def action_cost(level: Any, meter: str, rule_id: str) -> float:
    """What the level's cost-of-acting rule ``rule_id`` (``move_cost`` or ``interact_cost``)
    charges ``meter``: its literal additive write, or 0 where it writes none."""
    writes = [
        write
        for rule in (level.rules.rules if level.rules is not None else ())
        if rule.id == rule_id
        for write in rule.writes
        if write.variable_id == meter
    ]
    if not writes:
        return 0.0
    (write,) = writes
    match = re.fullmatch(r"\(?-([0-9.e+-]+)\)?", write.expression)
    if match is None or write.composition != "additive_delta":
        raise ValueError(f"{rule_id} on {meter!r} is not a literal charge: {write.expression!r}")
    return float(match.group(1))


def meter_roster(level: Any) -> tuple[str, ...]:
    """The level's meters: every bounded agent-scope scalar, in declaration order.

    A bounded variable is stored (an expression variable cannot declare bounds), so each one has a
    column in the agent state; this is the same rule the viewer's bar roster falls back to.
    """
    return tuple(
        variable.id
        for variable in level.vfs_variables
        if VariableScope(variable.scope) == VariableScope.AGENT and variable.type == "scalar" and variable.bounds is not None
    )


def meter_columns(env: Any) -> dict[str, int]:
    """Each meter's column in ``env.vfs_registry.agent_state()``, in meter order."""
    columns = env.vfs_registry.agent_state_columns
    return {name: columns[name] for name in meter_roster(env.level)}
