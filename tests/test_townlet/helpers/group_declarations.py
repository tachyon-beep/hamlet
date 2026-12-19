"""Build schema-5 test packs from explicit storage choices in Python fixtures."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def group(name: str, kind: str, members: list[dict], *, capacity: int = 1, identity: str = "observed") -> dict:
    return {"name": name, "kind": kind, "members": members, "capacity": capacity, "identity": identity}


def group_document(groups: Sequence[dict]) -> dict:
    return {"groups": {"version": "1.0", "groups": list(groups), "traits": {}, "member_traits": {}}}


def agent_members(document: dict) -> list[dict]:
    return next(row["members"] for row in document["groups"]["groups"] if row["kind"] == "agent")


def simple_behavior(name: str) -> dict:
    return {
        "id": name,
        "name": name,
        "icon": "T",
        "duration": None,
        "cooldown": None,
        "programs": {},
    }


def object_catalog(item_types: list[dict], *, ground: int, arena: int, projection: str | None) -> dict:
    """An explicit catalog without any selectable actions."""
    return {
        "version": "1.0",
        "item_types": item_types,
        "max_items_in_world": ground,
        "arena_capacity": arena,
        "projection": projection,
        "actions": [],
    }


def _populate(doc: dict, declarations: Iterable[dict[str, Any]]) -> list[dict]:
    """Route fixture columns to their storage and return the world declarations."""
    rows = doc["groups"]["groups"]
    agent = agent_members(doc)
    world: list[dict] = []
    items = {g["name"]: g for g in rows if g["kind"] == "item"}
    affordances = [g for g in rows if g["kind"] == "affordance"]
    for var in declarations:
        member = dict(var)
        scope = member.pop("scope")
        owner = member.pop("item_profile", None)
        if scope == "agent":
            agent.append(member)
        elif scope == "global":
            world.append(member)
        elif scope == "affordance":
            for row in affordances:
                column = deepcopy(member)
                if isinstance(column.get("initial_value"), dict):
                    column["initial_value"] = column["initial_value"][row["name"]]
                row["members"].append(column)
        elif scope == "item":
            items[owner]["members"].append(member)
        else:
            raise ValueError(f"Unknown fixture scope {scope!r}")
    return world


def append_members(pack: Path, declarations: Iterable[dict[str, Any]]) -> None:
    """Extend a copied pack without disturbing its existing variables or groups."""
    path = pack / "groups.yaml"
    groups = yaml.safe_load(path.read_text())
    world = _populate(groups, declarations)
    path.write_text(yaml.safe_dump(groups, sort_keys=False))
    if world:
        path = pack / "variables.yaml"
        variables = yaml.safe_load(path.read_text())
        variables["variables"]["declarations"].extend(world)
        path.write_text(yaml.safe_dump(variables, sort_keys=False))


def write_roster(pack: Path, declarations: Iterable[dict[str, Any]], *, retain_meters: bool) -> list[dict]:
    """Write group members to a fixture and return its world declarations.

    Each input names a storage scope so a test can exercise the same contract across
    engine stores. Only the enclosing group selects storage in the written pack.
    """
    path = pack / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    agent = agent_members(doc)
    current = list(agent)
    for group in doc["groups"]["groups"]:
        group["members"].clear()
    world = _populate(doc, declarations)
    names = {entry["id"] for entry in (*agent, *world)}
    if retain_meters:
        agent[:0] = [d for d in current if d.get("bounds") is not None and d["id"] not in names]
    agent.extend(d for d in current if d["type"] == "collection")
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return world


def add_item(pack: Path, name: str, *, ground: int, bag: int) -> None:
    """Give a copied, item-free pack one explicit item behaviour and roster."""
    path = pack / "groups.yaml"
    doc = yaml.safe_load(path.read_text())
    if bag:
        agent_members(doc).append({"id": "bag", "type": "collection", "capacity": bag, "holds": [name]})
    doc["groups"]["groups"].append(group(name, "item", [], capacity=ground + bag, identity="interchangeable"))
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    item = simple_behavior(name)
    items = object_catalog([item], ground=ground, arena=ground + bag, projection="bag" if bag else None)
    if bag:
        # These fixtures exercise the pickup and slot actions of the smoke pack.
        path = Path(__file__).resolve().parents[3] / "configs/test/items_smoke/items.yaml"
        smoke = yaml.safe_load(path.read_text())["items"]
        item["programs"] = smoke["item_types"][0]["programs"]
        item["programs"]["use"] = []
        items["actions"] = [action for action in smoke["actions"] if action["source"]["type"] == "ground" or action["source"]["slot"] < bag]
    (pack / "items.yaml").write_text(yaml.safe_dump({"items": items}, sort_keys=False))
