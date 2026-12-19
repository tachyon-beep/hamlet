"""Make the former item interaction protocol explicit in authored schema-5 packs."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from textwrap import indent
from typing import TYPE_CHECKING, Any

import yaml

from townlet.vfs.collections import MAX_COLLECTION_SIZE
from townlet.world.expression.references import is_identifier

from . import explicit_fields, expressions
from .yaml_edit import LINE_BREAK, _last_value, comments, expand_aliases, mapping_entry, render_flow_value, split_sequence, value_end

if TYPE_CHECKING:
    from .groups import Family

_LOG = logging.getLogger(__name__)
Row = dict[str, Any]
_HEADERS = {"actions", "arena_capacity", "projection"}
_HOOKS = {"on_pickup", "on_use", "on_drop", "local_commands", "inventory_commands"}


@dataclass(frozen=True)
class _Program:
    name: str
    lead: list[Row]
    commands: list[Row]
    source: yaml.MappingNode
    key: str


def _verb(item: str, scope: str, command: Row) -> str:
    """Preserve the previous public action name, including its item and location."""
    return f"ITEM_{scope.upper()}_{item.upper()}_{command['name'].upper()}"


def _program_name(action: str) -> str:
    """Public verbs admit Unicode. Their program identifiers use the expression alphabet."""
    if is_identifier(action):
        return action
    # Public names are uppercase, so no literal character can supply the lowercase
    # 'u' introducing an escape. Preserve distinct providers across all groups.
    return "".join(char if char.isascii() else f"_u{ord(char):04X}_" for char in action)


def _selectors(rows: list[Row], slots: int) -> list[Row]:
    def action(name: str, source: Row, run: str, *, where: str = "true", description: str | None = None) -> Row:
        return {"name": name, "description": description, "source": source.copy(), "where": where, "run": run}

    ground: Row = {"type": "ground", "at": "here"}
    held: Row = {"type": "collection", "path": "bag", "slot": None}
    actions = [action("GET", ground, "take", where="count(bag) < capacity(bag) and not contains(bag, item)")]
    for slot in range(slots):
        source: Row = {**held, "slot": slot}
        actions.append(action(f"USE_SLOT_{slot}", source, "use"))
        actions.append(action(f"DROP_SLOT_{slot}", source, "release"))
    for item in rows:
        for scope, source in (("local", ground), ("inventory", held)):
            for verb in item["interactions"][f"{scope}_commands"]:
                name = _verb(item["id"], scope, verb)
                actions.append(action(name, source, _program_name(name), description=verb.get("description")))
    duplicates = [name for name, count in Counter(row["name"] for row in actions).items() if count > 1]
    if duplicates:
        raise ValueError(f"Legacy item verbs have duplicate action names {duplicates}")
    return actions


def _check(item: Row) -> None:
    if "programs" in item:
        raise ValueError("Cannot combine old item behaviour with programs")
    if type(item.get("exclusive")) is not bool:
        raise ValueError(f"Item {item['id']!r} must declare exclusive as a boolean")
    hooks = item.get("interactions")
    if not isinstance(hooks, dict):
        raise ValueError(f"Item {item['id']!r} must declare interactions")
    if set(hooks) != _HOOKS:
        raise ValueError(f"Unexpected or missing interactions fields on {item['id']!r}: {sorted(set(hooks) ^ _HOOKS)}")
    if any(not isinstance(commands, list) or not all(isinstance(cmd, dict) for cmd in commands) for commands in hooks.values()):
        raise ValueError(f"Item {item['id']!r} interaction hooks must be lists of commands")
    for verb in hooks["local_commands"] + hooks["inventory_commands"]:
        if (
            not isinstance(verb.get("name"), str)
            or not verb["name"].replace("_", "").isalnum()
            or not isinstance(verb.get("effects"), list)
            or not verb["effects"]
            or set(verb) - {"name", "description", "effects"}
        ):
            raise ValueError(f"Invalid custom command for item {item['id']!r}: {verb!r}")


def _programs(item: Row, source: yaml.MappingNode, admitted: bool, restricted: bool) -> list[_Program]:
    hooks = item["interactions"]
    take: list[Row] = []
    release: list[Row] = []
    if admitted:
        take.append({"insert": "item", "into": "bag", "slot": None})
        release.append({"discard": "item", "from": "bag"})
        if item["exclusive"]:
            take.append({"attach": "item", "to": "target"})
            release.append({"place": "item", "position": "target"})
    # GET only sees providers of 'take'. Preserve an excluded group's dormant
    # pickup hook without making that group eligible for collection insertion.
    result = [
        _Program("pickup" if restricted else "take", take, hooks["on_pickup"], source, "on_pickup"),
        _Program("use", [], hooks["on_use"], source, "on_use"),
        _Program("release", release, hooks["on_drop"], source, "on_drop"),
    ]
    for scope in ("local", "inventory"):
        key = f"{scope}_commands"
        _, sequence = mapping_entry(source, key)
        for verb, node in zip(hooks[key], sequence.value, strict=True):
            result.append(_Program(_program_name(_verb(item["id"], scope, verb)), [], verb["effects"], node, "effects"))
    if len({p.name for p in result}) != len(result):
        raise ValueError(f"Duplicate program on {item['id']!r}")
    return result


def _program_text(text: str, row: yaml.MappingNode, item: Row, holds: set[str]) -> tuple[int, int, str]:
    """Retain authored command rows, comments and expression quoting in block mappings."""
    key, hooks = mapping_entry(row, "interactions")
    if not isinstance(hooks, yaml.MappingNode):
        raise ValueError(f"Expected an interactions mapping on {item['id']!r}")
    admitted = item["id"] in holds
    programs = _programs(item, hooks, admitted, bool(holds) and not admitted)
    expected = {p.name: p.lead + p.commands for p in programs}
    start = key.start_mark.index
    end = value_end(text, _last_value(hooks))
    if row.flow_style:
        return start, end, "programs: " + render_flow_value(expected)

    line_break = LINE_BREAK.search(text, end)
    end = line_break.start() if line_break else len(text)
    newline = line_break.group() if line_break else "\n"
    lines: list[str] = []
    for p in programs:
        if not p.source.flow_style:
            old_key, _ = mapping_entry(p.source, p.key)
            first = old_key.start_mark.index - old_key.start_mark.column
            notes = []
            for previous in reversed(text[:first].splitlines()):
                if not previous.lstrip().startswith("#"):
                    break
                notes.append(previous.lstrip())
            lines.extend(reversed(notes))
        _, old = split_sequence(text, p.source, p.key, set())
        commands = ["- " + render_flow_value(cmd) for cmd in p.lead] + old
        lines.append(p.name + (":" if commands else ": []"))
        lines.extend(indent(cmd.replace("\r\n", "\n"), "  ") for cmd in commands)
    # Comments attached to a disappearing hook key belong with the new programs.
    body = "\n".join(lines)
    missing = Counter(comments(text[start:end])) - Counter(comments(body))
    body = "\n".join([*missing.elements(), body])
    rendered = "programs:\n" + indent(body, " " * (key.start_mark.column + 2))
    if not explicit_fields._same(yaml.safe_load(rendered), {"programs": expected}):
        raise ValueError(f"Expand the item commands for {item['id']!r} before migration")
    return start, end, rendered.replace("\n", newline)


def _convert_file(text: str, fragments: list[Family], header: Row | None, holds: set[str]) -> str:
    """Edit only this catalog's fragments. The roster and action order span all fragments."""
    nodes = [f.mapping(text, "items") for f in fragments]
    text = expand_aliases(text, [(n.start_mark.index, n.end_mark.index) for n in nodes])
    original = list(yaml.safe_load_all(text))

    def fields(family: str, data: Row) -> None:
        nonlocal header
        if family != "items":
            return
        if header is not None:
            data.update(header)
            header = None
        for item in explicit_fields._rows(data, "item_types"):
            item.pop("exclusive")

    text = explicit_fields.convert_fields(text, fields)
    changes = []
    for f in fragments:
        items = original[f.document]["items"]
        if "item_types" not in items:
            continue
        _, types = mapping_entry(f.mapping(text, "items"), "item_types")
        for item, node in zip(items["item_types"], types.value, strict=True):
            changes.append(_program_text(text, node, item, holds))
    for start, end, replacement in sorted(changes, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def _legacy_bag(groups: list[Family], ids: set[str]) -> tuple[int, set[str]]:
    """The intermediate schema had one possible collection, the agent's bag."""
    collections = [
        (group, member) for f in groups for group in f.fields["groups"] for member in group["members"] if member.get("type") == "collection"
    ]
    if not collections:
        return 0, set()
    group, bag = collections[0]
    if len(collections) != 1 or group["kind"] != "agent" or group["capacity"] != 1 or bag["id"] != "bag":
        raise ValueError("Cannot infer the legacy item projection from these collection declarations")
    holds = bag["holds"]
    if (
        not isinstance(holds, list)
        or not all(isinstance(name, str) for name in holds)
        or len(set(holds)) != len(holds)
        or not set(holds) <= ids
        or not holds
    ):
        raise ValueError("Expected bag.holds to list distinct item types from the catalog")
    if type(bag["capacity"]) is not int or bag["capacity"] < 1:
        raise ValueError("Expected positive bag capacity")
    return bag["capacity"], set(holds)


def upgrade(files: dict[Path, str], fragments: list[Family], catalog: Row, *, groups: list[Family] | None, label: Path) -> bool:
    """Convert a schema-4 or single-bag catalog and return whether it changed."""
    existing = set().union(*(_HEADERS & f.fields.keys() for f in fragments))
    rows = catalog["item_types"]
    if existing:
        if (
            groups is None
            or existing != _HEADERS
            or any("programs" not in row or {"exclusive", "interactions"} & row.keys() for row in rows)
        ):
            raise ValueError(f"Cannot combine old item behaviour with {sorted(existing)}")
        return False
    for item in rows:
        _check(item)
    ids = {item["id"] for item in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate item type IDs")
    slots, holds = (catalog["max_items_per_agent"], ids) if groups is None else _legacy_bag(groups, ids)
    ground = catalog["max_items_in_world"]
    if type(slots) is not int or not 0 <= slots <= MAX_COLLECTION_SIZE or type(ground) is not int or ground < 0:
        raise ValueError(f"Expected nonnegative ground space and a bag capacity no greater than {MAX_COLLECTION_SIZE}")
    if slots and not holds:
        raise ValueError("Cannot migrate a positive bag capacity without any item groups")
    if not slots:
        holds = set()
    if slots and ground:
        for row in rows:
            if row["id"] not in holds and row["interactions"]["inventory_commands"]:
                name = _verb(row["id"], "inventory", row["interactions"]["inventory_commands"][0])
                raise ValueError(f"{name} cannot be migrated. Its only provider is excluded from bag.holds")
    header: Row | None = {
        "arena_capacity": ground + slots,
        "projection": "bag" if slots else None,
        "actions": _selectors(rows, slots) if ground and slots else [],
    }
    # Fragments concatenate item_types in transport order. Emit the complete
    # selector list once so slot actions always precede every custom action.
    for path in dict.fromkeys(f.path for f in fragments):
        parts = [f for f in fragments if f.path == path]
        files[path] = _convert_file(files[path], parts, header, holds)
        header = None
    migrate_loops(files, has_bag=bool(slots))
    shared = [item["id"] for item in rows if item["id"] in holds and not item["exclusive"]]
    if ground and shared:
        _LOG.warning(
            "%s: shared pickup (exclusive: false) for %s keeps the object on the ground. "
            "GET skips existing references. Observations and spawn_item origins self and random now follow ground placement. "
            "To spawn at the actor during direct use or a held verb, choose position: target. "
            "To carry the object, add {attach: item, to: target} after insert and {place: item, position: target} after discard.",
            label,
            ", ".join(repr(name) for name in shared),
        )
    return True


def migrate_loops(files: dict[Path, str], *, has_bag: bool) -> None:
    """Rewrite only authored loop operands, including those in level documents."""

    def loop(value: str, _path: Path, _line: int, _family: str) -> str:
        if value != "inventory_items":
            return value
        if not has_bag:
            raise ValueError("Cannot convert for_each: inventory_items without an agent bag")
        return "bag"

    for path, text in files.items():
        if "inventory_items" in text or "\\" in text:
            if "&" in text and "*" in text:
                changed = [
                    (doc.start_mark.index, doc.end_mark.index)
                    for doc in yaml.compose_all(text, Loader=yaml.SafeLoader)
                    if isinstance(doc, yaml.MappingNode)
                    and any(
                        operand and field.value == "inventory_items" for field, operand in expressions._scalars(doc, only_for_each=True)
                    )
                ]
                if changed:
                    text = expand_aliases(text, changed)
            files[path] = expressions.rewrite_expressions(path, text, loop, only_for_each=True)
