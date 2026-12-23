"""Spell out existing behavior and retire redundant catalog and write fields."""

from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import yaml
from pydantic import NonNegativeInt, TypeAdapter

from townlet.universe.declarations import config_documents
from townlet.vfs.schema import MAX_WRITE_PRIORITY

from .yaml_edit import insert_fields, remove_field, render_flow_value, value_end

Row = dict[str, Any]
_OLD_PRIORITY = TypeAdapter(NonNegativeInt)
_INTERACTIONS = ("on_pickup", "on_use", "on_drop", "local_commands", "inventory_commands")


def rows(parent: Row, key: str) -> Iterator[Row]:
    """Copy only the path being upgraded. Aliased data in other declarations must not change."""
    values = parent.get(key)
    if isinstance(values, list):
        parent[key] = values.copy()
        for index, value in enumerate(values):
            if isinstance(value, dict):
                parent[key][index] = value.copy()
                yield parent[key][index]


def _normalize_priority(row: Row) -> None:
    """Write the integer the legacy rule and action DTOs actually used."""
    if row.get("priority") is not None:
        try:
            row["priority"] = _OLD_PRIORITY.validate_python(row["priority"])
        except ValueError as exc:
            raise ValueError(f"Expected a nonnegative integer priority, got {row['priority']!r}") from exc
        if row["priority"] > MAX_WRITE_PRIORITY:
            raise ValueError(f"Write priority exceeds {MAX_WRITE_PRIORITY}")


def _same(left: Any, right: Any) -> bool:
    """YAML edits must distinguish booleans and integral floats from integers."""
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right, strict=True))
    return bool(left == right)


def _upgrade(family: str, fields: Row) -> None:
    if family == "experiment":
        # Every version up to 0.3.0 required this name and read it nowhere.
        fields.pop("experiment_name", None)
    elif family == "variables":
        for variable in rows(fields, "declarations"):
            variable.setdefault("expression", None)
    elif family == "items":
        for item in rows(fields, "item_types"):
            item.pop("tags", None)
            item.setdefault("duration", None)
            item.setdefault("cooldown", None)
            interactions = item.get("interactions")
            if isinstance(interactions, dict):
                item["interactions"] = {**{name: [] for name in _INTERACTIONS}, **interactions}
                for name in ("local_commands", "inventory_commands"):
                    for command in interactions.get(name, []):
                        if isinstance(command, dict) and "effects" not in command:
                            raise ValueError(f"Provide at least one effect for {name} command {command.get('name')!r}")
    elif family == "items_appearance":
        fields.setdefault("items", [])
        for appearance in rows(fields, "items"):
            if appearance.pop("when_ast", None) is not None:
                raise ValueError("Remove the compiler-owned when_ast and supply its predicate in when before migration")
            appearance.setdefault("max_total", None)
            appearance.setdefault("when", None)
    elif family == "effects":
        for effect in rows(fields, "effect_definitions"):
            # The other effects have a subject. Its author decides whether a policy may see which one it is.
            if effect.get("observable") is False or str(effect.get("scope")).lower() in ("agent", "global"):
                effect.setdefault("subject_disclosure", None)
    elif family == "terminals":
        # Every terminal ended the episode. The first in the list won.
        conditions = fields.get("conditions")
        if isinstance(conditions, list) and all(isinstance(row, dict) and "id" in row for row in conditions):
            fields.setdefault("stops", [row["id"] for row in conditions])
    elif family == "drive":
        # A step that a terminal ended paid no step term and no novelty. Nothing rescaled the sum.
        fields.setdefault("delivery", "combined")
        fields.setdefault("novelty", "continuing")
        for ledger in ("extrinsic", "shaping"):
            for term in rows(fields, ledger):
                if term.get("kind") == "step":
                    term.setdefault("eligibility", "continuing")
                if term.get("kind") in ("step", "terminal"):
                    term.setdefault("weight", "1.0")
    elif family == "arena":
        if "axes" in fields or "map" in fields:
            # Each structure row stood for a whole wall.
            fields.setdefault("structure_disclosure", "whole_region")
    elif family in ("rules", "actions"):
        rules = family == "rules"
        for row in rows(fields, "rules" if rules else "custom_actions"):
            if rules:
                row.setdefault("priority", None)
                _normalize_priority(row)
            else:
                row.setdefault("source_affordance", None)
                row.setdefault("writes", [])
            for write in rows(row, "writes"):
                _normalize_priority(write)
                if write.get("composition") in ("clamp", "last_write_wins"):
                    write["composition"] = "overwrite"
                if rules:
                    write.setdefault("phase", None)
                    write.setdefault("priority", None)
                    effect = write.pop("effect", None)
                    if effect is not None and write.get("telemetry_label") is None:
                        if not isinstance(effect, str) or not effect.strip() or not isinstance(row.get("id"), str):
                            raise ValueError("Expected a rule id and nonempty effect before deriving a telemetry label")
                        # The old compiler stripped the id, then the whole derived label.
                        write["telemetry_label"] = f"{row['id'].strip()}:{effect}".strip()
                    write.setdefault("telemetry_label", None)


def _replace(text: str, node: yaml.ScalarNode, value: object) -> str:
    separator = " " if text[node.start_mark.index - 1] == ":" else ""
    return text[: node.start_mark.index] + separator + render_flow_value(value) + text[value_end(text, node) :]


def _edits(node: yaml.Node, before: Any, after: Any) -> Iterator[tuple[tuple[int, int], Callable[[str], str]]]:
    """Apply all fields right to left, including siblings after a changed child."""
    if _same(before, after):
        return
    if isinstance(node, yaml.SequenceNode):
        for child, old, new in zip(node.value, before, after, strict=True):
            yield from _edits(child, old, new)
    elif isinstance(node, yaml.MappingNode):
        additions = {name: value for name, value in after.items() if name not in before}
        if additions:
            yield (node.start_mark.index, 0), partial(insert_fields, node=node, fields=additions, keep_id=True)
        for key, child in node.value:
            name = key.value
            if name not in after:
                yield (key.start_mark.index, 1), partial(remove_field, row=node, key=key, value=child)
            elif isinstance(child, yaml.ScalarNode) and not _same(before[name], after[name]):
                if child.start_mark.index < key.end_mark.index:
                    raise ValueError(f"Expand the alias for {name} before migration")
                yield (child.start_mark.index, 1), partial(_replace, node=child, value=after[name])
            else:
                yield from _edits(child, before[name], after[name])


def convert_fields(text: str, upgrade: Callable[[str, Row], None]) -> str:
    documents = list(yaml.safe_load_all(text))
    before = [doc.copy() if isinstance(doc, dict) else doc for doc in documents]
    for doc in documents:
        if isinstance(doc, dict):
            for family, fields in doc.items():
                if isinstance(fields, dict):
                    doc[family] = fields.copy()
                    upgrade(family, doc[family])
    if _same(documents, before):
        return text
    changes: dict[tuple[int, int], Callable[[str], str]] = {}
    for node, old, new in zip(yaml.compose_all(text, Loader=yaml.SafeLoader), before, documents, strict=True):
        changes.update(_edits(node, old, new))
    for _, apply in sorted(changes.items(), reverse=True):
        text = apply(text)
    try:
        edited = list(yaml.safe_load_all(text))
    except yaml.composer.ComposerError as exc:
        raise ValueError(f"An edit removed a value that an alias repeats. Expand shared YAML aliases before migration: {exc}") from exc
    if not _same(edited, documents):
        raise ValueError("An edit affected another field. Expand shared YAML aliases before migration")
    return text


def migrate(root: Path) -> None:
    """Edit only the migration's private copy, regardless of declaration file names."""
    for path in config_documents(root):
        source = path.read_bytes().decode("utf-8")
        try:
            updated = convert_fields(source, _upgrade)
        except (ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if source != updated:
            path.write_bytes(updated.encode("utf-8"))
