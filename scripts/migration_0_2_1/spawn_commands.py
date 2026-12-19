"""Check command-local names and give legacy spawns an explicit empty success block."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import yaml

from townlet.world.expression.references import COLLECTION_OPERANDS

from .yaml_edit import LINE_BREAK, _last_value, expand_aliases, key_token, value_end

# Paths to command lists. A program may itself be named "spawn_item", and
# metadata and distribution parameters can use the same key as literal data.
_LISTS = (
    "actions.custom_actions.*.commands",
    "items.item_types.*.programs.*",
    *(f"effects.effect_definitions.*.{name}" for name in ("on_spawn", "on_tick", "on_despawn", "on_interrupt")),
    *(f"affordances.affordances.*.interactions.{name}" for name in ("on_start", "per_tick", "on_completion")),
    # Unversioned fragments in the combined migration can still have old hooks.
    *(f"items.item_types.*.interactions.{name}" for name in ("on_pickup", "on_use", "on_drop")),
    *(f"items.item_types.*.interactions.{name}.*.effects" for name in ("local_commands", "inventory_commands")),
)


def _select(node: yaml.Node, path: str) -> Iterator[yaml.Node]:
    if not path:
        yield node
        return
    segment, _, rest = path.partition(".")
    if isinstance(node, yaml.MappingNode):
        for key, child in node.value:
            if segment == "*" or key.value == segment:
                yield from _select(child, rest)
    elif isinstance(node, yaml.SequenceNode) and segment == "*":
        for entry in node.value:
            yield from _select(entry, rest)


def _walk(commands: yaml.Node) -> Iterator[yaml.MappingNode]:
    if not isinstance(commands, yaml.SequenceNode):
        return
    for node in commands.value:
        if not isinstance(node, yaml.MappingNode):
            continue
        yield node
        for branch in ("then", "else", "do", "parallel", "default", "cases.*.do"):
            for nested in _select(node, branch):
                yield from _walk(nested)


def _commands(doc: yaml.Node) -> Iterator[yaml.MappingNode]:
    for path in _LISTS:
        for commands in _select(doc, path):
            yield from _walk(commands)


def check_let_bindings(files: dict[Path, str], *, agent_collections: set[str]) -> None:
    """Reject only command locals that would collide with new collection names or functions."""
    reserved = agent_collections | COLLECTION_OPERANDS.keys()
    for path, text in files.items():
        if "let" not in text and "\\" not in text:
            continue
        for doc in yaml.compose_all(text, Loader=yaml.SafeLoader):
            for command in _commands(doc):
                for key, value in command.value:
                    if key.value == "let" and isinstance(value, yaml.ScalarNode) and value.value in reserved:
                        raise ValueError(
                            f"{path}:{key.start_mark.line + 1}: Rename let {value.value!r} and its uses before migration. "
                            "The name is reserved by a collection member or function."
                        )


def _legacy_commands(doc: yaml.Node) -> Iterator[yaml.MappingNode]:
    for node in _commands(doc):
        keys = {key.value for key, _ in node.value}
        if "spawn_item" in keys and "do" not in keys:
            yield node


def upgrade(text: str) -> str:
    """Append do: [] after the original fields, preserving quotes, comments and newlines."""
    if "spawn_item" not in text and "\\" not in text:
        return text
    if "*" in text and "&" in text:
        changed = [
            (doc.start_mark.index, doc.end_mark.index)
            for doc in yaml.compose_all(text, Loader=yaml.SafeLoader)
            if any(_legacy_commands(doc))
        ]
        if changed:
            text = expand_aliases(text, changed)
    edits: dict[int, str] = {}
    for doc in yaml.compose_all(text, Loader=yaml.SafeLoader):
        for command in _legacy_commands(doc):
            last = command.value[-1][1]
            end = value_end(text, _last_value(last))
            if command.flow_style:
                edits[end] = ", do: []"
            else:
                line = LINE_BREAK.search(text, end)
                newline = line.group() if line else ("\r\n" if "\r\n" in text else "\n")
                column = key_token(text, command.value[0][0]).start_mark.column
                edits[line.start() if line else len(text)] = newline + " " * column + "do: []"
    for index, addition in sorted(edits.items(), reverse=True):
        text = text[:index] + addition + text[index:]
    return text
