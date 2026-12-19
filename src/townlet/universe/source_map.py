"""Named provenance lookups for compiler products that refer to declaration entities."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic_core import ErrorDetails

from townlet.world.expression.checked import Origin

_TRAILING_SEGMENT = re.compile(r"(\.[A-Za-z_0-9]+|\[\d+\])$")


def member_pointer(pointer: str, key: Any) -> str:
    if isinstance(key, int):
        return f"{pointer}[{key}]"
    return f"{pointer}.{key}" if pointer else str(key)


def validation_pointer(payload: Any, segments: tuple[str | int, ...], issue: ErrorDetails) -> str:
    """Locate a validation failure in either a source declaration or a cached family."""
    context = issue.get("ctx")
    pointer = ""
    node: Any = payload
    tagged_node = None
    for index, segment in enumerate(segments):
        if isinstance(node, Mapping):
            if segment == "variable" and pointer.startswith("groups[") and ".members[" in pointer and tagged_node is not node:
                tagged_node = node
                continue
            # Consume a union tag once, even when it also names an
            # authored field (a terminal term has a terminal key).
            if (
                node is not tagged_node
                and (segment not in node or (index + 1 < len(segments) and (segments[index + 1] in node or issue["type"] == "missing")))
                and any(node.get(key) == segment for key in ("type", "strategy", "mode", "kind"))
            ):
                tagged_node = node
                continue
            node = node.get(segment)
        elif isinstance(node, list) and isinstance(segment, int) and segment < len(node):
            node = node[segment]
        else:
            node = None
        pointer = member_pointer(pointer, segment)
    if issue["type"] == "union_tag_invalid" and isinstance(node, Mapping) and context:
        # Pydantic stringifies the tag even for numbers and null.
        # The quoted discriminator tells us which YAML key it read.
        for key in node:
            if repr(key) == context.get("discriminator"):
                pointer = member_pointer(pointer, key)
                break
    return pointer


def variable_location_key(profile: str | None, identifier: str) -> str:
    """Encode canonical variable identity without ambiguous name separators."""
    return f"variables:{json.dumps((profile, identifier), separators=(',', ':'))}"


class SourceMap:
    """An index of declaration origins for existing cross-family product consumers."""

    def __init__(self) -> None:
        self._origins: dict[str, Origin] = {}

    def record(self, key: str, file_path: Path, line: int | None) -> None:
        self.add(key, Origin(file_path, line, None, key))

    def add(self, key: str, origin: Origin) -> None:
        self._origins[key] = origin

    def lookup_origin(self, location: str) -> Origin | None:
        parts = location.split(":")
        for end in range(len(parts), 0, -1):
            candidate = ":".join(parts[:end])
            while True:
                if origin := self._origins.get(candidate):
                    return origin
                trimmed = _TRAILING_SEGMENT.sub("", candidate)
                if trimmed == candidate:
                    break
                candidate = trimmed
        return None

    def exact(self, key: str) -> str | None:
        """``path:line`` of exactly ``key``, never of an enclosing declaration."""
        origin = self._origins.get(key)
        return origin.location if origin is not None else None

    def lookup(self, location: str) -> str | None:
        origin = self.lookup_origin(location)
        return origin.location if origin is not None else None


def locate(source_map: SourceMap | None, key: str, fallback: str | None = None) -> str:
    """Resolve ``key`` to ``path:line`` where tracked, else the fallback (or the key)."""
    if source_map is not None:
        located = source_map.lookup(key)
        if located is not None:
            return located
    return fallback if fallback is not None else key
