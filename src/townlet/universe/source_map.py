"""Named provenance lookups for compiler products that refer to declaration entities."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path, PureWindowsPath
from types import MappingProxyType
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
        # A field that takes a number or a list labels each refusal with the branch that made it.
        if isinstance(node, list):
            arrived = node is issue["input"]
        else:
            arrived = node is not None and not isinstance(node, Mapping)
        if arrived:
            break
        if isinstance(node, list) and isinstance(segment, str) and segment.startswith("list["):
            continue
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
            # A second tag chooses a shape of that type. Nothing can lie below a key that the author did not write.
            if node is tagged_node and segment not in node and index + 1 < len(segments):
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


def _relative_path(stored: str) -> Path:
    path = Path(stored)
    windows = PureWindowsPath(stored)
    if path.is_absolute() or windows.drive or windows.root or ".." in path.parts or ".." in windows.parts:
        raise ValueError(f"Source origin {stored!r} must be pack-relative without '..' components")
    return path


def encode_origin(origin: Origin, root: Path | None) -> list[Any]:
    """Share one portable representation between checked expressions and declaration marks."""
    path = origin.path
    if root is not None:
        if not path.is_relative_to(root):
            raise ValueError(f"Source origin {path} lies outside the pack {root}")
        path = path.relative_to(root)
    return [_relative_path(path.as_posix()).as_posix(), origin.line, origin.column, origin.pointer]


def decode_origin(record: Any, root: Path | None) -> Origin:
    if not isinstance(record, list) or len(record) != 4:
        raise ValueError("Invalid source origin record")
    path, line, column, pointer = record
    if not isinstance(path, str) or not path or not isinstance(pointer, str):
        raise ValueError("Invalid source origin path or pointer")
    if any(v is not None and (type(v) is not int or v < 1) for v in (line, column)):
        raise ValueError("Invalid source origin line or column")
    relative = _relative_path(path)
    return Origin(relative if root is None else root / relative, line, column, pointer)


class SourceMap:
    """An index of declaration origins for existing cross-family product consumers."""

    def __init__(self) -> None:
        self._origins: dict[str, Origin] = {}
        self._fragment_order: dict[str, tuple[int, Origin]] = {}
        self._sealed = False

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SourceMap):
            return NotImplemented
        return self._origins == other._origins and self._fragment_order == other._fragment_order

    def sealed(self) -> SourceMap:
        """Retain the checked marks independently of the compiler's mutable working index."""
        if self._sealed:
            return self
        snapshot = SourceMap()
        snapshot._origins = self._origins.copy()
        snapshot._fragment_order = self._fragment_order.copy()
        snapshot._sealed = True
        return snapshot

    def to_plain(self, root: Path | None) -> dict[str, Any]:
        # An inherited declaration may have hundreds of effective aliases across levels.
        marks: dict[Origin, int] = {}

        def index(origin: Origin) -> int:
            if origin not in marks:
                marks[origin] = len(marks)
            return marks[origin]

        origins = {site: index(origin) for site, origin in self._origins.items()}
        order = {site: [str(position), index(origin)] for site, (position, origin) in self._fragment_order.items()}
        return {"marks": [encode_origin(mark, root) for mark in marks], "origins": origins, "fragment_order": order}

    @classmethod
    def from_plain(cls, payload: Mapping[str, Any], root: Path | None) -> SourceMap:
        if payload.keys() != {"marks", "origins", "fragment_order"} or not isinstance(payload["marks"], list):
            raise ValueError("Invalid compiled source_map fields. Recompile the config pack.")
        marks = [decode_origin(record, root) for record in payload["marks"]]
        origins = payload["origins"]
        order = payload["fragment_order"]
        if not isinstance(origins, dict) or not origins or not isinstance(order, dict):
            raise ValueError("Invalid compiled source_map origins or fragment_order")
        referenced: set[int] = set()

        def mark(site: str, index: int) -> Origin:
            if not isinstance(site, str) or not site or type(index) is not int or not 0 <= index < len(marks):
                raise ValueError(f"Invalid source_map mark at {site!r}")
            referenced.add(index)
            return marks[index]

        result = cls()
        for site, index in origins.items():
            result.add(site, mark(site, index))
        lists: dict[str, dict[int, tuple[int, Origin]]] = defaultdict(dict)
        for site, entry in order.items():
            if site not in origins or not isinstance(entry, list) or len(entry) != 2:
                raise ValueError(f"Invalid source_map fragment_order entry at {site!r}")
            position, index = entry
            # A YAML integer may be wider than a MessagePack integer.
            if not isinstance(position, str) or not re.fullmatch(r"0|-?[1-9][0-9]*", position):
                raise ValueError(f"Invalid source_map fragment_order position at {site!r}")
            evidence = mark(site, index)
            member = result._origins[site]
            prefix, _, row = site.rpartition("[")
            field = prefix.rpartition(":")[2]
            if re.fullmatch(r"[0-9]+\]", row) is None or evidence.pointer != f"fragment_order.{field}" or evidence.path != member.path:
                raise ValueError(f"Invalid source_map fragment_order origin at {site!r}")
            lists[prefix][int(row[:-1])] = int(position), evidence
        # The recorded precedence must explain the effective indices, regardless
        # of the order in which an encoder wrote the lookup table.
        for prefix, entries in lists.items():
            if len(entries) < 2 or f"{prefix}[{len(entries)}]" in origins:
                raise ValueError(f"Incomplete source_map fragment_order for {prefix!r}")
            for row in range(len(entries)):
                site = f"{prefix}[{row}]"
                if row not in entries:
                    raise ValueError(f"Missing source_map fragment_order at {site!r}")
                position, evidence = entries[row]
                if row:
                    prior, previous_origin = entries[row - 1]
                    if prior > position or (prior == position) != (previous_origin == evidence):
                        raise ValueError(f"Recorded fragment_order contradicts effective order at {site!r}")
                result.add_fragment_order(site, position, evidence)
        if len(referenced) != len(marks):
            raise ValueError("Invalid source_map with unreferenced source origins. Recompile the config pack.")
        return result

    @property
    def origins(self) -> Mapping[str, Origin]:
        return MappingProxyType(self._origins)

    def require_declaration(self, key: str, body: Mapping[str, Any]) -> None:
        """Check exact declaration coverage before a detached reader relies on these locations.

        Ancestor fallback helps explain a missing field while compiling. It cannot
        establish that the artifact retained a field which the author supplied.
        """

        def visit(value: Any, pointer: str) -> None:
            site = key
            if pointer:
                site = f"{key}:{pointer}"
            if site not in self._origins:
                raise ValueError(f"Missing source_map origin for {site}. Recompile the config pack.")
            if isinstance(value, Mapping):
                for field, child in value.items():
                    visit(child, member_pointer(pointer, field))
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    visit(child, member_pointer(pointer, index))

        visit(body, "")

    @property
    def fragment_order(self) -> Mapping[str, tuple[int, Origin]]:
        """Effective member keys mapped to the supplied position and its source."""
        return MappingProxyType(self._fragment_order)

    def add_fragment_order(self, key: str, position: int, origin: Origin) -> None:
        if self._sealed:
            raise TypeError("Compiled source_map is read-only")
        self._fragment_order[key] = (position, origin)

    def record(self, key: str, file_path: Path, line: int | None) -> None:
        self.add(key, Origin(file_path, line, None, key))

    def add(self, key: str, origin: Origin) -> None:
        if self._sealed:
            raise TypeError("Compiled source_map is read-only")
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
