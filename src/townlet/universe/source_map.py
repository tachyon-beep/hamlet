"""Named provenance lookups for compiler products that refer to declaration entities."""

from __future__ import annotations

import json
import re
from pathlib import Path

from townlet.world.expression.checked import Origin

_TRAILING_SEGMENT = re.compile(r"(\.[A-Za-z_0-9]+|\[\d+\])$")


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
