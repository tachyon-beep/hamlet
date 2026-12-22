"""The move function and attachments every pack with space declares, for packs that tests write by hand."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

STANDARD_MOVE: dict[str, Any] = {
    "name": "standard_move",
    "parameters": {"move": "vector"},
    "returns": "vector",
    "writes": [],
    "body": [{"return": "move"}],
}
#: The two families in document form. Copy them before editing.
STANDARD_MOVEMENT: Mapping[str, Any] = {
    "functions": {"version": "1.0", "functions": [STANDARD_MOVE]},
    "movement": {"version": "1.0", "attachments": [{"commands": "all", "move": "standard_move", "after_move": None}]},
}


def add_standard_movement(pack: Path) -> Path:
    """Let agents of a hand-written pack move exactly as they ask."""
    for family, body in STANDARD_MOVEMENT.items():
        (pack / f"{family}.yaml").write_text(yaml.safe_dump({family: body}, sort_keys=False))
    return pack


def drop_movement(pack: Path) -> Path:
    """Take both families out of a copied pack whose space the test removes."""
    for family in STANDARD_MOVEMENT:
        (pack / f"{family}.yaml").unlink()
    return pack
