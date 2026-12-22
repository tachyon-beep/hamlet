"""Write what every 0.2.0 world did where this version asks for it, and list what the author still has to settle."""

from collections.abc import Iterator
from itertools import count
from pathlib import Path
from typing import Any

import yaml

from scripts.validate_compiler_cli import iter_config_dirs
from townlet.config.effects_config import _COMMAND_KINDS, EXECUTION_LIMITS_REFERENCE
from townlet.universe.declarations import DeclarationStore, config_documents, is_hidden
from townlet.universe.errors import CompilationError

from .explicit_fields import Row, convert_fields, rows

_STANDARD_MOVE = """\
# In 0.2.0 an agent always got the move it asked for. This function does the same for every action.
movement:
  version: "1.0"
  attachments:
    - {commands: all, move: standard_move, after_move: null}
---
functions:
  version: "1.0"
  functions:
    - name: standard_move
      parameters: {move: vector}
      returns: vector
      writes: []
      body:
        - {return: "move"}
"""
_COMMAND_FAMILIES = ("effects", "affordances", "items", "actions")


def packs(root: Path) -> Iterator[Path]:
    return (directory for directory in iter_config_dirs(root) if not is_hidden(root, directory))


def declarations(pack: Path) -> Iterator[tuple[Path, str, Any]]:
    """Every wrapper as written, including the fragments of a split family."""
    for path in config_documents(pack):
        for document in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            if isinstance(document, dict):
                for family, fields in document.items():
                    yield path, family, fields


def authored(pack: Path) -> DeclarationStore:
    """Find declarations by wrapper and scope without checking them against this version's schemas."""
    store = DeclarationStore(pack)
    DeclarationStore._discover_documents(store)
    return store


def _without_movement(store: DeclarationStore) -> list[str]:
    stratum = store.raw_decl("stratum", None)
    if stratum is None or not isinstance(stratum.value.get("substrate"), dict) or stratum.value["substrate"].get("type") == "aspatial":
        return []
    if store.raw_decl("movement", None) is not None:
        return []
    return [level for level in store.level_names if store.raw_decl("movement", level) is None]


def _attach_standard_move(pack: Path) -> None:
    if any(family in ("movement", "functions") for _, family, _ in declarations(pack)) or not _without_movement(authored(pack)):
        return
    target = pack / "movement.yaml"
    suffixes = count(1)
    while target.exists():
        target = pack / f"movement_{next(suffixes)}.yaml"
    target.write_text(_STANDARD_MOVE, encoding="utf-8")


def _type_linked_clocks(pack: Path) -> None:
    """A clock that sets a level's day was a scalar. It holds a tick, so it is now an int."""
    store = authored(pack)
    linked = set()
    for level in store.level_names:
        settings = store.raw_decl("level", level)
        if settings is not None and isinstance(settings.value.get("day_length"), dict):
            linked.add(settings.value["day_length"].get("period_of"))

    def upgrade(family: str, fields: Row) -> None:
        if family == "variables":
            for variable in rows(fields, "declarations"):
                start = variable.get("initial_value")
                if variable.get("id") in linked and variable.get("type") == "scalar" and isinstance(start, float) and start.is_integer():
                    variable.update(type="int", initial_value=int(start))

    for path in config_documents(pack):
        source = path.read_bytes().decode("utf-8")
        updated = convert_fields(source, upgrade)
        if updated != source:
            path.write_bytes(updated.encode("utf-8"))


def migrate(root: Path) -> None:
    for pack in packs(root):
        _type_linked_clocks(pack)
        _attach_standard_move(pack)


def _runs_command(value: Any) -> bool:
    if isinstance(value, dict):
        return not _COMMAND_KINDS.keys().isdisjoint(value) or any(map(_runs_command, value.values()))
    return isinstance(value, list) and any(map(_runs_command, value))


def remaining(root: Path) -> dict[Path, list[str]]:
    """What each written pack still lacks, by file, line and field, as the compiler refuses it."""
    found: dict[Path, list[str]] = {}
    for pack in packs(root):
        lines: list[str] = []
        try:
            DeclarationStore.discover(pack).load()
        except CompilationError as exc:
            lines += [f"{issue.location}: {issue.message}" for issue in exc.issues]
        # The compiler asks for these two only after every declaration has parsed.
        store = authored(pack)
        if levels := _without_movement(store):
            stratum = store.raw_decl("stratum", None)
            assert stratum is not None
            lines.append(f"{stratum.origin.location}: Attach a function to every action under movement, in {', '.join(levels)}")
        commands = [path for path, family, fields in declarations(pack) if family in _COMMAND_FAMILIES and _runs_command(fields)]
        effects = [fields for _, family, fields in declarations(pack) if family == "effects" and isinstance(fields, dict)]
        if commands and not any(fields.get("execution_limits") for fields in effects):
            owner = store.raw_decl("effects", None)
            where = f"{commands[0]}:1" if owner is None else owner.origin.location
            lines.append(f"{where}: Declare effects.execution_limits, because this pack runs commands. See {EXECUTION_LIMITS_REFERENCE}")
        if lines:
            prefix = f"{pack.resolve()}/"
            found[pack] = list(dict.fromkeys(line.replace(prefix, "").replace(f"{pack}/", "") for line in lines))
    return found
