"""Declare the current blocked-region count in each 0.2.0 grid arena."""

from pathlib import Path

import yaml

from townlet.config.arena_config import ArenaConfig, GridArena
from townlet.universe.declarations import config_documents
from townlet.universe.validation.semantics import grid_cell_error

from .yaml_edit import insert_fields


def _migrate_document(text: str) -> str:
    edits: list[tuple[yaml.MappingNode, int]] = []
    loader = yaml.SafeLoader(text)
    try:
        while loader.check_node():
            document = loader.get_node()
            if not isinstance(document, yaml.MappingNode):
                continue
            for key, node in document.value:
                if key.value != "arena" or not isinstance(node, yaml.MappingNode):
                    continue
                fields = loader.construct_document(node)
                if "max_structure_regions" in fields or not ({"axes", "map"} & fields.keys()):
                    continue
                # Parse both spellings through the compiler's DTO. The temporary cap is
                # replaced by the exact count before this declaration is written.
                probe = {"structure_disclosure": "whole_region", "max_structure_regions": 0} | fields
                arena = ArenaConfig.model_validate({"arena": probe}).arena
                assert isinstance(arena, GridArena)
                for cell in arena.blocked:
                    if message := grid_cell_error(cell, arena.sizes):
                        raise ValueError(f"Blocked cell {list(cell)} {message}.")
                edits.append((node, len(arena.blocked_regions())))
    finally:
        loader.dispose()
    for node, count in reversed(edits):
        text = insert_fields(text, node, {"max_structure_regions": count})
    return text


def migrate(root: Path) -> None:
    """Update a configs tree in place, leaving existing caps and continuous spaces alone."""
    for path in config_documents(root):
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Declaration resolves outside configs: {path}")
        source = path.read_text(encoding="utf-8", newline="")
        try:
            updated = _migrate_document(source)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if source != updated:
            path.write_text(updated, encoding="utf-8", newline="")
