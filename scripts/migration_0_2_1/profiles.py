"""Migrate item profile references and remove unused hidden variable labels."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, get_args

import yaml

from townlet.universe.declarations import config_documents
from townlet.vfs.semantic_type import SemanticType

from .yaml_edit import expand_aliases, remove_scalar_field


def _edits(
    document: yaml.Node, data: dict[str, Any]
) -> Iterator[tuple[dict[str, Any], yaml.MappingNode, yaml.ScalarNode, yaml.ScalarNode]]:
    """Follow only the declaration lists. Identical names in commands or descriptions are literals."""
    if not isinstance(document, yaml.MappingNode):
        return
    for wrapper, family in document.value:
        if wrapper.value not in ("variables", "items") or not isinstance(family, yaml.MappingNode):
            continue
        variables = wrapper.value == "variables"
        collection, old = ("declarations", "profile") if variables else ("item_types", "vfs_profile")
        rows = next((value for key, value in family.value if key.value == collection), None)
        if not isinstance(rows, yaml.SequenceNode):
            continue
        for index, row in enumerate(rows.value):
            if not isinstance(row, yaml.MappingNode):
                continue
            fields = data[wrapper.value][collection][index]
            for key, value in row.value:
                if key.value == old or (variables and key.value == "semantic_type" and fields.get("exposed_to") == []):
                    yield fields, row, key, value


def _convert(path: Path, text: str) -> str:
    expected = list(yaml.safe_load_all(text))
    documents = list(yaml.compose_all(text, Loader=yaml.SafeLoader))
    if "*" in text:
        # Aliases share their anchor's source marks. Give every edited occurrence
        # its own location, including labels shared by exposed and hidden rows.
        changed = [
            (doc.start_mark.index, doc.end_mark.index)
            for doc, data in zip(documents, expected, strict=True)
            if next(_edits(doc, data), None) is not None
        ]
        if changed:
            text = expand_aliases(text, changed)
            detached = list(yaml.safe_load_all(text))
            if detached != expected:
                raise ValueError(f"{path}: expanding YAML aliases would change another field")
            expected = detached
            documents = list(yaml.compose_all(text, Loader=yaml.SafeLoader))

    changes = []
    for document, data in zip(documents, expected, strict=True):
        for fields, row, key, value in _edits(document, data):
            location = f"{path}:{key.start_mark.line + 1}"
            remove = key.value == "semantic_type"
            if remove:
                if fields.pop("semantic_type") not in get_args(SemanticType):
                    raise ValueError(f"{location}: invalid semantic_type on a hidden variable")
            else:
                if "item_profile" in fields:
                    raise ValueError(f"{location}: both {key.value} and item_profile are present. Choose one before migrating")
                # A null profile was legal outside item scope. It meant no binding.
                profile = fields.pop(key.value)
                remove = key.value == "profile" and profile is None and fields.get("scope") in ("global", "agent", "affordance")
                if not remove:
                    fields["item_profile"] = profile
            changes.append((row, key, value, remove))

    for row, key, value, remove in reversed(changes):
        if remove:
            text = remove_scalar_field(text, row, key, value)
        else:
            quote = key.style if key.style in ("'", '"') else ""
            text = text[: key.start_mark.index] + quote + "item_profile" + quote + text[key.end_mark.index :]
    if changes:
        try:
            converted = list(yaml.safe_load_all(text))
        except yaml.YAMLError as exc:
            raise ValueError(f"{path}: expand aliases or explicit keys before migration: {exc}") from exc
        if converted != expected:
            raise ValueError(f"{path}: an edit affected another field. Expand shared aliases before migration")
    return text


def migrate(root: Path) -> None:
    """Edit only declarations in the shared migration's private copy."""
    for path in config_documents(root):
        text = path.read_text(encoding="utf-8", newline="")
        if "profile" not in text and "semantic_type" not in text and "\\" not in text:
            continue
        converted = _convert(path, text)
        if converted != text:
            path.write_text(converted, encoding="utf-8", newline="")
