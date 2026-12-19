"""Make the former fixed Q head settings explicit in every declaration."""

from pathlib import Path

import yaml

from townlet.universe.declarations import config_documents

from .yaml_edit import insert_fields


def _member(node: yaml.Node | None, name: str) -> yaml.Node | None:
    if isinstance(node, yaml.MappingNode):
        return next((value for key, value in node.value if key.value == name), None)
    return None


def migrate(root: Path) -> None:
    """Find brains by wrapper, including level overrides and benchmark templates."""
    for path in config_documents(root):
        source = path.read_text(encoding="utf-8", newline="")
        text = source
        for document in reversed(list(yaml.compose_all(source, Loader=yaml.SafeLoader))):
            head = _member(_member(document, "brain"), "head")
            kind = _member(head, "type")
            if isinstance(head, yaml.MappingNode) and isinstance(kind, yaml.ScalarNode) and kind.value == "q":
                text = insert_fields(text, head, {"activation": "relu", "layer_norm": True, "dropout": 0.0})
        if text != source:
            path.write_text(text, encoding="utf-8", newline="")
