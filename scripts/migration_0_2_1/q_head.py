"""Make the former fixed Q head settings explicit, and drop layer settings where there is no hidden layer."""

from pathlib import Path

import yaml

from townlet.config.brain_config import LAYER_SETTINGS
from townlet.universe.declarations import config_documents

from .explicit_fields import Row, convert_fields
from .yaml_edit import insert_fields


def _member(node: yaml.Node | None, name: str) -> yaml.Node | None:
    if isinstance(node, yaml.MappingNode):
        return next((value for key, value in node.value if key.value == name), None)
    return None


def _drop_unused(family: str, fields: Row) -> None:
    """Every version up to 0.3.0 required these settings on an empty stack, where nothing read them."""
    if family != "brain":
        return
    for slot, kind in (("encoder", "flat_mlp"), ("head", "q")):
        stack = fields.get(slot)
        if isinstance(stack, dict) and stack.get("type") == kind and stack.get("hidden") == []:
            fields[slot] = {name: value for name, value in stack.items() if name not in LAYER_SETTINGS}


def migrate(root: Path) -> None:
    """Find brains by wrapper, including level overrides and benchmark templates."""
    for path in config_documents(root):
        source = path.read_text(encoding="utf-8", newline="")
        text = source
        for document in reversed(list(yaml.compose_all(source, Loader=yaml.SafeLoader))):
            head = _member(_member(document, "brain"), "head")
            kind = _member(head, "type")
            hidden = _member(head, "hidden")
            direct = isinstance(hidden, yaml.SequenceNode) and not hidden.value
            if isinstance(head, yaml.MappingNode) and isinstance(kind, yaml.ScalarNode) and kind.value == "q" and not direct:
                text = insert_fields(text, head, {"activation": "relu", "layer_norm": True, "dropout": 0.0})
        try:
            text = convert_fields(text, _drop_unused)
        except (ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if text != source:
            path.write_text(text, encoding="utf-8", newline="")
