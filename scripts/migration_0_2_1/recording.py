"""Use the presence of a recording sink as the sole recording switch."""

from pathlib import Path

import yaml
from pydantic import TypeAdapter

from townlet.universe.declarations import config_documents

from .yaml_edit import expand_aliases, remove_scalar_field

_OLD_SWITCH = TypeAdapter(bool)


def _member(node: yaml.Node | None, *names: str) -> yaml.Node | None:
    for name in names:
        if not isinstance(node, yaml.MappingNode):
            return None
        node = next((value for key, value in node.value if key.value == name), None)
    return node


def _convert(path: Path, text: str) -> str:
    expected = list(yaml.safe_load_all(text))
    documents = list(yaml.compose_all(text, Loader=yaml.SafeLoader))
    original = text
    if "*" in text:
        changed = [
            (run.start_mark.index, run.end_mark.index)
            for doc in documents
            if (run := _member(doc, "run")) is not None and _member(run, "envelope", "recording", "enabled") is not None
        ]
        if changed:
            text = expand_aliases(text, changed)
            documents = list(yaml.compose_all(text, Loader=yaml.SafeLoader))
    # Apply edits backwards to keep source marks valid across document boundaries.
    for doc, data in reversed(list(zip(documents, expected, strict=True))):
        sink = _member(doc, "run", "envelope", "recording")
        if not isinstance(sink, yaml.MappingNode):
            continue
        switch = next(((key, val) for key, val in sink.value if key.value == "enabled"), None)
        if switch is None:
            continue
        key, value = switch
        # Copy only the edited branch. An anchor may also feed a separate declaration.
        data["run"] = data["run"].copy()
        settings = data["run"]["envelope"] = data["run"]["envelope"].copy()
        fields = settings["recording"].copy()
        try:
            enabled = _OLD_SWITCH.validate_python(fields.pop("enabled"))
        except ValueError as exc:
            raise ValueError(f"{path}:{key.start_mark.line + 1}: expected a boolean for run.envelope.recording.enabled") from exc
        settings["recording"] = fields if enabled else None

        if enabled and fields:
            text = remove_scalar_field(text, sink, key, value)
        else:
            start, end = sink.start_mark.index, sink.end_mark.index
            replacement = "{}" if enabled else "null"
            if not sink.flow_style:
                # Stop at the last value. A block's end mark can include comments
                # that belong to the following declaration.
                end = max(
                    t.end_mark.index
                    for t in yaml.scan(text, Loader=yaml.SafeLoader)
                    if start <= t.start_mark.index < end and not isinstance(t, yaml.BlockEndToken)
                )
                end = start + len(text[start:end].rstrip())
                line = len(text[:start].rstrip())
                if line and text[line - 1] == ":":
                    start, replacement = line, " " + replacement
            text = text[:start] + replacement + text[end:]
    if text != original and list(yaml.safe_load_all(text)) != expected:
        raise ValueError(f"{path}: migration would change fields outside run.envelope.recording")
    return text


def migrate(root: Path) -> None:
    """Edit all visible run declarations in the shared migrator's private copy."""
    for path in config_documents(root):
        text = path.read_text(encoding="utf-8", newline="")
        if "enabled" not in text and "\\" not in text:
            continue
        converted = _convert(path, text)
        if converted != text:
            path.write_text(converted, encoding="utf-8", newline="")
