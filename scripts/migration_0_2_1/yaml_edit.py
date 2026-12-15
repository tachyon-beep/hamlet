"""Edit only new YAML entries, preserving the source text of existing declarations."""

import yaml


def insert_fields(text: str, node: yaml.MappingNode, fields: dict[str, object]) -> str:
    """Prepend missing entries. Apply edits to the same source from last mapping to first."""
    present = {key.value for key, _ in node.value}
    missing = {key: value for key, value in fields.items() if key not in present}
    if not missing:
        return text

    # Render just the new mapping. Splice it before the first key, retaining any
    # leading comments, anchors, original line endings and trailing comma.
    rendered = yaml.safe_dump(missing, default_flow_style=node.flow_style, sort_keys=False, width=2**31 - 1).rstrip("\n")
    if node.flow_style:
        index = node.value[0][0].start_mark.index if node.value else node.end_mark.index - 1
        addition = rendered[1:-1] + (", " if node.value else "")
    else:
        mark = node.value[0][0].start_mark
        index = mark.index
        newline = "\r\n" if "\r\n" in text else "\n"
        addition = (rendered + "\n").replace("\n", newline + " " * mark.column)
    return text[:index] + addition + text[index:]
