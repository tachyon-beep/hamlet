"""Edit only new YAML entries, preserving the source text of existing declarations."""

import re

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
    # A composed alias points back to its anchor. A composed explicit key starts
    # after the '?'. Only the token stream locates the entry in this mapping.
    mark = next(
        token.start_mark
        for token in yaml.scan(text, Loader=yaml.SafeLoader)
        if node.start_mark.index <= token.start_mark.index < node.end_mark.index
        and isinstance(token, (yaml.KeyToken, yaml.FlowMappingEndToken))
    )
    index = mark.index
    if node.flow_style:
        addition = rendered[1:-1] + (", " if node.value else "")
    else:
        line_break = re.search(r"\r\n?|[\n\x85\u2028\u2029]", text)
        newline = line_break.group() if line_break else "\n"
        addition = (rendered + "\n").replace("\n", newline + " " * mark.column)
    return text[:index] + addition + text[index:]
