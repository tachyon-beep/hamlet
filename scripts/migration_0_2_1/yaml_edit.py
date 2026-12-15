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


LINE_BREAK = re.compile(r"\r\n|[\r\n\x85\u2028\u2029]")


def key_token(text: str, key: yaml.ScalarNode) -> yaml.KeyToken:
    """Include the optional '?' in an explicit YAML key."""
    return max(
        (
            token
            for token in yaml.scan(text, Loader=yaml.SafeLoader)
            if isinstance(token, yaml.KeyToken) and token.start_mark.index <= key.start_mark.index
        ),
        key=lambda token: token.start_mark.index,
    )


def extract_mapping(
    text: str, document: yaml.MappingNode, index: int, wrapper: yaml.ScalarNode, fields: yaml.MappingNode
) -> tuple[str, str]:
    """Split out one wrapper, leaving the other declarations in their original transport."""
    end = fields.end_mark.index
    if len(document.value) == 1:
        # A YAML stream may contain several documents. Keep each '---' with its own document.
        starts = []
        for event in yaml.parse(text, Loader=yaml.SafeLoader):
            if isinstance(event, yaml.DocumentStartEvent):
                assert event.start_mark is not None
                starts.append(event.start_mark.index)
        starts[0] = 0
        starts.append(len(text))
        start, end = starts[index : index + 2]
    elif document.flow_style:
        # A flow mapping needs its enclosing braces and one fewer comma.
        start = key_token(text, wrapper).start_mark.index
        section = "{" + text[start:end] + "}"
        commas = [token.start_mark.index for token in yaml.scan(text, Loader=yaml.SafeLoader) if isinstance(token, yaml.FlowEntryToken)]
        if wrapper is document.value[0][0]:
            separator = next(position for position in commas if position >= end)
            return section, text[:start] + text[end:separator] + text[separator + 1 :]
        separator = max(position for position in commas if position < start)
        return section, text[:separator] + text[separator + 1 : start] + text[end:]
    else:
        mark = key_token(text, wrapper).start_mark
        start = mark.index - mark.column
        if fields.flow_style:
            # The end mark of an inline value precedes its trailing comment and newline.
            line_break = LINE_BREAK.search(text, end)
            end = line_break.end() if line_break else len(text)
        elif end < len(text):
            end -= fields.end_mark.column
    return text[start:end], text[:start] + text[end:]
