"""Edit YAML fields while preserving the surrounding source text."""

import re

import yaml


def insert_fields(text: str, node: yaml.MappingNode, fields: dict[str, object], *, keep_id: bool = False) -> str:
    """Prepend missing entries. Apply edits to the same source from last mapping to first."""
    present = {key.value for key, _ in node.value}
    missing = {key: value for key, value in fields.items() if key not in present}
    if not missing:
        return text

    # Render just the new mapping. Splice it before the first key, retaining any
    # leading comments, anchors, original line endings and trailing comma.
    rendered: str = yaml.safe_dump(missing, default_flow_style=node.flow_style, sort_keys=False, width=2**31 - 1).rstrip("\n")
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
        indent: str = " " * mark.column
        if keep_id and node.value:
            first, value = node.value[0]
            if first.value in ("id", "name", "variable_id", "item_type", "version") and value.end_mark.line == mark.line:
                # Keep declaration names and family versions at the start of their mappings.
                end = LINE_BREAK.search(text, value.end_mark.index)
                index = end.start() if end else len(text)
                addition = (newline + indent) + rendered.replace("\n", newline + indent)
                return text[:index] + addition + text[index:]
        addition = (rendered + "\n").replace("\n", newline + indent)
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


def value_end(text: str, value: yaml.Node) -> int:
    """Keep the line break that separates a block scalar from the next sibling."""
    end = value.end_mark.index
    if isinstance(value, yaml.ScalarNode) and value.style in ("|", ">"):
        start = value.start_mark.index
        end = start + len(text[start:end].rstrip())
    return end


def remove_field(text: str, row: yaml.MappingNode, key: yaml.ScalarNode, value: yaml.Node) -> str:
    """Remove one entry from a mapping with other entries, retaining comments and list markers."""
    mark = key_token(text, key).start_mark
    if value.start_mark.index < key.end_mark.index:
        raise ValueError(f"Expand the alias for {key.value} before migration")
    if isinstance(value, yaml.SequenceNode) and not value.flow_style:
        # A block list ends at the following key, including its indentation.
        value = value.value[-1]
    start, end = mark.index, value_end(text, value)
    if len(row.value) == 1:
        return text[:start] + ("" if row.flow_style else "{}") + text[end:]
    if row.flow_style:
        # Remove one separator, keeping intervening comments and the other fields.
        separators = [token.start_mark.index for token in yaml.scan(text, Loader=yaml.SafeLoader) if isinstance(token, yaml.FlowEntryToken)]
        if key is row.value[0][0]:
            separator = next(index for index in separators if index >= end)
            # The next key takes this one's place. A comment needs the space in front of it.
            return text[:start] + text[end:separator] + re.sub(r"\A[ \t]+(?![ \t#])", "", text[separator + 1 :])
        separator = max(index for index in separators if index < start)
        return text[:separator] + text[separator + 1 : start].rstrip(" \t") + text[end:]

    # Preserve the list dash if this is the first entry and any inline comment.
    line = start - mark.column
    newline = LINE_BREAK.search(text, end)
    if not text[line:start].strip() and not text[end : newline.start() if newline else None].strip():
        return text[:line] + (text[newline.end() :] if newline else "")
    return text[:start].rstrip(" \t") + text[end:] if text[line:start].strip() else text[:start] + text[end:]


def render_flow_value(value: object) -> str:
    """Quote for a flow position and escape YAML line separators without losing Unicode."""
    # Rendering inside [] also quotes commas and brackets for an enclosing flow mapping.
    sequence = yaml.safe_dump(
        [value], default_flow_style=True, default_style='"' if isinstance(value, str) else None, sort_keys=False, width=2**31 - 1
    )
    return sequence.rstrip("\n")[1:-1]


class _AliasLoader(yaml.SafeLoader):
    """Keep the source extent of each alias, which composition normally discards."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.aliases: list[tuple[int, int, int, object]] = []

    def compose_node(self, parent, index):
        event = self.peek_event()
        node = super().compose_node(parent, index)
        if isinstance(event, yaml.AliasEvent):
            self.aliases.append(
                (event.start_mark.index, event.end_mark.index, node.start_mark.index, self.construct_object(node, deep=True))
            )
        return node


def expand_aliases(text: str, changed: list[tuple[int, int]]) -> str:
    """Detach aliases that refer to or occur within edited spans, leaving surrounding YAML in place."""
    loader = _AliasLoader(text)
    try:
        while loader.check_data():
            loader.get_data()
        for start, end, anchor, value in reversed(loader.aliases):
            if any(a <= start < b or a <= anchor < b for a, b in changed):
                text = text[:start] + render_flow_value(value) + text[end:]
    finally:
        loader.dispose()
    return text


def mapping_entry(mapping: yaml.MappingNode, name: str) -> tuple[yaml.ScalarNode, yaml.Node]:
    for key, value in mapping.value:
        if key.value == name:
            return key, value
    raise ValueError(f"Missing {name} in the declaration at line {mapping.start_mark.line + 1}")


def comments(text: str) -> list[str]:
    """A hash inside an authored scalar is data, not a YAML comment."""
    spans = [
        (token.start_mark.index, token.end_mark.index)
        for token in yaml.scan(text, Loader=yaml.SafeLoader)
        if isinstance(token, yaml.ScalarToken)
    ]
    return [
        comment.group()
        for comment in re.finditer(r"(?<!\S)#[^\r\n]*", text)
        if not any(start <= comment.start() < end for start, end in spans)
    ]


def _last_value(node: yaml.Node) -> yaml.Node:
    """Stop before the whitespace and comments consumed by a block collection's end mark."""
    while isinstance(node, (yaml.MappingNode, yaml.SequenceNode)) and not node.flow_style and node.value:
        node = node.value[-1][1] if isinstance(node, yaml.MappingNode) else node.value[-1]
    return node


def replace_value(text: str, mapping: yaml.MappingNode, name: str, value: object) -> str:
    """Replace a block or flow value, leaving the key and the following siblings alone."""
    key, node = mapping_entry(mapping, name)
    colon = text.index(":", key.end_mark.index, node.start_mark.index)
    return text[: colon + 1] + " " + render_flow_value(value) + text[value_end(text, _last_value(node)) :]


def split_sequence(text: str, mapping: yaml.MappingNode, name: str, keep: set[int]) -> tuple[str, list[str]]:
    """Keep the selected list entries in place and return relocatable source for every row.

    Preserve the indentation relative to each list marker and each row's preceding
    comment lines. The caller edits the individual fields before moving these rows.
    """
    from textwrap import dedent

    key, sequence = mapping_entry(mapping, name)
    if not isinstance(sequence, yaml.SequenceNode):
        raise ValueError(f"Expected a sequence under {name}")
    if not sequence.value:
        return text, []
    if sequence.flow_style:
        rows = [text[row.start_mark.index : row.end_mark.index] for row in sequence.value]
        remaining = ", ".join(row for index, row in enumerate(rows) if index in keep)
        return text[: sequence.start_mark.index] + "[" + remaining + "]" + text[sequence.end_mark.index :], ["- " + row for row in rows]

    # A block sequence may start with a tag or anchor. Its first entry token
    # gives the actual list indentation used to distinguish nested commands.
    column = None
    starts = []
    for token in yaml.scan(text, Loader=yaml.SafeLoader):
        mark = token.start_mark
        if (
            isinstance(token, yaml.BlockEntryToken)
            and sequence.start_mark.index <= mark.index < sequence.end_mark.index
            and (column is None or mark.column == column)
        ):
            column = mark.column
            first = mark.index - column
            while first > 0:
                previous = text.rfind("\n", 0, first - 1) + 1
                if not text[previous:first].lstrip().startswith("#"):
                    break
                first = previous
            starts.append(first)
    if len(starts) != len(sequence.value):
        raise ValueError(f"Expand the sequence under {name} before moving its entries")
    line_break = LINE_BREAK.search(text, value_end(text, _last_value(sequence)))
    end = line_break.end() if line_break else len(text)
    entries = [text[a:b] for a, b in zip(starts, [*starts[1:], end], strict=True)]
    if keep:
        text = text[: starts[0]] + "".join(row for i, row in enumerate(entries) if i in keep) + text[end:]
    else:
        colon = text.index(":", key.end_mark.index, sequence.start_mark.index)
        text = text[: colon + 1] + " []" + text[colon + 1 : starts[0]] + text[end:]
    return text, [dedent(row).rstrip("\r\n") for row in entries]
