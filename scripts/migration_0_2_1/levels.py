"""Move 0.2.0 curriculum declarations to one level.yaml per level."""

import re
from pathlib import Path

import yaml

from scripts.validate_compiler_cli import iter_config_dirs
from townlet.universe.declarations import DeclarationStore, config_documents, is_hidden

_LINE_BREAK = re.compile(r"\r\n|[\r\n\x85\u2028\u2029]")


def _key_token(text: str, key: yaml.ScalarNode) -> yaml.KeyToken:
    """Include the optional '?' in an explicit YAML key."""
    return max(
        (
            token
            for token in yaml.scan(text, Loader=yaml.SafeLoader)
            if isinstance(token, yaml.KeyToken) and token.start_mark.index <= key.start_mark.index
        ),
        key=lambda token: token.start_mark.index,
    )


def _extract(text: str, document: yaml.MappingNode, index: int, wrapper: yaml.ScalarNode, fields: yaml.MappingNode) -> tuple[str, str]:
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
        start = _key_token(text, wrapper).start_mark.index
        section = "{" + text[start:end] + "}"
        commas = [token.start_mark.index for token in yaml.scan(text, Loader=yaml.SafeLoader) if isinstance(token, yaml.FlowEntryToken)]
        if wrapper is document.value[0][0]:
            separator = next(position for position in commas if position >= end)
            return section, text[:start] + text[end:separator] + text[separator + 1 :]
        separator = max(position for position in commas if position < start)
        return section, text[:separator] + text[separator + 1 : start] + text[end:]
    else:
        mark = _key_token(text, wrapper).start_mark
        start = mark.index - mark.column
        if fields.flow_style:
            # The end mark of an inline value precedes its trailing comment and newline.
            line_break = _LINE_BREAK.search(text, end)
            end = line_break.end() if line_break else len(text)
        elif end < len(text):
            end -= fields.end_mark.column
    return text[start:end], text[:start] + text[end:]


def _rewrite(text: str, wrapper: yaml.ScalarNode, fields: yaml.MappingNode) -> str:
    # Only replace the changed nodes. Re-emitting YAML would discard comments,
    # quote styles and the author's list formatting.
    for key, value in fields.value:
        if key.value == "enabled_actions" and value.tag == "tag:yaml.org,2002:null":
            start, end = value.start_mark.index, value.end_mark.index
            if start < key.end_mark.index:
                raise ValueError("Expand the null alias in enabled_actions before migration")
            replacement = "{custom: []}"
            if start == end:  # A bare key or an empty value denotes null.
                if text[key.end_mark.index : start].endswith(":"):
                    replacement = " " + replacement
                    if text[start : start + 1] == " " and text[start + 1 : start + 2] != "#":
                        end += 1
                elif fields.flow_style:
                    start = end = key.end_mark.index
                    replacement = ": " + replacement
                else:
                    # A block key written '? enabled_actions' needs a separate value line.
                    line_break = _LINE_BREAK.search(text, key.end_mark.index)
                    start = end = line_break.start() if line_break else len(text)
                    newline = line_break.group() if line_break else "\n"
                    indent = " " * _key_token(text, key).start_mark.column
                    replacement = f"{newline}{indent}: {replacement}"
            text = text[:start] + replacement + text[end:]
            break
    quote = wrapper.style or ""
    return text[: wrapper.start_mark.index] + quote + "level" + quote + text[wrapper.end_mark.index :]


def _plan_pack(pack: Path, edits: dict[Path, str | None], additions: dict[Path, str]) -> None:
    locations: dict[Path, Path] = {}
    old: dict[Path, str] = {}
    levels = pack / "levels"
    if levels.is_symlink():
        raise ValueError(f"Cannot migrate symlinked {levels}")
    for path in config_documents(pack):
        if path.is_symlink():
            raise ValueError(f"Materialize the YAML symlink before migrating {path}")
        text = path.read_text(encoding="utf-8", newline="")
        for index, document in enumerate(yaml.compose_all(text, Loader=yaml.SafeLoader)):
            if not isinstance(document, yaml.MappingNode):
                continue
            for key, fields in document.value:
                if key.value not in ("level", "curriculum"):
                    continue
                scope = pack
                if path.is_relative_to(levels):
                    if path.parent == levels:
                        raise ValueError(f"{path} belongs to no level")
                    scope = levels / path.relative_to(levels).parts[0]
                if scope in locations:
                    raise ValueError(f"Conflicting level declarations in {locations[scope]} and {path}")
                locations[scope] = path
                if key.value == "level":
                    continue
                if not isinstance(fields, yaml.MappingNode):
                    raise ValueError(f"{path}: expected a curriculum: mapping")
                try:
                    if scope != pack and path == scope / "level.yaml":
                        # The author already used the new filename, possibly with other families.
                        old[scope] = _rewrite(text, key, fields)
                    else:
                        section, remainder = _extract(text, document, index, key, fields)
                        if remainder:
                            list(yaml.safe_load_all(remainder))
                        extracted = yaml.compose(section, Loader=yaml.SafeLoader)
                        if not isinstance(extracted, yaml.MappingNode) or len(extracted.value) != 1:
                            raise ValueError(f"{path}: unable to extract the curriculum: declaration")
                        ((wrapper, settings),) = extracted.value
                        old[scope] = _rewrite(section, wrapper, settings)
                        edits[path] = remainder or None
                    list(yaml.safe_load_all(old[scope]))
                except yaml.YAMLError as exc:
                    raise ValueError(f"{path}: cannot separate the level declaration. Expand any shared YAML alias. {exc}") from exc

    if not old:
        return
    names = DeclarationStore(pack).level_names
    if not names:
        raise ValueError(f"{pack} has no levels to receive its settings")
    for name in names:
        directory = levels / name
        scope = directory if directory in old else pack
        if scope not in old:
            continue
        source = locations[scope]
        target = directory / "level.yaml"
        if directory.is_symlink():
            raise ValueError(f"Cannot migrate a symlinked level directory {directory}")
        if directory in locations and directory not in old:
            raise FileExistsError(f"Level declaration {locations[directory]} conflicts with {source}")
        if target == source:
            edits[target] = old[scope]
        elif target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {target}")
        else:
            additions[target] = old[scope]


def migrate(root: Path) -> None:
    """Check every pack for conflicts before moving declarations under a copy of configs/."""
    root = root.resolve(strict=True)
    edits: dict[Path, str | None] = {}
    additions: dict[Path, str] = {}
    # Stop at the first pack boundary. Nested folders named "levels" can be transport.
    for pack in iter_config_dirs(root):
        if is_hidden(root, pack):
            continue
        if pack.resolve() != pack:
            raise ValueError(f"Cannot migrate a symlinked config pack {pack}")
        _plan_pack(pack, edits, additions)
    for path, text in additions.items():
        with path.open("x", encoding="utf-8", newline="") as output:
            output.write(text)
    for path, content in edits.items():
        if content is None:
            path.unlink()
        else:
            path.write_text(content, encoding="utf-8", newline="")
