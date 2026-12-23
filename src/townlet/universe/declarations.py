"""Discover, merge and validate registered YAML declarations with authored provenance."""

from __future__ import annotations

import hashlib
import math
import os
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import yaml
from pydantic import BaseModel, ValidationError

from townlet.config import brain_config
from townlet.config.errors import DuplicateIdentifierError
from townlet.config.groups_config import GroupTraitError
from townlet.config.world_roster import same_value
from townlet.universe import families
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationErrorCollector, CompilationMessage
from townlet.universe.families import Family, MemberIdentity, Scope
from townlet.universe.fixed_settings import literal_advice
from townlet.universe.source_map import SourceMap, member_pointer, validation_pointer, variable_location_key
from townlet.universe.stages import CompilationStage
from townlet.world.expression.checked import Origin

#: Wrapper keys that are no longer declaration families, with where their content now lives.
_NOT_A_LITERAL_REFUSAL: Final = frozenset({"extra_forbidden", "missing", "value_error", "assertion_error", "movement_commands"})
"""Schema refusals that say nothing about wanting a literal value in place of a string."""

_MOVED_FAMILIES: Final[Mapping[str, str]] = {
    "environment": (
        "The environment family was removed. Replace environment.affordances with kind: affordance entries in groups.groups. "
        "Declare meters as bounded members of the agent group."
    ),
    "curriculum": (
        "The 'curriculum:' declaration moved to 'level:'. Declare it once per level in levels/<id>/level.yaml. "
        "For no custom actions, write enabled_actions: {custom: []}."
    ),
    "bars": (
        "'bars' is not a declaration family: a meter is a bounded agent member in 'groups', and its rates and "
        "cascades are 'rules' and its lethal bounds are 'terminals'."
    ),
}


class MarkedMapping(dict[Any, Any]):
    """A mapping carrying marks separately from its authored keys."""

    def __init__(self, line: int, column: int) -> None:
        super().__init__()
        self.line = line
        self.column = column
        self.key_lines: dict[Any, int] = {}
        self.key_columns: dict[Any, int] = {}
        self.path: Path | None = None
        self.key_paths: dict[Any, Path] = {}


class MarkedSequence(list[Any]):
    """A sequence retaining each item's source mark, even for scalar items."""

    def __init__(self, marks: tuple[tuple[int, int], ...]) -> None:
        super().__init__()
        self.marks = marks
        self.path: Path | None = None


class DeclarationLoader(yaml.SafeLoader):
    """Safe YAML loader that refuses duplicate keys before they disappear."""


class _DeclarationKeyError(ValueError):
    """Carry the offending key's mark just as PyYAML does for syntax errors."""

    def __init__(self, message: str, node: yaml.Node) -> None:
        super().__init__(message)
        self.problem_mark = node.start_mark


def _construct_mapping(loader: DeclarationLoader, node: yaml.MappingNode) -> MarkedMapping:
    result = MarkedMapping(node.start_mark.line + 1, node.start_mark.column + 1)
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        line = key_node.start_mark.line + 1
        if not isinstance(key, (str, int)):
            raise _DeclarationKeyError(f"Declaration keys must be strings or integer identifiers (line {line})", key_node)
        if key in result:
            raise _DeclarationKeyError(f"Duplicate declaration key '{key}' at lines {result.key_lines[key]} and {line}", key_node)
        result.key_lines[key] = line
        result.key_columns[key] = key_node.start_mark.column + 1
        result[key] = loader.construct_object(value_node, deep=True)
    return result


def _construct_sequence(loader: DeclarationLoader, node: yaml.SequenceNode) -> MarkedSequence:
    result = MarkedSequence(tuple((child.start_mark.line + 1, child.start_mark.column + 1) for child in node.value))
    result.extend(loader.construct_sequence(node, deep=True))
    return result


DeclarationLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
DeclarationLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_SEQUENCE_TAG, _construct_sequence)

YAML_SUFFIXES = frozenset({".yaml", ".yml"})


def is_hidden(experiment_dir: Path, path: Path) -> bool:
    """A dotfile or anything under a dot directory: editor locks, VCS, the compile cache.

    These are never declaration transport, so discovery, the config hash and the symlink
    walk all ignore them (`.compiled/` is one such directory).
    """
    return any(part.startswith(".") for part in path.relative_to(experiment_dir).parts)


def config_documents(experiment_dir: Path) -> tuple[Path, ...]:
    """Enumerate all YAML transports: every lowercase ``.yaml``/``.yml`` file that is not hidden."""
    paths = [
        path
        for path in experiment_dir.rglob("*")
        if path.is_file() and path.suffix in YAML_SUFFIXES and not is_hidden(experiment_dir, path)
    ]
    return tuple(
        sorted(paths, key=lambda path: (path.relative_to(experiment_dir).parts[0] == "levels", path.relative_to(experiment_dir).as_posix()))
    )


@dataclass(frozen=True)
class Decl[T]:
    family: Family[Any]
    scope: str | None
    value: T
    origins: Mapping[str, Origin]

    def __post_init__(self) -> None:
        object.__setattr__(self, "origins", MappingProxyType(dict(self.origins)))

    @property
    def key(self) -> str:
        return f"levels/{self.scope}/{self.family.key}" if self.scope is not None else self.family.key

    @property
    def origin(self) -> Origin:
        return self.origins[""]

    def at(self, pointer: str) -> Origin:
        """Use the nearest authored container for missing fields and union-branch labels."""
        return self.origins[self._nearest(pointer)]

    def _nearest(self, pointer: str) -> str:
        while pointer not in self.origins:
            pointer = pointer.rpartition("." if not pointer.endswith("]") else "[")[0]
        return pointer

    def authored_pointer(self, pointer: str) -> str:
        """Restore the local list index of a fragment, keeping any missing-field suffix."""
        nearest = self._nearest(pointer)
        return self.origins[nearest].pointer + pointer[len(nearest) :]


def _origins(value: MarkedMapping, root: Origin) -> dict[str, Origin]:
    origins = {"": root}

    def walk(node: Any, pointer: str) -> None:
        if isinstance(node, MarkedMapping):
            for key, child in node.items():
                child_pointer = member_pointer(pointer, key)
                origins[child_pointer] = Origin(node.key_paths[key], node.key_lines[key], node.key_columns[key], child_pointer)
                walk(child, child_pointer)
        elif isinstance(node, MarkedSequence):
            assert node.path is not None
            for index, child in enumerate(node):
                child_pointer = f"{pointer}[{index}]"
                origins[child_pointer] = Origin(node.path, *node.marks[index], child_pointer)
                walk(child, child_pointer)

    walk(value, "")
    return origins


def _number_advice(text: str, *, whole: bool) -> str:
    """The number to write when a number field holds text that spells one: a quoted ``64``, or ``1e-4`` without a decimal point."""
    number: int | float
    try:
        number = int(text)
    except ValueError:
        try:
            number = float(text)
        except ValueError:
            return ""
        if not math.isfinite(number) or (whole and not number.is_integer()):
            return ""
        if whole:
            number = int(number)
    return f". YAML reads this as text. Write {yaml.safe_dump(number).split()[0]}"


type RawDecl = Decl[Mapping[str, Any]]


class DeclarationStore:
    """One scoped declaration inventory. No filename selects a schema."""

    def __init__(self, experiment_dir: Path) -> None:
        self.experiment_dir = experiment_dir
        self.document_text: dict[Path, str] = {}
        self.config_mtime = 0.0
        self.declarations: dict[tuple[str | None, str], RawDecl] = {}
        self._fragments: dict[tuple[str | None, str], list[RawDecl]] = defaultdict(list)
        self._member_sources: dict[tuple[str, str], dict[str | tuple[str, str], Origin]] = defaultdict(dict)
        self._unattributed: set[str | None] = set()
        self._malformed: set[tuple[str | None, str]] = set()
        self._duplicate_members: set[str] = set()
        self.source_map = SourceMap()
        levels_dir = experiment_dir / "levels"
        if levels_dir.is_dir() and levels_dir.resolve().is_relative_to(experiment_dir):
            self.level_names = tuple(sorted(path.name for path in levels_dir.iterdir() if path.is_dir() and not path.name.startswith(".")))
        else:
            self.level_names = ()
        self.errors = CompilationErrorCollector(stage=CompilationStage.PREFLIGHT.label)

    def config_hash(self) -> str:
        """Hash the captured UTF-8 text and pack-relative path in discovery order.

        Reading in text mode normalizes newlines. Keep mapping order, comments and
        spacing because they can affect presentation or shift declaration origins.
        """
        digest = hashlib.sha256()
        for path, source in self.document_text.items():
            for part in (path.relative_to(self.experiment_dir).as_posix(), source):
                encoded = part.encode("utf-8")
                digest.update(len(encoded).to_bytes(8, "big"))
                digest.update(encoded)
        return digest.hexdigest()

    @classmethod
    def discover(cls, experiment_dir: Path) -> DeclarationStore:
        store = cls(Path(experiment_dir).resolve())
        if store.experiment_dir.parent.name == "levels":
            store.errors.add(
                f"Cannot validate level directory directly. Validate its experiment root: {store.experiment_dir.parent.parent}",
                code=ErrorCode.SCOPING_LEVEL_DIRECTORY,
                location=f"{store.experiment_dir}:1",
            )
            store.errors.check_and_raise()
        cls._discover_documents(store)
        for key, fragments in store._fragments.items():
            if len(fragments) > 1 or "fragment_order" in fragments[0].value:
                store.declarations[key] = store._merge(fragments)
        store._fragments.clear()
        store._member_sources.clear()
        store._require_families()
        for declaration in store.declarations.values():
            store._index_origins(declaration, declaration.key)
        for scope in store.level_names:
            for family in families.scoped_families(True):
                effective = family.effective_decl(store.declarations, scope)
                if effective is not None and effective.scope is None:
                    store._index_origins(effective, f"levels/{scope}/{family.key}")
        if store.errors.issues:
            store.load()  # Keep independent DTO errors under the first failing stage.
        store.errors.stage = CompilationStage.PARSE.label
        return store

    @staticmethod
    def _discover_documents(store: DeclarationStore) -> None:
        for path in store.experiment_dir.rglob("*"):
            if is_hidden(store.experiment_dir, path):
                continue
            # One spelling for transport: a `.YAML`/`.YML` file would otherwise be ignored by
            # discovery and by the config hash, so an edit to it could never be seen.
            if path.is_file() and path.suffix.lower() in YAML_SUFFIXES and path.suffix not in YAML_SUFFIXES:
                store.errors.add(
                    f"Declaration transport must use a lowercase .yaml or .yml suffix, not '{path.suffix}'",
                    code=ErrorCode.DECLARATION_SCOPE,
                    location=f"{path}:1",
                )
            if path.is_symlink():
                if not path.resolve().is_relative_to(store.experiment_dir):
                    store.errors.add(
                        "Declaration transport resolves outside the pack", code=ErrorCode.DECLARATION_SCOPE, location=f"{path}:1"
                    )
                elif path.is_dir():
                    store.errors.add(
                        "Directory symlinks cannot carry declarations; use ordinary transport subfolders",
                        code=ErrorCode.DECLARATION_SCOPE,
                        location=f"{path}:1",
                    )
                elif not path.exists() and path.suffix in {".yaml", ".yml"}:
                    store.errors.add("Declaration transport is a broken symlink", code=ErrorCode.DECLARATION_SCOPE, location=f"{path}:1")
        for path in config_documents(store.experiment_dir):
            if not path.resolve().is_relative_to(store.experiment_dir):
                store.errors.add("Declaration transport resolves outside the pack", code=ErrorCode.DECLARATION_SCOPE, location=f"{path}:1")
                continue
            relative = path.relative_to(store.experiment_dir)
            if relative.parts[0] == "levels" and len(relative.parts) >= 3:
                scope = relative.parts[1]
            elif relative.parts[0] == "levels":
                # Directly under levels/: in no level's scope, and not pack scope either.
                store.errors.add(
                    "A file directly under levels/ belongs to no level; move it into levels/<id>/ or out of levels/",
                    code=ErrorCode.DECLARATION_SCOPE,
                    location=f"{path}:1",
                )
                continue
            else:
                scope = None
            try:
                with path.open(encoding="utf-8") as handle:
                    source = handle.read()
                    store.config_mtime = max(store.config_mtime, os.fstat(handle.fileno()).st_mtime)
                store.document_text[path] = source
                documents = list(yaml.load_all(source, Loader=DeclarationLoader))
            except (OSError, UnicodeDecodeError) as exc:
                store._unattributed.add(scope)
                line = 1
                if isinstance(exc, UnicodeDecodeError):
                    # Include the offending byte so a failure just after a newline counts as a new line.
                    line = len(exc.object[: exc.start + 1].splitlines())
                store.errors.add(f"Cannot read declaration: {exc}", code=ErrorCode.DECLARATION_READ_ERROR, location=f"{path}:{line}")
                continue
            except (yaml.YAMLError, ValueError) as exc:
                store._unattributed.add(scope)
                mark = getattr(exc, "problem_mark", None)
                if mark is not None:
                    line = mark.line + 1
                else:
                    line = 1
                store.errors.add(str(exc), code=ErrorCode.YAML_SYNTAX_ERROR, location=f"{path}:{line}")
                continue
            if not documents:
                documents = [None]
            for document in documents:
                store._bind_paths(document, path)
                store._consume(document, path, scope)

    @staticmethod
    def _bind_paths(value: Any, path: Path) -> None:
        if isinstance(value, MarkedMapping):
            value.path = path
            value.key_paths.update({key: path for key in value})
            for child in value.values():
                DeclarationStore._bind_paths(child, path)
        elif isinstance(value, list):
            if isinstance(value, MarkedSequence):
                value.path = path
            for child in value:
                DeclarationStore._bind_paths(child, path)

    def _consume(self, document: Any, path: Path, scope: str | None) -> None:
        line = 1
        if isinstance(document, MarkedMapping):
            line = document.line
        keys = ", ".join(f"'{family.key}:'" for family in families.FAMILIES if family.scope.admits(scope is not None))
        if not isinstance(document, MarkedMapping) or not document or any(not isinstance(key, str) for key in document):
            self._unattributed.add(scope)
            self.errors.add(
                f"Expected a nonempty mapping of declaration wrappers. Use a wrapper key: {keys}",
                code=ErrorCode.DECLARATION_UNKNOWN,
                location=f"{path}:{line}",
            )
            return
        remaining = set(document)
        for family in families.FAMILIES:
            if family.key not in document:
                continue
            remaining.remove(family.key)
            payload = document[family.key]
            root = Origin(path, document.key_lines[family.key], document.key_columns[family.key], "")
            if not family.scope.admits(scope is not None):
                related = [entry.origin.location for entry in self.declarations.values() if entry.family is family]
                counterpart = ""
                if related:
                    counterpart = f"; related declarations: {', '.join(related)}"
                self.errors.add(
                    f"{family.key} declaration is not allowed at {'pack' if scope is None else 'level'} scope{counterpart}. "
                    f"Use a wrapper key for this scope: {keys}",
                    code=ErrorCode.DECLARATION_SCOPE,
                    location=root.location,
                )
            elif not isinstance(payload, MarkedMapping):
                self._malformed.add((scope, family.key))
                self.errors.add(
                    f"{family.key} declaration must be a mapping under '{family.key}:'. Use one wrapper key: {keys}",
                    code=ErrorCode.LOAD_ERROR if scope is None else ErrorCode.LEVEL_LOAD_ERROR,
                    location=root.location,
                )
            else:
                self._add(Decl(family, scope, MappingProxyType(payload), _origins(payload, root)))
        if remaining:
            self._unattributed.add(scope)
            first = min(remaining, key=lambda key: document.key_lines[key])
            origins = ", ".join(f"{key} at {path}:{document.key_lines[key]}" for key in sorted(remaining))
            moved = "".join(f" {_MOVED_FAMILIES[key]}" for key in sorted(remaining) if key in _MOVED_FAMILIES)
            self.errors.add(
                f"Unknown declaration fields: {sorted(remaining)}; {origins}.{moved} Use a wrapper key: {keys}",
                code=ErrorCode.DECLARATION_UNKNOWN,
                location=f"{path}:{document.key_lines[first]}",
            )

    def _add(self, incoming: RawDecl) -> None:
        family = incoming.family
        key = (incoming.scope, family.key)
        previous = self.declarations.get(key)
        merge = family.merge
        if previous is not None and (merge is None or (incoming.scope is None and family.scope is Scope.LEVEL_WITH_PACK_DEFAULT)):
            self.errors.add(
                f"Duplicate {family.key} declaration; first declared at {previous.origin.location}",
                code=ErrorCode.DECLARATION_COLLISION,
                location=incoming.origin.location,
            )
            return
        for field, identity in family.member_identities.items():
            values = incoming.value.get(field)
            if isinstance(values, list):
                self._duplicates(identity, field, incoming, values)
        if merge is not None:
            self._fragments[key].append(incoming)
            # Every fragment writes its keyed mappings, so a pack that names nothing says so.
            for field in sorted(merge.keyed - incoming.value.keys()):
                self.errors.add(
                    f"{family.key}.{field} is required. Write {field}: {{}} if this pack names none.",
                    code=ErrorCode.DECLARATION_MISSING,
                    location=incoming.origin.location,
                )
        if previous is None:
            self.declarations[key] = incoming

    def _duplicates(
        self,
        identity: MemberIdentity,
        field: str,
        incoming: RawDecl,
        values: list[Any],
    ) -> None:
        def identifier_path(index: int) -> str:
            member = f"{field}[{index}]"
            return member if identity.field is None else member_pointer(member, identity.field)

        seen = self._member_sources[incoming.key, field]
        for index, item in enumerate(values):
            key = identity(item)
            if key is None:
                continue  # The schema reports malformed identities.
            origin = incoming.at(identifier_path(index))
            if key in seen:
                self._duplicate_members.add(incoming.key)
                if isinstance(key, tuple):
                    label = ":".join(key)
                else:
                    label = key
                self.errors.add(
                    f"Duplicate {incoming.family.key} identifier '{label}'; first declared at {seen[key].location}",
                    code=ErrorCode.DECLARATION_COLLISION,
                    location=origin.location,
                )
            else:
                seen[key] = origin

    def _fragment_positions(self, fragments: list[RawDecl], ordered: frozenset[str]) -> dict[str, dict[Origin, int]]:
        """Validate positions against all contributors before assigning any array indices."""
        positions: dict[str, dict[Origin, int]] = {field: {} for field in ordered}
        contributors = {
            field: [part for part in fragments if isinstance(part.value.get(field), list) and part.value[field]]
            for field in sorted(ordered)
        }

        def refuse(part: RawDecl, pointer: str, message: str, code: ErrorCode) -> None:
            origin = part.at(pointer)
            self.errors.add(
                CompilationMessage(
                    code, f"{part.key}: {message}", origin.location, field_path=f"{part.key}:{pointer}", column=origin.column
                )
            )

        collision = ErrorCode.DECLARATION_COLLISION
        for part in fragments:
            if "fragment_order" not in part.value:
                continue
            supplied = part.value["fragment_order"]
            if not isinstance(supplied, Mapping) or not supplied:
                refuse(part, "fragment_order", "fragment_order requires a nonempty mapping of split list names to integers.", collision)
                continue
            for field, position in supplied.items():
                pointer = member_pointer("fragment_order", field)
                if field not in ordered:
                    refuse(part, pointer, f"{pointer} does not name an ordered list. Remove this fragment_order entry.", collision)
                elif not isinstance(part.value.get(field), list) or not part.value[field]:
                    refuse(part, pointer, f"{pointer} requires a nonempty {field} list in this fragment.", collision)
                elif len(contributors[field]) == 1:
                    refuse(part, pointer, f"Remove {pointer}. A single contributor already supplies the order of {field}.", collision)
                elif type(position) is not int:
                    refuse(part, pointer, f"{pointer} requires an integer position.", collision)
                else:
                    positions[field][part.origin] = position
        for field, parts in contributors.items():
            if len(parts) < 2:
                continue
            pointer = f"fragment_order.{field}"
            locations = ", ".join(part.at(field).location for part in parts)
            used: dict[int, Origin] = {}
            for part in parts:
                supplied = part.value.get("fragment_order")
                if "fragment_order" in part.value and (not isinstance(supplied, Mapping) or not supplied):
                    continue  # Already refused the malformed mapping at its own source.
                if supplied is None or field not in supplied:
                    refuse(
                        part,
                        field,
                        f"Declare a distinct integer {pointer} in each contributor to {field} ({locations}). Lower positions come first.",
                        ErrorCode.DECLARATION_MISSING,
                    )
                elif type(position := supplied[field]) is int:
                    if position in used:
                        refuse(
                            part,
                            pointer,
                            f"Duplicate {pointer} {position}, first declared at {used[position].location}. Choose a unique position.",
                            collision,
                        )
                    else:
                        used[position] = part.at(pointer)
        return positions

    def _merge(self, fragments: list[RawDecl]) -> RawDecl:
        """Merge by field. The same fragment can come first for items and last for actions."""
        first = fragments[0]
        catalog = first.family.merge
        assert catalog is not None
        positions = self._fragment_positions(fragments, first.family.ordered_lists)
        values: dict[str, Any] = {}
        origins = {"": first.origin}
        fields: dict[str, list[RawDecl]] = defaultdict(list)
        for fragment in fragments:
            for field in fragment.value:
                if field != "fragment_order":
                    fields[field].append(fragment)

        for field, parts in fields.items():
            order = positions.get(field)
            if order:
                # Empty or invalid fragments have no position. Invalid inputs still
                # reach schema validation to collect independent field diagnostics.
                parts.sort(key=lambda part: (part.origin not in order, order.get(part.origin)))
            for part in parts:
                value = part.value[field]
                offset = 0
                if field in catalog.identity and isinstance(value, list) and (field not in values or isinstance(values[field], list)):
                    if field not in values:
                        values[field] = []
                    rows = values[field]
                    offset = len(rows)
                    rows.extend(value)
                    if order and part.origin in order:
                        for index in range(offset, len(rows)):
                            self.source_map.add_fragment_order(
                                f"{part.key}:{field}[{index}]", order[part.origin], part.at(f"fragment_order.{field}")
                            )
                elif field not in values:
                    values[field] = value
                elif field in catalog.headers and same_value(values[field], value):
                    # All repeated headers must agree in YAML type as well as value.
                    # Otherwise discovery order could hide 13.0 behind an integer 13.
                    continue
                elif field in catalog.keyed and isinstance(values[field], Mapping) and isinstance(value, Mapping):
                    merged = dict(values[field])
                    for key, entry in value.items():
                        if key in merged:
                            pointer = member_pointer(field, key)
                            self.errors.add(
                                f"Trait '{key}' is declared in two {first.family.key} fragments; first declared at "
                                f"{origins[pointer].location}. Declare each trait in one fragment.",
                                code=ErrorCode.DECLARATION_COLLISION,
                                location=part.at(pointer).location,
                            )
                        else:
                            merged[key] = entry
                    values[field] = merged
                else:
                    self.errors.add(
                        f"Duplicate/conflicting {first.family.key} field '{field}'; first declared at {origins[field].location}",
                        code=ErrorCode.DECLARATION_COLLISION,
                        location=part.at(field).location,
                    )
                    continue
                for pointer, origin in part.origins.items():
                    if pointer.startswith(f"{field}["):
                        if offset:
                            local_index, _, suffix = pointer[len(field) + 1 :].partition("]")
                            pointer = f"{field}[{int(local_index) + offset}]{suffix}"
                        origins[pointer] = origin
                    elif (pointer == field or pointer.startswith(f"{field}.")) and pointer not in origins:
                        origins[pointer] = origin
        return Decl(first.family, first.scope, MappingProxyType(values), origins)

    def _index_origins(self, declaration: Decl[Mapping[str, Any]], key: str) -> None:
        self.source_map.add(key, declaration.origin)
        for pointer, origin in declaration.origins.items():
            if pointer:
                self.source_map.add(f"{key}:{pointer}", origin)
        family = declaration.family
        for field, identify in family.member_identities.items():
            values = declaration.value.get(field)
            if isinstance(values, list):
                for index, value in enumerate(values):
                    identity = identify(value)
                    if identity is None:
                        continue
                    origin = declaration.at(f"{field}[{index}]")
                    if family.key == "groups" and isinstance(value, Mapping):
                        members = value.get("members")
                        if isinstance(members, list):
                            self._index_group_members(declaration, index, value, members)
                    if family.entity_key is not None:
                        self.source_map.add(family.entity_key(identity), origin)
                    elif isinstance(identity, str):
                        self.source_map.add(f"{key}:{identity}", origin)
                        # A member's nested keys resolve by its name too (``actions:WAIT:writes[0]``),
                        # so a refusal keyed by name lands on the authored line, not the member's.
                        member = f"{field}[{index}]."
                        for pointer, nested in declaration.origins.items():
                            if pointer.startswith(member):
                                self.source_map.add(f"{key}:{identity}:{pointer.removeprefix(member)}", nested)

    def _index_group_members(self, declaration: Decl[Mapping[str, Any]], index: int, group: Mapping[str, Any], members: list[Any]) -> None:
        """Only members of the same group share a declaration namespace."""
        seen: dict[str, Origin] = {}
        for position, member in enumerate(members):
            if not isinstance(member, Mapping) or not isinstance(name := member.get("id"), str):
                continue
            pointer = f"groups[{index}].members[{position}]"
            origin = declaration.at(f"{pointer}.id")
            if name in seen:
                self._duplicate_members.add(declaration.key)
                self.errors.add(
                    f"Duplicate groups identifier '{group['name']}:{name}'; first declared at {seen[name].location}",
                    code=ErrorCode.DECLARATION_COLLISION,
                    location=origin.location,
                )
                continue
            seen[name] = origin
            if member.get("type") != "collection":
                owner = None
                if group.get("kind") == "item":
                    owner = group["name"]
                self.source_map.add(variable_location_key(owner, name), declaration.at(pointer))

    def _require_families(self) -> None:
        if not self.level_names:
            self.errors.add("No level declarations found", code=ErrorCode.NO_LEVELS, location=f"{self.experiment_dir}:1")
        for family in families.FAMILIES:
            if not family.required:
                continue
            # A known wrapper with an invalid payload already has a located refusal.
            # An unreadable document could supply any missing wrapper in its own scope.
            if family.scope.admits(False) and ((None, family.key) in self._malformed or (None, family.key) in self.declarations):
                continue
            if family.required_at(False):
                self._report_missing(family.key, [], None in self._unattributed)
                continue
            missing: list[str] = []
            uncertain: list[str] = []
            for level in self.level_names:
                if (level, family.key) in self._malformed or (level, family.key) in self.declarations:
                    continue
                if family.scope is Scope.LEVEL:
                    self._report_missing(family.key, [level], level in self._unattributed)
                elif level in self._unattributed or None in self._unattributed:
                    uncertain.append(level)
                else:
                    missing.append(level)
            # One missing pack default may leave many levels without a declaration.
            if missing:
                self._report_missing(family.key, missing, False)
            if uncertain:
                self._report_missing(family.key, uncertain, True)

    def _report_missing(self, family: str, levels: list[str], tentative: bool) -> None:
        directory = self.experiment_dir
        if len(levels) == 1:
            directory = directory / "levels" / levels[0]
        subject = f"required {family} declaration"
        if levels:
            subject += f" for levels {', '.join(levels)}"
        if tentative:
            self.errors.add_hint(
                CompilationMessage(
                    ErrorCode.DECLARATION_UNRESOLVED,
                    f"Could not confirm the {subject}. Check again after repairing the unreadable declaration.",
                    f"{directory}:1",
                )
            )
        else:
            self.errors.add(f"Missing {subject}", code=ErrorCode.DECLARATION_MISSING, location=f"{directory}:1")

    def raw_decl(self, family: str, scope: str | None) -> Decl[Mapping[str, Any]] | None:
        return self.declarations.get((scope, family))

    def load(self) -> tuple[dict[tuple[str | None, str], Decl[BaseModel]], dict[tuple[str | None, str], Decl[BaseModel]]]:
        """Parse authored documents once, then resolve level defaults before cross-family lowering."""
        parsed: dict[tuple[str | None, str], Decl[BaseModel]] = {}
        for family in families.FAMILIES:
            for scope in (None, *self.level_names):
                key = (scope, family.key)
                if (decl := self.declarations.get(key)) is not None and (loaded := self._parse(decl, decl.value)) is not None:
                    parsed[key] = loaded
        for family in families.FAMILIES:
            if family.scope is Scope.LEVEL_WITH_PACK_DEFAULT and (baseline := parsed.get((None, family.key))) is not None:
                for scope in self.level_names:
                    # Invalid authored replacements refuse in _parse, so do not project
                    # the default into those levels even while collecting other errors.
                    key = (scope, family.key)
                    if key not in self.declarations:
                        parsed[key] = baseline
        lowered: dict[tuple[str | None, str], Decl[BaseModel]] = {}
        for family in families.FAMILIES:
            if family.lower is not None:
                lowered.update(family.lower(self, parsed))
        self.errors.check_and_raise()
        return parsed, lowered

    def _parse(self, declaration: Decl[Mapping[str, Any]], payload: Mapping[str, Any]) -> Decl[BaseModel] | None:
        family = declaration.family
        if declaration.scope is None:
            code = ErrorCode.LOAD_ERROR
        else:
            code = ErrorCode.LEVEL_LOAD_ERROR
        issue_count = len(self.errors.issues)
        if family.validate_input is not None:
            family.validate_input(declaration, self)
        located_traits = any(issue.code == ErrorCode.TRAIT_DECLARATION for issue in self.errors.issues[issue_count:])
        try:
            value = family.schema.model_validate(family.input_value(payload))
        except ValidationError as exc:
            issues = exc.errors(include_url=False)
            for issue in issues:
                segments = issue["loc"]
                context = issue.get("ctx")
                if context and isinstance(context.get("error"), GroupTraitError) and located_traits:
                    continue  # The same role was checked in authored order, before trait lists were sorted.
                if declaration.key in self._duplicate_members and context and isinstance(context.get("error"), DuplicateIdentifierError):
                    continue  # Discovery already located both members. Preserve all other DTO errors.
                if (
                    issue["type"] == "too_short"
                    and isinstance(issue["input"], list)
                    and len(issue["input"]) >= issue["ctx"]["min_length"]
                    and any(len(child["loc"]) > len(segments) and child["loc"][: len(segments)] == segments for child in issues)
                ):
                    # Pydantic counts only valid elements. The authored list was
                    # long enough and each rejected element has its own error.
                    continue
                if family.dto_wrapper and segments and segments[0] == family.key:
                    segments = segments[1:]
                if issue["type"] == "missing" and len(segments) == 1 and family.merge is not None and segments[0] in family.merge.keyed:
                    continue  # Refused per fragment at discovery, naming the fragment.
                pointer = validation_pointer(payload, segments, issue)
                authored = declaration.authored_pointer(pointer)
                display = authored
                if family.key == "arena":
                    # Keep the selected placement tag in the message. The YAML
                    # pointer skips it because it is a value, not a field name.
                    display = "arena"
                    for segment in segments:
                        display = member_pointer(display, segment)
                message = issue["msg"]
                if issue["type"] == "extra_forbidden":
                    match (family.key, *segments):
                        case ("experiment", "experiment_name"):
                            message += ". Remove experiment_name. Nothing read it, and metadata.name names the universe"
                        case ("variables" | "groups", *_, "scope"):
                            message += ". Remove scope. Use variables.declarations for the world and groups.groups[].members for a group"
                        case ("variables" | "groups" | "items", *_, "item_profiles" | "item_profile" | "profile" | "vfs_profile"):
                            message += ". Replace profiles with kind: item groups named by the item type id and declare their members there"
                        case ("brain", _, _, brain_config.NO_LAYERS, setting) if setting in brain_config.LAYER_SETTINGS:
                            message += f". Remove {setting}. No layer would use it, because hidden is []"
                        case ("items", "max_items_per_agent"):
                            message += ". Declare collection members on groups and set arena_capacity, projection and actions in items"
                if issue["type"] == "missing" and (family.key, segments[-1]) == ("movement", "after_move"):
                    message += ". Name a function to run after the move, or write after_move: null for none"
                written = issue["input"]
                if issue["type"] == "union_tag_invalid" and context:
                    written = context["tag"]
                if not issue["type"].startswith("string_") and issue["type"] not in _NOT_A_LITERAL_REFUSAL:
                    message += literal_advice(self, declaration, authored, written)
                if issue["type"] in {"int_type", "float_type"} and isinstance(written, str):
                    message += _number_advice(written, whole=issue["type"] == "int_type")
                origin = declaration.at(pointer)
                self.errors.add(
                    CompilationMessage(
                        code=code,
                        message=f"Invalid {family.key} declaration ({display or family.key}): {message}",
                        location=origin.location,
                        field_path=f"{declaration.key}:{authored}" if authored else declaration.key,
                        column=origin.column,
                    )
                )
            return None
        loaded = Decl(family, declaration.scope, value, declaration.origins)
        if family.validate is not None:
            family.validate(loaded, self)
        return loaded
