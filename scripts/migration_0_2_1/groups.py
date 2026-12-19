"""Move schema 4's scoped variables, named profiles and affordance roster into schema 5 groups."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from textwrap import indent
from typing import Any

import yaml

from scripts.validate_compiler_cli import iter_config_dirs
from townlet.universe.declarations import config_documents, is_hidden
from townlet.world.expression.references import COLLECTION_OPERANDS, RESERVED_NAMES, is_identifier

from . import explicit_fields, expressions, item_actions, spawn_commands
from .yaml_edit import comments as yaml_comments
from .yaml_edit import expand_aliases, extract_mapping, mapping_entry, render_flow_value, replace_value, split_sequence

_LOG = logging.getLogger(__name__)
_PACK_FAMILIES = {"variables", "items", "environment", "groups"}
Row = dict[str, Any]


@dataclass(frozen=True)
class Family:
    path: Path
    document: int
    fields: Row

    def root(self, text: str) -> yaml.MappingNode:
        root = list(yaml.compose_all(text, Loader=yaml.SafeLoader))[self.document]
        if not isinstance(root, yaml.MappingNode):
            raise ValueError(f"{self.path}: expected a mapping for document {self.document + 1}")
        return root

    def mapping(self, text: str, name: str) -> yaml.MappingNode:
        _, node = mapping_entry(self.root(text), name)
        if not isinstance(node, yaml.MappingNode):
            raise ValueError(f"{self.path}: expected a mapping for {name}")
        return node


def _families(root: Path, files: dict[Path, str]) -> dict[str, list[Family]]:
    found: dict[str, list[Family]] = {}
    for path, text in files.items():
        if path.relative_to(root).parts[0] == "levels":
            continue
        for index, document in enumerate(yaml.safe_load_all(text)):
            if not isinstance(document, dict):
                continue
            for name, fields in document.items():
                if name not in _PACK_FAMILIES:
                    continue
                if name == "environment" and name in found:
                    raise ValueError(f"{path}: duplicate environment declaration, already declared in {found[name][0].path}")
                if not isinstance(fields, dict):
                    raise ValueError(f"{path}: expected a mapping for {name}")
                found.setdefault(name, []).append(Family(path, index, fields))
    return found


def _catalog(family: str, fragments: list[Family]) -> Row:
    """Resolve the schema 4 catalog in the compiler's file, document and row order."""
    headers = {"version"} if family == "variables" else {"version", "max_items_in_world", "max_items_per_agent"}
    sequences = {"item_profiles", "declarations"} if family == "variables" else {"item_types"}
    merged: Row = {}
    for fragment in fragments:
        fields = fragment.fields
        if family == "variables" and "traits" not in fields:
            raise ValueError(f"{fragment.path}: each variables fragment must declare traits")
        for name, value in fields.items():
            if name in headers:
                previous = merged.setdefault(name, value)
                if value != previous or type(previous) is not type(value):
                    raise ValueError(f"{fragment.path}: conflicting {family}.{name} across fragments")
            elif name in sequences:
                if not isinstance(value, list):
                    raise ValueError(f"{fragment.path}: expected a list of {family}.{name}")
                merged.setdefault(name, []).extend(value)
            elif name == "traits" and family == "variables":
                roles = merged.setdefault("traits", {})
                if not isinstance(value, dict):
                    raise ValueError(f"{fragment.path}: expected a mapping of variable traits")
                if repeated := roles.keys() & value.keys():
                    raise ValueError(f"{fragment.path}: duplicate variable traits {sorted(repeated)}")
                roles.update(value)
    return merged


def _strip_fields(family: str, fields: Row) -> None:
    """Strip only the fields whose values are now represented in the group roster."""
    if family == "variables":
        fields.pop("item_profiles", None)
        for row in explicit_fields._rows(fields, "declarations"):
            row.pop("scope")
            row.pop("item_profile", None)
    elif family == "items":
        fields.pop("max_items_per_agent", None)
        for row in explicit_fields._rows(fields, "item_types"):
            row.pop("item_profile")
    elif family == "brain" and isinstance(encoder := fields.get("encoder"), dict) and encoder.get("type") == "token_set":
        if "item_join" in fields["encoder"]:
            raise ValueError("A schema 4 token_set encoder cannot already specify item_join")
        fields["encoder"] = {**fields["encoder"], "item_join": "coordinates"}


def _rewrite_files(files: dict[Path, str], mapping: dict[str, str]) -> None:
    names = "|".join(re.escape(name) for name in mapping if name != "item")
    pattern = re.compile(rf"{expressions._STRING}|(?<![\w.:])(?P<profile>{names})(?=\s*\.\s*[a-zA-Z_])")

    def rewrite(value: str, _path: Path, _line: int, _family: str) -> str:
        return pattern.sub(lambda match: mapping[match["profile"]] if match["profile"] else match[0], value)

    for path, text in files.items():
        if "*" in text and "&" in text:
            changed = [
                (doc.start_mark.index, doc.end_mark.index)
                for doc in yaml.compose_all(text, Loader=yaml.SafeLoader)
                if isinstance(doc, yaml.MappingNode) and any(k.value in _PACK_FAMILIES | {"brain"} for k, _ in doc.value)
            ]
            if changed:
                text = expand_aliases(text, changed)
        if names and ("." in text or "\\" in text):
            text = expressions.rewrite_expressions(path, text, rewrite)
        if any(name in text for name in ("variables", "items", "brain", "\\")):
            text = explicit_fields.convert_fields(text, _strip_fields)
        files[path] = text


def _check_group_spelling(name: str) -> None:
    if not isinstance(name, str) or not is_identifier(name):
        raise ValueError(f"Rename {name!r} before migration. A group name must be an expression identifier")


def _check_reserved_group_name(name: str, *, affordance: bool) -> None:
    if name in COLLECTION_OPERANDS or (affordance and name in {"item", "self"}):
        raise ValueError(f"Rename {name!r} before migration. The name is reserved for collection expressions")


def _check_existing_bindings(found: dict[str, list[Family]], files: dict[Path, str]) -> None:
    """The assembled member paths, not the spelling of a group, reserve bare names."""
    groups = [g for part in found["groups"] for g in part.fields.get("groups", [])]
    agent_paths = set()
    variables = {var["id"] for part in found.get("variables", []) for var in part.fields.get("declarations", [])}
    for group in groups:
        _check_reserved_group_name(group["name"], affordance=group["kind"] == "affordance")
        for member in group["members"]:
            if member.get("type") == "collection":
                if group["kind"] == "agent":
                    agent_paths.add(member["id"])
            elif group["kind"] != "item":
                variables.add(member["id"])
    if collisions := sorted(agent_paths & variables):
        raise ValueError(f"Variable names {collisions} conflict with agent collection members")
    if reserved := sorted(variables.intersection(COLLECTION_OPERANDS)):
        raise ValueError(f"Rename variables {reserved} before migration. These names are reserved for collection expressions")
    spawn_commands.check_let_bindings(files, agent_collections=agent_paths)


def _check_roster(variables: Row, environment: Row, items: Row | None) -> tuple[list[str], dict[str, str]]:
    if set(environment) != {"version", "affordances"} or environment["version"] != "1.0":
        raise ValueError("Expected schema 4 environment with version '1.0' and affordances only")
    if not isinstance(environment["affordances"], list) or any(
        not isinstance(entry, dict) or set(entry) != {"name"} for entry in environment["affordances"]
    ):
        raise ValueError("The environment must declare an ordered list of affordance names")
    names = [entry["name"] for entry in environment["affordances"]]
    profiles = variables["item_profiles"]
    if not isinstance(profiles, list) or any(not isinstance(profile, str) or not profile for profile in profiles):
        raise ValueError("Expected item_profiles to list string profile names")
    if len(set(profiles)) != len(profiles):
        raise ValueError("Found duplicate item profiles")
    mapping: dict[str, str] = {}
    if items is not None:
        for key in ("max_items_per_agent", "max_items_in_world"):
            if type(items[key]) is not int or items[key] < 0:
                raise ValueError(f"Expected a nonnegative integer for items.{key}")
        for row in items["item_types"]:
            profile, name = row["item_profile"], row["id"]
            if profile not in profiles:
                raise ValueError(f"Unknown item profile {profile!r} on item {name!r}")
            if profile in mapping:
                raise ValueError(f"{profile!r} is shared by {mapping[profile]!r} and {name!r}. Give each item type its own roster")
            mapping[profile] = name
        if mapping and not (items["max_items_per_agent"] + items["max_items_in_world"]):
            raise ValueError("An item group needs capacity in the item arena")
    seen = {"agent"}
    for name in [*names, *mapping.values()]:
        _check_group_spelling(name)
        _check_reserved_group_name(name, affordance=name in names)
        if name in seen:
            raise ValueError(f"Group name {name!r} collides with another group")
        seen.add(name)
    # Item observation rows used profile declaration order. Actions and bag admission
    # still use the independent behaviour roster, even when it was written backwards.
    return names, {profile: mapping[profile] for profile in profiles if profile in mapping}


def _complete_padding(root: Path, files: dict[Path, str], row: Row, names: list[str]) -> None:
    """Materialize the old padding only where no level deploys this affordance."""
    from townlet.universe.compilers.vfs import per_affordance_rows

    initial = row["initial_value"]
    if unknown := sorted(set(initial) - set(names)):
        raise ValueError(f"Variable {row['id']!r} names unknown affordances {unknown!r}")
    deployed = set()
    levels = set()
    for path, text in files.items():
        parts = path.relative_to(root).parts
        if parts[0] == "levels":
            for document in yaml.safe_load_all(text):
                if isinstance(document, dict) and "level" in document:
                    levels.add(parts[1])
                    deployed.update(document["level"]["enabled_affordances"])
    if not levels or any(
        level.is_dir() and not level.name.startswith(".") and level.name not in levels for level in (root / "levels").iterdir()
    ):
        raise ValueError("Cannot infer missing per-affordance values without every level's enabled_affordances")
    values = per_affordance_rows(row["id"], initial, affordances=names, deployed=deployed, bounds=row.get("bounds"))
    for name, value in zip(names, values, strict=True):
        initial.setdefault(name, value)


def _owners(
    root: Path, files: dict[Path, str], variables: Row, names: list[str], profiles: dict[str, str], *, has_bag: bool
) -> dict[str, list[str]]:
    """Map the former trait spelling to all the groups that now own the variable."""
    owners: dict[str, list[str]] = {}
    registry_order = ("agent", "affordance", "global")
    previous: tuple[int, str] | None = None
    for row in variables["declarations"]:
        name, scope = row["id"], row["scope"]
        if has_bag and scope != "item" and name == "bag":
            raise ValueError("Rename the variable 'bag' before migration. The collection member reserves that name")
        if scope != "item" and name in RESERVED_NAMES:
            raise ValueError(f"Rename the variable {name!r} before migration. Non-item variables cannot use reserved expression names")
        if scope == "item":
            profile = row["item_profile"]
            if profile not in variables["item_profiles"]:
                raise ValueError(f"Unknown item profile {profile!r} on {name!r}")
            name = f"{profile}:{name}"
            targets = [profiles[profile]] if profile in profiles else []
            if not targets and row.get("exposed_to"):
                _LOG.warning("%s: dropping exposed member %r of an unused profile reduces the observation width", root.name, name)
        elif "item_profile" in row:
            raise ValueError(f"Unexpected item_profile on variable {name!r} with scope {scope!r}")
        elif scope == "global":
            targets = []
        elif scope == "agent":
            targets = ["agent"]
        elif scope == "affordance":
            targets = names
            if not targets:
                raise ValueError(f"Cannot move variable {name!r} without an affordance group")
            initial = row.get("initial_value")
            if isinstance(initial, dict) and set(initial) != set(names):
                _complete_padding(root, files, row, names)
        else:
            raise ValueError(f"Unknown variable scope {scope!r} on {name!r}")
        if scope != "item" and row.get("exposed_to"):
            position = registry_order.index(scope)
            if previous is not None and previous[0] > position:
                raise ValueError(
                    f"Cannot preserve observation order with {previous[1]!r} before {name!r}. "
                    "Arrange exposed registry variables in agent, affordance, global order in the source "
                    "and verify the new observation layout before migration."
                )
            previous = position, name
        if name in owners:
            raise ValueError(f"Found duplicate variable {name!r}")
        owners[name] = targets
    return owners


def _split_traits(roles: Row, owners: dict[str, list[str]]) -> tuple[Row, Row]:
    world: Row = {}
    members: Row = {}
    for role, references in roles.items():
        if not isinstance(references, list) or not references or len(set(references)) != len(references):
            raise ValueError(f"Variable trait {role!r} must name one or more distinct variables")
        for ref in references:
            if ref not in owners:
                raise ValueError(f"Variable trait {role!r} names missing member {ref!r}")
            if ":" in ref and not owners[ref]:
                _LOG.warning("Dropping unused carrier %r of trait %r", ref, role)
                continue
            if not owners[ref]:
                world.setdefault(role, []).append(ref)
            for group in owners[ref]:
                members.setdefault(role, []).append(f"{group}:{ref.rpartition(':')[2]}")
    return world, members


def _move_members(files: dict[Path, str], source: Family, owners: dict[str, list[str]]) -> tuple[dict[str, list[str]], Row]:
    original = source.fields
    world_roles, member_roles = _split_traits(original["traits"], owners)
    declarations = original.get("declarations", [])
    keep = {i for i, row in enumerate(declarations) if row["scope"] == "global"}
    text = files[source.path]
    fragments: list[str] = []
    if declarations:
        text, fragments = split_sequence(text, source.mapping(text, "variables"), "declarations", keep)
    if world_roles != original["traits"]:
        text = replace_value(text, source.mapping(text, "variables"), "traits", world_roles)
    files[source.path] = text

    members: dict[str, list[str]] = {}
    for row, fragment in zip(declarations, fragments, strict=True):
        ref = f"{row['item_profile']}:{row['id']}" if row["scope"] == "item" else row["id"]
        for group in owners[ref]:
            entry = fragment
            if row["scope"] == "affordance" and isinstance(row.get("initial_value"), dict):
                node = yaml.compose(entry, Loader=yaml.SafeLoader)
                if not isinstance(node, yaml.SequenceNode) or len(node.value) != 1 or not isinstance(node.value[0], yaml.MappingNode):
                    raise ValueError(f"Expected one declaration for per-affordance variable {ref!r}")
                entry = replace_value(entry, node.value[0], "initial_value", row["initial_value"][group])
            members.setdefault(group, []).append(entry)
    return members, member_roles


def _remove_environment(files: dict[Path, str], source: Family) -> list[str]:
    text = files[source.path]
    root = source.root(text)
    key, fields = mapping_entry(root, "environment")
    if not isinstance(fields, yaml.MappingNode):
        raise ValueError(f"{source.path}: expected environment mapping")
    removed, files[source.path] = extract_mapping(text, root, source.document, key, fields)
    return yaml_comments(removed)


def _emit(
    names: list[str], profiles: dict[str, str], items: Row | None, members: dict[str, list[str]], roles: Row, comments: list[str]
) -> str:
    lines = ["groups:", '  version: "1.0"', "  traits: {}"]
    lines.append(
        indent(yaml.safe_dump({"member_traits": roles}, sort_keys=False, default_flow_style=None).rstrip(), "  ")
        if roles
        else "  member_traits: {}"
    )
    lines.append("  groups:")

    def add(name: str, kind: str, capacity: int, identity: str) -> None:
        rows = members.get(name, [])
        fields = {"name": name, "kind": kind, "capacity": capacity, "identity": identity}
        if not rows:
            lines.append("    - " + render_flow_value({**fields, "members": []}))
            return
        block = yaml.safe_dump(fields, sort_keys=False, allow_unicode=True).rstrip()
        lines.append("    - " + block.replace("\n", "\n      "))
        lines.append("      members:")
        lines.extend(indent(row, "        ") for row in rows)

    if items is not None and items["max_items_per_agent"]:
        bag = {
            "id": "bag",
            "type": "collection",
            "holds": [item["id"] for item in items["item_types"]],
            "capacity": items["max_items_per_agent"],
        }
        members.setdefault("agent", []).append("- " + render_flow_value(bag))
    add("agent", "agent", 1, "observed")
    if items is not None:
        for name in profiles.values():
            add(name, "item", items["max_items_in_world"] + items["max_items_per_agent"], "interchangeable")
    lines.extend("    " + comment for comment in comments)
    for name in names:
        add(name, "affordance", 1, "observed")
    return "\n".join(lines) + "\n"


def _convert(root: Path, *, label: Path, allow_fragments: bool) -> list[str]:
    files = {path: path.read_text(encoding="utf-8", newline="") for path in config_documents(root)}
    found = _families(root, files)
    if "groups" in found:
        for family, fragments in found.items():
            for entry in fragments:
                if (
                    family == "environment"
                    or "item_profiles" in entry.fields
                    or "max_items_per_agent" in entry.fields
                    or any("scope" in row or "item_profile" in row for row in entry.fields.get("declarations", []))
                    or any("item_profile" in row for row in entry.fields.get("item_types", []))
                ):
                    raise ValueError("Found both schema 4 and schema 5 declarations")
        _check_existing_bindings(found, files)
        if "items" in found and item_actions.upgrade(
            files, found["items"], _catalog("items", found["items"]), groups=found["groups"], label=label
        ):
            for part in found["groups"]:
                for group in part.fields.get("groups", []):
                    _check_group_spelling(group["name"])
            _write_changes(files)
        return []
    if allow_fragments and "environment" not in found and not any("version" in part.fields for parts in found.values() for part in parts):
        return []  # The combined migration also accepts isolated, unversioned snippets of older families.
    if "variables" not in found or "environment" not in found:
        raise ValueError("Expected both variables and environment for migration from schema 4")
    env = found["environment"][0]
    variables = _catalog("variables", found["variables"])
    items = _catalog("items", found["items"]) if "items" in found else None
    names, mapping = _check_roster(variables, env.fields, items)
    has_bag = items is not None and items["max_items_per_agent"] > 0
    owners = _owners(root, files, variables, names, mapping, has_bag=has_bag)
    spawn_commands.check_let_bindings(files, agent_collections={"bag"} if has_bag else set())
    path = root / "groups.yaml"
    if path.exists():
        raise FileExistsError(f"Move the existing {path} before migration")
    _rewrite_files(files, mapping)
    if items is not None:
        item_actions.upgrade(files, found["items"], items, groups=None, label=label)
    else:
        item_actions.migrate_loops(files, has_bag=False)
    members: dict[str, list[str]] = {}
    roles: Row = {}
    for var in found["variables"]:
        local, traits = _move_members(files, var, owners)
        roles.update(traits)
        for group, rows in local.items():
            members.setdefault(group, []).extend(rows)
    comments = _remove_environment(files, env)
    output = _emit(names, mapping, items, members, roles, comments)
    newline = "\r\n" if "\r\n" in files[found["variables"][0].path] else "\n"
    path.write_text(output.replace("\r\n", "\n"), encoding="utf-8", newline=newline)
    _write_changes(files, env.path)
    return [profile for profile in variables["item_profiles"] if profile not in mapping]


def _write_changes(files: dict[Path, str], environment: Path | None = None) -> None:
    for path, text in files.items():
        if path == environment and not text.strip():
            path.unlink()
        elif text != path.read_text(encoding="utf-8", newline=""):
            path.write_text(text, encoding="utf-8", newline="")


def _standalone_brain(family: str, fields: Row) -> None:
    """A template has no pack schema. Preserve a join that is already explicit."""
    if family == "brain" and isinstance(encoder := fields.get("encoder"), dict) and "item_join" not in encoder:
        _strip_fields(family, fields)


def migrate(root: Path, *, allow_fragments: bool = False) -> None:
    """Convert a private copy of one or more schema 4 packs."""
    packs = iter_config_dirs(root)
    for pack in packs:
        if is_hidden(root, pack):
            continue
        try:
            unused = _convert(pack, label=pack.relative_to(root), allow_fragments=allow_fragments)
        except KeyError as exc:
            raise ValueError(f"{pack}: missing schema 4 field {exc}") from exc
        except (ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{pack}: {exc}") from exc
        for profile in unused:
            _LOG.warning("%s: dropped unused item profile %r", pack.relative_to(root), profile)
    # After conversion, item hooks and verbs are ordinary program lists.
    # A collection may also carry standalone brain templates installed by a benchmark.
    roots = set(packs)
    for path in config_documents(root):
        source = path.read_text(encoding="utf-8", newline="")
        try:
            updated = spawn_commands.upgrade(source)
            if not any(parent in roots for parent in path.parents):
                updated = explicit_fields.convert_fields(updated, _standalone_brain)
        except (ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if source != updated:
            path.write_text(updated, encoding="utf-8", newline="")
