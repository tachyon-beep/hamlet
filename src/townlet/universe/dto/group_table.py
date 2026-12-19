"""Frozen instance limits, member order and token bindings for a compiled level.

Item groups share one arena. Each limits its own live instances independently
of the ground and collection limits. The level's affordance order determines
static slot indices. Declaration order determines item catalog indices.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, get_args

from pydantic import ConfigDict

from townlet.config.groups_config import GroupIdentity, GroupKind, GroupsConfig
from townlet.vfs.collections import CollectionSpec
from townlet.vfs.schema import NormalizationSpec

if TYPE_CHECKING:
    from townlet.config.affordances_config import AffordancesConfig
    from townlet.config.items_config import ItemsCatalogConfig
    from townlet.universe.compiled import CompiledVFSProfiles
    from townlet.vfs.profiles import CompiledVariable


#: The kinds in table order: the agent, then item groups, then affordance groups.
GROUP_KINDS: Final[tuple[GroupKind, ...]] = get_args(GroupKind)

RowBinding = Literal["static_slot", "arena_row"]

#: How an instance of each kind gets its row. A static slot is fixed at compile, one per unit of
#: the group's capacity. An arena row is taken at spawn from the one arena every such group
#: shares, so the kind's row count is the arena's and not a sum over groups.
GROUP_ROW_BINDING: Final[Mapping[GroupKind, RowBinding]] = MappingProxyType(
    {"agent": "static_slot", "item": "arena_row", "affordance": "static_slot"}
)

GROUP_TOKEN_TYPES: Final[Mapping[GroupKind, tuple[str, ...]]] = MappingProxyType(
    {"agent": ("self", "agent"), "item": ("item",), "affordance": ("affordance",)}
)


class _FixedNormalization(NormalizationSpec):
    """A normalization on a stored roster must not modify the observation contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")


def _repeated(names: Iterable[str]) -> list[str]:
    """The names that occur more than once, sorted."""
    return sorted(name for name, count in Counter(names).items() if count > 1)


@dataclass(frozen=True)
class RosterMember:
    """A snapshot of an item variable's token inputs, detached from live VFS storage."""

    name: str
    type: str
    lifetime: str
    readable_by: tuple[str, ...]
    writable_by: tuple[str, ...]
    exposed_to: tuple[str, ...]
    initial_value: object
    semantic_type: str | None
    normalization: NormalizationSpec | None
    bounds: tuple[float, float] | None

    @classmethod
    def from_variable(cls, variable: CompiledVariable) -> RosterMember:
        return cls(
            name=variable.name,
            type=variable.type,
            lifetime=variable.lifetime,
            readable_by=tuple(variable.readable_by),
            writable_by=tuple(variable.writable_by),
            exposed_to=tuple(variable.exposed_to),
            initial_value=deepcopy(variable.initial_value),
            semantic_type=variable.semantic_type,
            normalization=(
                None
                if variable.normalization is None
                else _FixedNormalization.model_validate(variable.normalization.model_dump(exclude_unset=True))
            ),
            bounds=variable.bounds,
        )


@dataclass(frozen=True)
class GroupRoster:
    """The member variables of a single group in its declared order."""

    name: str
    members: tuple[RosterMember, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "members", tuple(self.members))


@dataclass(frozen=True)
class Group:
    """A static or pooled group with its member and identity contract."""

    name: str
    kind: GroupKind
    capacity: int
    roster: str | None
    identity: GroupIdentity
    members: tuple[str, ...]

    @property
    def token_types(self) -> tuple[str, ...]:
        return GROUP_TOKEN_TYPES[self.kind]

    @property
    def binding(self) -> RowBinding:
        return GROUP_ROW_BINDING[self.kind]

    @property
    def key(self) -> str:
        return self.name if self.identity == "observed" else "*"


@dataclass(frozen=True)
class GroupTable:
    """The groups of one level, the rosters they name, and the size of the pooled arena.

    ``arena_rows`` is what the table stores. A reader asks ``rows(kind)``, which answers for
    every kind, so that no reader needs to know which kinds live in the arena.
    """

    groups: tuple[Group, ...]
    rosters: tuple[GroupRoster, ...]
    arena_rows: int
    collections: tuple[CollectionSpec, ...]
    projection: str | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "groups", tuple(self.groups))
        object.__setattr__(self, "rosters", tuple(self.rosters))
        object.__setattr__(self, "collections", tuple(self.collections))
        if self.arena_rows < 0:
            raise ValueError(f"The group table's arena has {self.arena_rows} rows; an arena has 0 or more")
        roster_names = [roster.name for roster in self.rosters]
        repeated_rosters = _repeated(roster_names)
        if repeated_rosters:
            raise ValueError(f"The group table holds more than one roster named {repeated_rosters}; a roster's name is unique")
        for group in self.groups:
            if group.kind not in GROUP_KINDS:
                raise ValueError(f"Group {group.name!r} has kind {group.kind!r}; a group's kind is one of {GROUP_KINDS}")
            if GROUP_ROW_BINDING[group.kind] == "arena_row":
                if self.arena_rows == 0:
                    raise ValueError(f"The {group.kind} group {group.name!r} has no arena row to live in: the arena has 0 rows")
                if group.roster is None:
                    raise ValueError(
                        f"The {group.kind} group {group.name!r} names no roster; its instances need one to store their members"
                    )
                if group.roster not in roster_names:
                    raise ValueError(
                        f"The {group.kind} group {group.name!r} names roster {group.roster!r}, which the table does not hold "
                        f"(rosters: {roster_names})"
                    )
            elif group.roster is not None:
                raise ValueError(
                    f"The {group.kind} group {group.name!r} names roster {group.roster!r}; only a group whose instances live in "
                    "the arena carries a roster"
                )
            if group.binding == "arena_row" and group.capacity > self.arena_rows:
                raise ValueError(f"Group {group.name!r} capacity {group.capacity} exceeds arena size {self.arena_rows}")
            if group.capacity < 1:
                raise ValueError(
                    f"The {group.kind} group {group.name!r} has capacity {group.capacity}; a group holds at least one instance"
                )
        repeated_groups = _repeated(group.name for group in self.groups)
        if repeated_groups:
            raise ValueError(f"The group table holds more than one group for {repeated_groups}. Group names are unique")
        agents = len(self.of_kind("agent"))
        if agents != 1:
            raise ValueError(f"The group table holds {agents} agent groups; a level has exactly one")

    def of_kind(self, kind: GroupKind) -> tuple[Group, ...]:
        """The groups of one kind, in table order."""
        return tuple(group for group in self.groups if group.kind == kind)

    @property
    def agent(self) -> Group:
        """The level's one agent group."""
        (group,) = self.of_kind("agent")
        return group

    def group(self, kind: GroupKind, name: str) -> Group:
        """The group of this kind and name."""
        for group in self.of_kind(kind):
            if group.name == name:
                return group
        raise KeyError(f"The group table holds no {kind} group named {name!r}")

    def roster(self, name: str) -> GroupRoster:
        """The roster of this name."""
        for roster in self.rosters:
            if roster.name == name:
                return roster
        raise KeyError(f"The group table holds no roster named {name!r}")

    def catalog(self, kind: GroupKind) -> tuple[str, ...]:
        """One entry per observed pooled group, plus one shared entry in a mixed catalog."""
        if GROUP_ROW_BINDING[kind] != "arena_row":
            return ()
        groups = self.of_kind(kind)
        observed = tuple(group.name for group in groups if group.identity == "observed")
        if observed and len(observed) < len(groups):
            return (*observed, "*")
        return observed

    def rows(self, kind: GroupKind) -> int:
        """Rows of one world that instances of a kind can occupy.

        Groups bound to static slots have a slot per unit of capacity. Arena-bound groups share
        the arena, so the count is the arena's whatever their number.
        """
        if GROUP_ROW_BINDING[kind] == "arena_row":
            return self.arena_rows
        return sum(group.capacity for group in self.of_kind(kind))


def derive_group_table(
    *,
    declarations: GroupsConfig,
    affordances: AffordancesConfig,
    items_catalog: ItemsCatalogConfig | None,
    compiled_vfs_profiles: CompiledVFSProfiles | None,
) -> GroupTable:
    """Rebuild from declared groups, level-specific slot order and compiled storage."""
    agent = declarations.agent
    items = declarations.of_kind("item")
    names = tuple(group.name for group in items)
    behaviors: tuple[str, ...] = ()
    arena_rows = 0
    projection = None
    if items_catalog is not None:
        if items_catalog.collections != declarations.collections:
            raise ValueError("Item catalog and group collection declarations disagree")
        arena_rows = items_catalog.arena_capacity
        projection = items_catalog.projection
        behaviors = tuple(item.id for item in items_catalog.item_types)
    if set(names) != set(behaviors) or len(names) != len(behaviors):
        raise ValueError(f"Expected item groups {names}, got item types {behaviors}")
    by_name = {group.name: group for group in declarations.affordances}
    order = tuple(affordance.name for affordance in affordances.affordances)
    if by_name.keys() != set(order) or len(order) != len(by_name):
        raise ValueError(f"Affordance group vocabulary {tuple(by_name)} disagrees with the level's affordances {order}")
    profiles = None
    if compiled_vfs_profiles is not None:
        profiles = compiled_vfs_profiles.item_profiles
    if set(profiles or ()) != set(names):
        raise ValueError(f"Compiled item rosters {tuple(profiles or ())} disagree with declared item groups {names}")
    rosters: tuple[GroupRoster, ...] = ()
    if profiles is not None:
        rosters = tuple(
            GroupRoster(name=name, members=tuple(RosterMember.from_variable(v) for v in profiles[name].variables)) for name in names
        )
    ordered = (agent, *items, *(by_name[name] for name in order))
    groups = tuple(
        Group(
            name=group.name,
            kind=group.kind,
            capacity=group.capacity,
            identity=group.identity,
            members=tuple(member.id for member in group.members),
            roster=group.name if GROUP_ROW_BINDING[group.kind] == "arena_row" else None,
        )
        for group in ordered
    )
    return GroupTable(groups=groups, rosters=rosters, arena_rows=arena_rows, collections=declarations.collections, projection=projection)


__all__ = [
    "GROUP_KINDS",
    "GROUP_ROW_BINDING",
    "Group",
    "GroupKind",
    "GroupRoster",
    "GroupTable",
    "RowBinding",
    "RosterMember",
    "derive_group_table",
]
