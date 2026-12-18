"""The group table: every instanced thing of one level, one record each.

A group is the agent, an item type or an affordance. The table says how many instances of each
a world holds, which roster of member variables an item group's instances carry, and how many
rows the pooled item arena has. The token derivations and the environment read those facts here,
so that none of them asks the declarations again.

The table is derived in memory from the declarations a pack has today. It is not stored in the
compiled artifact. Until a pack declares its groups, three things hold:

- the agent has no declared name or count, so its group is named ``agent`` and has capacity 1;
- an item group's roster is its item profile, and two item groups may name one roster;
- an agent or affordance group has no roster here: its members are the registry variables of its
  scope, read in registry order.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, get_args

if TYPE_CHECKING:
    from townlet.config.affordances_config import AffordancesConfig
    from townlet.config.items_config import ItemsCatalogConfig
    from townlet.universe.compiled import CompiledVFSProfiles
    from townlet.vfs.profiles import CompiledVariable

GroupKind = Literal["agent", "item", "affordance"]

#: The kinds in table order: the agent, then item groups, then affordance groups.
GROUP_KINDS: Final[tuple[GroupKind, ...]] = get_args(GroupKind)

RowBinding = Literal["static_slot", "arena_row"]

#: How an instance of each kind gets its row. A static slot is fixed at compile, one per unit of
#: the group's capacity. An arena row is taken at spawn from the one arena every such group
#: shares, so the kind's row count is the arena's and not a sum over groups.
GROUP_ROW_BINDING: Final[Mapping[GroupKind, RowBinding]] = MappingProxyType(
    {"agent": "static_slot", "item": "arena_row", "affordance": "static_slot"}
)

#: The name of the agent group while no pack declares one.
IMPLICIT_AGENT_GROUP: Final[str] = "agent"

#: Agents per world while no pack declares a count.
IMPLICIT_AGENT_CAPACITY: Final[int] = 1

#: Instances of one affordance per world: an affordance is deployed once or not at all.
AFFORDANCE_GROUP_CAPACITY: Final[int] = 1


def _repeated(names: Iterable[str]) -> list[str]:
    """The names that occur more than once, sorted."""
    return sorted(name for name, count in Counter(names).items() if count > 1)


@dataclass(frozen=True)
class GroupRoster:
    """The member variables that the instances of one or more arena-bound groups carry.

    Today a roster is an item profile, and ``members`` are its compiled variables in the
    profile's own order.
    """

    name: str
    members: tuple[CompiledVariable, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "members", tuple(self.members))


@dataclass(frozen=True)
class Group:
    """One instanced thing: its name, what drives it, and how many a world may hold.

    ``roster`` names the table roster an arena-bound group's instances carry, and is None for a
    group bound to static slots. An arena-bound group's ``capacity`` is the most instances of it
    that may be alive at once; nothing limits a group below the arena yet, so it is derived as
    the arena's size.
    """

    name: str
    kind: GroupKind
    capacity: int
    roster: str | None


@dataclass(frozen=True)
class GroupTable:
    """The groups of one level, the rosters they name, and the size of the pooled arena.

    A roster that no group names is kept: an item profile still publishes its exposed variables
    whether or not an item type uses it.

    ``arena_rows`` is what the table stores. A reader asks ``rows(kind)``, which answers for
    every kind, so that no reader needs to know which kinds live in the arena.
    """

    groups: tuple[Group, ...]
    rosters: tuple[GroupRoster, ...]
    arena_rows: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "groups", tuple(self.groups))
        object.__setattr__(self, "rosters", tuple(self.rosters))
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
            if group.capacity < 1:
                raise ValueError(
                    f"The {group.kind} group {group.name!r} has capacity {group.capacity}; a group holds at least one instance"
                )
        repeated_groups = sorted(key for key, count in Counter((group.kind, group.name) for group in self.groups).items() if count > 1)
        if repeated_groups:
            listed = ", ".join(f"{kind} {name!r}" for kind, name in repeated_groups)
            raise ValueError(f"The group table holds more than one group for {listed}; a group's name is unique within its kind")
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
    affordances: AffordancesConfig,
    items_catalog: ItemsCatalogConfig | None,
    compiled_vfs_profiles: CompiledVFSProfiles | None,
) -> GroupTable:
    """Build a level's group table from today's declarations.

    One agent group. One group per catalogued item type, whose roster is the type's item
    profile. One group per affordance of the level, in declaration order. The arena has the
    ground cap plus one bag per agent: a live item is on the ground or in a bag.

    The declarations are checked here, before the table is built, so that a refusal names the
    declaration an author must change. The pack loader refuses each of these states first; they
    are reached here only by a caller that built its declarations by hand.
    """
    agent = Group(name=IMPLICIT_AGENT_GROUP, kind="agent", capacity=IMPLICIT_AGENT_CAPACITY, roster=None)

    repeated_affordances = _repeated(affordance.name for affordance in affordances.affordances)
    if repeated_affordances:
        raise ValueError(
            f"The affordances declaration contains duplicate names {repeated_affordances}; affordance token identity must be unique"
        )

    rosters: tuple[GroupRoster, ...] = ()
    if compiled_vfs_profiles is not None and compiled_vfs_profiles.item_profiles is not None:
        rosters = tuple(GroupRoster(name=name, members=profile.variables) for name, profile in compiled_vfs_profiles.item_profiles.items())
    declared_profiles = [roster.name for roster in rosters]

    arena_rows = 0
    item_groups: tuple[Group, ...] = ()
    if items_catalog is not None:
        ground, bag = items_catalog.max_items_in_world, items_catalog.max_items_per_agent
        if ground < 0 or bag < 0:
            raise ValueError(
                f"item capacities must be >= 0: the items declaration has max_items_in_world={ground} and max_items_per_agent={bag}"
            )
        arena_rows = ground + bag * agent.capacity
        item_types = items_catalog.item_types
        if item_types and arena_rows == 0:
            raise ValueError(
                f"items declares {len(item_types)} item type(s) but "
                "max_items_in_world + max_items_per_agent × agents_per_world is 0: there is no item arena "
                "for them. Give at least one capacity a positive value, or delete the item types."
            )
        repeated_item_types = _repeated(item_type.id for item_type in item_types)
        if repeated_item_types:
            raise ValueError(f"The items declaration contains duplicate item type ids {repeated_item_types}; an item type's id is unique")
        for item_type in item_types:
            if item_type.item_profile not in declared_profiles:
                raise ValueError(
                    f"Item type '{item_type.id}' binds item_profile '{item_type.item_profile}', which the pack's variables "
                    f"declaration does not declare (declared item profiles: {sorted(declared_profiles)})."
                )
        item_groups = tuple(
            Group(name=item_type.id, kind="item", capacity=arena_rows, roster=item_type.item_profile) for item_type in item_types
        )

    affordance_groups = tuple(
        Group(name=affordance.name, kind="affordance", capacity=AFFORDANCE_GROUP_CAPACITY, roster=None)
        for affordance in affordances.affordances
    )
    return GroupTable(groups=(agent, *item_groups, *affordance_groups), rosters=rosters, arena_rows=arena_rows)


__all__ = [
    "AFFORDANCE_GROUP_CAPACITY",
    "GROUP_KINDS",
    "GROUP_ROW_BINDING",
    "IMPLICIT_AGENT_CAPACITY",
    "IMPLICIT_AGENT_GROUP",
    "Group",
    "GroupKind",
    "GroupRoster",
    "GroupTable",
    "RowBinding",
    "derive_group_table",
]
