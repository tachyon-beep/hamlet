"""Group tables built by hand, for tests that call a token derivation without a pack."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from townlet.universe.dto.group_table import Group, GroupRoster, GroupTable


def bare_table(*, agents: int, arena_rows: int, rosters: Mapping[str, Sequence[object]], affordances: Sequence[str]) -> GroupTable:
    """One agent group of ``agents``, no item group, one group per affordance name, and the
    given rosters over an arena of ``arena_rows``. A roster's members are whatever stands in for
    compiled item variables in the test."""
    return GroupTable(
        groups=(
            Group(name="agent", kind="agent", capacity=agents, roster=None, identity="observed", members=()),
            *(Group(name=name, kind="affordance", capacity=1, roster=None, identity="observed", members=()) for name in affordances),
        ),
        rosters=tuple(GroupRoster(name=name, members=tuple(members)) for name, members in rosters.items()),  # type: ignore[arg-type]
        arena_rows=arena_rows,
        collections=(),
        projection=None,
    )


#: One agent, no arena, no roster, no affordance: the table of a pack that declares only variables.
NO_GROUPS = bare_table(agents=1, arena_rows=0, rosters={}, affordances=())
