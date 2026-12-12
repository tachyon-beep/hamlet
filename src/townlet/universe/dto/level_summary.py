"""One level's public shape, derived from its compiled products and never serialized."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class LevelSummary:
    """The counts and rosters a runtime or a CLI reads about one compiled level."""

    level_name: str
    affordance_count: int
    affordance_ids: tuple[str, ...]
    affordance_id_to_index: Mapping[str, int]
    action_count: int
    observation_dim: int
    # Exact finite-cell count; None for continuous and aspatial substrates.
    grid_cells: int | None
    # The active clock period; 0 when the level runs without temporal mechanics.
    ticks_per_day: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "affordance_ids", tuple(self.affordance_ids))
        object.__setattr__(self, "affordance_id_to_index", MappingProxyType(dict(self.affordance_id_to_index)))

    def __deepcopy__(self, memo: dict[int, object]) -> LevelSummary:
        """A summary is immutable all the way down (tuples, str/int values, read-only maps).

        ``copy.deepcopy`` cannot pickle a mappingproxy, and there is nothing to copy: an
        environment cloned with its summary shares this one.
        """
        return self
