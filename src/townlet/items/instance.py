"""ItemInstance dataclass for runtime item state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = ["ItemInstance", "SpatialParent", "SpawnPosition"]


@dataclass(frozen=True, slots=True)
class SpawnPosition:
    """A command's selected origin. Draw the actual position only after admission."""

    strategy: str
    origin: tuple[float, ...] | tuple[int, ...] | None
    explicit: tuple[float, ...] | tuple[int, ...] | None


@dataclass(frozen=True)
class SpatialParent:
    """The agent row or stable item instance ID that supplies an object's origin."""

    kind: Literal["agent", "item"]
    identifier: int


@dataclass
class ItemInstance:
    """Runtime instance of an item in the world.

    Tracks position, VFS state index, lifecycle timers.
    """

    name: str | None
    icon: str | None

    item_type: str  # Reference to ItemTypeConfig.id
    instance_id: int  # Unique within this episode, allocated from the world's own sequence
    position: tuple[int, ...] | tuple[float, ...]  # Last free-standing coordinates (grid or continuous)
    vfs_index: int  # Flat item-arena row: world * items_per_world + slot (`VariableRegistry.item_world`)
    item_profile: str  # VFS profile of this item group

    spawn_tick: int  # When item was spawned
    duration_total: int | None  # Total lifetime (None = permanent)
    duration_remaining: int | None  # Ticks until despawn (None = permanent)

    def tick(self) -> None:
        """Advance lifecycle by one tick."""
        if self.duration_remaining is not None:
            self.duration_remaining -= 1

    def is_expired(self) -> bool:
        """Check if item should despawn."""
        return self.duration_remaining is not None and self.duration_remaining <= 0
