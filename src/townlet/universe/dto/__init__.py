"""Universe metadata DTOs shared between compiler and training systems."""

from townlet.universe.dto.action_metadata import ActionMetadata, ActionSpaceMetadata, RuntimeAction, RuntimeActionSpace
from townlet.universe.dto.affordance_metadata import (
    AffordanceInfo,
    AffordanceMetadata,
)
from townlet.universe.dto.level_summary import LevelSummary
from townlet.universe.dto.universe_metadata import UniverseMetadata

__all__ = [
    "ActionMetadata",
    "ActionSpaceMetadata",
    "RuntimeAction",
    "RuntimeActionSpace",
    "AffordanceInfo",
    "AffordanceMetadata",
    "LevelSummary",
    "UniverseMetadata",
]
