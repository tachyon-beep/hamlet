"""The closed vocabulary of affordance interaction types.

An affordance must declare `interaction_type` in `affordances.yaml`. It selects whether
an INTERACT completes in one tick or accumulates progress over `duration_ticks`.

Every place that declares, checks, or stores an interaction type references this module.
"""

from __future__ import annotations

from typing import Final, Literal, get_args

InteractionType = Literal["instant", "multi_tick"]
AffordanceLifecycleStage = Literal["on_start", "per_tick", "on_completion"]
AFFORDANCE_LIFECYCLE_STAGES: Final[tuple[AffordanceLifecycleStage, ...]] = get_args(AffordanceLifecycleStage)

INTERACTION_TYPES: Final[frozenset[str]] = frozenset(get_args(InteractionType))

# The members that accumulate progress and therefore REQUIRE `duration_ticks`.
PROGRESS_INTERACTION_TYPES: Final[frozenset[str]] = frozenset({"multi_tick"})

__all__ = ["AFFORDANCE_LIFECYCLE_STAGES", "INTERACTION_TYPES", "PROGRESS_INTERACTION_TYPES", "AffordanceLifecycleStage", "InteractionType"]
