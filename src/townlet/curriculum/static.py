"""The fixed curriculum lane clock."""

from typing import Any

from townlet.curriculum.completion import CompletionCurriculum
from townlet.training.episode import LaneOutcome


class StaticCurriculum(CompletionCurriculum):
    """Advance completion clocks without changing the environment."""

    def _initial_lane(self) -> dict[str, Any]:
        return {"stage": 0, "dwell": 0, "episodes_at_stage": 0}

    def _validate_lane(self, lane: dict[str, Any]) -> bool:
        return bool(lane["stage"] == 0 and lane["dwell"] >= 0 and lane["episodes_at_stage"] >= 0)

    def _advance_lane(self, lane: dict[str, Any], event: LaneOutcome) -> None:
        """Record a counted completion for this lane."""
        lane["dwell"] += event.outcome.survival_time
        lane["episodes_at_stage"] += 1

    def get_stage_info(self, agent_idx: int) -> dict[str, Any]:
        return self._stage_info(agent_idx)
