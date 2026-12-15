"""The fixed curriculum lane clock."""

import math
from typing import Any

from townlet.curriculum.completion import CompletionCurriculum


class StaticCurriculum(CompletionCurriculum):
    """Advance completion clocks without changing the environment."""

    def _initial_lane(self) -> dict[str, Any]:
        return {"stage": 0, "measure_total": 0.0, "episodes_at_stage": 0}

    def _validate_lane(self, lane: dict[str, Any]) -> bool:
        return bool(lane["stage"] == 0 and math.isfinite(lane["measure_total"]) and lane["episodes_at_stage"] >= 0)

    def _advance_lane(self, lane: dict[str, Any], sample: float) -> None:
        """Accumulate signed values in the declared units."""
        lane["measure_total"] += sample
        if not math.isfinite(lane["measure_total"]):
            raise ValueError("Curriculum measure total must be finite")
        lane["episodes_at_stage"] += 1

    def get_stage_info(self, agent_idx: int) -> dict[str, Any]:
        return self._stage_info(agent_idx)
