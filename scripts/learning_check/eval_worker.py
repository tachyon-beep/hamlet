"""Run one stock held-out evaluation and retain separate live-step Delirium diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.learning_check import evidence


@dataclass
class Behaviour:
    steps: int = 0
    low_steps: int = 0
    uses: int = 0
    low_uses: int = 0
    meter_at_use_sum: float = 0.0


class Capture:
    """Count only live decisions and successful interactions, keyed to the evaluator's rows."""

    def __init__(self, meter: str, affordance: str, low: float) -> None:
        self.variable = meter
        self.affordance = affordance
        self.low = low
        self.rows: defaultdict[tuple[int, str], Behaviour] = defaultdict(Behaviour)
        self.illegal_actions = 0

    def record(self, *, episode: int, world_id: str, before: float, legal: bool, interaction: str | None) -> None:
        row = self.rows[episode, world_id]
        row.steps += 1
        row.low_steps += int(before < self.low)
        self.illegal_actions += int(not legal)
        if interaction == self.affordance:
            row.uses += 1
            row.low_uses += int(before < self.low)
            row.meter_at_use_sum += before

    def result(self, worlds: list[dict]) -> dict:
        rows = []
        for world in worlds:
            key = (world["episode"], world["world_id"])
            if key not in self.rows or self.rows[key].steps != world["live_transitions"]:
                raise ValueError(f"Diagnostic and evaluation step counts disagree at {key}")
            rows.append({"episode": key[0], "world_id": key[1], **asdict(self.rows[key])})
        if len(self.rows) != len(rows) or self.illegal_actions:
            raise ValueError("Unexpected live decisions or illegal actions in held-out evaluation")
        return {
            "meter": self.variable,
            "affordance": self.affordance,
            "low_threshold": self.low,
            "illegal_actions": self.illegal_actions,
            **evidence.diagnostic_values(worlds, rows),
            "execution": evidence.worker_execution(),
            "rows": rows,
        }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--level", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--policy", choices=("trained", "random", "wait"), required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    from townlet.demo.policy_evaluation import evaluate_policy

    diagnostics = Capture(meter="energy", affordance="SLEEP", low=0.2)
    report = evaluate_policy(
        config=a.pack,
        level=a.level,
        checkpoint=a.checkpoint,
        episodes=a.episodes,
        overrides={},
        baseline=None if a.policy == "trained" else a.policy,
        observer=diagnostics,
    )
    report["behaviour"] = diagnostics.result(report["worlds"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    staged = a.out.with_suffix(".tmp")
    staged.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    staged.replace(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
