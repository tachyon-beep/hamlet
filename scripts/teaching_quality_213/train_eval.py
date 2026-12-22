"""Evaluate one checkpoint, or one declared baseline, with the stock held-out evaluator.

The evaluator always starts at episode sequence 1 in the evaluation worlds, so ``--episodes 50``
covers the study's cohort (sequences 1 to 10) and the later cohorts in one run. ``--epsilon
declared`` gives no override, which is the study's evaluation. ``--epsilon 0`` turns exploration
off and changes nothing else. A read-only observer keeps, per world and episode, every
successful interaction and the energy before each SLEEP.

The report holds local paths. Keep it out of the repository; ``train_report.py`` tabulates it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.learning_check.eval_worker import Capture  # noqa: E402


class Observer:
    """Scalar copies of each live decision, keyed as the evaluator keys its rows."""

    def __init__(self, meter: str, bed: str) -> None:
        self.variable = meter
        self.bed = bed
        self.rows: dict[tuple[int, str], dict[str, Any]] = {}
        self.capture = Capture(meter, bed, low=0.2)

    def record(self, *, episode: int, world_id: str, before: float, legal: bool, interaction: str | None) -> None:
        row = self.rows.setdefault((episode, world_id), {"steps": 0, "interactions": Counter(), "energy_at_sleep": []})
        row["steps"] += 1
        self.capture.record(episode=episode, world_id=world_id, before=before, legal=legal, interaction=interaction)
        if interaction is not None:
            row["interactions"][interaction] += 1
            if interaction == self.bed:
                row["energy_at_sleep"].append(before)

    def result(self, worlds: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for world in worlds:
            key = (world["episode"], world["world_id"])
            if key not in self.rows or self.rows[key]["steps"] != world["live_transitions"]:
                raise ValueError(f"The observer and the evaluator count different steps at {key}")
            seen = self.rows[key]
            rows.append(
                {
                    "episode": key[0],
                    "world_id": key[1],
                    "interactions": dict(seen["interactions"]),
                    "energy_at_sleep": seen["energy_at_sleep"],
                }
            )
        if len(rows) != len(self.rows):
            raise ValueError("The observer saw a world episode the evaluator did not report")
        return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--level", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--policy", choices=("trained", "random", "wait"), required=True)
    p.add_argument("--epsilon", required=True, help="'declared', or a value that overrides the declared evaluation epsilon")
    p.add_argument("--meter", required=True, help="the meter read before each decision: energy")
    p.add_argument("--bed", required=True, help="the affordance whose uses are kept with that meter: SLEEP")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.policy != "trained" and a.epsilon != "declared":
        raise SystemExit("A baseline has no epsilon")

    from townlet.demo.policy_evaluation import evaluate_policy

    observer = Observer(a.meter, a.bed)
    started = time.monotonic()
    report = evaluate_policy(
        config=a.pack,
        level=a.level,
        checkpoint=a.checkpoint,
        episodes=a.episodes,
        overrides={} if a.epsilon == "declared" else {"epsilon": float(a.epsilon)},
        baseline=None if a.policy == "trained" else a.policy,
        observer=observer,
    )
    # Publish elapsed time with the measurements. A successful rename completes the entire step.
    report["wall_seconds"] = time.monotonic() - started
    report["behaviour"] = observer.capture.result(report["worlds"])
    report["observed"] = observer.result(report["worlds"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    staged = a.out.with_suffix(".tmp")
    staged.write_text(json.dumps(report, indent=1, sort_keys=True, allow_nan=False) + "\n")
    staged.replace(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
