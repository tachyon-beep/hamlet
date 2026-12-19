"""Train one seed and bind the completion receipt to the last published learner state."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--level", required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-world-steps", type=int, help="DemoRunner max_environment_steps: summed live-world transition budget")
    a = p.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.learning_check import evidence
    from townlet.demo.runner import DemoRunner
    from townlet.training.checkpoint_utils import load_checkpoint_publication
    from townlet.training.load_modes import publications, run_directory

    a.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        handlers=[logging.FileHandler(a.out / "training.log"), logging.StreamHandler(sys.stdout)],
    )
    t0 = time.monotonic()
    with DemoRunner(
        config_dir=a.pack,
        db_path=a.out / "metrics.db",
        checkpoint_dir=a.out / "checkpoints",
        max_episodes=a.episodes,
        level_name=a.level,
        max_environment_steps=a.max_world_steps,
    ) as runner:
        runner.run()
        episodes_done = runner.current_episode
        run_id = runner.training_run.run_id
        identity = runner.level.run.identity
        folder = run_directory(runner.checkpoint_dir, run_id)
    wall = time.monotonic() - t0
    checkpoints = [path.resolve() for _, path in sorted(publications(folder).items())]
    if not checkpoints:
        raise RuntimeError("Training produced no checkpoint")
    ref, payload = load_checkpoint_publication(checkpoints[-1], source_run_id=run_id, requested_mode="inference")
    training = evidence.training_view(a.out / "metrics.db", identity.worlds)
    if not (
        ref.next_episode == episodes_done == training["rows"]
        and training["world_steps"] == payload["completed_live_agent_steps"]
        and training["optimizer_updates"] == payload["population_state"]["clock_ledger"]["optimizer_updates"]
        and training["checkpoint_frontier"] == {"sequence": ref.sequence, "next_episode": ref.next_episode}
    ):
        raise RuntimeError("Training counters, metrics database and final checkpoint disagree")
    summary = {
        "level": a.level,
        "seed": identity.seed,
        "training_world_ids": list(identity.world_roster.world_ids),
        "pack": str(a.pack),
        "status": training["status"],
        "source_run_id": run_id,
        "episodes_requested": a.episodes,
        "episodes_done": episodes_done,
        "max_world_steps": a.max_world_steps,
        "wall_seconds": wall,
        "execution": evidence.worker_execution(),
        "training_epsilon": payload["epsilon"],
        "checkpoints": [str(c) for c in checkpoints],
        "final_checkpoint": str(ref.path),
        "checkpoint_sha256": ref.sha256,
        "checkpoint_sequence": ref.sequence,
        "optimizer_updates": payload["population_state"]["clock_ledger"]["optimizer_updates"],
        "training_view": training,
        "world_steps": training["world_steps"],
        "world_steps_per_second": training["world_steps"] / wall,
    }
    # On a graceful stop the runner discards the open batch and publishes its predecessor.
    # Preserve that evidence without admitting the interrupted run into the comparison.
    completed = training["status"] == "completed" and episodes_done > 0
    receipt = a.out / ("train_summary.json" if completed else "interrupted.json")
    staged = receipt.with_suffix(".tmp")
    staged.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    staged.replace(receipt)
    if not completed:
        print(f"Training stopped without completing the study budget. See {receipt}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
