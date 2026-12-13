"""Train one (pack copy, level) with the repo's DemoRunner. Run with the repo's python and PYTHONPATH=<repo>/src.

Writes <out>/metrics.db, <out>/checkpoints/, <out>/training.log and <out>/train_summary.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import time
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--level", required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-world-steps", type=int, help="DemoRunner max_environment_steps: summed live-world transition budget")
    a = p.parse_args()

    import torch

    from townlet.config.world_roster import WorldRosterDeclaration
    from townlet.demo.runner import DemoRunner

    a.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        handlers=[logging.FileHandler(a.out / "training.log"), logging.StreamHandler(sys.stdout)],
    )
    roster = WorldRosterDeclaration.from_dict(json.loads(a.roster.read_text()))
    t0 = time.monotonic()
    with DemoRunner(
        config_dir=a.pack,
        db_path=a.out / "metrics.db",
        checkpoint_dir=a.out / "checkpoints",
        max_episodes=a.episodes,
        world_roster=roster,
        level_name=a.level,
        max_environment_steps=a.max_world_steps,
    ) as runner:
        runner.run()
        episodes_done = runner.current_episode
    wall = time.monotonic() - t0

    checkpoints = sorted((a.out / "checkpoints").glob("**/checkpoint_ep*.pt"))
    summary = {
        "level": a.level,
        "pack": str(a.pack),
        "episodes_requested": a.episodes,
        "episodes_done": episodes_done,
        "max_world_steps": a.max_world_steps,
        "wall_seconds": wall,
        "device": torch.cuda.get_device_name(torch.cuda.current_device()) if torch.cuda.is_available() else "cpu",
        "checkpoints": [str(c) for c in checkpoints],
        "final_checkpoint": str(checkpoints[-1]) if checkpoints else None,
        "training_view": training_view(a.out / "metrics.db", len(roster.world_ids)),
    }
    summary["world_steps"] = summary["training_view"].get("world_steps")
    if summary["world_steps"]:
        summary["world_steps_per_second"] = summary["world_steps"] / wall
    if not checkpoints:
        print("NO CHECKPOINT WRITTEN", file=sys.stderr)
        return 2
    # Written last and only on success: run.py treats its presence as "training finished".
    (a.out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


def training_view(db: Path, worlds: int) -> dict:
    """Training-time mean world survival (live transitions / worlds per batch episode) from the run's metrics DB."""
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        cols = [r[1] for r in con.execute("PRAGMA table_info(episodes)")]
        if not {"live_agent_transitions"} <= set(cols):
            return {"columns": cols}
        rows = con.execute("SELECT episode_id, live_agent_transitions FROM episodes ORDER BY episode_id").fetchall()
        con.close()
    except sqlite3.Error as error:
        return {"error": str(error)}
    if not rows:
        return {}
    n = max(1, len(rows) // 10)
    return {
        "rows": len(rows),
        "world_steps": int(sum(r[1] for r in rows)),
        "mean_world_survival_first_10pct": sum(r[1] for r in rows[:n]) / n / worlds,
        "mean_world_survival_last_10pct": sum(r[1] for r in rows[-n:]) / n / worlds,
    }


if __name__ == "__main__":
    sys.exit(main())
