"""Check the study's native rows and committed training clocks before using a summary."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def worker_execution() -> dict:
    """Record the process that actually did this work, including on partial retries."""
    import numpy
    import torch

    from townlet.device import process_device

    jobs = os.environ.get("HAMLET_STUDY_JOBS")
    return {
        "device": str(process_device()),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "jobs": int(jobs) if jobs is not None else None,
        "versions": {"python": sys.version.split()[0], "torch": str(torch.__version__), "numpy": numpy.__version__},
    }


def training_view(db: Path, worlds: int) -> dict:
    """Read committed live transitions and optimizer updates from the same batches."""
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        state = dict(con.execute("SELECT key, value FROM system_state WHERE key IN ('training_status', 'checkpoint_frontier')"))
        batches = con.execute(
            "SELECT episode_id, live_agent_transitions, value FROM episodes "
            "LEFT JOIN system_state ON key = 'townlet.owned-batch:' || episode_id ORDER BY episode_id"
        ).fetchall()
    steps = []
    updates = 0
    for index, (episode_id, live_steps, payload) in enumerate(batches):
        if episode_id != index or not payload or live_steps <= 0:
            raise ValueError(f"Missing or invalid committed training batch {index}")
        batch = json.loads(payload)
        clocks = batch["clocks"]
        if batch["batch_episode"] != index or clocks["eligible_transitions"] != live_steps or clocks["optimizer_updates"] < 0:
            raise ValueError(f"Inconsistent training clocks for batch {index}")
        steps.append(live_steps)
        updates += clocks["optimizer_updates"]
    n = max(1, len(steps) // 10)
    return {
        "status": state["training_status"],
        "checkpoint_frontier": json.loads(state["checkpoint_frontier"]),
        "rows": len(steps),
        "world_steps": sum(steps),
        "optimizer_updates": updates,
        "mean_world_survival_first_10pct": sum(steps[:n]) / n / worlds if steps else None,
        "mean_world_survival_last_10pct": sum(steps[-n:]) / n / worlds if steps else None,
    }


def diagnostic_values(worlds: list[dict], rows: list[dict]) -> dict:
    """Use the same denominators on collection and on reload, including zero opportunities."""
    for world, row in zip(worlds, rows, strict=True):
        key = world["episode"], world["world_id"], world["survival_steps"]
        if (row["episode"], row["world_id"], row["steps"]) != key:
            raise ValueError(f"Diagnostic and evaluation rows disagree at {key}")
        steps, low, uses, low_uses = (row[field] for field in ("steps", "low_steps", "uses", "low_uses"))
        if (
            any(type(value) is not int for value in (steps, low, uses, low_uses))
            or not 0 <= low <= steps
            or not 0 <= low_uses <= min(low, uses)
            or uses - low_uses > steps - low
            or uses > world["action_counts"].get("INTERACT", 0)
            or not 0 <= row["meter_at_use_sum"] <= uses
        ):
            raise ValueError(f"Impossible low-energy or interaction counts at {key}")
    totals = {k: sum(r[k] for r in rows) for k in ("steps", "low_steps", "uses", "low_uses", "meter_at_use_sum")}
    return {
        "totals": totals,
        "low_exposure": totals["low_steps"] / totals["steps"],
        "low_use_rate": totals["low_uses"] / totals["low_steps"] if totals["low_steps"] else None,
        "use_rate": totals["uses"] / totals["steps"],
        "meter_at_use_mean": totals["meter_at_use_sum"] / totals["uses"] if totals["uses"] else None,
    }


def check_worlds(report: dict) -> None:
    """Reconcile all live decisions, terminal denominators and scores before aggregation."""
    worlds = report["worlds"]
    cap = report["episode_cap"]
    for row in worlds:
        steps = row["survival_steps"]
        counts = row["action_counts"]
        if (
            type(steps) is not int
            or not 0 < steps <= cap
            or any(type(n) is not int or n < 0 for n in counts.values())
            or sum(counts.values()) != steps
            or (report["policy"]["mode"] == "constant" and counts != {"WAIT": steps})
        ):
            raise ValueError("Action counts disagree with live decisions")
        terminal, outcome = row["terminal_id"], row["terminal_outcome"]
        if row["end_reason"] == "max_steps":
            valid = steps == cap and terminal is None and outcome is None
        else:
            valid = row["end_reason"] == "done" and isinstance(terminal, str) and bool(terminal) and outcome in ("success", "failure")
        if not valid or row["success"] != int(outcome == "success"):
            raise ValueError("Inconsistent terminal outcome or censoring")
        if row["metric_reward"] != row["reward_components"]["extrinsic"] or not math.isfinite(row["metric_reward"]):
            raise ValueError("Extrinsic return disagrees with the declared reward metric")
    n = len(worlds)
    expected = {
        "samples": n,
        "success_rate": sum(row["terminal_outcome"] == "success" for row in worlds) / n,
        "failure_rate": sum(row["terminal_outcome"] == "failure" for row in worlds) / n,
        "mean_survival_steps": sum(row["survival_steps"] for row in worlds) / n,
        "mean_metric_reward": math.fsum(row["metric_reward"] for row in worlds) / n,
        "mean_total_reward": math.fsum(row["total_reward"] for row in worlds) / n,
    }
    if report["summary"] != expected:
        raise ValueError("Evaluation summary disagrees with native world rows")
    observed = report["behaviour"]
    values = diagnostic_values(worlds, observed["rows"])
    if observed["illegal_actions"] or any(observed[key] != value for key, value in values.items()):
        raise ValueError("Delirium diagnostics disagree with live decisions")
