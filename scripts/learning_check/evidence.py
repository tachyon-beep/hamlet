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


TRAINING_SUMMARY = "training-summary-v2"


def training_view(db: Path, worlds: int, checkpoint_training: dict) -> dict:
    """Bind the latest receipt to a recorded launch and sum all seven committed clocks."""
    from dataclasses import asdict, fields

    from townlet.training.accounting import TrainingEvidence
    from townlet.training.clock_ledger import ClockLedger

    evidence_keys = {field.name for field in fields(TrainingEvidence)} | {"status", "unused_budget"}
    launch_keys = evidence_keys | {"schema", "run_id", "level", "checkpoint", "opportunity", "exit_code"}
    if not isinstance(checkpoint_training, dict) or checkpoint_training.keys() != evidence_keys:
        raise ValueError("Missing or invalid saved training evidence")
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        state = dict(
            con.execute("SELECT key, value FROM system_state WHERE key IN ('training_status', 'checkpoint_frontier', 'training_receipt')")
        )
        launches = [row[0] for row in con.execute("SELECT value FROM system_state WHERE key GLOB 'townlet.launch:*'")]
        if len(state) != 3 or state["training_receipt"] not in launches:
            raise ValueError("Missing committed training receipt or matching database launch")
        batches = con.execute(
            "SELECT episode_id, live_agent_transitions, value FROM episodes "
            "LEFT JOIN system_state ON key = 'townlet.owned-batch:' || episode_id ORDER BY episode_id"
        ).fetchall()
    steps = []
    totals = ClockLedger()
    clock_names = asdict(totals).keys()
    for index, (episode_id, live_steps, payload) in enumerate(batches):
        if episode_id != index or not payload or live_steps <= 0:
            raise ValueError(f"Missing or invalid committed training batch {index}")
        batch = json.loads(payload)
        clocks = batch["clocks"]
        if (
            batch["batch_episode"] != index
            or clocks.keys() != clock_names
            or clocks["completed_batch_episodes"] != 1
            or clocks["eligible_transitions"] != live_steps
        ):
            raise ValueError(f"Inconsistent training clocks for batch {index}")
        steps.append(live_steps)
        totals = totals.advance(**clocks)
    totals.validate_settled(world_count=worlds)
    receipt = json.loads(state["training_receipt"])
    frontier = json.loads(state["checkpoint_frontier"])
    if (
        not isinstance(receipt, dict)
        or receipt.keys() != launch_keys
        or receipt.get("schema") != "training-receipt-v1"
        or receipt.get("status") != state["training_status"]
        or receipt.get("first_tick_cost") != worlds
        or receipt.get("lifetime") != asdict(totals)
        or not isinstance(receipt.get("checkpoint"), dict)
        or receipt["checkpoint"].keys() != {"sequence", "next_episode", "sha256", "path"}
        or frontier != {"sequence": receipt["checkpoint"]["sequence"], "next_episode": len(steps)}
        or receipt["checkpoint"]["next_episode"] != len(steps)
    ):
        raise ValueError("Committed training receipt disagrees with clocks, status or checkpoint frontier")
    # Reopening a checkpoint can change the launch status without publishing
    # another checkpoint. Require the launch that actually earned this save.
    for document in launches:
        publication = json.loads(document)
        if (
            isinstance(publication, dict)
            and publication.keys() == launch_keys
            and all(publication[key] == receipt[key] for key in ("schema", "run_id", "level", "checkpoint", "lifetime"))
            and publication["starting_sequence"] < frontier["sequence"]
            and all(publication[key] == checkpoint_training[key] for key in evidence_keys)
        ):
            break
    else:
        raise ValueError("Saved training evidence disagrees with the committed launch")
    n = max(1, len(steps) // 10)
    return {
        "status": state["training_status"],
        "checkpoint_frontier": frontier,
        "receipt": receipt,
        "rows": len(steps),
        "world_steps": totals.eligible_transitions,
        "optimizer_updates": totals.optimizer_updates,
        "mean_world_live_transitions_first_10pct": sum(steps[:n]) / n / worlds if steps else None,
        "mean_world_live_transitions_last_10pct": sum(steps[-n:]) / n / worlds if steps else None,
    }


def check_receipt(summary: dict, view: dict) -> None:
    """Accept only the worker's own publication or an idempotent read of that same boundary."""
    launch = summary.get("receipt")
    saved = summary.get("checkpoint_training")
    stored = view["receipt"]
    worlds = len(summary["training_world_ids"])
    checkpoint = {
        "path": summary["final_checkpoint"],
        "sha256": summary["checkpoint_sha256"],
        "sequence": summary["checkpoint_sequence"],
        "next_episode": summary["episodes_done"],
    }
    if (
        summary.get("schema") != TRAINING_SUMMARY
        or not isinstance(launch, dict)
        or not isinstance(saved, dict)
        or launch.keys() != saved.keys() | {"schema", "level", "run_id", "checkpoint", "opportunity", "exit_code"}
        or launch.get("schema") != "training-receipt-v1"
        or launch.get("level") != summary["level"]
        or launch.get("run_id") != summary["source_run_id"]
        or launch.get("seed") != summary["seed"]
        or launch.get("status") != summary["status"]
        or launch.get("requested_episodes") != summary["episodes_requested"]
        or launch.get("requested_budget") != summary["max_world_steps"]
        or launch.get("first_tick_cost") != worlds
        or launch.get("checkpoint") != checkpoint
        or launch.get("lifetime") != stored["lifetime"]
        or not isinstance(launch.get("opportunity"), dict)
        or launch["opportunity"].get("first_tick_cost") != worlds
    ):
        raise ValueError("Training summary and worker receipt disagree")
    if any(
        launch[key] != stored[key]
        for key in ("level", "run_id", "seed", "checkpoint", "declared_episodes", "replay_rows", "budget_cuts", "budget_cut_digest")
    ):
        raise ValueError("Different run, checkpoint or replay in committed receipt")
    # A no-op may use different limits. It must start and stop at exactly the
    # published boundary and report the opportunity under the new request.
    reason = launch["stop_reason"]
    already = launch["starting_sequence"] == checkpoint["sequence"]
    if already:
        remaining = max(0, launch["requested_episodes"] - checkpoint["next_episode"])
        requested = launch["requested_budget"]
        unused = None if requested is None else requested - launch["lifetime"]["eligible_transitions"]
        if launch["requested_episodes"] == 0:
            expected = "inspection"
        elif remaining == 0:
            expected = "episode_limit_already_reached"
        elif unused is None or not 0 <= unused < worlds:
            raise ValueError("Worker claimed exhaustion while a whole tick remained")
        elif unused == 0 or (requested == saved["requested_budget"] and saved["stop_reason"] in ("budget_cut", "budget_reached")):
            expected = "budget_already_exhausted"
        else:
            expected = "no_fitting_tick"
        if (
            reason != expected
            or launch["starting"] != launch["lifetime"]
            or launch["attempted"] != dict.fromkeys(launch["lifetime"], 0)
            or launch["retained"] != launch["attempted"]
            or launch["interruptions"] != stored["interruptions"]
            or launch["unused_budget"] != unused
            or launch["opportunity"]["remaining_budget"] != unused
            or launch["opportunity"]["remaining_episodes"] != remaining
            or (reason == "no_fitting_tick") != bool(launch["diagnosis"])
            or (reason == "no_fitting_tick") != (launch["status"] == "no_work")
        ):
            raise ValueError("Repeated worker reported new work or a different training request")
    elif launch != stored:
        raise ValueError("Worker receipt does not match the committed training launch")
    if launch["status"] == "completed" and (
        launch["exit_code"] != 0
        or reason
        not in ("episode_limit", "episode_limit_already_reached", "budget_reached", "budget_cut", "budget_already_exhausted", "inspection")
        or (reason == "inspection" and launch["requested_episodes"] != 0)
        or (not already and launch["requested_episodes"] and not launch["retained"]["eligible_transitions"])
    ):
        raise ValueError("Invalid training completion receipt")


def diagnostic_values(worlds: list[dict], rows: list[dict]) -> dict:
    """Use the same denominators on collection and on reload, including zero opportunities."""
    for world, row in zip(worlds, rows, strict=True):
        key = world["episode"], world["world_id"], world["live_transitions"]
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
    from townlet.universe.compilers.terminals import validate_event_record

    worlds = report["worlds"]
    cap = report["episode_cap"]
    for row in worlds:
        steps = row["live_transitions"]
        counts = row["action_counts"]
        if (
            type(steps) is not int
            or not 0 < steps <= cap
            or any(type(n) is not int or n < 0 for n in counts.values())
            or sum(counts.values()) != steps
            or (report["policy"]["mode"] == "constant" and counts != {"WAIT": steps})
        ):
            raise ValueError("Action counts disagree with live decisions")
        if {"success", "terminal_outcome", "end_reason", "survival_steps"}.intersection(row):
            raise ValueError("Stale evaluation world format")
        previous = 0
        selected = None
        for event in row["events"]:
            validate_event_record(event)
            if (
                event["world_id"] != row["world_id"]
                or event["world_episode_seq"] != row["world_episode_seq"]
                or not previous < event["tick"] <= steps
                or not event["matched"]
                or (event["terminal_id"] is not None and event["tick"] != steps)
            ):
                raise ValueError("Event disagrees with its world, tick or ending")
            previous, selected = event["tick"], event["terminal_id"]
        if selected != row["terminal_id"] or (
            (selected is None and (row["completion_reason"] != "cap" or steps != cap))
            or (selected is not None and row["completion_reason"] != "authored_terminal")
        ):
            raise ValueError("Inconsistent selected stop or time cap")
        if row["metric_reward"] != row["reward_components"]["extrinsic"] or not math.isfinite(row["metric_reward"]):
            raise ValueError("Extrinsic return disagrees with the declared reward metric")
    n = len(worlds)
    expected = {
        "samples": n,
        "mean_live_transitions": sum(row["live_transitions"] for row in worlds) / n,
        "mean_metric_reward": math.fsum(row["metric_reward"] for row in worlds) / n,
        "mean_total_reward": math.fsum(row["total_reward"] for row in worlds) / n,
    }
    if report["summary"] != expected:
        raise ValueError("Evaluation summary disagrees with native world rows")
    observed = report["behaviour"]
    values = diagnostic_values(worlds, observed["rows"])
    if observed["illegal_actions"] or any(observed[key] != value for key, value in values.items()):
        raise ValueError("Delirium diagnostics disagree with live decisions")
