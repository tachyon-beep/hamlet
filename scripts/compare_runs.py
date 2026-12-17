#!/usr/bin/env python3
"""Compare two published checkpoints on one declared measure in the same held-out worlds.

    compare_runs.py --a PACK LEVEL CHECKPOINT --b PACK LEVEL CHECKPOINT --measure NAME --episodes N

Each pack supplies its own recorded training inputs and the common evaluation protocol.
The JSON report on stdout gives both scores and their raw A minus B difference.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from townlet.demo.policy_evaluation import evaluate_policy  # noqa: E402
from townlet.universe.errors import CompilationError  # noqa: E402


def _protocol(report: dict[str, Any]) -> dict[str, Any]:
    # evaluation_identity includes the reward design, a deliberate difference between runs.
    # world_identity includes the physical declarations and terminals, excluding the time cap.
    return {
        "world_ids": report["run"]["world_ids"],
        "evaluation_seed": report["seeds"]["evaluation"],
        "episodes": report["episodes"],
        "episode_cap": report["episode_cap"],
        "policy_mode": report["policy"]["mode"],
        "epsilon": report["epsilon"],
        "reward_metric": report["reward_metric"],
        "evaluation_hash": report["evaluation_hash"],
        "evaluation_worlds_hash": report["evaluation_worlds_hash"],
        "world_identity": report["run"]["world_identity"],
    }


def _run(report: dict[str, Any], name: str) -> dict[str, Any]:
    scores = [episode["measures"][name] for episode in report["episode_measures"]]
    values = [score["value"] for score in scores if score["samples"]]
    return {
        **{key: report["run"][key] for key in ("source_run_id", "config_root", "level", "training_world_ids")},
        "training_seed": report["seeds"]["training"],
        **{key: report[key] for key in ("policy", "degraded", "curiosity", "evaluation_identity", "reward_identity", "measures_hash")},
        "summary": {
            "eligible_episodes": len(values),
            "mean": statistics.fmean(values) if values else None,
            "min": min(values, default=None),
            "max": max(values, default=None),
        },
    }


def _compare(a: dict[str, Any], b: dict[str, Any], name: str) -> dict[str, Any]:
    # A checkpoint is read on its own run seed whatever seed each pack declares, so the pack no
    # longer tells two runs apart. One checkpoint given for both sides is a comparison with itself.
    digest = a["policy"]["checkpoint"]["sha256"]
    if digest == b["policy"]["checkpoint"]["sha256"]:
        raise ValueError(
            f"Runs a and b are the same checkpoint (sha256 {digest}, run {a['run']['source_run_id']}, "
            f"training seed {a['seeds']['training']}). Give each side its own run's checkpoint."
        )
    declaration = a["measure_declarations"][name]
    if declaration != b["measure_declarations"][name]:
        raise ValueError(f"Different declarations for measure {name!r}")
    families_a, families_b = a["run"]["family_hashes"], b["run"]["family_hashes"]
    differences = {key: {"a": value, "b": families_b[key]} for key, value in families_a.items() if value != families_b[key]}
    protocol, other = _protocol(a), _protocol(b)
    mismatches = [key for key, value in protocol.items() if value != other[key]]
    if mismatches:
        raise ValueError(f"Incompatible evaluation inputs: {', '.join(mismatches)}. Changed families: {sorted(differences)}")

    worlds = []
    keys = ("episode", "world_id", "world_episode_seq")
    fields = ("end_reason", "terminal_id", "terminal_outcome", "survival_steps", "action_counts")
    for left, right in zip(a["worlds"], b["worlds"], strict=True):
        if any(left[key] != right[key] for key in keys):
            raise ValueError("Held-out world episodes do not pair")
        worlds.append(
            {
                **{key: left[key] for key in keys},
                "a": {**{key: left[key] for key in fields}, "value": left["measures"][name]},
                "b": {**{key: right[key] for key in fields}, "value": right["measures"][name]},
            }
        )

    # Use each declared batch aggregate, including min and max. An empty fallback is not a sample.
    episodes = []
    deltas = []
    for left, right in zip(a["episode_measures"], b["episode_measures"], strict=True):
        if left["episode"] != right["episode"]:
            raise ValueError("Episode scores do not pair")
        x, y = left["measures"][name], right["measures"][name]
        eligible = bool(x["samples"] and y["samples"])
        if eligible:
            deltas.append(x["value"] - y["value"])
        episodes.append({"episode": left["episode"], "a": x, "b": y, "eligible": eligible})
    source = declaration["source"]
    return {
        "schema": "run-comparison-v1",
        "qualification": "Descriptive comparison of these two checkpoints only.",
        "measure": {"name": name, "declaration": declaration, "unit": "fraction" if source["stat"] == "rate" else source.get("episode")},
        "protocol": protocol,
        "family_differences": differences,
        "runs": {"a": _run(a, name), "b": _run(b, name)},
        "episodes": episodes,
        "worlds": worlds,
        "mean_a_minus_b": statistics.fmean(deltas) if deltas else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    for side in ("--a", "--b"):
        parser.add_argument(side, nargs=3, metavar=("PACK", "LEVEL", "CHECKPOINT"), required=True)
    parser.add_argument("--measure", required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--curiosity-source-world-ids", nargs="+", help="shared per-world snapshot source mapping, in held-out order")
    args = parser.parse_args(argv)
    overrides = {}
    if args.curiosity_source_world_ids is not None:
        overrides["curiosity_source_world_ids"] = args.curiosity_source_world_ids
    reports = {}
    for side, (pack, level, checkpoint) in (("a", args.a), ("b", args.b)):
        try:
            report = evaluate_policy(
                config=Path(pack), level=level, checkpoint=Path(checkpoint), episodes=args.episodes, overrides=overrides
            )
        except (CompilationError, ValueError, OSError) as exc:
            parser.error(f"Run {side} ({pack}, {level}, {checkpoint}) failed. {exc}")
        if args.measure not in report.get("measure_declarations", {}):
            parser.error(f"Run {side} has no declared measure {args.measure!r}")
        reports[side] = report
    try:
        comparison = _compare(reports["a"], reports["b"], args.measure)
    except ValueError as exc:
        parser.error(str(exc))
    for side, run in comparison["runs"].items():
        for line in run["degraded"]:
            print(f"Run {side}: {line}", file=sys.stderr)
    print(json.dumps(comparison, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
