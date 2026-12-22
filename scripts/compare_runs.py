#!/usr/bin/env python3
"""Compare two published checkpoints on one declared measure in the same held-out worlds.

    compare_runs.py --a PACK LEVEL CHECKPOINT --b PACK LEVEL CHECKPOINT --measure NAME --episodes N

Each pack supplies its own recorded training inputs and the common evaluation protocol.
Use --treatment information to isolate a change in what an agent observes.
The JSON report retains both scores when a paired claim cannot be made.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from townlet.config.measures_config import MeasureConfig  # noqa: E402
from townlet.demo.policy_evaluation import EVALUATION_SCHEMA, evaluate_policy  # noqa: E402
from townlet.demo.trial_inputs import due  # noqa: E402
from townlet.measures import aggregate_samples  # noqa: E402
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
        "view_identity": report["view_identity"],
        "randomness": report["randomness"],
        "vfs_domain": report["comparison_contract"]["vfs_domain"],
        "expression_semantics": report["comparison_contract"]["expression_semantics"],
        "level": report["comparison_contract"]["level"],
        "vision": report["comparison_contract"]["vision"],
        "practice": report["comparison_contract"]["practice"],
        **{f"execution_limits.{name}": value for name, value in report["comparison_contract"]["execution_limits"].items()},
    }


def _played(practice: dict[str, Any] | None) -> str:
    if practice is None:
        return "a level without a practice plan"
    return f"stage {practice['stage']!r} with {json.dumps(practice['settings'], sort_keys=True)}"


def _protocol_mismatches(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Each differing field by name. Different stages are different tasks, so that refusal says what each side played."""
    reasons = [name for name in _differences(a, b) if name != "practice"]
    if a["practice"] != b["practice"]:
        reasons.append(
            f"practice differs, so the tasks differ. Run a played {_played(a['practice'])}. Run b played {_played(b['practice'])}"
        )
    return reasons


def _measure_unit(declaration: dict[str, Any] | None) -> str | None:
    if declaration is None:
        return None
    source = declaration["source"]
    if source.get("stat") == "rate":
        return "fraction"
    if "episode" in source:
        return str(source["episode"])
    if "variable" in source:
        return "authored variable scale"
    if "expression" in source:
        return "authored expression scale"
    raise ValueError(f"Unknown measure source {source!r}")


def _run(report: dict[str, Any], name: str) -> dict[str, Any]:
    declaration = report.get("measure_declarations", {}).get(name)
    summary = None
    if declaration is not None:
        scores = [episode["measures"][name] for episode in report["episode_measures"]]
        values = [score["value"] for score in scores if score["samples"]]
        summary = {
            "eligible_episodes": len(values),
            "samples": sum(score["samples"] for score in scores),
            "excluded": sum(score["excluded"] for score in scores),
            "mean": statistics.fmean(values) if values else None,
            "min": min(values, default=None),
            "max": max(values, default=None),
        }
    trained = report["training"]["lifetime"]["optimizer_updates"] > 0
    return {
        **{key: report["run"][key] for key in ("source_run_id", "config_root", "level", "training_world_ids", "world_identity")},
        "training_seed": report["seeds"]["training"],
        "evaluation_seed": report["seeds"]["evaluation"],
        "evaluation_repeats": report["episodes"],
        "trained_policies": int(trained),
        "zero_updates": not trained,
        **{key: report[key] for key in ("policy", "degraded", "curiosity", "evaluation_identity", "reward_identity", "training")},
        "measures_hash": report.get("measures_hash"),
        "measure_declaration": declaration,
        "measure_unit": _measure_unit(declaration),
        "protocol": _protocol(report),
        "publication": report["comparison_contract"]["publication"],
        "sources": report["comparison_contract"]["sources"],
        "play_draws": report["comparison_contract"]["play_draws"],
        "pay_draws": report["comparison_contract"]["pay_draws"],
        "summary": summary,
    }


def _differences(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {
        key: {"a": a.get(key), "b": b.get(key)} for key in sorted(a.keys() | b.keys()) if key not in a or key not in b or a[key] != b[key]
    }


def _information_mismatches(a: dict[str, Any], b: dict[str, Any], publications: dict[str, Any]) -> list[str]:
    left, right = a["comparison_contract"], b["comparison_contract"]
    # This treatment claims that both policies met the same events, which a draw that play can change breaks.
    reasons = [*left["play_draws"], *right["play_draws"]]
    reasons.extend(_differences(left["projection"], right["projection"]))
    reasons.extend(_differences(left["state_fields"], right["state_fields"]))
    if not publications:
        reasons.append("no information publication changed")
    for key, change in publications.items():
        before, after = change["a"], change["b"]
        if before is None or after is None:
            reasons.append(f"{key} changed membership")
        elif before["exposed_to"] == after["exposed_to"]:
            # A changed scale on a still-visible variable is a second treatment.
            reasons.extend(f"{key}.{field}" for field in _differences(before, after))
    if a["policy"]["checkpoint"]["transfer_report_digest"] != b["policy"]["checkpoint"]["transfer_report_digest"]:
        reasons.append("different transfer histories")
    for field in ("seed", "requested_episodes", "requested_budget", "budget_cuts"):
        if a["training"][field] != b["training"][field]:
            reasons.append(f"training.{field}")
    if (
        a["training"]["budget_cuts"] == b["training"]["budget_cuts"]
        and a["training"]["budget_cut_digest"] != b["training"]["budget_cut_digest"]
    ):
        reasons.append("training.budget_cut_digest")
    # Identical requests can select different saves. Early authored stops
    # can legitimately yield unequal numbers of live transitions and updates.
    if a["training"]["lifetime"]["completed_batch_episodes"] != b["training"]["lifetime"]["completed_batch_episodes"]:
        reasons.append("training.lifetime.completed_batch_episodes")
    return reasons


CHANCE_NOTE = (
    "Play can change some random values, named in play_draws. After the two policies part, each meets its own chance, "
    "and mean_a_minus_b includes it."
)


def _inputs_match(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Why the external inputs both sides reached do not agree. Draws that play can change are not among them."""
    left, right = a["comparison_contract"], b["comparison_contract"]
    sources = left["sources"]
    if sources != right["sources"]:
        return ["different external input sources"]
    for report in (a, b):
        order = [(episode, world_id, episode) for episode in range(1, report["episodes"] + 1) for world_id in report["run"]["world_ids"]]
        if [(row["episode"], row["world_id"], row["world_episode_seq"]) for row in report["worlds"]] != order:
            return ["incomplete or unexpected ordered world episodes"]
    if len(a["worlds"]) != len(b["worlds"]):
        return ["different world episode counts"]
    names = {source["site"]: source["name"] or source["site"] for source in sources}
    for x, y in zip(a["worlds"], b["worlds"], strict=True):
        if any(x[key] != y[key] for key in ("episode", "world_id", "world_episode_seq")):
            return ["different ordered world episodes"]
        for row in (x, y):
            expected = [
                (tick, source["site"])
                for tick in range(row["live_transitions"] if sources else 0)
                for source in sources
                if due(source["timing"], episode=row["world_episode_seq"], tick=tick)
            ]
            if [(item["tick"], item["site"]) for item in row["input_digests"]] != expected:
                return [f"incomplete external inputs for {row['world_id']} episode {row['episode']}"]
        # Both lists are complete and in tick order, so the shorter one covers exactly the decisions both trials made.
        for left_item, right_item in zip(x["input_digests"], y["input_digests"], strict=False):
            if left_item != right_item:
                where = f"{x['world_id']} episode {x['episode']} tick {left_item['tick']}"
                return [f"different external inputs ({names[left_item['site']]}) for {where}"]
    return []


def _paired_scores(
    a: dict[str, Any], b: dict[str, Any], name: str, measure: MeasureConfig
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float | None]:
    worlds = []
    keys = ("episode", "world_id", "world_episode_seq")
    fields = ("completion_reason", "terminal_id", "events", "live_transitions", "action_counts", "total_reward")
    paired: dict[int, list[tuple[float, float]]] = {}
    for left, right in zip(a["worlds"], b["worlds"], strict=True):
        x, y = left["measures"][name], right["measures"][name]
        eligible = x is not None and y is not None
        shared = min(len(left["input_digests"]), len(right["input_digests"]))
        if eligible:
            paired.setdefault(left["episode"], []).append((x, y))
        worlds.append(
            {
                **{key: left[key] for key in keys},
                "input_digests": left["input_digests"][:shared],
                "a": {**{key: left[key] for key in fields}, "value": x, "unmatched_inputs": left["input_digests"][shared:]},
                "b": {**{key: right[key] for key in fields}, "value": y, "unmatched_inputs": right["input_digests"][shared:]},
                "eligible": eligible,
                "excluded_sides": [side for side, reading in (("a", x), ("b", y)) if reading is None],
                "a_minus_b": x - y if eligible else None,
            }
        )
    episodes = []
    deltas = []
    for left, right in zip(a["episode_measures"], b["episode_measures"], strict=True):
        if left["episode"] != right["episode"]:
            raise ValueError("Episode scores do not pair")
        samples = paired.get(left["episode"], [])
        difference = None
        if samples:
            # Respect the selected min/mean/max on exactly the common eligible population.
            first = aggregate_samples(measure, [x for x, _ in samples])
            second = aggregate_samples(measure, [y for _, y in samples])
            assert first is not None and second is not None
            difference = first - second
            deltas.append(difference)
        episodes.append(
            {
                "episode": left["episode"],
                "a": left["measures"][name],
                "b": right["measures"][name],
                "eligible": bool(samples),
                "paired_samples": len(samples),
                "a_minus_b": difference,
            }
        )
    return worlds, episodes, statistics.fmean(deltas) if deltas else None


def _compare(a: dict[str, Any], b: dict[str, Any], name: str, treatment: str) -> dict[str, Any]:
    if a["schema"] != EVALUATION_SCHEMA or b["schema"] != EVALUATION_SCHEMA:
        raise ValueError("Comparison requires two current policy evaluations")
    digest = a["policy"]["checkpoint"]["sha256"]
    if digest == b["policy"]["checkpoint"]["sha256"]:
        raise ValueError(
            f"Runs a and b are the same checkpoint (sha256 {digest}, run {a['run']['source_run_id']}, "
            f"training seed {a['seeds']['training']}). Give each side its own run's checkpoint."
        )
    same_run = a["run"]["source_run_id"] == b["run"]["source_run_id"]
    if (
        same_run
        and a["training"]["lifetime"] == b["training"]["lifetime"]
        and a["policy"]["parameter_digest"] == b["policy"]["parameter_digest"]
    ):
        raise ValueError(
            f"Runs a and b publish the same learner at the same training boundary "
            f"(run {a['run']['source_run_id']}, completed episodes {a['training']['lifetime']['completed_batch_episodes']}, "
            f"parameters {a['policy']['parameter_digest']}). Give each side a distinct checkpoint."
        )
    runs = {"a": _run(a, name), "b": _run(b, name)}
    declaration = runs["a"]["measure_declaration"]
    if declaration is None and runs["b"]["measure_declaration"] is None:
        raise ValueError(f"Neither run declares measure {name!r}")
    differences = _differences(a["run"]["family_hashes"], b["run"]["family_hashes"])
    publications = _differences(runs["a"]["publication"], runs["b"]["publication"])
    protocol = runs["a"]["protocol"]
    reasons = _protocol_mismatches(protocol, runs["b"]["protocol"])
    if declaration != runs["b"]["measure_declaration"]:
        reasons.append(f"Different declarations for measure {name!r}")
    if treatment == "information":
        reasons.extend(_information_mismatches(a, b, publications))
    elif treatment == "reward":
        if a["run"]["world_identity"] != b["run"]["world_identity"]:
            reasons.append(f"world_identity differs. Changed families {sorted(differences)}")
    else:
        raise ValueError(f"Unknown comparison treatment {treatment!r}")
    reasons.extend(_inputs_match(a, b))
    worlds: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    difference = None
    if reasons:
        for side, report in (("a", a), ("b", b)):
            runs[side]["worlds"] = report["worlds"]
    else:
        worlds, episodes, difference = _paired_scores(a, b, name, MeasureConfig.model_validate(declaration))
    return {
        "schema": "run-comparison-v5",
        "treatment": treatment,
        "qualification": "Descriptive comparison of two checkpoints. Repeated plays share the same weights.",
        "same_source_run": same_run,
        "distinct_trained_runs": len({run["source_run_id"] for run in runs.values() if run["trained_policies"]}),
        "direction": "a - b",
        "measure": {
            "name": name,
            "declaration": declaration if not reasons else None,
            "unit": runs["a"]["measure_unit"] if declaration == runs["b"]["measure_declaration"] else None,
        },
        "paired": not reasons,
        "mismatches": list(dict.fromkeys(reasons)),
        "protocol": protocol if not reasons else None,
        "family_differences": differences,
        "publication_changes": publications,
        "runs": runs,
        "episodes": episodes,
        "worlds": worlds,
        "paired_input_events": sum(len(row["input_digests"]) for row in worlds),
        "unmatched_input_events": {side: sum(len(row[side]["unmatched_inputs"]) for row in worlds) for side in runs},
        "paired_world_episodes": sum(int(row["eligible"]) for row in worlds),
        "mean_a_minus_b": difference,
        "chance_note": CHANCE_NOTE if not reasons and any(run["play_draws"] for run in runs.values()) else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    for side in ("--a", "--b"):
        parser.add_argument(side, nargs=3, metavar=("PACK", "LEVEL", "CHECKPOINT"), required=True)
    parser.add_argument("--measure", required=True)
    parser.add_argument("--treatment", choices=("reward", "information"), default="reward")
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--practice-stage", help="the declared stage both sides play, required exactly when the levels declare practice")
    parser.add_argument("--curiosity-source-world-ids", nargs="+", help="shared per-world snapshot source mapping, in held-out order")
    args = parser.parse_args(argv)
    overrides = {}
    if args.curiosity_source_world_ids is not None:
        overrides["curiosity_source_world_ids"] = args.curiosity_source_world_ids
    reports = {}
    for side, (pack, level, checkpoint) in (("a", args.a), ("b", args.b)):
        try:
            report = evaluate_policy(
                config=Path(pack),
                level=level,
                checkpoint=Path(checkpoint),
                episodes=args.episodes,
                overrides=overrides,
                practice_stage=args.practice_stage,
            )
        except (CompilationError, ValueError, OSError) as exc:
            parser.error(f"Run {side} ({pack}, {level}, {checkpoint}) failed. {exc}")
        reports[side] = report
    try:
        comparison = _compare(reports["a"], reports["b"], args.measure, args.treatment)
    except ValueError as exc:
        parser.error(str(exc))
    for side, run in comparison["runs"].items():
        for line in run["degraded"]:
            print(f"Run {side}: {line}", file=sys.stderr)
    print(json.dumps(comparison, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
