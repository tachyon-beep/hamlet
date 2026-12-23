#!/usr/bin/env python3
"""Compare two policies on one declared measure in the same held-out worlds.

    compare_runs.py --a PACK LEVEL CHECKPOINT --a-policy POLICY --b PACK LEVEL CHECKPOINT --b-policy POLICY
                    --measure NAME --episodes N

POLICY is ``latest`` for the learner that the run resumes, ``candidate`` for the model that its training
results selected, or ``baseline:NAME`` for an entry of the level's ``evaluation.baselines``. Both sides can
use one checkpoint. Neither option has a default, because the choice decides what the result means.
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

from townlet.supported_system import SUPPORTED, UNSUPPORTED_SYSTEM  # noqa: E402

if not SUPPORTED:
    sys.exit(UNSUPPORTED_SYSTEM)

from townlet.config.measures_config import MeasureConfig  # noqa: E402
from townlet.demo.policy_evaluation import EVALUATION_SCHEMA, evaluate_policy  # noqa: E402
from townlet.demo.trial_inputs import due  # noqa: E402
from townlet.measures import aggregate_samples  # noqa: E402
from townlet.universe.errors import CompilationError  # noqa: E402


def _choice(report: dict[str, Any]) -> str:
    """The policy that played, spelled as the command takes it."""
    policy = report["policy"]
    if policy["baseline"] is not None:
        return f"baseline:{policy['baseline']['name']}"
    return "latest" if policy["candidate"] is None else "candidate"


def _policy_identity(report: dict[str, Any]) -> dict[str, Any]:
    """What plays, whichever file it came from. Equal parameters are one policy only under one contract."""
    policy = report["policy"]
    if policy["baseline"] is not None:
        return {"rule": {key: value for key, value in policy["baseline"].items() if key != "name"}}
    return {"parameters": policy["parameter_digest"], **report["comparison_contract"]["policy_contract"]}


def _selection(report: dict[str, Any]) -> dict[str, Any]:
    """How this side turns a decision into an action, and which draws that takes."""
    return {
        "policy_mode": report["policy"]["mode"],
        "epsilon": report["epsilon"],
        **{name: report["randomness"][name] for name in ("selection_domain", "dropout_domain", "dropout_seed")},
    }


def _work(report: dict[str, Any]) -> dict[str, int] | None:
    """The training behind the policy that played. A candidate stops at the batch that earned its score."""
    policy = report["policy"]
    if policy["baseline"] is not None:
        return None
    if policy["candidate"] is not None:
        # Batches are numbered from zero.
        return {"batch_episodes": policy["candidate"]["batch_episode"] + 1, "optimizer_updates": policy["candidate"]["optimizer_updates"]}
    lifetime = report["training"]["lifetime"]
    return {"batch_episodes": lifetime["completed_batch_episodes"], "optimizer_updates": lifetime["optimizer_updates"]}


def _protocol(report: dict[str, Any], *, networks: bool) -> dict[str, Any]:
    """The inputs both sides share. Two networks must also choose alike. A baseline has its own way to choose."""
    if networks:
        selection = {"policy_mode": report["policy"]["mode"], "epsilon": report["epsilon"], "randomness": report["randomness"]}
    else:
        selection = {"randomness": {name: report["randomness"][name] for name in ("simulation_seed", "command_domain")}}
    # evaluation_identity includes the reward design, a deliberate difference between runs.
    # world_identity includes the physical declarations and terminals, excluding the time cap.
    return {
        "world_ids": report["run"]["world_ids"],
        "evaluation_seed": report["seeds"]["evaluation"],
        "episodes": report["episodes"],
        "episode_cap": report["episode_cap"],
        **selection,
        "reward_metric": report["reward_metric"],
        "evaluation_hash": report["evaluation_hash"],
        "evaluation_worlds_hash": report["evaluation_worlds_hash"],
        "view_identity": report["view_identity"],
        "vfs_domain": report["comparison_contract"]["vfs_domain"],
        "expression_semantics": report["comparison_contract"]["expression_semantics"],
        "level": report["comparison_contract"]["level"],
        "vision": report["comparison_contract"]["vision"],
        "practice": report["comparison_contract"]["practice"],
        **{f"execution_limits.{name}": value for name, value in report["comparison_contract"]["execution_limits"].items()},
    }


def _task(practice: dict[str, Any] | None) -> str:
    if practice is None:
        return "a level without a practice plan"
    return f"stage {practice['stage']!r} with {json.dumps(practice['settings'], sort_keys=True)}"


def _protocol_mismatches(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Each differing field by name. Different stages are different tasks, so that refusal says what each side played."""
    reasons = [name for name in _differences(a, b) if name != "practice"]
    if a["practice"] != b["practice"]:
        reasons.append(f"practice differs, so the tasks differ. Run a played {_task(a['practice'])}. Run b played {_task(b['practice'])}")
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


def _run(report: dict[str, Any], name: str, *, networks: bool) -> dict[str, Any]:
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
    work = _work(report)
    trained = work is not None and work["optimizer_updates"] > 0
    return {
        "played": _choice(report),
        "work": work,
        "selection": _selection(report),
        **{key: report["run"][key] for key in ("source_run_id", "config_root", "level", "training_world_ids", "world_identity")},
        "training_seed": report["seeds"]["training"],
        "evaluation_seed": report["seeds"]["evaluation"],
        "evaluation_repeats": report["episodes"],
        "trained_policies": int(trained),
        "zero_updates": None if work is None else not trained,
        **{key: report[key] for key in ("policy", "degraded", "curiosity", "evaluation_identity", "reward_identity")},
        # A baseline only borrows the save. Its training belongs to a policy that did not play.
        "training": None if work is None else report["training"],
        "measures_hash": report.get("measures_hash"),
        "measure_declaration": declaration,
        "measure_unit": _measure_unit(declaration),
        "protocol": _protocol(report, networks=networks),
        "policy_contract": report["comparison_contract"]["policy_contract"],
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
    baselines = [side for side, report in (("a", a), ("b", b)) if report["policy"]["baseline"] is not None]
    if baselines:
        reasons.extend(f"run {side} plays a baseline, which reads nothing that the packs publish" for side in baselines)
        return reasons
    first, second = a["policy"]["candidate"], b["policy"]["candidate"]
    if (first is None) != (second is None):
        reasons.append(f"run a plays {_choice(a)} and run b plays {_choice(b)}")
    elif first is not None:
        # A save's later work does not show in its candidate, so the two choices must agree as well.
        reasons.extend(f"policy.candidate.{field}" for field in ("batch_episode", "rule_hash") if first[field] != second[field])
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
SELECTION_NOTE = "The two sides choose actions in different ways. Read selection in runs.a and runs.b."
HISTORY_NOTE = "Both policies come from one training run, so they share its history. This is not evidence from two trained runs."


def _refuse_one_policy(a: dict[str, Any], b: dict[str, Any]) -> None:
    identity = _policy_identity(a)
    if identity != _policy_identity(b):
        return
    if "rule" in identity:
        same = f"Both follow the rule {json.dumps(identity['rule'], sort_keys=True)}."
    else:
        same = f"Both hold parameters {identity['parameters']} under one observation and action contract."
    sides = " ".join(
        f"Run {side} plays {_choice(report)} with checkpoint {report['policy']['checkpoint']['path']} "
        f"(run {report['run']['source_run_id']}, training seed {report['seeds']['training']})."
        for side, report in (("a", a), ("b", b))
    )
    raise ValueError(f"Runs a and b play the same policy. {same} {sides} Give each side a different policy.")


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
    _refuse_one_policy(a, b)
    networks = a["policy"]["baseline"] is None and b["policy"]["baseline"] is None
    # A baseline learned nothing from the run whose save it plays with.
    same_run = networks and a["run"]["source_run_id"] == b["run"]["source_run_id"]
    runs = {"a": _run(a, name, networks=networks), "b": _run(b, name, networks=networks)}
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
        "schema": "run-comparison-v6",
        "treatment": treatment,
        "qualification": "Descriptive comparison of two policies. Repeated plays of one side are the same policy.",
        "same_source_run": same_run,
        "history_note": HISTORY_NOTE if same_run else None,
        "selection_note": SELECTION_NOTE if runs["a"]["selection"] != runs["b"]["selection"] else None,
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


def _policy(text: str) -> dict[str, Any]:
    """The matching ``evaluate_policy`` arguments."""
    kind, _, name = text.partition(":")
    if text == "latest":
        return {"candidate": False, "baseline": None}
    if text == "candidate":
        return {"candidate": True, "baseline": None}
    if kind == "baseline" and name:
        return {"candidate": False, "baseline": name}
    raise argparse.ArgumentTypeError(f"{text!r} is not latest, candidate or baseline:NAME")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    for side in ("--a", "--b"):
        parser.add_argument(side, nargs=3, metavar=("PACK", "LEVEL", "CHECKPOINT"), required=True)
        parser.add_argument(
            f"{side}-policy", type=_policy, metavar="POLICY", required=True, help="what this side plays: latest, candidate or baseline:NAME"
        )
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
    for side, (pack, level, checkpoint), played in (("a", args.a, args.a_policy), ("b", args.b, args.b_policy)):
        try:
            report = evaluate_policy(
                config=Path(pack),
                level=level,
                checkpoint=Path(checkpoint),
                episodes=args.episodes,
                overrides=overrides,
                practice_stage=args.practice_stage,
                **played,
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
