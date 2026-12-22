"""Tabulate one run of ``train_experiment.py`` and apply the declared decision rule.

Reads the output directory of the experiment and writes, under ``--results``:

    <prefix>__report.md              every table, the pipeline checks and the verdict
    <prefix>__summary.json           the numbers behind the report
    <prefix>__heldout_episodes.csv   one line per arm, seed, setting, world and episode
    <prefix>__pack_diffs.txt         each pack copy against the shipped pack
    <prefix>__<arm>__seed<N>__world_episodes.csv   training, one line per batch episode and world

``<prefix>`` is ``training`` for the declared design and ``smoke`` for the wiring test. The
files carry no absolute path; the script refuses to write one that does.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.learning_check import run as study  # noqa: E402
from scripts.teaching_quality_213 import train_arm, train_experiment, training_behaviour  # noqa: E402

STUDY_JSON = REPO / "docs" / "experiments" / "learning-0.2.1.json"
WAIT_STEPS = 99
LOW = 0.3
MIN_K = 20  # the declared rule: episodes of the recorded world with a SLEEP below 0.3 energy
SETTINGS = ("greedy", "declared")
BANDS = (("wait", 0, 99), ("energy", 100, 180), ("partial", 181, 999), ("cap", 1000, 1000))


def band(steps: int) -> str:
    return next(name for name, low, high in BANDS if low <= steps <= high)


def evaluation_identity(report: dict) -> str:
    """Recompute the evaluator's identity including any greedy epsilon override."""
    from townlet.config.world_roster import canonical_hash

    candidate = report["policy"]["candidate"]
    return canonical_hash(
        {
            "schema": "held-out-evaluation-v4",
            "practice": report["comparison_contract"]["practice"],
            "candidate_rule": candidate and candidate["rule_hash"],
            "randomness": report["randomness"],
            "world_identity": report["run"]["world_identity"],
            "reward_identity": report["reward_identity"],
            "episode_cap": report["episode_cap"],
            "reward_metric": report["reward_metric"],
            "curiosity": report["curiosity"],
            "mode": report["policy"]["mode"],
            "epsilon": report["epsilon"],
            "baseline": report["policy"]["baseline"],
        }
    )


def study_views(pack: Path, level: str, world_identity: str) -> dict[str, str]:
    """Resolve both views from the same prepared pack, including the greedy epsilon override."""
    from townlet.config.resolved_launch import resolve_launch
    from townlet.demo.evaluation_view import resolve_evaluation_view

    compiled = resolve_launch(pack, level_name=level).compiled
    selected = compiled.get_level(level)
    return {
        tag: resolve_evaluation_view(
            selected.evaluation,
            evaluation_hash=selected.evaluation_hash,
            policy_identity=compiled.resume_hash_for_level(level),
            exploration_policy=compiled.exploration_policy_for_level(level),
            time_limit=selected.settings.episode.time_limit,
            overrides={"epsilon": 0.0} if tag == "greedy" else {},
            world_identity=world_identity,
        ).evaluation_identity
        for tag in SETTINGS
    }


def load_long(path: Path, tag: str, episodes: int, short: dict, views: dict[str, str]) -> tuple[list[dict[str, Any]], float, dict]:
    """Bind the full cohort to the stock worker's verified report for this checkpoint and policy."""
    report = json.loads(path.read_text())
    variable = {"worlds", "episode_measures", "episodes", "summary", "behaviour", "observed", "wall_seconds", "evaluation_identity"}
    expected = {key: value for key, value in short.items() if key not in variable}
    if short["view_identity"] != views["declared"]:
        raise ValueError("Study evaluation uses a different view from the prepared pack")
    if tag == "greedy":
        expected.update(epsilon=0.0, overrides={"epsilon": 0.0}, view_identity=views["greedy"])
    if {key: value for key, value in report.items() if key not in variable} != expected or report["episodes"] != episodes:
        raise ValueError(f"{path.name} differs from the requested checkpoint, evaluation or policy")
    if report["evaluation_identity"] != evaluation_identity(report):
        raise ValueError(f"{path.name} has a different evaluation identity")
    seconds = report["wall_seconds"]
    execution = report["behaviour"]["execution"]
    if not math.isfinite(seconds) or seconds <= 0 or execution["versions"] != short["behaviour"]["execution"]["versions"]:
        raise ValueError(f"{path.name} has invalid elapsed time or different worker versions")
    study.seed_metrics(report)  # all world × episode pairs, native measures, action counts and independent diagnostics
    if tag != "greedy":
        n = len(short["worlds"])
        if report["worlds"][:n] != short["worlds"] or report["behaviour"]["rows"][:n] != short["behaviour"]["rows"]:
            raise ValueError(f"{path.name} does not begin with the corresponding study evaluation")
    rows = []
    for world, seen, checked in zip(report["worlds"], report["observed"], report["behaviour"]["rows"], strict=True):
        if (world["episode"], world["world_id"]) != (seen["episode"], seen["world_id"]):
            raise ValueError(f"{path.name} has out-of-order observations")
        energies = seen["energy_at_sleep"]
        interactions = seen["interactions"]
        if (
            any(type(count) is not int or count < 0 for count in interactions.values())
            or sum(interactions.values()) > world["action_counts"].get("INTERACT", 0)
            or interactions.get("SLEEP", 0) != len(energies)
            or any(type(energy) not in (int, float) or not 0 <= energy <= 1 for energy in energies)
            or len(energies) != checked["uses"]
            or sum(energy < 0.2 for energy in energies) != checked["low_uses"]
            or not math.isclose(sum(energies), checked["meter_at_use_sum"], abs_tol=1e-9)
        ):
            raise ValueError(f"{path.name} has inconsistent interactions or SLEEP energies")
        rows.append(
            {
                "episode": world["episode"],
                "world_id": world["world_id"],
                "steps": world["live_transitions"],
                "ended": world["terminal_id"] if world["terminal_id"] is not None else world["completion_reason"],
                "return": world["metric_reward"],
                "actions": world["action_counts"],
                "waits": world["action_counts"].get("WAIT", 0),
                "interactions": seen["interactions"],
                "energy_at_sleep": energies,
                "sleeps": len(energies),
                "sleeps_below_low": sum(energy < LOW for energy in energies),
                "min_energy_at_sleep": min(energies) if energies else None,
            }
        )
    return rows, seconds, execution


def cohort_stats(rows: list[dict[str, Any]], wait: list[dict[str, Any]], cohort: list[int]) -> dict[str, Any]:
    first, last = cohort
    mine = [row for row in rows if first <= row["episode"] <= last]
    base = {(row["episode"], row["world_id"]): row for row in wait if first <= row["episode"] <= last}
    steps = [row["steps"] for row in mine]
    diffs = [row["steps"] - base[row["episode"], row["world_id"]]["steps"] for row in mine]
    return {
        "world_episodes": len(mine),
        "mean_steps": statistics.fmean(steps),
        "median_steps": statistics.median(steps),
        "min_steps": min(steps),
        "max_steps": max(steps),
        "mean_return": statistics.fmean(row["return"] for row in mine),
        "longer_than_wait": sum(value > WAIT_STEPS for value in steps),
        "bands": {name: sum(band(value) == name for value in steps) for name, _, _ in BANDS},
        "vs_wait": [sum(d > 0 for d in diffs), sum(d == 0 for d in diffs), sum(d < 0 for d in diffs)],
        "wait_share": sum(row["waits"] for row in mine) / sum(steps),
        "sleeps": sum(row["sleeps"] for row in mine),
        "sleeps_below_low": sum(row["sleeps_below_low"] for row in mine),
        "ended": {key: sum(row["ended"] == key for row in mine) for key in sorted({row["ended"] for row in mine})},
    }


def training_measures(base: Path, design: dict, label: str, summary: dict) -> tuple[dict, str]:
    """Rebuild the behaviour summary and its CSV together from the finished worker's primary evidence."""
    from townlet.demo.run_identity import read_training_run, training_event_directory
    from townlet.training.load_modes import run_directory

    db = base / "train" / "metrics.db"
    run = read_training_run(db)
    roster = [f"w{i}" for i in range(8)]
    if run.run_id != summary["source_run_id"] or list(run.world_roster.world_ids) != roster or summary["training_world_ids"] != roster:
        raise ValueError("Training run identity or roster disagrees with the receipt or declaration")
    lane = design["recording_lane"]
    root = run_directory(db.parent / "checkpoints", run.run_id)
    folder = run_directory(root / "recordings", run.run_id) / f"lane-{lane}"
    argv = ["--label", label, "--level", train_experiment.LEVEL, "--db", str(db)]
    argv += ["--tensorboard", str(training_event_directory(db, run_id=run.run_id)), "--recordings", str(folder)]
    argv += ["--recorded-lane", str(lane), *train_experiment.LEVEL_FACTS, "--blocks", str(design["behaviour_blocks"])]
    argv += ["--out", str(base)]
    behaviour, rows = training_behaviour.analyse(training_behaviour.parse_args(argv))
    if behaviour["batch_episodes"] != summary["episodes_done"] or behaviour["transitions"] != summary["world_steps"]:
        raise ValueError("Behaviour evidence does not cover the completed training run")
    return behaviour, training_behaviour.world_csv(rows)


def load_run(out: Path, design: dict, arm: str, seed: int, results: dict) -> dict[str, Any]:
    base = out / arm / f"seed{seed}"
    summary = json.loads((base / "train" / "train_summary.json").read_text())
    episodes = design["arms"][arm]["episodes"]
    pack = base / "pack"
    if Path(summary["pack"]) != pack or not pack.is_dir():
        raise ValueError(f"Wrong training pack for {arm} seed {seed}")
    level = train_experiment.LEVEL
    train_arm.build_pack(
        pack, level, seed, design["arms"][arm]["behaviour_decay"], str(design["recording_lane"]), str(design["checkpoint_interval"])
    )
    full = design == train_experiment.DESIGNS["declared"]
    study.verify_training(summary, level, seed, episodes, design["max_world_steps"], full)
    run: dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "batch_episodes": summary["episodes_done"],
        "transitions": summary["world_steps"],
        "optimizer_updates": summary["optimizer_updates"],
        "final_epsilon": summary["training_epsilon"],
        "last_launch_seconds": summary["wall_seconds"],
        "device": summary["execution"]["device"],
        "jobs": summary["execution"]["jobs"],
        "versions": summary["execution"]["versions"],
        "launches": (base / "launches.txt").read_text().split("\n")[:-1],
        "source_run_id": summary["source_run_id"],
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "pack_diff": train_arm.pack_diff(pack),
        "evaluation_devices": {},
        "evaluation_jobs": {},
        "study_eval": {},
        "long_eval_seconds": {},
    }
    short = {}
    for policy in study.POLICIES:
        report = json.loads((base / f"eval_study_{policy}.json").read_text())
        metrics = study.check_report(results, arm, policy, summary, report)
        if Path(report["run"]["config_root"]) != pack or report["evaluation_identity"] != evaluation_identity(report):
            raise ValueError("Study evaluation has the wrong config root or evaluation identity")
        run["study_eval"][policy] = {key: metrics[key] for key in ("episode_length", "return", "wait_rate", "low_steps", "use_rate")}
        execution = report["behaviour"]["execution"]
        run["evaluation_devices"][f"study_{policy}"] = execution["device"]
        run["evaluation_jobs"][f"study_{policy}"] = execution["jobs"]
        short[policy] = report
    views = study_views(pack, level, short["trained"]["run"]["world_identity"])
    long_rows = {}
    for tag, (policy, _) in train_experiment.LONG_EVALS.items():
        rows, seconds, execution = load_long(base / f"eval_long_{tag}.json", tag, design["long_eval_episodes"], short[policy], views)
        long_rows[tag] = rows
        run["long_eval_seconds"][tag] = seconds
        run["evaluation_devices"][f"long_{tag}"] = execution["device"]
        run["evaluation_jobs"][f"long_{tag}"] = execution["jobs"]
    run["long_eval_begins_with_study_eval"] = True  # load_long refuses differing prefixes
    run["rows"] = long_rows
    run["cohorts"] = {
        name: {tag: cohort_stats(long_rows[tag], long_rows["wait"], design[f"{name}_cohort"]) for tag in long_rows}
        for name in ("study", "fresh")
    }
    run["behaviour"], run["world_csv"] = training_measures(base, design, f"{arm}__seed{seed}", summary)
    recorded = run["behaviour"]["recorded_world"][-1]
    run["K"] = recorded[f"episodes_with_sleep_below_{LOW}"]
    return run


def control_check(run: dict[str, Any], reference: dict[str, Any], index: int) -> dict[str, Any]:
    """The two levels of agreement with the study that the declaration names."""
    timing = next(t for t in reference["timings"] if t["arm"] == "L0_5_dual_resource" and t["seed"] == run["seed"] and t["step"] == "train")
    trained = reference["arms"]["L0_5_dual_resource"]["trained"]
    mine = run["study_eval"]["trained"]
    same_run = (run["batch_episodes"], run["transitions"], run["optimizer_updates"]) == (
        timing["episodes"],
        timing["world_steps"],
        timing["optimizer_updates"],
    )
    same_evaluation = all(mine[key] == trained[key]["per_seed"][index] for key in ("episode_length", "return", "wait_rate"))
    close = (
        96 <= mine["episode_length"] <= 104
        and mine["wait_rate"] >= 0.90
        and run["cohorts"]["study"]["greedy"]["median_steps"] <= WAIT_STEPS
        and run["cohorts"]["fresh"]["greedy"]["median_steps"] <= WAIT_STEPS
    )
    return {
        "study": {
            "batch_episodes": timing["episodes"],
            "transitions": timing["world_steps"],
            "optimizer_updates": timing["optimizer_updates"],
            **{key: trained[key]["per_seed"][index] for key in ("episode_length", "return", "wait_rate")},
        },
        "same_run": same_run,
        "same_evaluation": same_evaluation,
        "close_enough": close,
    }


def verdict(runs: dict[str, dict[int, dict]], checks: dict[int, dict], baselines_equal_study: bool, design_name: str) -> dict[str, Any]:
    above = {
        arm: {seed: run["cohorts"]["fresh"]["greedy"]["median_steps"] > WAIT_STEPS for seed, run in by.items()} for arm, by in runs.items()
    }
    disagree = [
        f"{arm} seed {seed}"
        for arm, by in runs.items()
        for seed, run in by.items()
        if (run["cohorts"]["fresh"]["declared"]["median_steps"] > WAIT_STEPS) != above[arm][seed]
    ]
    devices = sorted(
        {device for by in runs.values() for run in by.values() for device in (run["device"], *run["evaluation_devices"].values())}
    )
    result: dict[str, Any] = {
        "above_wait": above,
        "greedy_and_declared_disagree": disagree,
        "K": {seed: run["K"] for seed, run in runs["treatment"].items()},
        "devices": devices,
        "control_valid": None,
        "verdict": None,
    }
    if design_name != "declared":
        result["verdict"] = "none: this is a wiring test, not the declared experiment"
        return result
    if devices != ["cpu"]:
        result["verdict"] = f"none: the declaration names CPU for both arms and these runs record {', '.join(devices)}"
        return result
    valid = baselines_equal_study and not any(above["control"].values()) and all(check["close_enough"] for check in checks.values())
    result["control_valid"] = valid
    treated = sum(above["treatment"].values())
    if not valid:
        result["verdict"] = "none: the control did not reproduce the study"
    elif treated == len(above["treatment"]):
        result["verdict"] = "A: exploration alone changes the outcome"
    elif treated:
        result["verdict"] = "mixed: the treatment seeds disagree"
    elif all(k >= MIN_K for k in result["K"].values()):
        result["verdict"] = "B: the learner meets the paying step and does not keep it"
    else:
        result["verdict"] = "C: the learner does not meet the paying step even with more exploration"
    return result


def fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render(summary: dict[str, Any], runs: dict[str, dict[int, dict]], design: dict) -> str:
    smoke = summary["design"] != "declared"
    lines = ["# Exploration experiment on L0_5: " + ("SMOKE TEST" if smoke else "results"), ""]
    if smoke:
        lines += ["**Wiring test with a tiny budget. Every number below shows that a stage ran. None is a result.**", ""]
    lines += [
        f"Design `{summary['design']}`: seeds {design['seeds']}, {design['max_world_steps']} live transitions per run, "
        f"study cohort sequences {design['study_cohort'][0]} to {design['study_cohort'][1]}, "
        f"fresh cohort sequences {design['fresh_cohort'][0]} to {design['fresh_cohort'][1]}. "
        f"Training and evaluation devices were {', '.join(summary['verdict']['devices'])}.",
        "",
        "## Training runs",
        "",
        "| Arm | Seed | Batch episodes | Transitions | Optimizer updates | Final epsilon | Device | Launches | Seconds, last launch |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for arm, by in runs.items():
        for seed, run in by.items():
            lines.append(
                f"| {arm} | {seed} | {run['batch_episodes']} | {run['transitions']} | {run['optimizer_updates']} | "
                f"{run['final_epsilon']:.4f} | {run['device']} | {len(run['launches'])} | {run['last_launch_seconds']:.0f} |"
            )
    lines += [
        "",
        "A run with more than one launch was interrupted and continued from its last checkpoint.",
        "",
        "## Pipeline checks",
        "",
        "| Check | Result |",
        "| --- | --- |",
        f"| WAIT and the uniform baseline equal the study on the study cohort | {summary['baselines_equal_study']} |",
        f"| Baselines identical across all runs | {summary['baselines_identical_across_runs']} |",
        f"| Long evaluations match the corresponding study prefix | {summary['long_evals_begin_with_study_eval']} |",
        "",
        (
            "The comparisons with the study cannot hold at a smoke budget and cohort. They are printed to show that the code ran."
            if smoke
            else "The declaration needs the first check to be True and every control seed to be close enough."
        ),
        "",
        "The control against the study's L0_5 runs, on the study cohort at the declared exploration:",
        "",
        "| Seed | Batch episodes, here / study | Transitions | Optimizer updates | Mean steps | Return | WAIT share | "
        "Same run | Same evaluation | Close enough |",
        "| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for seed, check in summary["control_checks"].items():
        run = runs["control"][seed]
        mine, ref = run["study_eval"]["trained"], check["study"]
        lines.append(
            f"| {seed} | {run['batch_episodes']} / {ref['batch_episodes']} | {run['transitions']} / {ref['transitions']} | "
            f"{run['optimizer_updates']} / {ref['optimizer_updates']} | {mine['episode_length']:.2f} / {ref['episode_length']:.2f} | "
            f"{mine['return']:.2f} / {ref['return']:.2f} | {mine['wait_rate']:.3f} / {ref['wait_rate']:.3f} | "
            f"{check['same_run']} | {check['same_evaluation']} | {check['close_enough']} |"
        )
    for name in ("fresh", "study"):
        first, last = design[f"{name}_cohort"]
        lines += [
            "",
            f"## Held-out evaluation, {name} cohort (sequences {first} to {last})",
            "",
            "Greedy is exploration off. Declared is the evaluation's declared epsilon of 0.01. W/T/L counts world episodes "
            "longer than, equal to and shorter than WAIT on the same start. Bands: wait 99 or fewer steps, energy 100 to 180, "
            "partial 181 to 999, cap 1,000.",
            "",
            "| Arm | Seed | Setting | World episodes | Mean steps | Median | Min | Max | Mean return | W/T/L vs WAIT | "
            "wait / energy / partial / cap | "
            f"WAIT share | SLEEPs | SLEEPs below {LOW} |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |",
        ]
        for arm, by in runs.items():
            for seed, run in by.items():
                for tag in SETTINGS:
                    s = run["cohorts"][name][tag]
                    lines.append(
                        f"| {arm} | {seed} | {tag} | {s['world_episodes']} | {s['mean_steps']:.2f} | {s['median_steps']:g} | "
                        f"{s['min_steps']} | {s['max_steps']} | {s['mean_return']:.2f} | {'/'.join(map(str, s['vs_wait']))} | "
                        f"{' / '.join(str(s['bands'][b]) for b, _, _ in BANDS)} | {s['wait_share']:.3f} | {s['sleeps']} | "
                        f"{s['sleeps_below_low']} |"
                    )
        some = next(iter(runs["control"].values()))["cohorts"][name]
        for tag in ("wait", "random"):
            s = some[tag]
            lines.append(
                f"| baseline | | {tag} | {s['world_episodes']} | {s['mean_steps']:.2f} | {s['median_steps']:g} | {s['min_steps']} | "
                f"{s['max_steps']} | {s['mean_return']:.2f} | {'/'.join(map(str, s['vs_wait']))} | "
                f"{' / '.join(str(s['bands'][b]) for b, _, _ in BANDS)} | {s['wait_share']:.3f} | {s['sleeps']} | {s['sleeps_below_low']} |"
            )
    lines += [
        "",
        "## Treatment minus control, same seed, fresh cohort",
        "",
        "| Setting | Mean steps, per seed | Mean | Sample SD | Descriptive 95% interval | Mean return, per seed |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for tag in SETTINGS:
        paired = summary["paired"][tag]
        lines.append(
            f"| {tag} | {' / '.join(f'{d:+.2f}' for d in paired['steps'])} | {paired['mean']:+.2f} | {fmt(paired['sd'])} | "
            f"{study.interval_text(paired['interval'])} | {' / '.join(f'{d:+.2f}' for d in paired['return'])} |"
        )
    v = summary["verdict"]
    lines += [
        "",
        "## The declared rule",
        "",
        "A seed is above WAIT if its greedy median on the fresh cohort is more than 99 steps. "
        f"K is the number of training episodes of the recorded world with a SLEEP below {LOW} energy.",
        "",
        "| Arm | Seed | Greedy median, fresh cohort | Above WAIT | Declared-exploration median | K |",
        "| --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for arm, by in runs.items():
        for seed, run in by.items():
            lines.append(
                f"| {arm} | {seed} | {run['cohorts']['fresh']['greedy']['median_steps']:g} | {v['above_wait'][arm][seed]} | "
                f"{run['cohorts']['fresh']['declared']['median_steps']:g} | {run['K']} |"
            )
    lines += [
        "",
        f"Greedy and declared exploration fall on different sides of 99: {', '.join(v['greedy_and_declared_disagree']) or 'no seed'}.",
        "",
        f"Control valid: {v['control_valid']}.",
        "",
        f"**Verdict: {v['verdict']}.**",
        "",
        "## Training-time behaviour",
    ]
    for by in runs.values():
        for run in by.values():
            text = training_behaviour.render(run["behaviour"])
            lines += ["", *(("##" + line if line.startswith("#") else line) for line in text.rstrip("\n").split("\n"))]
    lines += ["", "## Pack copies against the shipped pack", "", "See the `pack_diffs.txt` file beside this report."]
    return "\n".join(lines) + "\n"


def heldout_csv(every: list[dict[str, Any]]) -> str:
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(
        [
            "arm",
            "seed",
            "setting",
            "episode",
            "world",
            "steps",
            "ended",
            "return",
            "action_counts",
            "energy_at_sleep",
            "waits",
            "sleeps",
            "sleeps_below_0.3",
            "min_energy_at_sleep",
        ]
    )
    for run in every:
        for tag in ("greedy", "declared", "wait", "random"):
            if tag in ("wait", "random") and run is not every[0]:
                continue  # the baselines do not depend on the checkpoint
            for row in run["rows"][tag]:
                energy = "" if row["min_energy_at_sleep"] is None else f"{row['min_energy_at_sleep']:.4f}"
                who = ("baseline", "") if tag in ("wait", "random") else (run["arm"], run["seed"])
                writer.writerow(
                    [
                        *who,
                        tag,
                        row["episode"],
                        row["world_id"],
                        row["steps"],
                        row["ended"],
                        row["return"],
                        json.dumps(row["actions"], sort_keys=True, separators=(",", ":")),
                        json.dumps(row["energy_at_sleep"], separators=(",", ":")),
                        row["waits"],
                        row["sleeps"],
                        row["sleeps_below_low"],
                        energy,
                    ]
                )
    return table.getvalue()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="the output directory of train_experiment.py")
    p.add_argument("--results", type=Path, required=True, help="where to write the result files")
    a = p.parse_args()
    out = a.out.resolve()
    experiment = json.loads((out / "experiment.json").read_text())
    design, name = experiment["settings"], experiment["design"]
    study.check_experiment(out, train_experiment.fingerprint(name, experiment["gpus"]))
    prefix = "training" if name == "declared" else "smoke"
    reference = json.loads(STUDY_JSON.read_text())

    study_results = {"eval_episodes": design["study_eval_episodes"], "world_identity": {}, "reward_identity": {}}
    runs = {arm: {seed: load_run(out, design, arm, seed, study_results) for seed in design["seeds"]} for arm in design["arms"]}
    every = [run for by in runs.values() for run in by.values()]
    baseline_rows = [json.dumps({tag: run["rows"][tag] for tag in ("wait", "random")}, sort_keys=True) for run in every]
    if len(set(baseline_rows)) != 1:
        raise ValueError("Held-out baseline trajectories differ between runs")
    study_baselines = reference["arms"]["L0_5_dual_resource"]
    baselines_equal_study = all(
        run["study_eval"][policy][key] == study_baselines[policy][key]["per_seed"][0]
        for run in every
        for policy in ("wait", "random")
        for key in ("episode_length", "return")
    )
    checks = {seed: control_check(run, reference, index) for index, (seed, run) in enumerate(runs["control"].items())}
    paired = {}
    for tag in SETTINGS:
        steps = [
            runs["treatment"][seed]["cohorts"]["fresh"][tag]["mean_steps"] - runs["control"][seed]["cohorts"]["fresh"][tag]["mean_steps"]
            for seed in design["seeds"]
        ]
        returns = [
            runs["treatment"][seed]["cohorts"]["fresh"][tag]["mean_return"] - runs["control"][seed]["cohorts"]["fresh"][tag]["mean_return"]
            for seed in design["seeds"]
        ]
        paired[tag] = {
            "steps": steps,
            "return": returns,
            "mean": statistics.fmean(steps),
            "sd": statistics.stdev(steps) if len(steps) > 1 else None,
            "interval": study.paired_interval(steps),
        }
    summary: dict[str, Any] = {
        "design": name,
        "smoke_test_not_a_result": name != "declared",
        "settings": design,
        "repo_head": experiment["repo_head"],
        "repo_src_or_configs_dirty": experiment["repo_src_or_configs_dirty"],
        "analysis_inputs_sha256": experiment["analysis_inputs_sha256"],
        "baselines_equal_study": baselines_equal_study,
        "baselines_identical_across_runs": len(set(baseline_rows)) == 1,
        "long_evals_begin_with_study_eval": all(run["long_eval_begins_with_study_eval"] for run in every),
        "control_checks": checks,
        "paired": paired,
        "verdict": verdict(runs, checks, baselines_equal_study, name),
        "runs": [{key: value for key, value in run.items() if key not in ("rows", "world_csv", "pack_diff")} for run in every],
    }

    files: dict[str, str] = {
        f"{prefix}__report.md": render(summary, runs, design),
        f"{prefix}__summary.json": json.dumps(summary, indent=1, allow_nan=False) + "\n",
        f"{prefix}__pack_diffs.txt": "".join(f"## {run['arm']} seed {run['seed']}\n{run['pack_diff']}\n" for run in every),
    }
    files[f"{prefix}__heldout_episodes.csv"] = heldout_csv(every)
    for run in every:
        label = f"{run['arm']}__seed{run['seed']}"
        files[f"{prefix}__{label}__world_episodes.csv"] = run["world_csv"]

    a.results.mkdir(parents=True, exist_ok=True)
    for filename, text in files.items():
        if str(out) in text or str(REPO) in text or str(Path.home()) in text:
            raise SystemExit(f"{filename} would carry an absolute path")
    for filename, text in files.items():
        staged = a.results / f".{filename}.tmp"
        staged.write_text(text)
        staged.replace(a.results / filename)
    print(files[f"{prefix}__report.md"], end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
