"""Tabulate the run files of ``run.py`` and check the harness against the 0.2.1 study.

Reads every ``*.json`` under ``--results`` and writes, under ``--out``:
``harness_check.txt``, one ``<level>__<cohort>[__<tag>].md`` per run file and ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
STUDY_JSON = REPO / "docs" / "experiments" / "learning-0.2.1.json"
TIE = 1e-9


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def _table(header: list[str], rows: list[list[Any]]) -> str:
    def cell(value: Any) -> str:
        return f"{value:.2f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


def _wtl(diffs: list[float]) -> str:
    wins = sum(d > TIE for d in diffs)
    losses = sum(d < -TIE for d in diffs)
    return f"{wins}/{len(diffs) - wins - losses}/{losses}"


def _key(record: dict[str, Any]) -> tuple[int, str]:
    return record["episode"], record["world_id"]


def _paired(records: list[dict[str, Any]], base: dict[tuple[int, str], dict[str, Any]], field: str) -> list[float]:
    return [record[field] - base[_key(record)][field] for record in records]


def _moves(counts: dict[str, int]) -> int:
    return sum(count for name, count in counts.items() if name not in ("WAIT", "INTERACT"))


def _summary_rows(run: dict[str, Any]) -> tuple[list[list[Any]], dict[str, Any]]:
    shaping = any(term.startswith("shaping:") for term in run["meta"]["reward_terms"])
    base = {_key(record): record for record in _records(run, "wait")}
    rows, numbers = [], {}
    for block in run["policies"]:
        name, records = block["summary"]["policy"], block["records"]
        steps = [record["steps"] for record in records]
        returns = [record["extrinsic_return"] for record in records]
        ends = Counter(record["terminal_id"] or "cap" for record in records)
        decisions = sum(steps)
        d_steps = _paired(records, base, "steps")
        d_return = _paired(records, base, "extrinsic_return")
        d_discounted = _paired(records, base, "discounted_extrinsic_from_start")
        numbers[name] = {
            "mean_steps": _mean(steps),
            "median_steps": statistics.median(steps),
            "min_steps": min(steps),
            "max_steps": max(steps),
            "mean_extrinsic_return": _mean(returns),
            "ends": dict(ends),
            "wait_share": sum(record["action_counts"].get("WAIT", 0) for record in records) / decisions,
            "steps_vs_wait": {"wtl": _wtl(d_steps), "mean": _mean(d_steps), "median": statistics.median(d_steps)},
            "return_vs_wait": {"wtl": _wtl(d_return), "mean": _mean(d_return), "median": statistics.median(d_return)},
            "mean_discounted_from_start": _mean([record["discounted_extrinsic_from_start"] for record in records]),
            "discounted_vs_wait": {"wtl": _wtl(d_discounted), "mean": _mean(d_discounted), "median": statistics.median(d_discounted)},
            "low_energy_steps": sum(record["low_energy_steps"] for record in records),
            "sleeps": sum(record["interactions"].get("SLEEP", 0) for record in records),
        }
        row = [
            name,
            _mean(steps),
            statistics.median(steps),
            f"{min(steps)}-{max(steps)}",
            ", ".join(f"{key} {count}" for key, count in sorted(ends.items())),
            _mean(returns),
        ]
        if shaping:
            row.append(_mean([record["delivered_return"] - record["extrinsic_return"] for record in records]))
        row += [
            f"{numbers[name]['wait_share']:.3f}",
            _wtl(d_steps),
            _mean(d_steps),
            statistics.median(d_steps),
            _wtl(d_return),
            _mean(d_return),
            statistics.median(d_return),
        ]
        rows.append(row)
    return rows, numbers


def _records(run: dict[str, Any], policy: str) -> list[dict[str, Any]]:
    for block in run["policies"]:
        if block["summary"]["policy"] == policy:
            return block["records"]
    raise SystemExit(f"{run['meta']['level']} {run['meta']['cohort']} has no {policy!r} run")


def _has(run: dict[str, Any], policy: str) -> bool:
    return any(block["summary"]["policy"] == policy for block in run["policies"])


def _per_world(run: dict[str, Any]) -> str:
    worlds = run["meta"]["world_ids"]
    rows = []
    for block in run["policies"]:
        row: list[Any] = [block["summary"]["policy"]]
        for world in worlds:
            mine = [record for record in block["records"] if record["world_id"] == world]
            row += [_mean([record["steps"] for record in mine]), _mean([record["extrinsic_return"] for record in mine])]
        rows.append(row)
    header = ["policy"] + [f"{world} {what}" for world in worlds for what in ("steps", "return")]
    return _table(header, rows)


def _per_episode(run: dict[str, Any], field: str) -> str:
    names = [block["summary"]["policy"] for block in run["policies"]]
    by = {name: {_key(record): record for record in _records(run, name)} for name in names}
    rows = []
    for start in run["starts"]:
        key = (start["episode"], start["world_id"])
        row: list[Any] = [start["episode"], start["world_id"], start["spawn_distance"]["SLEEP"]]
        for name in names:
            value = by[name][key][field]
            ended = by[name][key]["terminal_id"]
            mark = {"energy_lethal_min": "e", "health_lethal_min": "h", None: "c"}[ended] if field == "steps" else ""
            row.append(f"{value}{mark}" if field == "steps" else f"{value:.1f}")
        rows.append(row)
    return _table(["episode", "world", "spawn to SLEEP"] + names, rows)


def _actions(run: dict[str, Any]) -> str:
    rows = []
    for block in run["policies"]:
        records = block["records"]
        decisions = sum(record["steps"] for record in records)
        counts: Counter[str] = Counter()
        legal: Counter[str] = Counter()
        used: Counter[str] = Counter()
        for record in records:
            counts.update(record["action_counts"])
            legal.update(record["legal_counts"])
            used.update(record["interactions"])
        move_names = [name for name in run["meta"]["action_names"] if name not in ("WAIT", "INTERACT")]
        rows.append(
            [
                block["summary"]["policy"],
                decisions,
                counts.get("WAIT", 0),
                _moves(counts),
                counts.get("INTERACT", 0),
                ", ".join(f"{name} {count}" for name, count in sorted(used.items())) or "none",
                sum(record["interact_failed"] for record in records),
                sum(record["moved_steps"] for record in records),
                f"{legal.get('WAIT', 0) / decisions:.3f}",
                f"{sum(legal.get(name, 0) for name in move_names) / (decisions * len(move_names)):.3f}",
                f"{legal.get('INTERACT', 0) / decisions:.3f}",
            ]
        )
    header = [
        "policy",
        "decisions",
        "WAIT",
        "moves",
        "INTERACT",
        "interactions that succeeded",
        "INTERACT with no effect",
        "steps that changed position",
        "WAIT legal",
        "a move legal (mean of 8)",
        "INTERACT legal",
    ]
    return _table(header, rows)


def _effects(run: dict[str, Any], policy: str) -> str:
    block = next(block for block in run["policies"] if block["summary"]["policy"] == policy)
    meters = ("energy", "health", "satiation", "money", "mood", "hygiene")
    rows = [
        [kind, values["count"]] + [f"{values[meter]:+.4f}" for meter in meters]
        for kind, values in block["summary"]["action_effects"].items()
    ]
    return _table(["action", "count"] + [f"mean change in {meter}" for meter in meters], rows)


def _signal(run: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    gamma = run["meta"]["gamma"]
    wait = {_key(record): record for record in _records(run, "wait")}
    per_step = [value for record in wait.values() for value in record["extrinsic_rewards"]]
    numbers: dict[str, Any] = {
        "gamma": gamma,
        "wait_reward_per_step": {
            "mean": _mean(per_step),
            "sd": statistics.pstdev(per_step),
            "min": min(per_step),
            "max": max(per_step),
        },
        "departures": {},
    }
    rows = []
    for block in run["policies"]:
        name, records = block["summary"]["policy"], block["records"]
        if name.startswith(("eps:", "random", "wait")):
            continue
        gaps, firsts, energies, mine, theirs = [], [], [], [], []
        for record in records:
            first = record["first_nonwait_step"]
            if first is None:
                continue
            tail = wait[_key(record)]["extrinsic_rewards"][first:]
            waiting = math.fsum(gamma**k * reward for k, reward in enumerate(tail))
            firsts.append(first)
            energies.append(record["energy_at_first_nonwait"])
            mine.append(record["discounted_extrinsic_from_first_nonwait"])
            theirs.append(waiting)
            gaps.append(record["discounted_extrinsic_from_first_nonwait"] - waiting)
        if not gaps:
            continue
        numbers["departures"][name] = {
            "first_step_mean": _mean(firsts),
            "first_step_min": min(firsts),
            "first_step_max": max(firsts),
            "energy_mean": _mean(energies),
            "policy_return_to_go": _mean(mine),
            "wait_return_to_go": _mean(theirs),
            "gap_mean": _mean(gaps),
            "gap_min": min(gaps),
            "gap_max": max(gaps),
        }
        rows.append(
            [
                name,
                _mean(firsts),
                f"{min(firsts)}-{max(firsts)}",
                _mean(energies),
                _mean(mine),
                _mean(theirs),
                _mean(gaps),
                f"{min(gaps):.2f} to {max(gaps):.2f}",
            ]
        )
    header = [
        "policy",
        "first step that is not WAIT (mean)",
        "range",
        "energy then",
        "discounted return-to-go, policy",
        "discounted return-to-go, WAIT from the same state",
        "gap (mean)",
        "gap range",
    ]
    return _table(header, rows), numbers


def _starts(run: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    starts = run["starts"]
    names = sorted(starts[0]["spawn_distance"])
    rows = []
    for name in names:
        values = [start["spawn_distance"][name] for start in starts]
        rows.append([name, min(values), statistics.median(values), max(values), f"{_mean(values):.2f}"])
    layouts = Counter(json.dumps([start["spawn"], start["layout"]], sort_keys=True) for start in starts)
    numbers = {"starts": len(starts), "distinct_spawn_and_layout": len(layouts)}
    text = _table(["affordance", "min cells from spawn", "median", "max", "mean"], rows)
    return text + f"\n\n{len(starts)} starts, {len(layouts)} distinct spawn and layout combinations.", numbers


def _exploration(run: dict[str, Any]) -> str:
    rows = []
    for block in run["policies"]:
        records = block["records"]
        decisions = sum(record["steps"] for record in records)
        sleeps = sum(record["interactions"].get("SLEEP", 0) for record in records)
        slept = [record for record in records if record["interactions"].get("SLEEP", 0)]
        low = [record for record in slept if record["min_energy_at_sleep"] < 0.3]
        weights = [record["interactions"]["SLEEP"] for record in slept]
        at_sleep = math.fsum(record["mean_energy_at_sleep"] * w for record, w in zip(slept, weights, strict=True)) / max(sum(weights), 1)
        rows.append(
            [
                block["summary"]["policy"],
                len(records),
                _mean([record["steps"] for record in records]),
                max(record["steps"] for record in records),
                sum(record["steps"] > 99 for record in records),
                len(slept),
                len(low),
                f"{1000 * sleeps / decisions:.2f}",
                f"{at_sleep:.2f}" if slept else "n/a",
                f"{sum(record['legal_counts'].get('INTERACT', 0) for record in records) / decisions:.3f}",
                sum(record["action_counts"].get("INTERACT", 0) for record in records),
                sum(record["interact_failed"] for record in records),
                sum(count for record in records for name, count in record["interactions"].items() if name != "SLEEP"),
            ]
        )
    header = [
        "policy",
        "world episodes",
        "mean steps",
        "max steps",
        "episodes longer than 99",
        "episodes with a SLEEP",
        "episodes with a SLEEP below 0.3 energy",
        "SLEEPs per 1,000 decisions",
        "mean energy at SLEEP",
        "INTERACT legal",
        "INTERACT taken",
        "with no effect",
        "on another affordance",
    ]
    return _table(header, rows)


def _episodes_csv(run: dict[str, Any]) -> str:
    """One line per policy, world and episode: the record behind every table."""
    starts = {(start["episode"], start["world_id"]): start for start in run["starts"]}
    used = sorted({name for block in run["policies"] for record in block["records"] for name in record["interactions"]})
    header = ["policy", "episode", "world", "world_episode_seq", "spawn_to_sleep", "steps", "end", "terminal", "extrinsic_return"]
    header += ["shaping_return", "discounted_extrinsic_from_start", "wait", "moves", "interact", "interact_no_effect"]
    header += [f"used_{name}" for name in used] + ["interact_legal_steps", "low_energy_steps", "min_energy", "first_nonwait_step"]
    lines = [",".join(header)]
    for block in run["policies"]:
        for record in block["records"]:
            start = starts[_key(record)]
            counts = record["action_counts"]
            first = record["first_nonwait_step"]
            row = [block["summary"]["policy"], record["episode"], record["world_id"], start["world_episode_seq"]]
            row += [start["spawn_distance"]["SLEEP"], record["steps"], record["end"], record["terminal_id"] or ""]
            row += [f"{record['extrinsic_return']:.6f}", f"{record['delivered_return'] - record['extrinsic_return']:.6f}"]
            row += [f"{record['discounted_extrinsic_from_start']:.6f}", counts.get("WAIT", 0), _moves(counts), counts.get("INTERACT", 0)]
            row += [record["interact_failed"]] + [record["interactions"].get(name, 0) for name in used]
            row += [
                record["legal_counts"].get("INTERACT", 0),
                record["low_energy_steps"],
                record["min_energy"],
                "" if first is None else first,
            ]
            lines.append(",".join(str(value) for value in row))
    return "\n".join(lines) + "\n"


def _harness_check(runs: dict[str, dict[str, Any]], study: dict[str, Any]) -> tuple[str, bool]:
    lines, ok = [], True
    for name, run in sorted(runs.items()):
        meta = run["meta"]
        if meta["cohort"] != "heldout" or name.count("__") != 1:
            continue
        level = meta["level"]
        same = meta["world_identity"] == study["world_identity"][level]
        ok &= same
        lines.append(f"{level}: held-out world identity equals the study's: {same}")
        for policy in ("wait", "random"):
            records = _records(run, policy)
            decisions = sum(record["steps"] for record in records)
            mine = {
                "episode_length": _mean([record["steps"] for record in records]),
                "return": _mean([record["extrinsic_return"] for record in records]),
                "wait_rate": sum(record["action_counts"].get("WAIT", 0) for record in records) / decisions,
                "low_steps": sum(record["low_energy_steps"] for record in records),
            }
            for field, value in mine.items():
                recorded = study["arms"][level][policy][field]["per_seed"][0]
                match = math.isclose(value, recorded, rel_tol=1e-12, abs_tol=1e-12)
                ok &= match
                lines.append(f"  {policy:6s} {field:14s} harness {value!r:22} study {recorded!r:22} match {match}")
        trained = study["arms"][level]["trained"]
        for policy in ("eps:wait:0.01", "eps:sleep_on_bed:0.01"):
            if not _has(run, policy):
                continue
            records = _records(run, policy)
            decisions = sum(record["steps"] for record in records)
            lines.append(f"  stand-in {policy} against the study's trained policies (seeds {study['seeds']}):")
            for field, value in (
                ("episode_length", _mean([record["steps"] for record in records])),
                ("return", _mean([record["extrinsic_return"] for record in records])),
                ("wait_rate", sum(record["action_counts"].get("WAIT", 0) for record in records) / decisions),
                ("low_steps", sum(record["low_energy_steps"] for record in records)),
                ("use_rate", sum(record["interactions"].get("SLEEP", 0) for record in records) / decisions),
            ):
                per_seed = trained[field]["per_seed"]
                equal = [
                    seed for seed, recorded in zip(study["seeds"], per_seed, strict=True) if math.isclose(value, recorded, rel_tol=1e-12)
                ]
                lines.append(f"    {field:14s} stand-in {value!r:22} trained {per_seed} equal for seeds {equal}")
    lines.append(f"all baseline checks passed: {ok}")
    return "\n".join(lines) + "\n", ok


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True, help="directory of run.py output files")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    runs = {path.stem: json.loads(path.read_text()) for path in sorted(a.results.glob("L*__*.json"))}
    if not runs:
        raise SystemExit("No run files found")
    study = json.loads(STUDY_JSON.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    check, ok = _harness_check(runs, study)
    (a.out / "harness_check.txt").write_text(check)
    summary: dict[str, Any] = {}
    for name, run in runs.items():
        meta = run["meta"]
        title = f"# {meta['level']}, {meta['cohort']} cohort" + (f", {name.split('__')[2]}" if name.count("__") == 2 else "")
        parts = [
            title,
            f"Worlds {', '.join(meta['world_ids'])}; seed {meta['seed']}; {meta['episodes']} episodes per world; "
            f"cap {meta['episode_cap']}; grid {meta['grid'][0]}x{meta['grid'][1]}; discount {meta['gamma']}.",
        ]
        if not _has(run, "wait"):
            parts += ["## Exploration around a fixed greedy policy", _exploration(run)]
            (a.out / f"{name}.md").write_text("\n\n".join(parts) + "\n")
            continue
        rows, numbers = _summary_rows(run)
        header = ["policy", "mean steps", "median", "range", "ended by", "mean extrinsic return"]
        if any(term.startswith("shaping:") for term in meta["reward_terms"]):
            header.append("mean shaping return")
        header += [
            "WAIT share",
            "steps vs WAIT W/T/L",
            "mean diff",
            "median diff",
            "return vs WAIT W/T/L",
            "mean diff",
            "median diff",
        ]
        signal_text, signal = _signal(run)
        starts_text, starts = _starts(run)
        primary = meta["primary"]
        parts += [
            "## Policies against WAIT on matched starts",
            _table(header, rows),
            "## Per world",
            _per_world(run),
            "## Steps per world and episode (e: energy terminal, h: health terminal, c: cap)",
            _per_episode(run, "steps"),
            "## Extrinsic return per world and episode",
            _per_episode(run, "extrinsic_return"),
            "## Actions taken and how often each was legal",
            _actions(run),
            f"## What each action changed under `{primary}` (mean change per step, drains included)",
            _effects(run, primary),
            "## What WAIT changed",
            _effects(run, "wait"),
            "## Discounted return at the first departure from WAIT",
            signal_text,
            "## Starts",
            starts_text,
        ]
        (a.out / f"{name}.md").write_text("\n\n".join(parts) + "\n")
        (a.out / f"{name}__episodes.csv").write_text(_episodes_csv(run))
        summary[name] = {"policies": numbers, "signal": signal, "starts": starts}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(check, end="")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
