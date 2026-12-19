"""Tabulate the fits and rollouts of ``clone_fit.py`` and ``clone_rollout.py`` and apply the declared rule.

Reads the teacher summaries under ``--data`` and every ``fit__*.json`` and ``rollout__*.json``
under ``--fits``. Writes, under ``--out``, per level: ``representation__<level>.md``,
``representation__<level>__episodes.csv`` (one line per run, world and episode),
``representation__<level>__agreement.csv`` and ``representation__<level>__loss.csv``; and one
``representation_summary.json``.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clone  # noqa: E402
import harness  # noqa: E402

PASS_SHARE = 0.9  # of the held-out world episodes in which the teacher itself reaches the cap
ENERGY_MARK = 180  # a median at or below this is a fail
HIGH_OVERALL = 0.95
HIGH_PER_TYPE = 0.90
TYPE_FLOOR = 100  # a decision type counts towards "high agreement" from this many states
MONEY_PAIR_SHARE = 0.90
SETS = ("fit", "validation", "heldout")


def _table(header: list[str], rows: list[list[Any]]) -> str:
    def cell(value: Any) -> str:
        if value is None:
            return ""
        return f"{value:.2f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


def _share(cell: dict[str, Any]) -> str:
    return "" if cell["share"] is None else f"{cell['share']:.4f}"


def _key(record: dict[str, Any]) -> tuple[int, str]:
    return record["episode"], record["world_id"]


def _run(item: dict[str, Any]) -> tuple[str, int, int]:
    return item["tag"], item["round"], item["seed"]


def _label(item: dict[str, Any]) -> str:
    return f"`{item['tag']}` r{item['round']} s{item['seed']}"


def _end(record: dict[str, Any]) -> str:
    return {"energy_lethal_min": "e", "health_lethal_min": "h", None: "c"}[record["terminal_id"]]


def _fit_spans(fit: dict[str, Any]) -> list[list[int]]:
    """The fit set's episode spans. The first fits were written when the fit set was one span."""
    recorded = fit["episodes"]["fit"]
    return [recorded] if isinstance(recorded[0], int) else recorded


def is_high(agreement: dict[str, Any]) -> bool:
    types = [cell for cell in agreement["by_type"].values() if cell["states"] >= TYPE_FLOOR]
    return agreement["overall"]["share"] >= HIGH_OVERALL and all(cell["share"] >= HIGH_PER_TYPE for cell in types)


def money_ok(fit: dict[str, Any]) -> bool:
    gated = [fit["agreement"]["heldout"]["by_type"][name] for name in clone.MONEY_GATED]
    pairs = fit["money_pairs"]["all"]
    types_ok = all(cell["share"] >= HIGH_PER_TYPE for cell in gated if cell["states"] >= TYPE_FLOOR)
    return types_ok and pairs["pairs"] > 0 and pairs["both_right"] / pairs["pairs"] >= MONEY_PAIR_SHARE


def closed_loop(rollout: dict[str, Any], teacher: dict[tuple[int, str], dict[str, Any]]) -> dict[str, Any]:
    records = rollout["records"]
    steps = [record["steps"] for record in records]
    teacher_capped = [record for record in records if teacher[_key(record)]["end"] == "cap"]
    capped = sum(record["band"] == "cap" for record in teacher_capped)
    return {
        "world_episodes": len(records),
        "teacher_capped": len(teacher_capped),
        "capped": capped,
        "needed_to_pass": math.ceil(PASS_SHARE * len(teacher_capped)),
        "bands": dict(sorted(Counter(record["band"] for record in records).items())),
        "ends": dict(sorted(Counter(record["terminal_id"] or "cap" for record in records).items())),
        "min_steps": min(steps),
        "median_steps": statistics.median(steps),
        "max_steps": max(steps),
        "mean_steps": math.fsum(steps) / len(steps),
        "mean_extrinsic_return": math.fsum(record["extrinsic_return"] for record in records) / len(records),
        "agreement_on_visited_states": rollout["on_visited_states"]["overall"]["share"],
    }


def verdict(seeds: list[dict[str, Any]]) -> str:
    if all(seed["capped"] >= seed["needed_to_pass"] for seed in seeds):
        return "pass"
    return "partial" if all(seed["median_steps"] > ENERGY_MARK for seed in seeds) else "fail"


def _level_report(
    level: str, data: Path, fits: list[dict[str, Any]], rollouts: list[dict[str, Any]]
) -> tuple[str, dict[str, Any], dict[str, str]]:
    fits = sorted(fits, key=_run)
    rollouts = sorted(rollouts, key=lambda item: (item["cohort"], item["epsilon"], *_run(item)))
    first = fits[0]
    episodes = first["episodes"]
    held = json.loads((data / f"teacher__{level}__heldout__{episodes['heldout'][0]}-{episodes['heldout'][1]}.json").read_text())
    teacher = {_key(record): record for record in held["teacher_records"]}
    wait = {_key(record): record for record in held["wait"]}
    names = first["action_names"]
    parts = [f"# {level}: the declared brain fitted to `{first['teacher']}`", "CPU only. Every number is measured."]
    summary: dict[str, Any] = {"runs": {}, "verdicts": {}}

    # Cohorts and the network.
    def teacher_set(cohort: str, chunks: list[list[int]]) -> list[Any]:
        metas = [json.loads((data / f"teacher__{level}__{cohort}__{first_}-{last}.json").read_text()) for first_, last in chunks]
        records = [record for meta in metas for record in meta["teacher_records"]]
        starts = [clone.starts_key(start) for meta in metas for start in meta["starts"]]
        waits = sorted({record["steps"] for meta in metas for record in meta["wait"]})
        return [
            metas[0]["seed"],
            f"{metas[0]['world_ids'][0]} to {metas[0]['world_ids'][-1]}",
            ", ".join(f"{first_} to {last}" for first_, last in chunks),
            len(starts),
            len(set(starts)),
            sum(meta["states"] for meta in metas),
            f"{sum(record['end'] == 'cap' for record in records)}/{len(starts)}",
            f"{waits[0]} to {waits[-1]}",
        ]

    sets = []
    for chunks in sorted({tuple(map(tuple, _fit_spans(fit))) for fit in fits}):
        users = sorted({f"`{fit['tag']}`" for fit in fits if tuple(map(tuple, _fit_spans(fit))) == chunks})
        sets.append([f"fit, for {', '.join(users)}", *teacher_set("dev", [list(chunk) for chunk in chunks])])
    sets.append(["validation", *teacher_set("dev", [episodes["validation"]])])
    sets.append(["held-out", *teacher_set("heldout", [episodes["heldout"]])])
    header = [
        "Set",
        "Seed",
        "World IDs",
        "Episode sequences",
        "World episodes",
        "Distinct starts",
        "Teacher states",
        "Teacher at cap",
        "WAIT steps",
    ]
    parts += ["## Cohorts", _table(header, sets)]
    shared = sorted({fit["starts_shared_by_fit_and_heldout"] for fit in fits})
    parts.append(f"Starts with the same spawn cell and layout in both a fit set and the held-out set: {', '.join(map(str, shared))}.")
    shapes = ", ".join(f"`{key}` {tuple(value)}" for key, value in first["state_shapes"].items())
    parts += [
        "## The network",
        f"Built by `NetworkFactory.build` from the level's compiled brain declaration: `{json.dumps(first['brain']['encoder'])}`, "
        f"head `{json.dumps(first['brain']['head'])}`. Observation {first['observation_dim']} values, {len(names)} actions, "
        f"{first['parameters']} parameters. State: {shapes}.",
    ]

    # Fits.
    rows = []
    for fit in fits:
        agreement = fit["agreement"]
        rows.append(
            [
                f"`{fit['tag']}`",
                fit["round"],
                fit["seed"],
                fit["labels"],
                ", ".join(f"{steps} at {rate:g}" for steps, rate in fit["phases"]),
                fit["states"]["trained_on"],
                f"{fit['loss_curve'][0]['loss']:.4f}",
                f"{fit['loss_curve'][-1]['loss']:.4f}",
                _share(agreement["trained_labels"]),
                *(_share(agreement[key]["overall"]) for key in SETS),
                *("yes" if is_high(agreement[key]) else "no" for key in SETS),
                fit["fit_seconds"],
            ]
        )
        summary["runs"]["/".join(str(part) for part in _run(fit))] = {
            "labels": fit["labels"],
            "money_factor": fit["money_factor"],
            "phases": fit["phases"],
            "trained_on": fit["states"]["trained_on"],
            "final_loss": fit["loss_curve"][-1]["loss"],
            "agreement": {key: agreement[key]["overall"]["share"] for key in SETS},
            "agreement_by_type_heldout": {name: cell["share"] for name, cell in agreement["heldout"]["by_type"].items()},
            "high_agreement": {key: is_high(agreement[key]) for key in SETS},
            "money_pairs": fit["money_pairs"]["all"],
            "money_criterion": money_ok(fit),
            "money_weights": fit["money_weights"],
            "fit_seconds": fit["fit_seconds"],
        }
    header = ["Run", "Round", "Seed", "Labels", "Steps at learning rate", "States trained on", "First loss", "Last loss"]
    header += [
        "Agreement with the labels trained on",
        "Fit set",
        "Validation",
        "Held-out",
        "High: fit",
        "High: validation",
        "High: held-out",
        "Fit s",
    ]
    parts += [
        "## Fits",
        'Agreement in the last seven columns is with `priority` on states `priority` visited. "High" is the declared convention: '
        f"at least {HIGH_OVERALL} overall and at least {HIGH_PER_TYPE} on every decision type with {TYPE_FLOOR} or more states. "
        "The loss is the mean over 250 steps.",
        _table(header, rows),
    ]
    mask_rule = first["mask_only_rule_on_heldout"]
    wait_share = first["agreement"]["heldout"]["by_action"]["WAIT"]["states"] / first["states"]["heldout"]
    parts.append(
        f"Reference rules on the held-out teacher-visited states: always WAIT agrees on {wait_share:.4f}; the fit set's most common "
        f"label for each legal mask agrees on {mask_rule['share']:.4f}."
    )

    # Agreement by type and by action on held-out teacher-visited states: one row per run.
    for group, title, order in (
        ("by_type", "## Held-out agreement by decision type", list(clone.DECISION_TYPES)),
        ("by_action", "## Held-out agreement by the teacher's action", names),
    ):
        cells = first["agreement"]["heldout"][group]
        shown = [name for name in order if cells[name]["states"]]
        rows = [["States", *(cells[name]["states"] for name in shown), first["states"]["heldout"]]]
        for fit in fits:
            cells = fit["agreement"]["heldout"][group]
            rows.append([_label(fit), *(_share(cells[name]) for name in shown), _share(fit["agreement"]["heldout"]["overall"])])
        parts += [title, _table(["Run", *(f"`{name}`" for name in shown), "all"], rows)]

    # Closed loop.
    rows = []
    loops: dict[tuple[str, int, float], list[dict[str, Any]]] = {}
    for rollout in rollouts:
        if rollout["cohort"] != "heldout":
            continue
        loop = closed_loop(rollout, teacher)
        loops.setdefault((rollout["tag"], rollout["round"], rollout["epsilon"]), []).append(loop)
        rows.append(
            [
                f"`{rollout['tag']}`",
                rollout["round"],
                rollout["seed"],
                f"{rollout['epsilon']:g}",
                f"{loop['capped']}/{loop['teacher_capped']}",
                *(loop["bands"].get(name, 0) for name in ("wait", "energy", "partial", "cap")),
                loop["min_steps"],
                loop["median_steps"],
                loop["max_steps"],
                loop["mean_steps"],
                loop["mean_extrinsic_return"],
                f"{loop['agreement_on_visited_states']:.4f}",
            ]
        )
        key = "/".join(str(part) for part in (*_run(rollout), f"eps{rollout['epsilon']:g}"))
        summary.setdefault("closed_loop", {})[key] = loop
    steps = [record["steps"] for record in held["teacher_records"]]
    returns = [record["extrinsic_return"] for record in held["teacher_records"]]
    wait_steps = [record["steps"] for record in held["wait"]]
    wait_returns = [record["extrinsic_return"] for record in held["wait"]]
    for name, lengths, values in (("`priority` (teacher)", steps, returns), ("`wait`", wait_steps, wait_returns)):
        bands = Counter(clone.band(length, held["episode_cap"]) for length in lengths)
        capped = sum(length >= held["episode_cap"] for length in lengths)
        rows.append([name, "", "", "0", f"{capped}/{len(lengths)}", *(bands.get(key, 0) for key in ("wait", "energy", "partial", "cap"))])
        rows[-1] += [
            min(lengths),
            statistics.median(lengths),
            max(lengths),
            math.fsum(lengths) / len(lengths),
            math.fsum(values) / len(values),
            "",
        ]
    header = [
        "Run",
        "Round",
        "Seed",
        "Epsilon",
        "At cap",
        "Band: wait",
        "energy",
        "partial",
        "cap",
        "Min steps",
        "Median",
        "Max",
        "Mean steps",
    ]
    header += ["Mean extrinsic return", "Agreement with the teacher on the states the network visited"]
    parts += [
        "## Closed loop on the held-out cohort",
        "Bands: `wait` 99 steps or fewer, `energy` 100 to 180, `partial` 181 to 999, `cap` 1,000. "
        f'"At cap" counts the world episodes in which the teacher also reached the cap. A seed passes at {PASS_SHARE:.0%} of them.',
        _table(header, rows),
    ]

    # Verdicts under the declared rule: greedy rollouts, every (run, round) that has all of its seeds.
    rows = []
    for (tag, round_, epsilon), seeds in sorted(loops.items()):
        if epsilon != 0.0:
            continue
        result = verdict(seeds)
        summary["verdicts"][f"{tag}/{round_}"] = {"verdict": result, "seeds": len(seeds)}
        rows.append([f"`{tag}`", round_, len(seeds), ", ".join(f"{seed['capped']}/{seed['teacher_capped']}" for seed in seeds), result])
    parts += ["## The declared rule, per run and round", _table(["Run", "Round", "Seeds", "At cap per seed", "Verdict"], rows)]

    # Per world and episode, greedy: one table per run.
    greedy = [rollout for rollout in rollouts if rollout["cohort"] == "heldout" and rollout["epsilon"] == 0.0]
    parts.append("## Per world and episode, greedy (e: energy terminal, h: health terminal, c: cap)")
    for tag in sorted({rollout["tag"] for rollout in greedy}):
        ours = [rollout for rollout in greedy if rollout["tag"] == tag]
        by_key = [{_key(record): record for record in rollout["records"]} for rollout in ours]
        header = ["Episode", "World", "`wait`", "`priority`", *(f"r{rollout['round']} s{rollout['seed']}" for rollout in ours)]
        rows = []
        for key in sorted(teacher):
            row = [key[0], key[1], f"{wait[key]['steps']}{_end(wait[key])}", f"{teacher[key]['steps']}{_end(teacher[key])}"]
            rows.append(row + [f"{records[key]['steps']}{_end(records[key])}" for records in by_key])
        parts += [f"### `{tag}`: steps", _table(header, rows)]
        rows = []
        for key in sorted(teacher):
            row = [key[0], key[1], wait[key]["extrinsic_return"], teacher[key]["extrinsic_return"]]
            rows.append(row + [records[key]["extrinsic_return"] for records in by_key])
        parts += [f"### `{tag}`: extrinsic return", _table(header, rows)]

    # Money.
    rows = []
    for fit in fits:
        pairs, weights = fit["money_pairs"]["all"], fit["money_weights"]
        gated = [fit["agreement"]["heldout"]["by_type"][name] for name in clone.MONEY_GATED]
        states = sum(cell["states"] for cell in gated)
        rows.append(
            [
                _label(fit),
                f"{fit['money_factor']:g}",
                f"{sum(cell['agree'] for cell in gated) / states:.4f}",
                f"{min(cell['share'] for cell in gated if cell['states'] >= TYPE_FLOOR):.4f}",
                pairs["pairs"],
                pairs["both_right"],
                pairs["same_action_on_both"],
                pairs["only_visited_right"],
                pairs["only_copy_right"],
                pairs["neither_right"],
                "yes" if money_ok(fit) else "no",
                f"{weights['money_column_max']:.3f}",
                f"{weights['other_varying_columns_mean']:.3f}",
                f"{weights['largest_unit_shift_for_one_wage']:.2e}",
            ]
        )
    header = ["Run", "Money input multiplied by", "Agreement on money-gated types", "Lowest money-gated type", "Money pairs", "Both right"]
    header += ["Same action on both", "Only the visited state right", "Only the copy right", "Neither right", "Money criterion met"]
    header += [
        "Largest first-layer weight on money",
        "Mean first-layer weight, other inputs",
        "Largest shift of a first-layer unit for one wage",
    ]
    parts += [
        "## Money",
        "A money pair is a held-out teacher-visited state of a money-gated type and a copy whose money input alone differs, kept "
        "where the teacher's action differs. Weights are absolute values. The last column is the largest first-layer weight on the "
        "money input times the change one wage (22.5) makes to that input.",
        _table(header, rows),
    ]
    by_type = first["money_pairs"]["by_type"]
    rows = [["Pairs", *(by_type[name]["pairs"] for name in clone.MONEY_GATED)]]
    for fit in fits:
        rows.append([_label(fit), *(fit["money_pairs"]["by_type"][name]["both_right"] for name in clone.MONEY_GATED)])
    header = ["Run", *(f"`{name}`" for name in clone.MONEY_GATED)]
    parts += ["Money pairs with both members right, by the type of the visited state:", _table(header, rows)]

    # Where the network first leaves the teacher, greedy.
    rows = []
    for rollout in greedy:
        kinds = Counter(row["teacher_type_at_departure"] or "never" for row in rollout["departures"])
        firsts = [row["first_departure_step"] for row in rollout["departures"] if row["first_departure_step"] is not None]
        rows.append(
            [
                _label(rollout),
                len(rollout["departures"]) - len(firsts),
                min(firsts) if firsts else None,
                statistics.median(firsts) if firsts else None,
                ", ".join(f"{kind} {count}" for kind, count in kinds.most_common()),
            ]
        )
    header = [
        "Run",
        "Episodes with no departure",
        "Earliest first departure (step)",
        "Median",
        "Teacher's decision type at the first departure",
    ]
    parts += ["## Where the network first chose differently from the teacher, greedy, held-out", _table(header, rows)]

    # What the teacher would have done on the states the network visited, greedy, by type.
    shown = [name for name in clone.DECISION_TYPES if any(rollout["on_visited_states"]["by_type"][name]["states"] for rollout in greedy)]
    rows = []
    for rollout in greedy:
        cells = rollout["on_visited_states"]["by_type"]
        rows.append([_label(rollout), *(f"{_share(cells[name])} of {cells[name]['states']}" for name in shown)])
    parts += [
        "## Agreement with the teacher on the states the network visited, greedy, held-out, by the teacher's decision type",
        _table(["Run", *(f"`{name}`" for name in shown)], rows),
    ]

    # Rollouts on the correction cohort.
    rows = []
    for rollout in rollouts:
        if rollout["cohort"] != "dev":
            continue
        lengths = [record["steps"] for record in rollout["records"]]
        capped = sum(record["band"] == "cap" for record in rollout["records"])
        visited = rollout["on_visited_states"]["overall"]
        rows.append(
            [_label(rollout), f"{capped}/{len(lengths)}", min(lengths), statistics.median(lengths), max(lengths), visited["states"]]
        )
        rows[-1].append(_share(visited))
    if rows:
        header = ["Run", "At cap", "Min steps", "Median", "Max", "States visited and labelled", "Agreement with the teacher on them"]
        parts += ["## Rollouts on the correction cohort (training roster)", _table(header, rows)]

    # Files.
    columns = "run,round,seed,epsilon,cohort,episode,world,steps,band,end,terminal,extrinsic_return,wait_steps,wait_return"
    columns += ",teacher_steps,teacher_return,decisions,agree_with_teacher,first_departure_step,teacher_type_at_departure"
    lines = [columns + ",teacher_action_at_departure,network_action_at_departure"]
    for rollout in rollouts:
        departures = {_key(row): row for row in rollout["departures"]}
        for record in rollout["records"]:
            key = _key(record)
            left = departures[key]
            ours = rollout["cohort"] == "heldout"
            values = [rollout["tag"], rollout["round"], rollout["seed"], f"{rollout['epsilon']:g}", rollout["cohort"], key[0], key[1]]
            values += [record["steps"], record["band"], record["end"], record["terminal_id"] or "", f"{record['extrinsic_return']:.6f}"]
            values += [wait[key]["steps"], f"{wait[key]['extrinsic_return']:.6f}"] if ours else ["", ""]
            values += [teacher[key]["steps"], f"{teacher[key]['extrinsic_return']:.6f}"] if ours else ["", ""]
            values += [left["decisions"], left["agree"]]
            values += ["" if left[name] is None else left[name] for name in ("first_departure_step", "teacher_type_at_departure")]
            values += [left["teacher_action_at_departure"] or "", left["network_action_at_departure"] or ""]
            lines.append(",".join(str(value) for value in values))
    files = {f"representation__{level}__episodes.csv": "\n".join(lines) + "\n"}
    lines = ["run,round,seed,set,group,name,states,agree,share"]
    for fit in fits:
        for key in SETS:
            agreement = fit["agreement"][key]
            cells = [("overall", "all", agreement["overall"])]
            cells += [("action", name, cell) for name, cell in agreement["by_action"].items()]
            cells += [("type", name, cell) for name, cell in agreement["by_type"].items()]
            for group, name, cell in cells:
                share = "" if cell["share"] is None else f"{cell['share']:.6f}"
                lines.append(f"{fit['tag']},{fit['round']},{fit['seed']},{key},{group},{name},{cell['states']},{cell['agree']},{share}")
    files[f"representation__{level}__agreement.csv"] = "\n".join(lines) + "\n"
    lines = ["run,round,seed,step,learning_rate,loss,batch_agreement"]
    for fit in fits:
        for point in fit["loss_curve"]:
            lines.append(
                f"{fit['tag']},{fit['round']},{fit['seed']},{point['step']},{point['learning_rate']:g},{point['loss']:.6f},{point['batch_agreement']:.6f}"
            )
    files[f"representation__{level}__loss.csv"] = "\n".join(lines) + "\n"
    files[f"representation__{level}.md"] = "\n\n".join(parts) + "\n"
    summary["seconds"] = {
        "fits": round(math.fsum(fit["seconds"] for fit in fits), 1),
        "rollouts": round(math.fsum(rollout["seconds"] for rollout in rollouts), 1),
    }
    return level, summary, files


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="where clone_data.py wrote")
    p.add_argument("--fits", type=Path, required=True, help="where clone_fit.py and clone_rollout.py wrote")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fits = [json.loads(path.read_text()) for path in sorted(a.fits.glob("fit__*.json"))]
    rollouts = [json.loads(path.read_text()) for path in sorted(a.fits.glob("rollout__*.json"))]
    summary = {}
    for level in harness.LEVELS:
        ours = [fit for fit in fits if fit["level"] == level]
        if not ours:
            continue
        name, numbers, files = _level_report(level, a.data, ours, [rollout for rollout in rollouts if rollout["level"] == level])
        summary[name] = numbers
        for file_name, text in files.items():
            (a.out / file_name).write_text(text)
        print(f"{level}: " + ", ".join(f"{key} {value['verdict']}" for key, value in numbers["verdicts"].items()))
    lines = ["CPU only, one torch thread per process. Up to four processes ran at once on a 4-core machine that another job kept busy", ""]
    lines[0] += " for part of the time, so the seconds are wall time under load."
    total = 0.0
    for path in sorted(a.data.glob("teacher__*.json")):
        meta = json.loads(path.read_text())
        total += meta["seconds"]
        lines.append(f"{path.stem}: {meta['states']} states in {meta['seconds']} s (WAIT and the teacher)")
    for fit in fits:
        total += fit["seconds"]
        steps = sum(count for count, _ in fit["phases"])
        name = f"fit {fit['level']} {fit['tag']} seed {fit['seed']} round {fit['round']}"
        lines.append(
            f"{name}: {steps} steps on {fit['states']['trained_on']} states in {fit['fit_seconds']} s, {fit['seconds']} s with measures"
        )
    for rollout in rollouts:
        total += rollout["seconds"]
        name = f"rollout {rollout['level']} {rollout['tag']} seed {rollout['seed']} round {rollout['round']} {rollout['cohort']}"
        lines.append(f"{name} epsilon {rollout['epsilon']:g}: {len(rollout['records'])} world episodes in {rollout['seconds']} s")
    lines += ["", f"sum over all processes: {total:.0f} s"]
    (a.out / "representation_timings.txt").write_text("\n".join(lines) + "\n")
    (a.out / "representation_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
