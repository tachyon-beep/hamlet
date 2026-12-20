"""Count, from what a training run already wrote, how often the agent slept and at what energy.

Read-only. It needs no checkpoint and trains nothing, so it also runs on the learning study's
existing runs. Three sources, each used when present:

``--db``            the run's ``metrics.db``. Per batch episode: epsilon at entry and the live
                    transitions. Per world: steps, how the episode ended, extrinsic return.
``--tensorboard``   the run's event directory. Per world and batch episode: successful
                    interactions per affordance, WAIT actions and the final energy.
``--recordings``    one world's recorded episodes, when the run declared a recording. Per
                    step: position, meters, action, legal mask and Q-values.

No source records the energy at which a SLEEP happened for every world. With the event
files, the script bounds it from the episode's energy budget (see ``sleep_energy_bound``).
With a recording it is exact for the recorded world, and the bound is checked against it.
Position is recorded only in a recording, so without one "reached the bed" is counted as a
successful SLEEP: the agent stood on the bed and chose INTERACT.

Writes ``<label>__behaviour.json``, ``<label>__behaviour.md`` and
``<label>__world_episodes.csv`` under ``--out``. No path is written into any of them.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

OWNED_BATCH = "townlet.owned-batch:"
LANE_FIELDS = ("world_id", "agent_id", "lane_index", "live_transitions", "completion_reason", "terminal_id", "extrinsic_reward")


def read_database(db: Path, bed: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """One entry per committed batch episode, in order, with its worlds, and what the visits table holds.

    ``affordance_visits`` holds, for the world of lane 0 only, each pair of consecutive
    successful interactions. An episode with a single interaction leaves no row there, so
    it undercounts. It is the fallback when the event files are gone.
    """
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        pairs = con.execute("SELECT episode_id, from_affordance, to_affordance FROM affordance_visits").fetchall()
        episodes = con.execute("SELECT episode_id, epsilon, live_agent_transitions FROM episodes ORDER BY episode_id").fetchall()
        owned = dict(con.execute("SELECT key, value FROM system_state WHERE substr(key, 1, ?) = ?", (len(OWNED_BATCH), OWNED_BATCH)))
    batches = []
    for index, (episode_id, epsilon, transitions) in enumerate(episodes):
        payload = owned.get(f"{OWNED_BATCH}{episode_id}")
        if episode_id != index or payload is None:
            raise SystemExit(f"Batch episode {index} is missing from the database or has no owned-batch record")
        lanes = json.loads(payload)["lanes"]
        for lane in lanes:
            absent = [field for field in LANE_FIELDS if field not in lane]
            if absent:
                raise SystemExit(f"Batch episode {index}: a world record lacks {absent}; this database has another schema")
        if sum(lane["live_transitions"] for lane in lanes) != transitions:
            raise SystemExit(f"Batch episode {index}: world steps do not add up to its live transitions")
        batches.append({"batch_episode": index, "epsilon": epsilon, "transitions": transitions, "lanes": lanes})
    if not batches:
        raise SystemExit("The database holds no committed batch episode")
    lane0 = {
        "episodes_with_two_or_more_interactions": len({episode for episode, _, _ in pairs}),
        "of_them_with_the_bed": len({episode for episode, first, second in pairs if bed in (first, second)}),
    }
    return batches, lane0


def event_directory(path: Path) -> Path:
    """The directory that holds the event files: ``path`` itself or its only ``run-*`` child."""
    if any(path.glob("events.out.tfevents.*")):
        return path
    children = [child for child in path.iterdir() if child.is_dir() and any(child.glob("events.out.tfevents.*"))]
    if len(children) != 1:
        raise SystemExit(f"Expected event files in {path.name} or in exactly one folder below it, found {len(children)} folders")
    return children[0]


def read_events(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Per agent and batch episode: successful interactions, WAIT actions and the final energy.

    A resumed run can hold an episode twice. The later event wins.
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(event_directory(path)), size_guidance={"scalars": 0})
    accumulator.Reload()
    rows: dict[tuple[str, int], dict[str, Any]] = defaultdict(lambda: {"interactions": {}, "waits": 0, "final_energy": None})
    for tag in accumulator.Tags()["scalars"]:
        agent, _, rest = tag.partition("/")
        family, _, name = rest.partition("/")
        if family not in ("Affordances", "CustomActions", "State") or (family, name) in (("State", ""),):
            continue
        if (family == "CustomActions" and name != "WAIT") or (family == "State" and name != "energy"):
            continue
        for event in sorted(accumulator.Scalars(tag), key=lambda item: item.wall_time):
            if family == "State":
                episode, steps = divmod(event.step, 10000)
                rows[agent, episode]["final_energy"] = (steps, event.value)
            elif family == "Affordances":
                rows[agent, event.step]["interactions"][name] = int(event.value)
            else:
                rows[agent, event.step]["waits"] = int(event.value)
    return rows


def sleep_energy_bound(
    *, steps: int, waits: int, interactions: int, sleeps: int, final_energy: float, died_of_energy: bool, costs: argparse.Namespace
) -> float | None:
    """An upper bound on the energy before at least one SLEEP of this world episode.

    Charge all non-SLEEP costs, leaving the *net* change across INTERACT and SLEEP.
    The engine floors the interaction cost at zero before applying the restoration.
    Even near zero, the net increase is at most sleep_gain, and the energy immediately
    afterwards is at most one. At least one SLEEP contributes the mean net increase or
    more. Allow for final-step overdraw on an energy death and float32 rounding.
    """
    if sleeps == 0:
        return None
    final = final_energy - (costs.max_last_step_loss if died_of_energy else 0.0)
    restored = final - costs.initial_energy + costs.step_drain * steps
    restored += costs.move_cost * (steps - waits - interactions) + costs.interact_cost * (interactions - sleeps)
    mean_gain = (restored - steps * 2e-7) / sleeps
    if mean_gain > costs.sleep_gain:
        raise SystemExit(f"A world episode needs {mean_gain:.3f} energy per SLEEP, above the declared {costs.sleep_gain}: check the costs")
    return 1.0 - mean_gain


def world_rows(batches: list[dict[str, Any]], events: dict | None, bed: str, costs: argparse.Namespace) -> list[dict[str, Any]]:
    rows = []
    done = 0
    total = sum(batch["transitions"] for batch in batches)
    for batch in batches:
        for lane in batch["lanes"]:
            row = {
                "batch_episode": batch["batch_episode"],
                "transitions_before": done,
                "run_transitions": total,
                "epsilon": batch["epsilon"],
                "world_id": lane["world_id"],
                "lane": lane["lane_index"],
                "steps": lane["live_transitions"],
                "ended": lane["terminal_id"] if lane["terminal_id"] is not None else lane["completion_reason"],
                "terminal": lane["terminal_id"] is not None,
                "extrinsic_return": lane["extrinsic_reward"],
                "sleeps": None,
                "other_interactions": None,
                "waits": None,
                "final_energy": None,
                "sleep_energy_at_most": None,
            }
            if events is not None and lane["live_transitions"] > 0:
                seen = events.get((lane["agent_id"], batch["batch_episode"]))
                if seen is None or seen["final_energy"] is None or seen["final_energy"][0] != lane["live_transitions"]:
                    raise SystemExit(
                        f"Batch episode {batch['batch_episode']}, {lane['world_id']}: the event files disagree with the database"
                    )
                interactions = sum(seen["interactions"].values())
                row["sleeps"] = seen["interactions"].get(bed, 0)
                row["other_interactions"] = interactions - row["sleeps"]
                row["waits"] = seen["waits"]
                row["final_energy"] = seen["final_energy"][1]
                if interactions + row["waits"] > row["steps"]:
                    raise SystemExit(f"Batch episode {batch['batch_episode']}, {lane['world_id']}: more actions counted than steps")
                row["sleep_energy_at_most"] = sleep_energy_bound(
                    steps=row["steps"],
                    waits=row["waits"],
                    interactions=interactions,
                    sleeps=row["sleeps"],
                    final_energy=row["final_energy"],
                    died_of_energy=lane["terminal_id"] == costs.energy_terminal,
                    costs=costs,
                )
            rows.append(row)
        done += batch["transitions"]
    return rows


def indexed_recordings(db: Path, run_id: str, lane: int, folder: Path):
    """Validate the run-scoped index once and verify each published file before counting."""
    from townlet.demo.database import read_scoped_recordings
    from townlet.recording.data_structures import validate_recording_episode
    from townlet.recording.replay import ReplayManager
    from townlet.training.load_modes import run_directory

    root = run_directory(db.resolve().parent / "checkpoints", run_id)
    if folder.resolve() != run_directory(root / "recordings", run_id) / f"lane-{lane}":
        raise ValueError("Wrong recording folder for this training run and lane")
    # Reading the training receipt can leave an empty WAL on metrics alone. Make
    # transactionally consistent copies of both stopped databases, including any
    # committed WAL pages. The stock reader then validates their family binding.
    with TemporaryDirectory() as directory:
        for source in (db, db.with_name(db.name + ".recordings.sqlite3")):
            with (
                closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as src,
                closing(sqlite3.connect(Path(directory) / source.name)) as dest,
            ):
                src.backup(dest)
        entries = read_scoped_recordings(Path(directory) / db.name, run_id=run_id, lane=lane)
    paths = {root / entry["file_path"] for entry in entries}
    if not entries or len(paths) != len(entries) or paths != set(folder.resolve().glob("episode_*.msgpack*")):
        raise ValueError("Missing, extra or duplicate recording for this training run and lane")
    replay = ReplayManager(db, root, run_id=run_id, lane=lane)
    for entry in entries:
        # ReplayManager.read_episode would load and verify the entire index again for every episode.
        data = replay._read_payload(entry)
        validate_recording_episode(data, expected_episode_id=entry["episode_id"])
        if data["metadata"] != json.loads(entry["metadata_json"]) or len(data["steps"]) != entry["frame_count"]:
            raise ValueError("Recording content differs from its published metadata")
        yield data


def read_recordings(
    folder: Path, level: str, bed: str, thresholds: list[float], *, db: Path, run_id: str, lane: int
) -> list[dict[str, Any]]:
    """Exact per-episode counts for the recorded world. Needs the repository's own packages."""
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.teaching_quality_213 import harness

    world = harness.build_world(level, "dev")
    names, deltas = world.static.action_names, world.static.deltas
    interact = names.index("INTERACT")
    wait = names.index("WAIT")
    world.env.begin_viewer_episode()
    initial_energy = float(world.env.vfs_registry.get("energy", reader="engine")[0])
    episodes = []
    for data in indexed_recordings(db, run_id, lane, folder):
        meta, steps = data["metadata"], data["steps"]
        energy_at = meta["state_names"].index("energy")
        spot = tuple(meta["affordance_layout"][bed])
        first = steps[0]
        position = tuple(int(p) - d for p, d in zip(first["position"], deltas[first["action"]], strict=True))
        energy = initial_energy
        mask: list[bool] | None = None
        row: dict[str, Any] = {
            "batch_episode": meta["episode_id"],
            "epsilon": meta["epsilon"],
            "steps": len(steps),
            "on_bed": 0,
            "sleeps": 0,
            "sleep_energies": [],
            "greedy": defaultdict(int),
        }
        for step in steps:
            on_bed = position == spot
            row["on_bed"] += int(on_bed)
            if on_bed and step["action"] == interact:
                row["sleeps"] += 1
                row["sleep_energies"].append(energy)
            if mask is not None and step["q_values"] is not None:
                q = torch.tensor(step["q_values"]).masked_fill(~torch.tensor(mask), -math.inf)
                best = int(q.argmax())
                if on_bed:
                    key = "bed_low" if energy < thresholds[0] else "bed_high"
                    row["greedy"][key] += 1
                    row["greedy"][f"{key}_interact"] += int(best == interact)
                else:
                    here = max(abs(a - b) for a, b in zip(position, spot, strict=True))
                    there = max(abs(a + d - b) for a, d, b in zip(position, deltas[best], spot, strict=True))
                    row["greedy"]["off_bed"] += 1
                    row["greedy"]["off_bed_wait"] += int(best == wait)
                    row["greedy"]["off_bed_nearer"] += int(there < here)
            position = tuple(int(p) for p in step["position"])
            energy = float(step["state"][energy_at])
            mask = list(step["action_masks"])
        if row["sleeps"] != meta["affordance_visits"].get(bed, 0):
            raise SystemExit(f"Recording of batch episode {meta['episode_id']}: rebuilt SLEEP count differs from the recorded one")
        row["greedy"] = dict(row["greedy"])
        episodes.append(row)
    if not episodes:
        raise SystemExit(f"No recorded episode in {folder.name}")
    return episodes


def block_of(row_transitions_before: int, run_transitions: int, blocks: int) -> int:
    return min(blocks - 1, row_transitions_before * blocks // run_transitions)


def summarise(
    rows: list[dict[str, Any]], recorded: list[dict[str, Any]] | None, blocks: int, thresholds: list[float], wait_steps: int, health: str
) -> dict[str, Any]:
    have_events = rows[0]["sleeps"] is not None or any(row["sleeps"] is not None for row in rows)
    run_transitions = rows[0]["run_transitions"]
    before = {row["batch_episode"]: row["transitions_before"] for row in rows}

    def empty() -> dict[str, Any]:
        table: dict[str, Any] = {
            "batch_episodes": set(),
            "epsilon_first": None,
            "epsilon_last": None,
            "world_episodes": 0,
            "cut_short": 0,
            "steps_sum": 0,
            "longer_than_wait": 0,
            "ended_on_health": 0,
            "with_sleep": 0,
            "sleeps": 0,
        }
        for value in thresholds:
            table[f"sleep_certainly_below_{value}"] = 0
        return table

    def empty_recorded() -> dict[str, Any]:
        table: dict[str, Any] = {"episodes": 0, "decisions": 0, "on_bed": 0, "sleeps": 0, "greedy": defaultdict(int)}
        for value in thresholds:
            table[f"sleeps_below_{value}"] = 0
            table[f"episodes_with_sleep_below_{value}"] = 0
        return table

    tables = [empty() for _ in range(blocks + 1)]  # the last one is the whole run
    for row in rows:
        for table in (tables[block_of(row["transitions_before"], run_transitions, blocks)], tables[-1]):
            table["batch_episodes"].add(row["batch_episode"])
            if table["epsilon_first"] is None:
                table["epsilon_first"] = row["epsilon"]
            table["epsilon_last"] = row["epsilon"]
            if not row["terminal"] and row["ended"] != "cap":
                table["cut_short"] += 1  # the budget stopped this world; it is not a finished episode
                continue
            table["world_episodes"] += 1
            table["steps_sum"] += row["steps"]
            table["longer_than_wait"] += int(row["steps"] > wait_steps)
            table["ended_on_health"] += int(row["ended"] == health)
            if row["sleeps"] is not None:
                table["with_sleep"] += int(row["sleeps"] > 0)
                table["sleeps"] += row["sleeps"]
                for value in thresholds:
                    bound = row["sleep_energy_at_most"]
                    table[f"sleep_certainly_below_{value}"] += int(bound is not None and bound < value)
    result: dict[str, Any] = {"all_worlds": [], "recorded_world": None}
    for index, table in enumerate(tables):
        episodes = sorted(table.pop("batch_episodes"))
        steps = table.pop("steps_sum")
        table.update(
            block="all" if index == blocks else index + 1,
            first_batch_episode=episodes[0] if episodes else None,
            last_batch_episode=episodes[-1] if episodes else None,
            mean_steps=steps / table["world_episodes"] if table["world_episodes"] else None,
        )
        if not have_events:
            for key in [k for k in table if k.startswith(("with_sleep", "sleeps", "sleep_certainly"))]:
                table[key] = None
        result["all_worlds"].append(table)
    if recorded is not None:
        recorded_tables = [empty_recorded() for _ in range(blocks + 1)]
        for row in recorded:
            for table in (recorded_tables[block_of(before[row["batch_episode"]], run_transitions, blocks)], recorded_tables[-1]):
                table["episodes"] += 1
                table["decisions"] += row["steps"]
                table["on_bed"] += row["on_bed"]
                table["sleeps"] += row["sleeps"]
                for value in thresholds:
                    low = sum(energy < value for energy in row["sleep_energies"])
                    table[f"sleeps_below_{value}"] += low
                    table[f"episodes_with_sleep_below_{value}"] += int(low > 0)
                for key, count in row["greedy"].items():
                    table["greedy"][key] += count
        for index, table in enumerate(recorded_tables):
            table["block"] = "all" if index == blocks else index + 1
            table["greedy"] = dict(table["greedy"])
        result["recorded_world"] = recorded_tables
    return result


def check_bound(rows: list[dict[str, Any]], recorded: list[dict[str, Any]], lane: int, thresholds: list[float]) -> dict[str, Any]:
    """Compare the energy bound with the recorded world's true energies. The bound must never be too low."""
    committed = [row for row in rows if row["lane"] == lane and row["steps"] > 0]
    expected = [row["batch_episode"] for row in committed]
    actual_ids = [row["batch_episode"] for row in recorded]
    if not expected or len(set(expected)) != len(expected) or actual_ids != expected:
        raise SystemExit(f"Lane {lane} needs exactly one ordered recording for each participating committed episode")
    compared = violations = 0
    certified = dict.fromkeys(thresholds, 0)
    actual = dict.fromkeys(thresholds, 0)
    for row, seen in zip(committed, recorded, strict=True):
        if seen["steps"] != row["steps"] or (row["sleeps"] is not None and seen["sleeps"] != row["sleeps"]):
            raise SystemExit(f"Batch episode {row['batch_episode']}: the recording and the run count different SLEEPs or steps")
        if row["sleeps"] is None:
            continue
        if not seen["sleeps"]:
            continue
        compared += 1
        lowest = min(seen["sleep_energies"])
        violations += int(lowest > row["sleep_energy_at_most"] + 1e-4)
        for value in thresholds:
            actual[value] += int(lowest < value)
            certified[value] += int(row["sleep_energy_at_most"] < value)
    return {
        "episodes_with_sleep_compared": compared,
        "bound_below_true_energy": violations,
        "episodes_truly_below": {str(k): v for k, v in actual.items()},
        "episodes_the_bound_certifies": {str(k): v for k, v in certified.items()},
    }


def _cell(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def _share(part: int | None, whole: int | None) -> str:
    return "n/a" if not whole or part is None else f"{part}/{whole}"


def render(result: dict[str, Any]) -> str:
    low, lower = result["thresholds"]
    lines = [
        f"# Training behaviour: {result['label']}",
        "",
        f"Level `{result['level']}`. {result['batch_episodes']} batch episodes, {result['transitions']} live transitions, "
        f"epsilon {result['epsilon_first']:.4f} at the first batch episode and {result['epsilon_last']:.4f} at the last.",
        f"Sources: database yes, event files {'yes' if result['sources']['events'] else 'no'}, "
        f"recording {'yes, world ' + result['recorded_world_id'] if result['sources']['recording'] else 'no'}.",
        f"The database's visits table, lane 0 only: {result['database_lane_0']['episodes_with_two_or_more_interactions']} batch "
        f"episodes with two or more successful interactions, {result['database_lane_0']['of_them_with_the_bed']} of them with a SLEEP.",
        "",
        "## All worlds, by tenth of the run's transitions" if result["blocks"] == 10 else "## All worlds, by block of transitions",
        "",
        "A world episode counts once it ended on a terminal or the cap. "
        '"Certainly below" counts world episodes whose energy budget proves a SLEEP below that energy; it is a lower bound.',
        "",
        f"| Block | Batch episodes | Epsilon | World episodes | Mean steps | Longer than {result['wait_steps']} | Ended on health | "
        f"With a SLEEP | SLEEPs | SLEEP certainly below {low} | Certainly below {lower} |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for table in result["all_worlds"]:
        if table["first_batch_episode"] is None:
            continue
        lines.append(
            f"| {table['block']} | {table['first_batch_episode']} to {table['last_batch_episode']} | "
            f"{table['epsilon_first']:.3f} to {table['epsilon_last']:.3f} | {table['world_episodes']} | {_cell(table['mean_steps'])} | "
            f"{table['longer_than_wait']} | {table['ended_on_health']} | {_cell(table['with_sleep'])} | {_cell(table['sleeps'])} | "
            f"{_cell(table[f'sleep_certainly_below_{low}'])} | {_cell(table[f'sleep_certainly_below_{lower}'])} |"
        )
    if result["recorded_world"] is not None:
        lines += [
            "",
            f"## World {result['recorded_world_id']}, from its recording",
            "",
            "Energy is the value before the action. The last three columns say what the network ranked first among the legal "
            "actions, whatever was played; they leave out the first decision of each episode.",
            "",
            f"| Block | Episodes | Decisions | On the bed | SLEEPs | SLEEPs below {low} | Below {lower} | "
            f"Episodes with a SLEEP below {low} | "
            f"Greedy INTERACT on the bed below {low} | Greedy INTERACT on the bed at {low} or above | "
            "Greedy WAIT off the bed | Greedy move nearer the bed |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
        ]
        for table in result["recorded_world"]:
            if not table["episodes"]:
                continue
            greedy = table["greedy"]
            lines.append(
                f"| {table['block']} | {table['episodes']} | {table['decisions']} | {table['on_bed']} | {table['sleeps']} | "
                f"{table[f'sleeps_below_{low}']} | {table[f'sleeps_below_{lower}']} | {table[f'episodes_with_sleep_below_{low}']} | "
                f"{_share(greedy.get('bed_low_interact', 0), greedy.get('bed_low'))} | "
                f"{_share(greedy.get('bed_high_interact', 0), greedy.get('bed_high'))} | "
                f"{_share(greedy.get('off_bed_wait', 0), greedy.get('off_bed'))} | "
                f"{_share(greedy.get('off_bed_nearer', 0), greedy.get('off_bed'))} |"
            )
    if result["bound_check"] is not None:
        check = result["bound_check"]
        lines += [
            "",
            "## The energy bound against the recording",
            "",
            f"{check['episodes_with_sleep_compared']} episodes of the recorded world had a SLEEP. The bound was below the true "
            f"energy in {check['bound_below_true_energy']} of them (it must be 0). "
            + " ".join(
                f"Below {value}: {check['episodes_truly_below'][str(value)]} episodes in truth, "
                f"{check['episodes_the_bound_certifies'][str(value)]} certified by the bound."
                for value in (low, lower)
            ),
        ]
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True, help="names the run in the output files, for example study__L0_5__seed42")
    p.add_argument("--level", required=True)
    p.add_argument("--db", type=Path, required=True, help="the run's metrics.db")
    p.add_argument("--tensorboard", required=True, help="the run's event directory, or 'none'")
    p.add_argument("--recordings", required=True, help="the folder of one world's recorded episodes (lane-<n>), or 'none'")
    p.add_argument("--recorded-lane", required=True, help="the world index the recording holds, or 'none'")
    p.add_argument("--bed", required=True, help="the affordance that restores energy: SLEEP")
    p.add_argument("--energy-terminal", required=True, help="the terminal for running out of energy: energy_lethal_min")
    p.add_argument("--health-terminal", required=True, help="the terminal for running out of health: health_lethal_min")
    p.add_argument("--low-energy", required=True, help="two energy lines, the higher first, for example 0.3,0.2")
    p.add_argument("--wait-steps", type=int, required=True, help="how long always waiting lasts: 99")
    p.add_argument("--blocks", type=int, required=True, help="how many equal parts of the run's transitions to report")
    p.add_argument("--initial-energy", type=float, required=True, help="energy at the start of an episode: 1.0")
    p.add_argument("--step-drain", type=float, required=True, help="energy lost on every step: 0.01")
    p.add_argument("--move-cost", type=float, required=True, help="further energy a move costs: 0.02")
    p.add_argument("--interact-cost", type=float, required=True, help="further energy an INTERACT costs: 0.05")
    p.add_argument("--sleep-gain", type=float, required=True, help="energy a SLEEP restores before the ceiling: 0.8")
    p.add_argument("--max-last-step-loss", type=float, required=True, help="most energy the last step of a death can take: 0.067")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def analyse(a: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    thresholds = [float(value) for value in a.low_energy.split(",")]
    if len(thresholds) != 2 or thresholds[0] <= thresholds[1]:
        raise SystemExit("--low-energy takes two values, the higher first")
    if a.interact_cost < a.move_cost:
        raise SystemExit("The energy bound assumes an INTERACT costs at least as much as a move")
    if (a.recordings == "none") != (a.recorded_lane == "none"):
        raise SystemExit("Give --recordings and --recorded-lane together, or 'none' for both")

    batches, lane0 = read_database(a.db, a.bed)
    events = None if a.tensorboard == "none" else read_events(Path(a.tensorboard))
    rows = world_rows(batches, events, a.bed, a)
    recorded = None
    if a.recordings != "none":
        from townlet.demo.run_identity import read_training_run, training_event_directory

        run = read_training_run(a.db)
        lane = int(a.recorded_lane)
        expected = list(enumerate(run.world_roster.world_ids))
        for batch in batches:
            if [(r["lane_index"], r["world_id"]) for r in batch["lanes"]] != expected:
                raise ValueError("Committed lanes do not match the training run roster")
        if events is not None and event_directory(Path(a.tensorboard)).resolve() != training_event_directory(a.db, run_id=run.run_id):
            raise ValueError("Wrong event directory for this training run")
        recorded = read_recordings(Path(a.recordings), a.level, a.bed, thresholds, db=a.db, run_id=run.run_id, lane=lane)
    result: dict[str, Any] = {
        "label": a.label,
        "level": a.level,
        "sources": {"database": True, "events": events is not None, "recording": recorded is not None},
        "thresholds": thresholds,
        "wait_steps": a.wait_steps,
        "blocks": a.blocks,
        "costs": {
            name: getattr(a, name)
            for name in ("initial_energy", "step_drain", "move_cost", "interact_cost", "sleep_gain", "max_last_step_loss")
        },
        "batch_episodes": len(batches),
        "transitions": sum(batch["transitions"] for batch in batches),
        "epsilon_first": batches[0]["epsilon"],
        "epsilon_last": batches[-1]["epsilon"],
        "database_lane_0": lane0,
        "recorded_world_id": None,
        "bound_check": None,
    }
    if recorded is not None:
        check = check_bound(rows, recorded, lane, thresholds)
        result["recorded_world_id"] = run.world_roster.world_ids[lane]
        if events is not None:
            result["bound_check"] = check
            if check["bound_below_true_energy"]:
                raise SystemExit("The energy bound fell below a recorded energy: the costs given do not describe this level")
    result.update(summarise(rows, recorded, a.blocks, thresholds, a.wait_steps, a.health_terminal))
    return result, rows


def world_csv(rows: list[dict[str, Any]]) -> str:
    handle = io.StringIO()
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(["batch_episode", "epsilon", "world", "steps", "ended", "return", "sleeps", "other", "waits", "sleep_energy_at_most"])
    for row in rows:
        bound = row["sleep_energy_at_most"]
        writer.writerow(
            [
                row["batch_episode"],
                f"{row['epsilon']:.4f}",
                row["world_id"],
                row["steps"],
                row["ended"],
                f"{row['extrinsic_return']:.2f}",
                "" if row["sleeps"] is None else row["sleeps"],
                "" if row["other_interactions"] is None else row["other_interactions"],
                "" if row["waits"] is None else row["waits"],
                "" if bound is None else f"{bound:.3f}",
            ]
        )
    return handle.getvalue()


def main() -> int:
    a = parse_args()
    result, rows = analyse(a)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.label}__behaviour.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    (a.out / f"{a.label}__behaviour.md").write_text(render(result))
    (a.out / f"{a.label}__world_episodes.csv").write_text(world_csv(rows))
    print(render(result), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
