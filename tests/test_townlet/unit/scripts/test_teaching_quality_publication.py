"""Check the public #213 evidence without the private checkpoints or recordings."""

import csv
import json
from itertools import product
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parents[4] / "scripts" / "teaching_quality_213" / "results"
RUNS = tuple(product(("control", "treatment"), (42, 43, 44)))


def test_published_pack_diffs_keep_inter_run_separators_and_one_final_newline():
    # The original writer added a blank separator after every patch, including the last.
    text = (RESULTS / "training__pack_diffs.txt").read_bytes()
    assert text.endswith(b"\n") and not text.endswith(b"\n\n")
    parts = text.decode("utf-8").split("\n\n## ")
    for (arm, seed), patch in zip(RUNS, parts, strict=True):
        assert patch.removeprefix("## ").startswith(f"{arm} seed {seed}\n")
        assert "+    checkpoint_interval: 100\n" in patch
        assert "+      lane: 0\n" in patch
        assert ("+    decay: 0.9995\n" in patch) == (arm == "treatment")
        if seed != 42:
            assert f"+    seed: {seed}\n" in patch


def test_published_heldout_table_reproduces_the_fresh_medians_at_both_settings():
    summary = json.loads((RESULTS / "training__summary.json").read_text())
    assert summary["design"] == "declared"
    assert summary["settings"]["fresh_cohort"] == [31, 50]
    runs = {(r["arm"], r["seed"]): r for r in summary["runs"]}
    assert len(summary["runs"]) == len(RUNS) and set(runs) == set(RUNS)
    groups = {(arm, str(seed), setting): {} for arm, seed in RUNS for setting in ("greedy", "declared")}
    groups.update({("baseline", "", key): {} for key in ("wait", "random")})
    with (RESULTS / "training__heldout_episodes.csv").open(newline="") as table:
        for row in csv.DictReader(table):
            records = groups[row["arm"], row["seed"], row["setting"]]
            key = int(row["episode"]), row["world"]
            assert key not in records
            records[key] = int(row["steps"])
            counts = json.loads(row["action_counts"])
            assert sum(counts.values()) == records[key]
            assert counts.get("WAIT", 0) == int(row["waits"])
            energies = json.loads(row["energy_at_sleep"])
            assert len(energies) == int(row["sleeps"])
            assert sum(energy < 0.3 for energy in energies) == int(row["sleeps_below_0.3"])
    roster = set(product(range(1, 51), ("eval0", "eval1")))
    assert all(set(records) == roster for records in groups.values())
    for (arm, seed), run in runs.items():
        assert run["K"] == run["behaviour"]["recorded_world"][-1]["episodes_with_sleep_below_0.3"]
        for setting in ("greedy", "declared"):
            steps = groups[arm, str(seed), setting]
            measured = median(value for (episode, _), value in steps.items() if 31 <= episode <= 50)
            assert run["cohorts"]["fresh"][setting]["median_steps"] == measured
            if setting == "greedy":
                assert summary["verdict"]["above_wait"][arm][str(seed)] == (measured > 99)
