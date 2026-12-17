# Teaching-level check for issue #213

These scripts run hand-authored policies on the real compiled worlds of `L0_5_dual_resource`
and `L1_full_observability` and compare them with always waiting. They train nothing and
load no checkpoint. Findings are in
[`docs/experiments/teaching-quality-213.md`](../../docs/experiments/teaching-quality-213.md).

All results here are **CPU-only**. Nothing was run on CUDA.

## Declared before the held-out run

This section was committed before any scripted policy ran on the held-out cohort.

- **Cohorts.** `heldout` is the study's evaluation cohort: worlds `eval0` and `eval1`,
  evaluation seed 1042, ten episodes each from episode sequence 1, the level's 1,000-step cap.
  `dev` is the level's training roster (`w0` to `w7`) with its training seed 42, two episodes
  each. The policies were written and tried on `dev` only.
- **Harness check.** Before this commit the harness ran only WAIT and the uniform baseline
  on `heldout`. Both matched the study's recorded lengths, returns, WAIT shares and
  low-energy step counts on both levels.
- **Primary policy.** `priority`, on both levels, with the thresholds in
  `policies.py` (`_BASE`). It uses only SLEEP, EAT, WORK and DOCTOR, so the two levels
  get the same policy.
- **Variants, all reported.** `priority_home`, `nearest`, `priority_low`, `priority_high`,
  `sleep_only`, `bed_camper`, and on L1 only `priority_extended`.
- **Probes, not candidates.** `probe_one_move`, `probe_walk_to_bed`,
  `probe_sleep_on_arrival`, `probe_one_timed_sleep`. Each departs from WAIT once.
- **Comparison.** Per world and episode, policy minus WAIT on the same start: steps
  (the study's `episode_length` measure) and extrinsic return (the study's return).
  Report wins, ties, losses, the mean and the median difference.
- **No changes after the first `dev` run.** The policies ran as first written. No
  threshold was tuned.

## Added after the held-out run

These were chosen after seeing the held-out results. No policy above changed.

- **Stand-ins for the trained policies.** `eps:wait:0.01` and `eps:sleep_on_bed:0.01`
  wrap a fixed greedy rule in the evaluator's own sampler at the declared 0.01
  exploration. `report.py` compares them with the study's trained values.
- **Exploration table.** The same wrapper at 0.5, 0.2, 0.05 and 0.01 around `wait` and
  `sleep_on_bed`, plus the uniform baseline, on `dev` with 25 episodes per world.
- **Output format.** `run.py` writes each start once and checks that every policy met
  the same starts. The first held-out run and the rerun agree on steps, returns, action,
  legality and interaction counts, terminals and discounted return for every policy
  both ran.

## Files

| File | Role |
| --- | --- |
| `harness.py` | Builds the evaluator's held-out world without a checkpoint, runs one policy, records each world and episode. |
| `policies.py` | The scripted policies and probes. Each reads one observation row and its legal-action mask. |
| `run.py` | Runs every policy for one level and cohort and writes one JSON file. |
| `describe.py` | Prints the files, actions, observation layout, reward terms and first legal actions of each level. |
| `report.py` | Tabulates the run files and checks WAIT and the uniform baseline against the study. |
| `results/` | The recorded outputs. |

## Reproduce

Run every command from the repository root. Each script writes only under `--out`.
Choose a directory outside the checkout.

```sh
OUT=$(mktemp -d)
LADDER=random,eps:wait:0.5,eps:wait:0.2,eps:wait:0.05,eps:wait:0.01
LADDER=$LADDER,eps:sleep_on_bed:0.5,eps:sleep_on_bed:0.2,eps:sleep_on_bed:0.05,eps:sleep_on_bed:0.01

uv run python scripts/teaching_quality_213/describe.py --out $OUT/runs
for LEVEL in L0_5_dual_resource L1_full_observability; do
  uv run python scripts/teaching_quality_213/run.py --level $LEVEL --cohort heldout --episodes 10 --out $OUT/runs
  uv run python scripts/teaching_quality_213/run.py --level $LEVEL --cohort dev --episodes 2 --out $OUT/runs
  uv run python scripts/teaching_quality_213/run.py --level $LEVEL --cohort dev --episodes 25 \
    --policies $LADDER --tag exploration --out $OUT/runs
done
uv run python scripts/teaching_quality_213/report.py --results $OUT/runs --out $OUT/report
```

`report.py` exits non-zero if WAIT or the uniform baseline disagrees with
`docs/experiments/learning-0.2.1.json`. Its output and the two `declarations__*.txt`
files are what `results/` holds. The run files themselves are 0.4 to 2.3 MB each and are
not committed.

## Runtimes

Measured on a 4-core machine that another job kept busy, with one torch thread.
`results/timings.txt` has the seconds per policy.

| Command | Wall time |
| --- | ---: |
| `describe.py` | 3 s |
| `run.py`, L0_5, `heldout`, 10 episodes, 15 policies | 297 s |
| `run.py`, L1, `heldout`, 10 episodes, 16 policies | 394 s |
| `run.py`, L0_5, `dev`, 2 episodes | 76 s |
| `run.py`, L1, `dev`, 2 episodes | 103 s |
| `run.py`, L0_5, `dev`, 25 episodes, exploration table | 117 s |
| `run.py`, L1, `dev`, 25 episodes, exploration table | 127 s |
| `report.py` | under 5 s |

A policy that reaches the cap takes about 50 to 70 s for its 20 held-out world episodes.

## Results

| File | Content |
| --- | --- |
| `harness_check.txt` | WAIT and the uniform baseline against the study; the two stand-ins against the trained policies. |
| `<level>__heldout.md` | Every table for the study's cohort: policies against WAIT, per world, per episode, actions, legality, state changes, discounted returns, starts. |
| `<level>__dev.md` | The same tables for the cohort the policies were written on. |
| `<level>__<cohort>__episodes.csv` | One line per policy, world and episode. The repository ignores `*.csv`, so these four were added with `git add -f`. |
| `<level>__dev__exploration.md` | What epsilon-greedy exploration around WAIT meets. |
| `declarations__<level>.txt` | Output of `describe.py`. |
| `summary.json` | The numbers behind the findings document. |
| `timings.txt` | Seconds per policy and per command. |
