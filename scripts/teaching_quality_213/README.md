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

## Second step: fitting the declared brain to `priority`

These scripts ask whether the declared network can reproduce `priority` from supervised
labels. They run no reinforcement learning and load no checkpoint. The declaration, the
results and their limits are in
[`docs/experiments/teaching-quality-213-representation.md`](../../docs/experiments/teaching-quality-213-representation.md).
The cohorts, measures and decision rule there were committed before the first fit.

| File | Role |
| --- | --- |
| `clone.py` | Builds the declared brain with `NetworkFactory.build`, fits it by cross-entropy over the legal outputs, measures agreement and the money pairs. |
| `clone_data.py` | Rolls the teacher out on one cohort and keeps every state with its label and decision type. Runs WAIT on the same starts. |
| `clone_fit.py` | One fit for a level, seed and round, with agreement on the fit, validation and held-out teacher-visited states. |
| `clone_rollout.py` | Rolls a fitted network out in closed loop, greedy over the legal actions or at an exploration rate, and labels every visited state with the teacher. |
| `clone_report.py` | Tabulates fits and rollouts and applies the declared rule. |

`harness.run_policy` gained a `first_episode` argument for this step, and `harness.World`
carries the level's compiled brain. `run.py` passes `first_episode=1`. WAIT, the uniform
baseline and `sleep_only` on the study's cohort gave the same lengths and returns after
the change as before it.

### Reproduce

Run every command from the repository root. `$OUT` ends up holding about 2.8 GB of
teacher states, correction states and fitted weights, so choose a directory outside the
checkout.

```sh
OUT=$(mktemp -d)
PY="uv run python scripts/teaching_quality_213"
BIG=1-32,41-72,73-104,105-136,137-168
for LEVEL in L0_5_dual_resource L1_full_observability; do
  for FIRST in 1 41 73 105 137; do
    $PY/clone_data.py --level $LEVEL --cohort dev --first-episode $FIRST --episodes 32 --teacher priority --out $OUT/data
  done
  $PY/clone_data.py --level $LEVEL --cohort dev --first-episode 33 --episodes 8 --teacher priority --out $OUT/data
  $PY/clone_data.py --level $LEVEL --cohort heldout --first-episode 11 --episodes 20 --teacher priority --out $OUT/data
done
```

One run is a level, a tag, a seed and a round. `fit_and_roll` below is the whole of it.
For a round above 0, the previous round's network is first rolled out on the correction
cohort and its states are kept: training-roster sequences 1 to 8 after round 0 and 1 to
32 after rounds 1 and 2.

```sh
fit_and_roll() {  # LEVEL TAG LABELS SEED ROUND PHASES MONEY_FACTOR FIT_EPISODES
  CORRECTION=1-8,1-32,1-32
  if [ "$5" -gt 0 ]; then
    if [ "$5" -eq 1 ]; then EPISODES=8; else EPISODES=32; fi
    $PY/clone_rollout.py --level $1 --tag $2 --seed $4 --round $(($5 - 1)) --cohort dev \
      --first-episode 1 --episodes $EPISODES --epsilon 0 --keep-states yes --out $OUT/fits
  fi
  $PY/clone_fit.py --level $1 --tag $2 --labels $3 --seed $4 --round $5 --phases $6 --batch 1024 \
    --log-every 250 --fit-episodes $8 --validation-episodes 33-40 --heldout-episodes 11-30 \
    --correction-episodes $CORRECTION --money-factor $7 --data $OUT/data --out $OUT/fits
  $PY/clone_rollout.py --level $1 --tag $2 --seed $4 --round $5 --cohort heldout \
    --first-episode 11 --episodes 20 --epsilon 0 --keep-states no --out $OUT/fits
}
explore() {  # LEVEL TAG SEED ROUND
  $PY/clone_rollout.py --level $1 --tag $2 --seed $3 --round $4 --cohort heldout \
    --first-episode 11 --episodes 20 --epsilon 0.01 --keep-states no --out $OUT/fits
}
SHORT=20000:1e-3,10000:1e-4
LONG=80000:1e-3,40000:1e-4
```

`clone_fit.py` reads one correction range per earlier round and ignores the rest, so the
same `--correction-episodes` serves every round.

The runs, each for seeds 1, 2 and 3:

| Tag | Call | Levels and rounds |
| --- | --- | --- |
| `main` | `fit_and_roll $LEVEL main teacher $SEED 0 $SHORT 1.0 1-32` | both levels, round 0 |
| `wait_labels` | `fit_and_roll $LEVEL wait_labels wait $SEED 0 $SHORT 1.0 1-32` | both levels, round 0 |
| `shuffled_labels` | `fit_and_roll $LEVEL shuffled_labels shuffled $SEED 0 $SHORT 1.0 1-32` | both levels, round 0 |
| `money_div100` | `fit_and_roll $LEVEL money_div100 teacher $SEED 0 $SHORT 9999.99 1-32` | both levels, round 0 |
| `main_long` | `fit_and_roll $LEVEL main_long teacher $SEED 0 $LONG 1.0 1-32` | both levels, round 0 |
| `money_div100_long` | `fit_and_roll $LEVEL money_div100_long teacher $SEED 0 $LONG 9999.99 1-32` | L0_5 only, round 0 |
| `main_big` | `fit_and_roll $LEVEL main_big teacher $SEED $ROUND $LONG 1.0 $BIG` | L0_5 rounds 0 to 3, L1 rounds 0 and 1 |
| `money_div100_big` | `fit_and_roll $LEVEL money_div100_big teacher $SEED $ROUND $LONG 9999.99 $BIG` | L0_5 rounds 0 to 3, L1 rounds 0 and 1 |

Rounds of one run and seed must run in order. Then the declared evaluation exploration
for `main` and `main_long` at round 0 and for the last round of the two larger-set runs,
and the report:

```sh
for SEED in 1 2 3; do
  for LEVEL in L0_5_dual_resource L1_full_observability; do
    explore $LEVEL main $SEED 0
    explore $LEVEL main_long $SEED 0
  done
  explore L0_5_dual_resource main_big $SEED 3
  explore L0_5_dual_resource money_div100_big $SEED 3
  explore L1_full_observability main_big $SEED 1
  explore L1_full_observability money_div100_big $SEED 1
done
$PY/clone_report.py --data $OUT/data --fits $OUT/fits --out $OUT/report
```

`clone_report.py` writes what `results/` holds under `representation`. Fits are
deterministic for a seed on one machine; a different CPU or torch build can change the
last digits of a fit and, through them, single episodes.

### Runtimes

Measured on a 4-core machine that other jobs also used, one torch thread per process, up
to four processes at once. `results/representation_timings.txt` has the seconds per
process.

| Command | Wall time |
| --- | ---: |
| `clone_data.py`, 32 episodes of the training roster (256,000 states) | 199 to 500 s |
| `clone_data.py`, held-out cohort (40,000 states) | 110 to 113 s |
| `clone_fit.py`, 30,000 steps | 222 to 267 s |
| `clone_fit.py`, 120,000 steps on 256 world episodes | 644 to 1,165 s |
| `clone_fit.py`, 120,000 steps on 1,280 world episodes, round 0 | 646 to 725 s |
| `clone_fit.py`, 120,000 steps, rounds 1 to 3 | 648 to 1,198 s |
| `clone_rollout.py`, held-out, a network that mostly reaches the cap | 134 to 244 s |
| `clone_report.py` | under 10 s |

All 200 processes together took 58,966 s. A 120,000-step fit on the larger set used about
3.4 GB of memory.

### Results

| File | Content |
| --- | --- |
| `representation__<level>.md` | Cohorts, the network, every fit, agreement by decision type and action, closed loop per run, the declared rule, steps and returns per world and episode, money, first departures, correction rollouts. |
| `representation__<level>__episodes.csv` | One line per run, round, seed, exploration rate, world and episode. Added with `git add -f`. |
| `representation__<level>__agreement.csv` | Agreement per run, round, seed, set and group. Added with `git add -f`. |
| `representation__<level>__loss.csv` | The loss curve of every fit, one point per 250 steps. Added with `git add -f`. |
| `representation_summary.json` | The numbers behind the findings document. |
| `representation_timings.txt` | Seconds per data collection, fit and rollout. |
