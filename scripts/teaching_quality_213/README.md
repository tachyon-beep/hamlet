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
| `results/` | Three recorded files that tests read. The [other reports and summaries](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results) are kept at an earlier revision. |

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
`docs/experiments/learning-0.2.1.json`. The [recorded results](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results) hold its reports and summaries and the two
`declarations__*.txt` files. The per-episode tables are among the [raw tables](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results).
The run files themselves are 0.4 to 2.3 MB each and are not committed.

## Runtimes

Measured on a 4-core machine that another job kept busy, with one torch thread.
[`timings.txt`](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/scripts/teaching_quality_213/results/timings.txt) has the seconds per policy.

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
| `<level>__<cohort>__episodes.csv` | One line per policy, world and episode. Kept with the [raw tables](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results). |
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

`clone_report.py` writes the `representation` files, which are among the [recorded results](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results). Fits are
deterministic for a seed on one machine; a different CPU or torch build can change the
last digits of a fit and, through them, single episodes.

### Runtimes

Measured on a 4-core machine that other jobs also used, one torch thread per process, up
to four processes at once. [`representation_timings.txt`](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/scripts/teaching_quality_213/results/representation_timings.txt) has the seconds per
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
| `representation__<level>__episodes.csv` | One line per run, round, seed, exploration rate, world and episode. [Raw table](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results). |
| `representation__<level>__agreement.csv` | Agreement per run, round, seed, set and group. [Raw table](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results). |
| `representation__<level>__loss.csv` | The loss curve of every fit, one point per 250 steps. [Raw table](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results). |
| `representation_summary.json` | The numbers behind the findings document. |
| `representation_timings.txt` | Seconds per data collection, fit and rollout. |

## Third step: one change to exploration, trained

These scripts train the declared learner on L0_5 with the learning study's own worker:
three seeds as the study trained them and three with `learner.behaviour.decay: 0.9995`
in a pack copy. The declaration is in
[`docs/experiments/teaching-quality-213-training.md`](../../docs/experiments/teaching-quality-213-training.md).
The [six CPU runs](../../docs/experiments/teaching-quality-213-training.md#results)
finished on 19 December 2026 UTC at source
`ec708a1c7aec92bac2f81a57487bf253aea9d222`, before schema 5.
The [report](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/scripts/teaching_quality_213/results/training__report.md) gives rule C. All six greedy
policies waited throughout the fresh evaluation. For treatment seeds 42, 43 and 44, the
recorded world slept at low energy in 28, 32 and 16 episodes respectively.
The threshold was 20 per seed. The earlier [`training_smoke.txt`](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/scripts/teaching_quality_213/results/training_smoke.txt) covers
the wiring test only.

| File | Role |
| --- | --- |
| `train_experiment.py` | The whole experiment in one command: pack copies, training, evaluations, training-time behaviour, report. Resumable. |
| `train_arm.py` | One arm and seed: the study's `prepare_pack`, the named edits, then `scripts/learning_check/train_worker.py` unchanged. |
| `train_eval.py` | One evaluation with the stock evaluator, at the declared exploration or with an epsilon override, keeping the energy before every SLEEP. |
| `training_behaviour.py` | Read-only. Counts SLEEPs and their energy from a run's database, event files and recording. Works on the study's existing runs. |
| `train_report.py` | Tabulates an experiment directory, checks the control against the study and applies the declared rule. |

### Run the declared experiment

The 19 December amendment allocates six CPU workers on the study machine.
From the repository root with the existing environment, run

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src:$PWD" \
  .venv/bin/python -B scripts/teaching_quality_213/train_experiment.py \
    --design declared --out ".cache/021-teaching-$(git rev-parse --short HEAD)" --gpus "" --jobs 6
```

- `--design declared` is the design in the declaration: seeds 42, 43 and 44, two arms,
  500,000 live transitions per run, a checkpoint every 100 batch episodes, a recording
  of world 0, the study's three evaluations of ten episodes, and 50-episode evaluations
  at the declared exploration and with exploration off. The values are in `DESIGNS` at
  the top of the script.
- `--gpus ""` is CPU. The study's L0_5 runs record device `cpu` with
  `CUDA_VISIBLE_DEVICES` empty and one thread (read,
  `docs/experiments/learning-0.2.1.json`). The declaration names the same device for
  both arms. A device list such as `--gpus 0,1` pins each pipeline to the least-loaded
  device, as the study's orchestrator does. The report then issues no verdict, because
  the runs would not be the ones declared. No CUDA run has been made or tested from here.
- `--jobs 6` runs the six arm-and-seed pipelines at once. Use fewer on a machine with
  fewer free cores.
- `--out` holds checkpoints, databases, recordings and pack copies. `.cache/` is ignored
  by the repository. Allow 20 GB (inferred: a checkpoint was 20 MB with 12,000
  transitions in replay, and replay holds 100,000).

Run the same command again after an interruption. Finished steps are kept, a training
run continues from its last checkpoint, and each run's `launches.txt` lists every launch.
A second launcher in the same directory is refused while any worker of the first is
alive. Keep the same source checkout and output directory through reporting.
The launcher refuses changes to the design, device list, source or study reference.
The report rebuilds its training tables from the original database, event files
and run-scoped recording index, even on retries.
Current runs check the worker's launch receipt against the recorded database
launch, all committed clocks and the checkpoint's training evidence. The
report resolves both declared and greedy views from the run's own pack and
checks selected stops against the events for that world and episode. Duration
is measured in live transitions. These checks require fresh runs with the
current formats.

When it finishes, `<out>/report` holds:

| File | Content |
| --- | --- |
| `training__report.md` | Runs, pipeline checks, the control against the study, held-out tables per seed for greedy and declared exploration on both cohorts, the paired difference, the declared rule and its verdict, training-time behaviour per run. |
| `training__summary.json` | The numbers behind the report. |
| `training__heldout_episodes.csv` | Per arm, seed, setting, world and episode, the table records steps, ending, return, all action counts, SLEEPs and every pre-SLEEP energy. The two baselines are shared after checking all runs agree. |
| `training__<arm>__seed<N>__world_episodes.csv` | Training: one line per batch episode and world. |
| `training__pack_diffs.txt` | Each pack copy against the shipped pack. |

### Reproduce the published files

The [19 December experiment](../../docs/experiments/teaching-quality-213-training.md#results)
ran at integration revision `ec708a1c7aec92bac2f81a57487bf253aea9d222`,
before the schema 5 migration. The revision identifies the archived experiment
source. The release combines the integration history into one commit.
The [published report](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/scripts/teaching_quality_213/results/training__report.md) is kept at an earlier revision.
Its held-out table is in `results/`. The six training tables are among the [raw tables](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results). Running the command on the release starts a new experiment
with the migrated pack. Its checkpoints, run IDs and source identity will differ.
Keep the checkout unchanged until reporting finishes.

Set `OUT` to the completed experiment directory. To rebuild the reports from
its original evidence, use the same source and environment used to launch it.
This step needs the original recordings, databases and checkpoints.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src:$PWD" \
  .venv/bin/python -B scripts/teaching_quality_213/train_report.py \
    --out "$OUT" --results "$OUT/recheck"
diff -qr "$OUT/report" "$OUT/recheck"
```

Keep the original exports with the run. On the publication checkout, copy the
report, summary, held-out table and pack diffs with the following command. It leaves out
the six raw training tables. The original writer appended an empty
separator line after each patch. The published text keeps those separators
between patches and ends in a single newline. All other files are unchanged.

```sh
.venv/bin/python -B - "$OUT/report" <<'PY'
from pathlib import Path
import sys

dest = Path("scripts/teaching_quality_213/results")
for source in sorted(Path(sys.argv[1]).glob("training__*")):
    if source.name.endswith("__world_episodes.csv"):
        continue
    content = source.read_bytes()
    if source.name == "training__pack_diffs.txt":
        assert content.endswith(b"\n\n")
        content = content[:-1]
    (dest / source.name).write_bytes(content)
PY
```

Keep databases, recordings, checkpoints and
the rest of the run directory out of version control. The
[publication tests](../../tests/test_townlet/unit/scripts/test_teaching_quality_publication.py)
check the patch separators and final newline, reconstruct fresh medians and
check action counts and energy lists against each episode.

### Wall time and space

The declared six-worker command took 4,079 seconds on the study machine.
The control jobs trained for 3,651 to 3,675 seconds each. The treatment jobs
trained for 3,856 to 3,904 seconds each. Training, evaluation and raw reports
used about 6 GiB. Allow extra space for retries and any separate analysis.
The earlier estimate for a four-core machine with three workers was about
four hours, based on 12,000-transition timing launches.

### Wiring test

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run python scripts/teaching_quality_213/train_experiment.py \
    --design smoke --out "$(mktemp -d)/smoke" --gpus "" --jobs 3
```

Two seeds, 6,000 transitions per run, four evaluation episodes. It took under five
minutes on four cores. Every file it writes is named `smoke__*` and says that it is not
a result. [`training_smoke.txt`](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/scripts/teaching_quality_213/results/training_smoke.txt) records that it ran here, with a run killed in
training and continued.

### The study's existing training runs

`training_behaviour.py` needs no checkpoint and no training. For one L0_5 run of the
study, from the repository root (`$RUN` is the study's `<out>/L0_5_dual_resource/seed42`):

```sh
uv run python scripts/teaching_quality_213/training_behaviour.py \
  --label study__L0_5__seed42 --level L0_5_dual_resource \
  --db "$RUN/train/metrics.db" --tensorboard "$RUN/train/tensorboard" \
  --recordings none --recorded-lane none \
  --bed SLEEP --energy-terminal energy_lethal_min --health-terminal health_lethal_min \
  --low-energy 0.3,0.2 --wait-steps 99 --blocks 10 \
  --initial-energy 1.0 --step-drain 0.01 --move-cost 0.02 --interact-cost 0.05 \
  --sleep-gain 0.8 --max-last-step-loss 0.067 \
  --out .cache/tq213-study-behaviour
```

For L1, change `--label`, `--level L1_full_observability` and the run folder. The other
arguments are the same on both levels (read from the study source’s `rules.yaml`,
`affordances.yaml`, `terminals.yaml` and `variables.yaml`): energy starts at 1.0, drains
0.01 a step, a move costs 0.02 more and an INTERACT 0.05 more, SLEEP restores 0.8 up to
the ceiling of 1.0, and every other affordance requires at least the energy it takes, so
the last step of a death removes at most 0.05 + 0.01 + 0.006 + 0.001. The script opens
the database read-only. If the event files were not kept, pass `--tensorboard none`.

What a study run records, and what the script can therefore say (read from the runner
at the study's commit and at this one):

| Question | Recorded? | What the script reports |
| --- | --- | --- |
| Epsilon at each batch episode | Yes, in the database | The range per tenth of the run |
| Steps, ending and extrinsic return per world | Yes, in the database | World episodes, mean steps, longer than 99 steps, ended on health |
| Did the agent reach the bed? | Position is not recorded | Successful SLEEPs per world and batch episode, from the event files: the agent stood on the bed and chose INTERACT. Visits without an INTERACT leave no trace |
| At what energy did it sleep? | Not recorded | A bound from the episode's energy budget: world episodes in which at least one SLEEP was certainly below 0.3 or 0.2 energy. It undercounts |
| Without event files | | Only lane 0's pairs of consecutive interactions, from the database's `affordance_visits` table. An episode with one SLEEP leaves no row |

The study declared no recording. Its exact counts of SLEEP at low energy
cannot be recovered. Across the six new runs the bound certified zero of
the 119 episodes where the recorded world slept below 0.3 energy. A zero
from the bound leaves that question open.

The [19 December read-only check](../../docs/experiments/teaching-quality-213-training.md#the-original-study-records)
used the six original L0_5 and L1 runs from study commit
`fa41f96785521012dbf08a1be61c315d34163031`. The archive
`hamlet-0.2.1-study-fa41f9678552.tar.gz` had SHA-256
`12b1d907975172bfb6405008281cca70874b4359f965c76f61b0a94eb1353f90`.
For each seed, the recorded checkpoint digest, training totals and execution
details matched the published study. The event directory was the one named
by the training run ID. The archive's databases and event files were read
from copies, with their checksums verified again after analysis.

To reproduce all six reports, use the command above with seeds 42, 43 and 44
on both levels. Set `$RUN` to each original run directory. Change the label
to `study__L0_5__seed<N>` or `study__L1__seed<N>`. Each label in
[`results/`](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results) has a Markdown table and a JSON summary. Its CSV, with
one row per batch episode and world, is among the [raw tables](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results). The last row for each world is a
budget cut. The summary excludes those eight cuts from completed episodes.
