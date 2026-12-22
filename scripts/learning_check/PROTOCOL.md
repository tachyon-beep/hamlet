# Held-out learning check

This protocol retains the questions and budgets from the
[0.2.1 study](../../docs/experiments/learning-0.2.1.md). Current runs use
the checkpoint and measure formats of this checkout. The published results
describe the original experiment.

## Questions

1. Does a trained policy beat both declared baselines on the level's **episode length**?
   Report the historical extrinsic return comparison separately.
2. In the same L0_0 world, does the Delirium treatment change **low-energy exposure**?
   The prediction is more exposure under the original reward settings.

The December 2026 check used ten episodes on eight **training** worlds per checkpoint.
This repeat uses the two **held-out** worlds in the shipped
[evaluation declaration](../../configs/default_curriculum/evaluation.yaml).
The roster, selection of a declared measure and schema changed together. A difference
between studies cannot isolate a cause.

## Training

Start from a clean checkout. Use the same Python environment for the orchestrator
and workers. Both import Townlet from the checkout's `src` directory.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
  uv run python scripts/learning_check/run.py --repo . --out .cache/a09-frozen --gpus '' --jobs 12
```

Each arm trains one fresh `DemoRunner` per seed **42, 43, 44**. Each of the twelve
jobs copies `configs/default_curriculum`, excluding compiled artifacts, and sets
`run.identity.seed`. The three reference levels keep all their other declarations.

| Arm | Physical level | Reward settings |
| --- | --- | --- |
| `L0_0_minimal` | L0_0 | Original, also the A/B control |
| `L0_5_dual_resource` | L0_5 | Original |
| `L1_full_observability` | L1 | Original |
| `L0_0_delirium_L0_5` | L0_0 | Three changes from L0_5 |

For the treatment, L0_5 supplies its level drive and its pack-level learner.
The harness checks that the donor differs only in the three settings below.
The world rules, affordances, observation model, architecture, optimizer and
training budget stay fixed. This tests the joint treatment. It cannot separate
the effects of individual settings.

| Setting | Control | Treatment |
| --- | --- | --- |
| Drive step term `alive` | `1.0 * energy * health` | `0.01 + 0.5 * energy + 0.5 * health` |
| `learner.intrinsic.weight` | `1.0` | `where(energy >= 0.2, 1.0, 0.0)` |
| `learner.intrinsic.base_weight` | 0.5 | 0.1 |

Stop at **1,000 batch episodes or 500,000 live world transitions**, whichever
binds first. Training uses eight worlds (`w0` through `w7`). The runner stops
before a vector step that would exceed the budget. Up to seven transitions can
remain unused. A budget cut commits its nonempty batch. The final checkpoint
must agree with both the committed database frontier and the live-transition
total. Use that checkpoint only, with at least one successful optimizer update
in every full study run. No selection by score, further tuning or early looks
at held-out outcomes decide the horizon.

Report the actual batch count, transitions, optimizer updates and final training
epsilon. The training trend is live transitions per world in the first and last
10% of committed batches, rounded down to whole batches with a minimum of one.
That descriptive trend includes any final budget cut. Epsilon can differ across
arms because one long batch consumes more transitions.

## Evaluation and matching

Use [the stock evaluator](../../docs/config-schemas/evaluation.md) with no overrides.
Every policy starts at episode sequence 1, with evaluation seed **1042**, ten
episodes in each of `eval0` and `eval1`, and a 1,000-step cap. Each checkpoint
therefore contributes 20 world episodes per policy. Evaluation curiosity starts
fresh and updates reward statistics only.

| Policy | Selection |
| --- | --- |
| Trained | Declared `greedy_eval` view, epsilon 0.01 |
| `random` | Declared `uniform_legal` baseline |
| `wait` | Declared `constant` baseline taking `WAIT` |

The baselines bypass network decisions. Each policy report must identify the
same source run, checkpoint digest, save sequence and next episode for its arm
and seed. Match evaluation worlds in order, episode sequences, physical identity
within each level, seed, protocol, cap and measure declarations. Check training
and evaluation worlds are disjoint. The A/B pair shares physical identity and
has different reward identities. Matching preserves the initial conditions and
world-keyed random draws. Different actions can lead to different future states.
For each fixed baseline on the same physical level, require identical per-world
episode lengths and action counts across seeds, including both Delirium arms.
Rewards may differ when settings differ. Action counts cannot establish order.

## Measurements

- **Episode length** uses the authored `episode_length` aggregate, with higher
  values preferred. Each episode averages final live transitions over the two
  worlds. Check both samples and their aggregate, then average the ten episode
  scores per training seed. A time cap contributes a full sample.
- **Extrinsic return** uses the evaluator's mean declared metric reward.
- **Endings** count authored stops and time caps separately, each divided by
  all world episodes. A selected stop takes priority on the final allowed tick.
  Every named match remains in the world event history. The WAIT share divides
  WAIT actions by live decisions.
- **Low-energy exposure** divides live decisions with pre-action energy
  below 0.2 by all live decisions within one checkpoint. A read-only observer
  records energy, action legality and successful SLEEP interactions per world
  and episode, including the final live decision. Reject any illegal action.
  Report SLEEP successes per low-energy step and mean energy at successful SLEEP.
  A zero denominator makes the corresponding diagnostic undefined.
  This diagnostic measures opportunities to act at low energy. Even with zero
  pre-action exposure in evaluation, an action can push energy below 0.2 before
  the curiosity calculation, or training can visit low-energy states.

## Comparison and uncertainty

The independent unit is the training seed. Average within each seed first and
report the three values, their mean and sample SD. Repeated episodes and the
same fixed baseline evaluated against different checkpoints add no independent
training seeds. The results condition on a single evaluation seed and two worlds.

For each reference level, evaluate episode length and return separately.
Select the baseline with the higher mean over seeds, choosing random on an exact
tie. Compute trained minus that baseline for each matched seed. The historical
rule passes only if the lowest trained value exceeds the highest value for that
baseline and the mean paired difference exceeds twice its sample SD.

For Delirium, subtract treatment from control for each matched seed. Keep only
complete pairs for an undefined secondary diagnostic and report their count.
With fewer than two pairs leave that contrast undefined. The historical rule
detects a contrast when the two ranges are disjoint and the absolute mean
difference exceeds twice the square root of the mean of the two sample variances.
Report its sign either way. If neither trained arm goes below 0.2, record the
mechanism as **untested** even though observed exposure is zero in both arms.

For exactly three pairs, give the descriptive 95% paired t interval as mean
difference ± 4.30265 × sample SD of the differences / √3. Its normality
assumption is hard to assess with three seeds. The decision rules are heuristics.
The intervals make no adjustment for baseline selection or multiple comparisons.
They quantify seed variation conditional on this fixed cohort.

## Outputs and recovery

- `experiment.json` binds the output directory to the source revision, any source
  or config edits, harness and protocol digests, arms, seeds, budgets, device
  list and thread settings. Workers share the output lock. If the orchestrator
  exits, a restart waits for the last worker to exit by refusing concurrent use.
- Each `<arm>/seed<N>/` contains the pack copy, training logs, `train/metrics.db`,
  checkpoint and digest, `train/train_summary.json` and three `eval_*.json`
  reports. The reports retain the native evaluation fields plus `behaviour`.
- `results.json` uses `learning-check-v4` and includes per-seed values, matched
  differences, versions, identities, checkpoint digests and timings. Each timing
  identifies its original worker's device, visible GPUs, versions and job limit.
  The current invocation's job limit is reported separately. `results.md`
  presents the comparisons and training costs. Keep raw run files local because
  the evaluator and logs include local paths.

Run the same command again to resume. Completed training and evaluations are
reused after matching their evidence. Before filling a missing policy, verify the
checkpoint and digest against the receipt and reread the committed database.
The `training-summary-v2` worker record includes the launch receipt, the
saved training evidence and the database's recorded launch. A repeat at an
already reached limit records zero new work at exactly the same save. The
database retains the launch that earned those totals. Inspection and requests
too short for a first tick produce no study completion record.
Reconcile the batch clocks, world counts, events, rewards and diagnostics
against the detailed rows before publishing. An interrupted worker preserves its
last verified checkpoint and writes `interrupted.json` on graceful shutdown.
A hard kill can leave fewer files. Without the completion receipt the next run
archives the unfinished training and any evaluations under `incomplete-*`,
then retrains that seed from scratch. A failed worker prevents publication of a
new aggregate. Training and evaluation timeouts are eight and four hours per
worker. Adjust `--jobs` to available memory and cores. On Linux,
`--min-avail-gib 10` delays new workers when available memory is below 10 GiB.

For a short wiring check, use a separate output directory and append
`--seeds 84 --eval-episodes 1 --max-world-steps L0_0_minimal=1200,L0_5_dual_resource=1200,L1_full_observability=1200`.
The report marks the reduced design as diagnostic.
