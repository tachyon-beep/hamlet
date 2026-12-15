# Held-out learning study for 0.2.1

Across three training seeds, L0_0 reached the cap every time. L0_5 averaged
1.18 more steps than always waiting and L1 averaged 2.15 fewer. L0_5 cleared
the test for episode length, but its 96.1% WAIT share limits what the small
increase says about learning to use the available actions.

The two Delirium arms both reached the cap with zero decisions below the
energy threshold. The comparison cannot tell us how the policies would behave
in an energy crisis. The small difference in energy when choosing SLEEP passed
the exploratory range rule. Its paired interval includes zero. That secondary
diagnostic does not answer the low-energy question.

## How to read the results

The [protocol](../../scripts/learning_check/PROTOCOL.md) fixes the budget,
metrics and decision rules. See the [per-seed data](learning-0.2.1.json) for
precise values, checkpoint digests, software versions and training clocks.
The run used [study commit `fa41f9678552`](https://github.com/tachyon-beep/hamlet/commit/fa41f96785521012dbf08a1be61c315d34163031),
including the merged [release schema](https://github.com/tachyon-beep/hamlet/pull/207).
The harness observes live choices in addition to the stock evaluation readings.

All 12 checkpoints matched the recorded frontiers and transition totals.
An independent calculation reconciled 5,847 committed training batches and
5,999,964 live transitions with 233,723 optimizer updates. Each final training
batch hit its transition budget. Its truncated lanes contributed training
steps and no completed-world measure. The comparisons below use 36 evaluation
reports covering 720 world episodes and 166,190 live choices.

Each baseline repeats on the same evaluation seed and worlds. Its zero spread
across checkpoints supplies no additional independent evidence. All three L1
seeds also gave the same average duration on this cohort. The zero-width
intervals describe those observations alone.

## Scores on the fixed cohort

Training used seeds 42, 43 and 44, eight worlds and 12 concurrent CPU jobs.
Each policy ran ten episodes in each of `eval0` and `eval1` with evaluation seed
1042 and a 1,000-step cap. The trained policy used the declared evaluation
exploration rate of 0.01. WAIT and uniform baselines bypassed the network.

The primary score is the declared mean episode length in live transitions. Extrinsic return is a separate historical comparison. Each cell shows mean ± sample SD across training seeds.

| Arm | Policy | Episode length | Extrinsic return | Success | Failure | Cap | WAIT share |
|---|---|---|---|---|---|---|---|
| L0_0_minimal | trained | 1000.00 ± 0.00 | 978.25 ± 5.23 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.196 ± 0.214 |
| L0_0_minimal | random | 48.45 ± 0.00 | 26.02 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.174 ± 0.000 |
| L0_0_minimal | wait | 101.00 ± 0.00 | 49.50 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.000 ± 0.000 |
| L0_5_dual_resource | trained | 100.18 ± 0.20 | 65.95 ± 0.52 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.961 ± 0.018 |
| L0_5_dual_resource | random | 39.90 ± 0.00 | 27.96 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.119 ± 0.000 |
| L0_5_dual_resource | wait | 99.00 ± 0.00 | 64.99 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.000 ± 0.000 |
| L1_full_observability | trained | 96.85 ± 0.00 | 63.70 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.987 ± 0.000 |
| L1_full_observability | random | 36.00 ± 0.00 | 25.15 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.113 ± 0.000 |
| L1_full_observability | wait | 99.00 ± 0.00 | 64.99 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.000 ± 0.000 |
| L0_0_delirium_L0_5 | trained | 1000.00 ± 0.00 | 1002.87 ± 2.48 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.038 ± 0.036 |
| L0_0_delirium_L0_5 | random | 48.45 ± 0.00 | 37.21 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.174 ± 0.000 |
| L0_0_delirium_L0_5 | wait | 101.00 ± 0.00 | 75.75 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.00 ± 0.00 | 1.000 ± 0.000 |

## Trained policies against the stronger declared baseline

A pass requires every trained seed to exceed the entire baseline range and the mean paired margin to exceed twice the sample SD of the differences. The 95% paired t intervals are descriptive. The small training sample and fixed evaluation worlds limit generalization.

| Level | Metric | Baseline | Margin | 95% interval | 2 SD | Result |
|---|---|---|---|---|---|---|
| L0_0_minimal | episode_length | wait | 899.000 | [899.000, 899.000] | 0.000 | pass |
| L0_0_minimal | return | wait | 928.747 | [915.751, 941.743] | 10.463 | pass |
| L0_5_dual_resource | episode_length | wait | 1.183 | [0.681, 1.685] | 0.404 | pass |
| L0_5_dual_resource | return | wait | 0.962 | [-0.328, 2.252] | 1.039 | fail |
| L1_full_observability | episode_length | wait | -2.150 | [-2.150, -2.150] | 0.000 | fail |
| L1_full_observability | return | wait | -1.292 | [-1.292, -1.292] | 0.000 | fail |

## Delirium in the L0_0 world

The treatment uses the L0_5 extrinsic reward, curiosity weight expression and base weight. Low exposure counts the fraction of live decisions with pre-action energy below 0.2. Zero exposure leaves low-energy decisions untested. Energy after an action and during training can still fall below 0.2.

| Arm | Low steps by seed | Low exposure | SLEEP rate when low | Energy at SLEEP |
|---|---|---|---|---|
| L0_0_minimal | [0, 0, 0] | 0.0000 ± 0.0000 | n/a | 0.981 ± 0.002 |
| L0_0_delirium_L0_5 | [0, 0, 0] | 0.0000 ± 0.0000 | n/a | 0.987 ± 0.004 |

| Metric | Pairs | Control − treatment | 95% interval | Pooled SD | Separate ranges | Contrast |
|---|---|---|---|---|---|---|
| low_exposure | 3 | 0.0000 | [0.000, 0.000] | 0.0000 | False | untested |
| low_use_rate | 0 | n/a | n/a | n/a | n/a | fewer than two matched seeds with both values |
| meter_at_use_mean | 3 | -0.0058 | [-0.018, 0.007] | 0.0029 | True | present |
| episode_length | 3 | 0.0000 | [0.000, 0.000] | 0.0000 | False | not detected |
| success_rate | 3 | 0.0000 | [0.000, 0.000] | 0.0000 | False | not detected |
| failure_rate | 3 | 0.0000 | [0.000, 0.000] | 0.0000 | False | not detected |
| cap_rate | 3 | 0.0000 | [0.000, 0.000] | 0.0000 | False | not detected |

## Committed training runs

| Arm | Seed | Episodes | Live steps | Optimizer updates | Final ε | Steps per world, first 10% → last 10% |
|---|---|---|---|---|---|---|
| L0_0_minimal | 42 | 133 | 499994 | 21118 | 0.513 | 57 → 956 |
| L0_0_minimal | 43 | 138 | 499995 | 21028 | 0.501 | 56 → 946 |
| L0_0_minimal | 44 | 132 | 499999 | 21029 | 0.516 | 53 → 919 |
| L0_5_dual_resource | 42 | 828 | 499994 | 18765 | 0.016 | 39 → 97 |
| L0_5_dual_resource | 43 | 830 | 499993 | 18187 | 0.016 | 40 → 97 |
| L0_5_dual_resource | 44 | 832 | 500000 | 18835 | 0.015 | 39 → 96 |
| L1_full_observability | 42 | 851 | 499997 | 17396 | 0.014 | 36 → 96 |
| L1_full_observability | 43 | 849 | 499997 | 17301 | 0.014 | 37 → 96 |
| L1_full_observability | 44 | 848 | 499999 | 17418 | 0.014 | 35 → 96 |
| L0_0_delirium_L0_5 | 42 | 134 | 499998 | 20779 | 0.511 | 58 → 911 |
| L0_0_delirium_L0_5 | 43 | 138 | 499998 | 20867 | 0.501 | 55 → 913 |
| L0_0_delirium_L0_5 | 44 | 134 | 500000 | 21000 | 0.511 | 53 → 966 |

## Timings including contention from concurrent runs

| Arm | Seed | Step | Device | Job limit | Wall s | Live steps | Steps/s |
|---|---|---|---|---|---|---|---|
| L0_0_minimal | 42 | train | cpu | 12 | 4290 | 499994 | 116.5 |
| L0_0_minimal | 42 | eval_trained | cpu | 12 | 99 | 20000 | 202.1 |
| L0_0_minimal | 42 | eval_random | cpu | 12 | 11 | 969 | 91.8 |
| L0_0_minimal | 42 | eval_wait | cpu | 12 | 15 | 2020 | 131.1 |
| L0_0_minimal | 43 | train | cpu | 12 | 4269 | 499995 | 117.1 |
| L0_0_minimal | 43 | eval_trained | cpu | 12 | 97 | 20000 | 205.5 |
| L0_0_minimal | 43 | eval_random | cpu | 12 | 8 | 969 | 120.7 |
| L0_0_minimal | 43 | eval_wait | cpu | 12 | 15 | 2020 | 132.5 |
| L0_0_minimal | 44 | train | cpu | 12 | 4309 | 499999 | 116.0 |
| L0_0_minimal | 44 | eval_trained | cpu | 12 | 108 | 20000 | 185.0 |
| L0_0_minimal | 44 | eval_random | cpu | 12 | 10 | 969 | 100.5 |
| L0_0_minimal | 44 | eval_wait | cpu | 12 | 14 | 2020 | 141.8 |
| L0_5_dual_resource | 42 | train | cpu | 12 | 4533 | 499994 | 110.3 |
| L0_5_dual_resource | 42 | eval_trained | cpu | 12 | 11 | 2006 | 187.8 |
| L0_5_dual_resource | 42 | eval_random | cpu | 12 | 7 | 798 | 119.6 |
| L0_5_dual_resource | 42 | eval_wait | cpu | 12 | 11 | 1980 | 184.6 |
| L0_5_dual_resource | 43 | train | cpu | 12 | 4454 | 499993 | 112.3 |
| L0_5_dual_resource | 43 | eval_trained | cpu | 12 | 12 | 2006 | 165.3 |
| L0_5_dual_resource | 43 | eval_random | cpu | 12 | 7 | 798 | 118.7 |
| L0_5_dual_resource | 43 | eval_wait | cpu | 12 | 12 | 1980 | 161.9 |
| L0_5_dual_resource | 44 | train | cpu | 12 | 4525 | 500000 | 110.5 |
| L0_5_dual_resource | 44 | eval_trained | cpu | 12 | 11 | 1999 | 177.2 |
| L0_5_dual_resource | 44 | eval_random | cpu | 12 | 7 | 798 | 116.1 |
| L0_5_dual_resource | 44 | eval_wait | cpu | 12 | 11 | 1980 | 174.0 |
| L1_full_observability | 42 | train | cpu | 12 | 4447 | 499997 | 112.4 |
| L1_full_observability | 42 | eval_trained | cpu | 12 | 15 | 1937 | 132.3 |
| L1_full_observability | 42 | eval_random | cpu | 12 | 6 | 720 | 114.8 |
| L1_full_observability | 42 | eval_wait | cpu | 12 | 13 | 1980 | 157.4 |
| L1_full_observability | 43 | train | cpu | 12 | 4397 | 499997 | 113.7 |
| L1_full_observability | 43 | eval_trained | cpu | 12 | 18 | 1937 | 107.9 |
| L1_full_observability | 43 | eval_random | cpu | 12 | 10 | 720 | 75.5 |
| L1_full_observability | 43 | eval_wait | cpu | 12 | 16 | 1980 | 120.3 |
| L1_full_observability | 44 | train | cpu | 12 | 4404 | 499999 | 113.5 |
| L1_full_observability | 44 | eval_trained | cpu | 12 | 17 | 1937 | 117.0 |
| L1_full_observability | 44 | eval_random | cpu | 12 | 9 | 720 | 78.8 |
| L1_full_observability | 44 | eval_wait | cpu | 12 | 15 | 1980 | 135.6 |
| L0_0_delirium_L0_5 | 42 | train | cpu | 12 | 4318 | 499998 | 115.8 |
| L0_0_delirium_L0_5 | 42 | eval_trained | cpu | 12 | 107 | 20000 | 187.6 |
| L0_0_delirium_L0_5 | 42 | eval_random | cpu | 12 | 10 | 969 | 98.0 |
| L0_0_delirium_L0_5 | 42 | eval_wait | cpu | 12 | 13 | 2020 | 151.4 |
| L0_0_delirium_L0_5 | 43 | train | cpu | 12 | 4295 | 499998 | 116.4 |
| L0_0_delirium_L0_5 | 43 | eval_trained | cpu | 12 | 107 | 20000 | 186.3 |
| L0_0_delirium_L0_5 | 43 | eval_random | cpu | 12 | 10 | 969 | 95.1 |
| L0_0_delirium_L0_5 | 43 | eval_wait | cpu | 12 | 15 | 2020 | 132.0 |
| L0_0_delirium_L0_5 | 44 | train | cpu | 12 | 4391 | 500000 | 113.9 |
| L0_0_delirium_L0_5 | 44 | eval_trained | cpu | 12 | 97 | 20000 | 205.3 |
| L0_0_delirium_L0_5 | 44 | eval_random | cpu | 12 | 7 | 969 | 138.0 |
| L0_0_delirium_L0_5 | 44 | eval_wait | cpu | 12 | 11 | 2020 | 189.2 |

## Follow-up checks

These checks were chosen after seeing the results. The original scores,
decision rule and [per-seed data](learning-0.2.1.json) above are unchanged.

### One shared episode accounts for the L0_5 advantage

The comparison pairs records by world ID and episode sequence.
WAIT lasted 99 steps in each case. In every seed L0_5 beat WAIT once, tied
six times and lost 13 times. The median difference was −2 steps. All successful
SLEEP interactions occurred in the same case, `eval1` episode 4.

| Training seed | Steps in that case | Extra steps over WAIT | SLEEP interactions | Total difference in the other 19 cases | Mean difference over all 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 165 | 66 | 69 | −40 | +1.30 |
| 43 | 165 | 66 | 10 | −40 | +1.30 |
| 44 | 158 | 59 | 69 | −40 | +0.95 |

The mean gain holds for the declared cohort. The three seeds encountered the
same favorable episode, so they provide little evidence for a gain on new worlds.

### Evaluation with exploration turned off

The declared evaluation policy uses epsilon 0.01. A second evaluation of the
same checkpoints changed only that setting to zero. It kept the same evaluation
seed, world IDs, episode sequences and cap. No policy was retrained.

| Arm | Mean steps at ε = 0 | WAIT decisions | Episodes at the cap |
| --- | ---: | ---: | ---: |
| L0_0 control | 1,000 | 11,923 / 60,000 | 60 / 60 |
| L0_0 treatment | 1,000 | 2,091 / 60,000 | 60 / 60 |
| L0_5 | 99 | 5,940 / 5,940 | 0 / 60 |
| L1 | 99 | 5,940 / 5,940 | 0 / 60 |

Every greedy L0_5 and L1 policy chose WAIT throughout. Each world episode
matched the constant baseline's length, terminal and extrinsic return.
The small L0_5 gain at epsilon 0.01 therefore depends on allowing exploration
in this evaluation. There is no evidence here for a better greedy strategy
on either of those levels.

To repeat this check after running the [protocol](../../scripts/learning_check/PROTOCOL.md),
select a run directory and use its final publication. For example, from the repository root
with the training environment active, run the following for L0_5 seed 42.

```bash
run=.cache/a09-frozen/L0_5_dual_resource/seed42
checkpoint=$(python -c 'import json,sys; print(json.load(sys.stdin)["final_checkpoint"])' < "$run/train/train_summary.json")
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python scripts/evaluate_policy.py \
  --config "$run/pack" --level L0_5_dual_resource --checkpoint "$checkpoint" \
  --episodes 10 --epsilon 0
```

### What was held out

All evaluations used distinct world IDs and a different seed from training.
The layout generator was shared. Replaying the [grid sampler](../../src/townlet/environment/arena_placement.py)
with each recorded seed, world ID and episode sequence reconstructs the ordered
affordance locations and agent spawn cell.

Each L0_0 arm trained on all 72 possible SLEEP and spawn pairs in the 3×3 room
for every seed. The 20 evaluation episodes used 18 distinct pairs, all familiar.
Reaching the cap here does not demonstrate success on unseen layouts. L0_5 and L1
each had 20 distinct evaluation layouts. None matched an entire training layout
for that level in these runs.
