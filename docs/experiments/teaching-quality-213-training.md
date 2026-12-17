# Does more exploration change what the learner finds on L0_5?

This is the third investigation step of
[issue #213](https://github.com/tachyon-beep/hamlet/issues/213). The
[first step](teaching-quality-213.md) showed that a scripted policy reaches the 1,000-step
cap on L0_5 where always waiting ends at step 99, and that the
[0.2.1 study](learning-0.2.1.md)'s trained policies behave like WAIT. The
[second step](teaching-quality-213-representation.md) showed that the declared network,
fitted with supervised labels, goes to the bed and sleeps at low energy. Neither step ran
the learner.

This step trains the declared learner on L0_5 six times: three seeds as the study trained
them and three seeds with one change to exploration. All runs are CPU-only. Nothing runs
on CUDA.

Each claim is marked **measured**, **read** or **inferred**, as in the earlier steps.

## Declared before the first training run (17 December 2026)

This section was committed before any full training run started. What had been run by
then is listed under [Cost and feasibility](#cost-and-feasibility): six launches of
about 12,000 transitions each, to time a run and to test the pipeline. No checkpoint of
theirs was evaluated.

### The question

With the study's level, learner and budget, does the learner ever meet the useful
behaviour on L0_5: being on the bed and choosing SLEEP at low energy? And does slowing
the decay of epsilon, with nothing else changed, change what the final policy does on
held-out worlds?

### Why exploration, and why this setting

The first step ranked "epsilon decays per episode, and short episodes spend it fast" as
a candidate cause it had not tested. The study's own table shows the size of it (read,
[learning-0.2.1.md](learning-0.2.1.md)):

| Level | Batch episodes in 500,000 transitions | Final training epsilon |
| --- | --- | --- |
| L0_0 | 132 to 138 | 0.501 to 0.516 |
| L0_5 | 828 to 832 | 0.0154 to 0.0158 |

How exploration is declared and resolved (read):

- The level's learner declares `behaviour: {type: epsilon_greedy, start: 1.0, end: 0.01, decay: 0.995}`
  ([`learner.yaml`](../../configs/default_curriculum/learner.yaml); L0_5 has no learner
  file of its own). These three numbers are the whole declared schedule
  (`EpsilonGreedyConfig` in
  [`learner_config.py`](../../src/townlet/config/learner_config.py)).
- `resolve_exploration_policy` copies them into `ResolvedExplorationPolicy`
  ([`exploration_policy.py`](../../src/townlet/config/exploration_policy.py)).
- Epsilon is multiplied by `decay` once for every committed batch episode and held at
  `end` (`commit_batch_episode` in the same file). It does not depend on transitions.

So an agent that dies early plays more batch episodes per transition and loses its
exploration sooner. `decay` is the one declared setting that sets how fast. The
treatment changes that number and nothing else.

### Arms

Both arms train `L0_5_dual_resource` with
[`scripts/learning_check/train_worker.py`](../../scripts/learning_check/train_worker.py),
the study's own worker, unchanged. Each run uses a copy of `configs/default_curriculum`
made by the study's `prepare_pack`, which sets `run.identity.seed`. The worker is
started with the environment the study's orchestrator gives it (`CUDA_VISIBLE_DEVICES`
empty, one thread for OpenMP, MKL and OpenBLAS). The launcher is
[`train_arm.py`](../../scripts/teaching_quality_213/train_arm.py). The study's
`run.py` is not used because it refuses a pack copy that it did not prepare itself. The
`--run-seed` flag of `run_demo.py` is not used either: the study's procedure is a pack
copy.

| Arm | `learner.behaviour.decay` | Stop rule |
| --- | --- | --- |
| Control | 0.995, as shipped | 1,000 batch episodes or 500,000 live transitions, the study's two bounds |
| Treatment | **0.9995** | 500,000 live transitions; the batch-episode bound is the level's declared 100,000 |

**The one change.** The exact difference between the treatment's pack copy and the
control's:

```diff
--- shipped/learner.yaml
+++ copy/learner.yaml
@@ -46,4 +46,4 @@
     type: epsilon_greedy
     start: 1.0
     end: 0.01
-    decay: 0.995
+    decay: 0.9995
```

**Why 0.9995.** The aim is exploration per transition comparable to what L0_0 received:
epsilon near 0.51 when the 500,000 transitions are spent. The first step measured the
mean steps per world episode around a WAIT-greedy policy at several rates on the
training roster: 39.20 at epsilon 1.0, 54.47 at 0.5, 74.29 at 0.2, 92.17 at 0.05 and
97.61 at 0.01. Interpolating between those and summing eight worlds per batch episode
predicts (inferred):

| `decay` | Predicted batch episodes | Predicted final epsilon |
| --- | --- | --- |
| 0.995 | 812 | 0.017 |
| 0.9995 | 1,320 | 0.517 |

The prediction for 0.995 is close to what the study recorded (828 to 832 and 0.015 to
0.016). The realised epsilon is an outcome and is reported. If the learner comes to
survive longer it plays fewer batch episodes and ends with a higher epsilon.

**The stop rule.** The study stopped at 1,000 batch episodes or 500,000 transitions. On
L0_5 the transitions bound first in every seed. Under the treatment the agent dies
sooner, and 1,000 batch episodes would arrive at about 360,000 transitions (inferred from
the same interpolation). That would make the amount of data a second difference between
the arms. The treatment therefore keeps the 500,000 transitions and passes the level's
declared horizon of 100,000 as the batch-episode bound, so that the transitions bind as
they do for the control. `--episodes` is the launch's stop bound only (read,
[run.md](../config-schemas/run.md)). The price is stated here: the treatment's command
differs from the control's in this argument as well as in the pack.

**What both arms share that the study did not have.** Two settings of the run envelope
differ from the shipped level, identically in both arms:

```diff
--- shipped/levels/L0_5_dual_resource/run.yaml
+++ copy/levels/L0_5_dual_resource/run.yaml
@@ -4,6 +4,13 @@
     worlds: 8
     episodes: 100000
   envelope:
-    checkpoint_interval: 5000
-    recording: null
+    checkpoint_interval: 100
+    recording:
+      output_dir: recordings
+      max_queue_size: 10000
+      compression: lz4
+      criteria:
+        periodic:
+          interval: 1
+      lane: 0
     output_subdir: L0_5_dual_resource
```

For seeds 43 and 44 the copy's `seed` line differs as well, as in the study's copies.
The recording supplies the
per-step record of one world that the training measures below need. The checkpoint
interval lets an interrupted run continue. The envelope is not part of the run's
identity (read, [run.md](../config-schemas/run.md)), and neither setting changed a
single recorded value in the short launches below (measured). The `pack.diff` of every
run is recorded with the results.

**What this does not test.** The intrinsic reward, replay, the learning rate, the
network, the reward, the level and the transition budget are unchanged. One value of
one setting is tried. A schedule that explores widely and then anneals to a low epsilon
inside the budget is not tried. The treatment's final checkpoint comes from a learner
that was still acting at random about half the time.

### Seeds, budget and cohorts

- **Training seeds.** 42, 43 and 44 in both arms, the study's seeds. Six training runs
  in all. No arm or seed will be added after results are seen.
- **Budget.** 500,000 live transitions per run, the study's budget.
- **Training roster.** Worlds `w0` to `w7` with the run's seed, as the level declares.
- **Study cohort.** Worlds `eval0` and `eval1`, evaluation seed 1042, episode sequences
  1 to 10: 20 world episodes. This is the study's cohort and the first step's. It is
  used for the check that the control reproduces the study, and reported for both arms.
- **Fresh cohort.** The same two worlds and seed, episode sequences **31 to 50**: 40
  world episodes. The first step used sequences 1 to 10 and the second step 11 to 30.
  No policy, threshold or network has been run, fitted or chosen on 31 to 50. The
  decision rule reads this cohort only.

The evaluator always starts at sequence 1, so one evaluation of 50 episodes covers
both cohorts. Starts and exploration draws depend on the seed, the world and the
sequence, not on earlier episodes (read, first step). The run checks that the first ten
episodes of a 50-episode evaluation equal the study worker's 10-episode evaluation of
the same checkpoint.

### Measures

**(a) During training.** Two sources, reported per seed and per tenth of the transition
budget, with the batch-episode range and the epsilon range of each tenth.

*All eight worlds, from what the study's worker already writes.* The metrics database
holds, per batch episode, epsilon at entry and, per world, steps, the terminal and the
extrinsic return. The TensorBoard events hold, per world and batch episode, the number
of successful interactions with each affordance. Reported: world episodes; world
episodes with at least one SLEEP; SLEEPs; world episodes longer than 99 steps; world
episodes that ended on the health terminal; mean steps. The energy at which a SLEEP
happened is **not** recorded for all worlds. Survival beyond 99 steps is not a
substitute at high epsilon: under uniform random actions the first step found a SLEEP
below 0.3 energy in 12 of 200 world episodes and none that outlasted 99 steps.

*World `w0`, from the recording.* Each step's position, meters, action, legal mask and
Q-values. Reported:

- decisions taken on the bed, and SLEEPs;
- SLEEPs with energy below 0.3 before the action, the line the first step's exploration
  table used, and below 0.2, the study's low-energy line;
- episodes with at least one SLEEP below 0.3 energy. This count over the whole run is
  **K**, used by the rule;
- what the network ranked first among the legal actions, whatever was played: on the
  bed below 0.3 energy, the share of decisions where that was INTERACT; off the bed, the
  share where it was WAIT and the share where it was a move that brought the agent
  nearer the bed.

One world is an eighth of the data. The SLEEP counts of `w0` are checked against the
all-worlds source.

**(b) Held-out evaluation.** The stock evaluator, `evaluate_policy`, with the final
checkpoint of each run, at the declared evaluation exploration of 0.01 and with
exploration off (epsilon 0), side by side. Per seed, world and episode: steps, extrinsic
return, the terminal, action counts, SLEEPs and the energy at each. Per seed and cohort:
mean and median steps, mean return, wins, ties and losses against WAIT on the same
starts, and the number of world episodes in each band:

| Band | Steps | Reference mark (measured, first step) |
| --- | --- | --- |
| `wait` | 99 or fewer | WAIT lasts 99 |
| `energy` | 100 to 180 | sleeping alone ends at 175 to 178 |
| `partial` | 181 to 999 | |
| `cap` | 1,000 | the scripted policy |

The study's three evaluations (trained at 0.01, the uniform baseline and WAIT, ten
episodes) are also run for every checkpoint with the study's `eval_worker.py`,
unchanged. WAIT and the uniform baseline are evaluated on the fresh cohort too.

### Decision rule

The rule reads the **greedy** evaluation on the **fresh cohort**: a seed is *above WAIT*
if its median over the 40 world episodes is more than 99 steps. The evaluation at 0.01
is reported beside it, and any seed where the two fall on different sides of 99 is
named.

- **The control is valid** if no control seed is above WAIT and the control passes the
  check under [Controls](#controls-for-the-pipeline).
- **A. Exploration alone changes the outcome.** The control is valid and all three
  treatment seeds are above WAIT. The band of each seed says how far: `energy` means
  the policy sleeps and still dies of health.
- **B. The learner meets the paying step and does not keep it.** The control is valid,
  no treatment seed is above WAIT, and **K is at least 20 in every treatment seed**.
  That would point away from the amount of exploration and towards credit assignment,
  replay or the reward. This experiment cannot separate those three.
- **C. The learner does not meet it even with more exploration.** The control is valid,
  no treatment seed is above WAIT, and K is below 20 in some treatment seed. That would
  point at how rare the sequence stays under uniform exploration.
- **Mixed.** One or two treatment seeds are above WAIT. No verdict. The seeds are
  reported one by one.

K is expected to be about 8 for a control seed and 26 to 80 for a treatment seed, from
the first step's rates of 2% of world episodes at epsilon 0.5 and 6% at 1.0 (inferred).
C is therefore unlikely before the fact. It is there in case the prediction is wrong.

The paired difference in mean steps, treatment minus control for the same seed, is
reported with its mean, sample SD and the descriptive interval the study used. It
decides nothing.

**What a null result will and will not show.** If the treatment is not above WAIT in any
seed, then this one slower decay, at this budget, did not change the outcome on this
level for these three seeds. It would not show that exploration is irrelevant: other
schedules, exploration that is not uniform, and longer budgets are untested. Three seeds
and 40 world episodes cannot rule out a small effect.

**What a positive result will and will not show.** A verdict of A is evidence about this
one change on this level. It is not a recommendation to change the level or the shipped
learner, and it says nothing about L1.

### Controls for the pipeline

The control arm repeats the study's L0_5 runs. The study ran on CPU with the same
PyTorch and NumPy versions as here (read: `2.15.0+cu132` and `2.5.5` in the study's
JSON; measured here). Its Python was 3.14.10 and this one is 3.14.6. Since the study,
92 files under `src` have changed; `configs/default_curriculum` and
`scripts/learning_check` have not (measured with `git diff --stat` against the study's
commit).

Two levels of agreement are possible, and the first is not required:

1. **The same run.** A control seed's batch episodes, transitions and optimizer updates
   equal the study's (828, 499,994 and 18,765 for seed 42; 830, 499,993 and 18,187 for
   43; 832, 500,000 and 18,835 for 44). Its study-cohort evaluation should then equal
   the study's.
2. **Close enough.** On the study cohort, each control seed's mean steps at 0.01 is
   between 96 and 104 and its WAIT share is at least 0.90, and its greedy median is 99
   or less on both cohorts. The study's seeds gave 100.3, 100.3 and 99.95 steps and WAIT
   shares of 0.949 to 0.982, and waited on every greedy decision. The first step's
   stand-ins put WAIT with 1% noise at 96.85 and "sleep on the bed, otherwise WAIT" at
   100.3. One lucky episode moves the mean by about 3.

If a control seed fails the second level, the control did not reproduce the study. The
arms are still reported side by side, no verdict A, B or C is issued, and the finding is
that the study's L0_5 outcome does not repeat on this machine and code.

WAIT and the uniform baseline must equal the study's values on the study cohort (99.0
and 39.9 steps), as they did in the first step.

### Cost and feasibility

Measured on a 4-core machine with one thread per process, before this declaration. Each
launch trained L0_5 seed 42 for 12,000 transitions. None is a result.

| Launch | Edits to the pack copy | Batch episodes | Transitions | Optimizer updates | Seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| 1, alone | none | 39 | 11,994 | 441 | 156 |
| 2, three at once | none | 39 | 11,994 | 441 | 148 |
| 3, three at once | recording on world 0 | 39 | 11,994 | 441 | 150 |
| 4, three at once | `decay: 0.9995` | 39 | 11,998 | 454 | 143 |
| 5, two at once | recording, checkpoint every 10 | 39 | 11,994 | 441 | 146 |
| 6, two at once | as 5, worker killed with SIGKILL after 85 s, then started again | 39 | 11,994 | 441 | 73 after the restart |

- **Speed.** About 80 transitions per second per process, alone or three at once. One
  run of 500,000 transitions should take about 1.75 hours and six runs, three at a
  time, about 3.5 hours. That is under the 10 hours allowed for training.
- **Memory.** The largest worker used 0.94 GB. The replay buffer was a tenth full.
- **Determinism.** Launches 1 and 2 agree on every recorded value: per batch episode
  the clocks and the mean TD error, and per world the steps, terminal and extrinsic,
  intrinsic and total reward.
- **The envelope does not change training.** Launches 3 and 5 agree with launch 1 on
  all of those values. Launch 3 used a recording queue of 1,000 and the declared runs
  use 10,000: the recorder raises an error when its queue is full (read), and an episode
  at the cap has 1,000 frames.
- **Resume.** With the shipped interval of 5,000 batch episodes a run of about 830
  publishes no checkpoint before its last, and the study's protocol trains an
  interrupted run again from the start. With an interval of 10, launch 6 was killed
  after its second checkpoint and continued from batch episode 20. Its recorded values
  equal launch 1's on every row.
- Launch 4 was used for its speed only. Its checkpoint was not evaluated and 0.9995 had
  been chosen before it ran.

### How the runs are managed

- Three training processes at a time. Evaluations run one process per checkpoint and
  setting, at most three at once.
- An interrupted run is started again in place and continues from its last checkpoint.
  Every launch of every run is listed in its `launches.txt`. A run that was resumed is
  named in the results.
- Checkpoints, databases, recordings and pack copies stay outside the repository. The
  results recorded under
  [`scripts/teaching_quality_213/results/`](../../scripts/teaching_quality_213/results/)
  carry no absolute paths.

### Amendments

A change to anything above is committed separately and dated. If it is made before any
held-out result it could affect has been read, it says so. If it is made after, it is
labelled as such and its results are reported apart from the declared ones.
