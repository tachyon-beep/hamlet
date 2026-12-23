# Can the declared network represent the scripted strategy on L0_5 and L1?

This is the second investigation step of
[issue #213](https://github.com/tachyon-beep/hamlet/issues/213). The
[first step](teaching-quality-213.md) showed that a hand-written policy, `priority`,
reaches the 1,000-step cap on both levels where always waiting lasts 99 steps. It left
open whether the declared brain can compute that policy from the declared observation at
all, and whether it can use money, which enters the observation divided by 999,999.

This step fits the declared brain to `priority`'s actions with supervised labels and no
reinforcement learning. Nothing is trained with rewards, no checkpoint is loaded and all
runs are CPU-only.

Each claim is marked **measured**, **read** or **inferred**, as in the first step.

## Declared before the first fit (17 December 2026)

This section was committed before any network was fitted and before the new held-out
cohort was opened. Three things had been run by then, none of them a fit (measured):

- The declared brain was built for both levels. It has the same shape on both: three
  linear layers, 102 → 256 → 128 → 10, with ReLU between them, 60,554 parameters.
- 500 optimiser steps on random numbers, to time a step (3.4 ms at batch 1,024).
- A check on the training roster that opening and closing an episode without stepping
  gives the next episode the same spawn cells and layouts as playing it through (equal for
  three episodes of eight worlds on both levels).

### The question

Can the declared network, reading the declared observation and choosing by the declared
masked greedy rule, reproduce `priority` well enough to reach the cap? And does it get the
decisions that depend on money right?

### The network and how it is fitted

- **Network (read).** `NetworkFactory.build` with the level's compiled `brain`
  declaration, the world's `observation_dim`, `action_dim` and `token_spec`. This is the
  call `VectorizedPopulation` makes for its Q-network. Nothing is hand-written.
- **Observation (read).** The observation rows the world returns, unchanged.
- **Action choice (read).** `q.masked_fill(~legal, -inf).argmax()`, the expression in
  `VectorizedPopulation.select_greedy_actions`, with the world's own legal-action mask.
- **Fit.** The brain's head is a Q head with ten outputs. Its greedy choice depends only
  on which legal output is largest. The fit therefore treats the ten outputs as scores
  and minimises cross-entropy between a softmax over the legal outputs and the teacher's
  action. Any weights this finds are weights of the declared architecture under which the
  declared greedy rule picks the teacher's action. That is what representing the policy
  means here. It does not ask the outputs to be action values, so it tests neither
  Q-learning nor whether the network can represent the strategy's action values finely
  enough for their argmax to be right.
- **Teacher.** `priority` from `policies.py`, unchanged. It keeps no memory, so its
  action is a function of one observation row and one mask, and any state can be labelled.
- **Optimiser.** Adam with the learner's declared betas (0.9, 0.999), epsilon (1e-8) and
  no weight decay. The learning rate is not the learner's: 1e-3 for 20,000 steps, then
  1e-4 for 10,000 steps. Batch 1,024, drawn uniformly with replacement. No gradient
  clipping. The optimiser is not part of the question, so it was chosen for a supervised
  fit.
- **Seeds.** Fit seeds 1, 2 and 3. A seed sets the initial weights (PyTorch's default
  initialisation, as the factory leaves it) and the batch order. Every fit, controls
  included, is run on all three.

### Cohorts

A world episode is identified by level, seed, world ID and episode sequence. Spawn cells
and layouts are drawn from exactly those (read, `ViewerWorld._viewer_draws`).

| Cohort | Seed | World IDs | Episode sequences | World episodes | Use |
| --- | ---: | --- | --- | ---: | --- |
| Fit | 42 | `w0` to `w7` (the level's training roster) | 1 to 32 | 256 | Teacher rollouts. The only source of gradients |
| Validation | 42 | `w0` to `w7` | 33 to 40 | 64 | Teacher rollouts. Decides the under-training and generalisation checks below |
| Correction | 42 | `w0` to `w7` | 1 to 8 | 64 per round | Rollouts of the fitted network, labelled by the teacher, if correction rounds run |
| Held-out | 1042 | `eval0`, `eval1` (the evaluation roster) | 11 to 30 | 40 | Agreement on teacher-visited states and closed-loop rollouts. Never used for a gradient or a choice of setting |

The first step used the evaluation roster at sequences 1 to 10. The held-out cohort here
starts at 11, so no result in the first step was computed on it. The held-out sets share
no seed and no world ID with the fit, validation or correction sets, so no world episode
is in both. The run also counts identical (spawn, layout) pairs between the fit and
held-out sets and reports the count.

If a time limit forces a smaller cohort, the doc will say so.

### Measures

**(a) Agreement on teacher-visited states.** `priority` is rolled out on the held-out
cohort. At each of its decisions the fitted network's masked greedy action is compared
with the teacher's. Reported per seed: overall, by teacher action, and by decision type.

| Decision type | Teacher's choice |
| --- | --- |
| `idle` | No rule fired: WAIT |
| `to_bed` | A move towards SLEEP |
| `sleep_low` | INTERACT on the bed with energy below 0.3 |
| `sleep_other` | INTERACT on the bed with energy at 0.3 or above |
| `to_work`, `work` | A move towards WORK; INTERACT on it |
| `to_doctor`, `doctor` | A move towards DOCTOR; INTERACT on it |
| `to_eat`, `eat` | A move towards EAT; INTERACT on it |

The six types in the last three rows are the **money-gated** types: the teacher chooses
between WORK and the affordance that costs money by reading money.

**(b) Closed loop.** The fitted network is rolled out on the held-out cohort, greedy and
legal-masked, from fresh worlds. Reported per seed, world and episode: steps, extrinsic
return and the terminal cause, beside WAIT and `priority` on the same starts. Each visited
state is also labelled by the teacher, to show where the network departs from it. Every
episode falls in one band, from the first step's reference marks:

| Band | Steps | Reference |
| --- | --- | --- |
| `wait` | 99 or fewer | WAIT lasts 99 |
| `energy` | 100 to 180 | Sleeping alone ends at 175 to 178 |
| `partial` | 181 to 999 | |
| `cap` | 1,000 | `priority` |

The final network of each seed is also rolled out at the declared evaluation exploration
of 0.01, with the evaluator's own sampler. That is a secondary result.

**(c) Money.** Two measures per seed:

- Agreement on the money-gated types among the held-out teacher-visited states.
- **Money pairs.** Each held-out teacher-visited state of a money-gated type is paired
  with a copy whose money input alone is changed: to 0 if the teacher was heading for
  DOCTOR or EAT, to 22.5 (one wage) if it was heading for WORK. The teacher labels the
  copy. Pairs where the teacher's action differs are kept. Reported: the number of pairs,
  how many the network gets right on both members, and how many it answers with the same
  action on both members. The mask does not depend on money: an affordance's `requires`
  is checked when the interaction resolves and is never part of the INTERACT mask (read,
  `vectorized_env.py`). So the copy keeps its mask. Some copies are states the
  teacher never reaches; the measure says whether the network reads the money input, not
  how it behaves in play.

The size of the first-layer weights on the money input is reported beside those on the
other inputs.

### Decision rule

Per level, from the three seeds of the main fit:

- **Pass.** Every seed reaches the cap in at least 90% of the held-out world episodes in
  which `priority` itself reaches it (36 of 40 if it reaches all). The verdict records
  whether plain fitting sufficed or correction rounds were needed.
- **Partial.** Not a pass, but every seed's median is above 180 steps.
- **Fail.** Any seed's median is 180 steps or fewer.

Conventions used to place a result that is not a pass:

- **High agreement** means at least 0.95 overall and at least 0.90 on every decision
  type that has 100 or more states in the set measured.
- **Money criterion.** For every seed: agreement of at least 0.90 on each money-gated
  type with 100 or more held-out states, and both members right on at least 90% of the
  money pairs.

Steps taken when a level is not a pass, in this order. All are reported whether or not
they change the verdict.

1. **Under-training.** If agreement on the fit set is not high, refit once at four times
   the steps (80,000 at 1e-3, then 40,000 at 1e-4) and report both loss curves. If the
   fit set then reaches high agreement, the longer fit replaces the shorter one. If not,
   the result is "not fitted by this optimiser in this budget". It is not called a
   representation limit unless the money diagnostic below explains it.
2. **Generalisation.** If agreement is high on the fit set but not on the validation
   set, the shortfall is a shortage of data, not of the network. It is reported as that
   and left unresolved.
3. **Covariate shift.** If agreement on held-out teacher-visited states is high and the
   closed loop is not a pass, run correction rounds in the style of DAgger: roll the
   fitted network out on the correction cohort, label every visited state with the
   teacher, add them to the fit set and refit from the same seed with the same budget. At
   most three rounds. Every round's agreement and closed loop are reported. Rounds stop at
   the first round where the level passes. That stopping point is read from the held-out
   result, so the passing round is a slightly favourable read; the margins between bands
   are large.
4. **Money diagnostic.** If the money criterion fails on a level, run one diagnostic on
   that level: the same procedure with the money input multiplied by 9,999.99 at the
   network's input, in the script only, so the network sees money divided by 100. Nothing
   in a pack, a level or `src` changes. It is a diagnostic, not a proposed change. It runs
   whether or not the level passed, since a network can pass on other cues without
   reading money.

A failure is attributed to **covariate shift** if step 3 turns it into a pass, to
**money's scale** if the diagnostic turns it into a pass while the main fit is not one,
and is otherwise reported as unexplained with the per-type agreement that locates it.

### Controls

Both use the main fit's observations, masks, seeds, steps and evaluation.

- **WAIT labels.** Every label is replaced by WAIT. Expected: 99 steps in every held-out
  world episode, and agreement with `priority` equal to the teacher's WAIT share.
- **Shuffled labels.** The teacher's labels are permuted among fit states that have the
  same legal mask, so every label stays legal and the action frequencies are unchanged.
  Expected: agreement near that of the best rule that sees only the mask, which is
  reported, and no pass.

If either control passes the closed-loop rule, the pipeline is unsound and the main
result is void.

### What a result will and will not show

- A pass shows that weights of the declared network exist, and are found by supervised
  fitting, under which the declared greedy rule follows the strategy to the cap. It rules
  out the observation and the network's capacity as sufficient causes of the study's
  waiting policies. It does not show that the declared learner would find those weights,
  nor that the network can represent the strategy's action values.
- A failure is first a failure of this fit. It becomes evidence about the observation or
  the network only through the ordered steps above.

### Budget

One torch thread per process. A fit of 30,000 steps is expected to take about two
minutes and a 40-episode closed-loop rollout that reaches the cap about two minutes.
Dataset sizes, fit steps and wall time are recorded with the results.

## Added after the first results: a larger fit set (17 December 2026)

This section was committed after the 30,000-step fits and their held-out results had
been seen, and before any fit on the larger set was run. The 120,000-step fits of step 1
were running and no result of theirs had been read.

What had been seen (measured, three seeds each, 30,000 steps, 256 fit world episodes):

| Level | Run | Fit-set agreement | Validation | Held-out | Held-out world episodes at the cap | Money pairs right on both members |
| --- | --- | --- | --- | --- | --- | --- |
| L0_5 | money as declared | 0.954 to 0.956 | 0.928 to 0.932 | 0.925 to 0.928 | 0 of 40, every seed | 0 of 7,371, every seed |
| L0_5 | money divided by 100 | 0.953 to 0.961 | 0.929 to 0.938 | 0.925 to 0.934 | 0 of 40, every seed | 362 to 406 of 7,371 |
| L1 | money as declared | 0.942 to 0.944 | 0.845 to 0.872 | 0.856 to 0.866 | 0 of 40, every seed | 0 of 8,530, every seed |
| L1 | money divided by 100 | 0.947 to 0.950 | 0.854 to 0.865 | 0.860 to 0.862 | 0 of 40, every seed | 151 to 229 of 8,530 |

The loss was still falling when the learning rate dropped, so step 1 applies to both the
main fit and the diagnostic. Validation agreement was below fit-set agreement in every
fit, by 2 to 3 points on L0_5 and 7 to 10 on L1. The fit set holds 256 layouts. The
study's learner met about 830 to 850 batch episodes of eight worlds on these levels,
several thousand layouts (read from the first step). Step 2 of the declared procedure
would therefore stop this check at "a shortage of data", a limit of this design.

The addition, decided from the validation set and the loss curves:

- **Larger fit set.** Training-roster sequences 1 to 32 and 41 to 168: 1,280 world
  episodes, five times the first set. Sequences 33 to 40 stay the validation set. The
  held-out cohort is unchanged.
- **Runs.** `main_big` with money as declared, and `money_div100_big` with the money
  input multiplied by 9,999.99. Seeds 1, 2 and 3. Both at the longer budget of step 1:
  80,000 steps at 1e-3, then 40,000 at 1e-4.
- **Rule.** The declared rule, conventions and steps apply to these runs unchanged,
  including the correction rounds on the correction cohort (sequences 1 to 8).
- The runs declared before the first fit are all still reported: the 30,000-step fits,
  the 120,000-step refits of the main fit and of the diagnostic on the first fit set, and
  the two controls.

A verdict reached only on the larger set is marked as such.

## Added after the larger-set fits on L0_5: correction rounds for `main_big` too (17 December 2026)

This note was committed after the first fits on the larger set had been seen on L0_5,
and before any correction round ran. No larger-set result on L1 had been read.

On L0_5, `money_div100_big` reached high agreement on the held-out teacher-visited
states and the cap in 36, 36 and 33 of 40 held-out world episodes. That is not a pass,
so step 3 applies to it as declared. `main_big` reached 0.977 to 0.979 overall and the
cap in 14, 14 and 11 of 40. Its `to_work` agreement was 0.880 to 0.890, under the 0.90
that "high" needs, so step 3 does not apply to it by the letter (all measured).

Departure from the declared procedure: the correction rounds are run on `main_big` as
well, under the same limits. The level's verdict is read from the run with money as
declared, and without the rounds the two runs could not be compared like for like. The
same is done on L1 whatever its agreement turns out to be.

## Added after correction round 1 on L0_5: a larger correction cohort for rounds 2 and 3 (17 December 2026)

This note was committed after round 1 had been seen for four of the six L0_5 runs, and
before any round 2 ran. No round 1 result on L1 had been read.

Round 1 as declared did not move the closed loop (measured, held-out world episodes at
the cap, round 0 then round 1): `money_div100_big` 36 then 35, 36 then 36 and 33 then
32 for seeds 1 to 3; `main_big` seed 1, 14 then 9.

The correction cohort was declared when the fit set held 256 world episodes. Its 64
world episodes were a quarter of that. They are a twentieth of the larger fit set, and a
round added 42,000 to 63,000 states to 1,280,000.

Departure from the declared procedure: rounds 2 and 3 roll the previous round's network
out on training-roster sequences 1 to 32 (256 world episodes, a fifth of the larger fit
set) in place of sequences 1 to 8. Everything else is as declared: the states of every
earlier round stay in the fit set, the refit starts from the same seed with the same
budget, there are at most three rounds, and rounds stop when the level passes. Round 1
on L1 runs as declared. This choice was made after held-out results of round 1 were
seen, so rounds 2 and 3 are not a clean pre-declared test. Their held-out results are
reported in full either way.

## Results (17 December 2026)

Everything in this section is **measured** on CPU unless it is marked **read** or
**inferred**. Nothing was run on CUDA. Per-seed values are written seed 1 / seed 2 /
seed 3. The tables per seed, world and episode are in `representation__<level>.md` in
[`scripts/teaching_quality_213/results/`](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results).
The three CSV files for each level are among the [raw tables](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results).

### Result in brief

- **No run passed the declared rule on either level.** Under the declaration as first
  written (256 fit world episodes) both levels are a **fail**: no held-out world episode
  reached the cap in the 30,000-step fits. On the larger fit set added afterwards both
  levels are **partial**.
- **The first fit set was too small.** With 256 world episodes the network matched the
  teacher on 0.975 to 0.984 of the fit states after 120,000 steps and on 0.843 to 0.941 of
  the validation states. That is a limit of this check's first design, not a finding
  about the network.
- **With 1,280 world episodes and money as declared**, held-out agreement was 0.968 to
  0.979 and the network reached the cap in 11 to 14 of 40 held-out world episodes per
  seed. It went to the bed and slept: `sleep_low` agreement was 1.000 and 33 to 40 of 40
  world episodes per seed lasted beyond 180 steps.
- **The fitted networks did not read money at its declared scale.** They got both members
  right on 0 to 9 of 7,371 money pairs on L0_5 and 0 to 6 of 8,530 on L1, and gave the
  same action to both members of at least 7,361 and 8,518.
- **With the money input rescaled in the script (money divided by 100)**, the same fit
  reached the cap in 33 to 36 of 40 on L0_5 and 27 to 34 of 40 on L1. The pass mark is
  36 in every seed. This is a diagnostic, not a proposed change.
- **Correction rounds did not produce a pass.** The best round was round 3 of the
  diagnostic on L0_5: 35, 38 and 39 of 40.
- **Both controls behaved as declared.** No control episode lasted beyond 99 steps.

### What was run

| Run | Money input | Fit world episodes | Steps | Rounds on L0_5 | Rounds on L1 | Declared |
| --- | --- | ---: | --- | --- | --- | --- |
| `main` | as declared | 256 | 30,000 | 0 | 0 | before the first fit |
| `wait_labels` | as declared | 256 | 30,000 | 0 | 0 | before the first fit |
| `shuffled_labels` | as declared | 256 | 30,000 | 0 | 0 | before the first fit |
| `money_div100` | × 9,999.99 | 256 | 30,000 | 0 | 0 | before the first fit (step 4) |
| `main_long` | as declared | 256 | 120,000 | 0 | 0 | before the first fit (step 1) |
| `money_div100_long` | × 9,999.99 | 256 | 120,000 | 0 | not run | before the first fit (steps 1 and 4) |
| `main_big` | as declared | 1,280 | 120,000 | 0 to 3 | 0 and 1 | after the first results |
| `money_div100_big` | × 9,999.99 | 1,280 | 120,000 | 0 to 3 | 0 and 1 | after the first results |

Every run has seeds 1, 2 and 3: 69 fits in all. The teacher reached the cap in every
world episode of every set, WAIT lasted 99 steps in every one, and no start (spawn cell
and layout) is in both a fit set and the held-out set. No cohort was made smaller than
declared.

Reference values on the held-out cohort, from the same starts:

| Policy | Steps, every world episode | Mean extrinsic return, L0_5 | Mean extrinsic return, L1 |
| --- | ---: | ---: | ---: |
| WAIT | 99 | 64.99 | 64.99 |
| `priority` (the teacher) | 1,000 | 692.35 | 678.79 |

Sleeping alone ended at 175 to 178 steps in the first step of this investigation (read).

### Controls

| Level | Control | Held-out agreement with `priority` | Steps on the held-out cohort | At the cap, of 40 |
| --- | --- | --- | --- | --- |
| L0_5 | `wait_labels` | 0.609 / 0.609 / 0.609 | 99 in all 40 world episodes, every seed | 0 / 0 / 0 |
| L0_5 | `shuffled_labels` | 0.603 / 0.603 / 0.597 | 34 to 99 | 0 / 0 / 0 |
| L1 | `wait_labels` | 0.541 / 0.541 / 0.541 | 99 in all 40 world episodes, every seed | 0 / 0 / 0 |
| L1 | `shuffled_labels` | 0.526 / 0.519 / 0.521 | 34 to 99 | 0 / 0 / 0 |

The teacher's WAIT share on the held-out states is 0.6085 on L0_5 and 0.5411 on L1. The
best rule that sees only the legal mask agrees on the same shares. Neither control came
near the closed-loop rule, so the pipeline does not produce a pass from the observations
and masks alone.

### Under the declaration as first written

Fit set of 256 world episodes (256,000 states). "At the cap" counts held-out world
episodes of 40.

| Level | Run | Fit-set agreement | Validation | Held-out | At the cap | Median steps | Mean extrinsic return | Rule |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0_5 | `main` | 0.956 / 0.956 / 0.954 | 0.932 / 0.930 / 0.928 | 0.928 / 0.927 / 0.925 | 0 / 0 / 0 | 115.5 / 122 / 134 | 83.0 / 89.2 / 104.4 | fail |
| L0_5 | `main_long` | 0.982 / 0.984 / 0.984 | 0.939 / 0.940 / 0.941 | 0.941 / 0.939 / 0.942 | 1 / 2 / 0 | 125.5 / 136.5 / 173 | 125.5 / 134.8 / 129.3 | fail |
| L0_5 | `money_div100` | 0.961 / 0.953 / 0.955 | 0.938 / 0.929 / 0.932 | 0.934 / 0.925 / 0.933 | 0 / 0 / 0 | 157 / 144.5 / 151.5 | 111.9 / 98.6 / 115.6 | fail |
| L0_5 | `money_div100_long` | 0.986 / 0.988 / 0.986 | 0.945 / 0.950 / 0.954 | 0.946 / 0.946 / 0.950 | 0 / 1 / 4 | 174.5 / 194 / 253 | 147.8 / 153.9 / 251.1 | fail |
| L1 | `main` | 0.942 / 0.943 / 0.944 | 0.859 / 0.845 / 0.872 | 0.856 / 0.859 / 0.866 | 0 / 0 / 0 | 119.5 / 113 / 111 | 80.3 / 77.8 / 81.1 | fail |
| L1 | `main_long` | 0.976 / 0.978 / 0.975 | 0.848 / 0.843 / 0.846 | 0.846 / 0.844 / 0.844 | 0 / 0 / 0 | 133 / 134.5 / 154.5 | 85.0 / 84.4 / 90.8 | fail |
| L1 | `money_div100` | 0.947 / 0.947 / 0.950 | 0.857 / 0.854 / 0.865 | 0.860 / 0.861 / 0.862 | 0 / 0 / 0 | 126.5 / 137 / 126.5 | 86.5 / 91.7 / 88.1 | fail |

The declared steps, applied in order:

1. **Under-training.** Fit-set agreement of `main` was not high in any seed, and the loss
   was still falling when the learning rate dropped (L0_5 seed 1: 0.176 at step 17,500,
   0.161 at step 20,000, 0.134 at the end). The 120,000-step refit raised fit-set
   agreement to 0.975 to 0.984. By the declared convention the fit set was then high in
   two of three seeds on L0_5 and in one of three on L1; the type that fell short was
   `to_work`, at 0.887 to 0.897.
2. **Generalisation.** Validation agreement was not high in any seed of any of these
   runs. Four times the steps moved it from 0.928 to 0.932 up to 0.939 to 0.941 on L0_5
   and from 0.845 to 0.872 down to 0.843 to 0.848 on L1, while fit-set agreement rose.
   Under the rule as first written the check ends here: **a shortage of fit data, left
   unresolved**.
3. **Covariate shift.** Not applicable: held-out agreement was not high.
4. **Money diagnostic.** The money criterion failed on both levels, so the diagnostic
   ran. It did not turn either level into a pass.

So the first declaration, taken alone, says nothing about the network. Its verdict is a
fail that belongs to the size of the fit set.

### On the larger fit set

Fit set of 1,280 world episodes (1,280,000 states), 120,000 steps. This set was added
after the results above had been seen; the note above records that.

| Level | Run | Fit-set agreement | Validation | Held-out | At the cap | Median steps | Mean extrinsic return | Rule |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0_5 | `main_big` | 0.982 / 0.983 / 0.980 | 0.978 / 0.978 / 0.976 | 0.978 / 0.979 / 0.977 | 14 / 14 / 11 | 728 / 601.5 / 638 | 467.3 / 416.6 / 439.5 | partial |
| L0_5 | `money_div100_big` | 0.989 / 0.991 / 0.982 | 0.984 / 0.987 / 0.979 | 0.985 / 0.988 / 0.980 | 36 / 36 / 33 | 1000 / 1000 / 1000 | 664.2 / 664.2 / 636.2 | partial |
| L1 | `main_big` | 0.980 / 0.979 / 0.979 | 0.970 / 0.969 / 0.970 | 0.970 / 0.968 / 0.971 | 13 / 14 / 13 | 493 / 422 / 525.5 | 374.7 / 374.9 / 384.3 | partial |
| L1 | `money_div100_big` | 0.989 / 0.985 / 0.987 | 0.982 / 0.977 / 0.980 | 0.984 / 0.977 / 0.981 | 34 / 33 / 27 | 1000 / 1000 / 1000 | 631.3 / 632.2 / 608.7 | partial |

The gap between the fit set and the validation set closed to between 0.3 and about 1
point. The loss
at the end was 0.049 to 0.061 for `main_big` and 0.030 to 0.052 for `money_div100_big`.

**(a) Held-out agreement on teacher-visited states, by decision type.**

| Level | Run | Seed | `idle` | `to_bed` | `sleep_low` | `sleep_other` | `to_work` | `work` | `to_doctor` | `doctor` | `to_eat` | `eat` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L0_5 | States | | 24,340 | 4,891 | 697 | 1,603 | 1,997 | 607 | 1,374 | 374 | 3,097 | 1,020 |
| L0_5 | `main_big` | 1 | 0.994 | 0.966 | 1.000 | 0.989 | 0.890 | 0.956 | 0.922 | 0.976 | 0.944 | 0.976 |
| L0_5 | `main_big` | 2 | 0.995 | 0.966 | 1.000 | 0.991 | 0.888 | 0.965 | 0.931 | 0.992 | 0.946 | 0.983 |
| L0_5 | `main_big` | 3 | 0.995 | 0.957 | 1.000 | 0.991 | 0.880 | 0.964 | 0.910 | 0.992 | 0.949 | 0.976 |
| L0_5 | `money_div100_big` | 1 | 0.995 | 0.965 | 1.000 | 0.964 | 0.961 | 0.987 | 0.940 | 1.000 | 0.974 | 0.990 |
| L0_5 | `money_div100_big` | 2 | 0.996 | 0.968 | 1.000 | 0.990 | 0.957 | 0.985 | 0.967 | 0.997 | 0.978 | 0.992 |
| L0_5 | `money_div100_big` | 3 | 0.995 | 0.942 | 1.000 | 0.978 | 0.912 | 0.990 | 0.943 | 0.997 | 0.971 | 0.984 |
| L1 | States | | 21,645 | 6,277 | 790 | 1,514 | 2,517 | 628 | 1,418 | 386 | 3,776 | 1,049 |
| L1 | `main_big` | 1 | 0.992 | 0.965 | 1.000 | 0.976 | 0.894 | 0.984 | 0.877 | 0.977 | 0.933 | 0.954 |
| L1 | `main_big` | 2 | 0.992 | 0.956 | 1.000 | 0.954 | 0.886 | 0.982 | 0.889 | 0.995 | 0.926 | 0.963 |
| L1 | `main_big` | 3 | 0.991 | 0.965 | 1.000 | 0.975 | 0.899 | 0.982 | 0.894 | 0.995 | 0.938 | 0.958 |
| L1 | `money_div100_big` | 1 | 0.994 | 0.969 | 1.000 | 0.962 | 0.963 | 0.998 | 0.948 | 0.997 | 0.979 | 0.988 |
| L1 | `money_div100_big` | 2 | 0.989 | 0.960 | 1.000 | 0.950 | 0.964 | 0.997 | 0.913 | 0.997 | 0.973 | 0.985 |
| L1 | `money_div100_big` | 3 | 0.989 | 0.971 | 0.999 | 0.979 | 0.963 | 1.000 | 0.939 | 0.990 | 0.966 | 0.984 |

By the declared convention `money_div100_big` is high on the fit, validation and
held-out sets in every seed on both levels. `main_big` is not high on the held-out set
in any seed: `to_work` is 0.880 to 0.899 on both levels and `to_doctor` 0.877 to 0.894 on
L1. On the fit set itself `main_big` is short on `to_work` in all three seeds on L0_5
(0.890 to 0.896) and in one on L1. So with money as declared the network did not fully
fit the money-gated moves even on the states it was trained on.

**Held-out agreement by the teacher's action.**

| Level | Run | Seed | DOWN | DOWN_LEFT | DOWN_RIGHT | INTERACT | LEFT | RIGHT | UP | UP_LEFT | UP_RIGHT | WAIT |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L0_5 | States | | 1,765 | 1,487 | 984 | 4,301 | 1,433 | 1,449 | 1,697 | 1,035 | 1,509 | 24,340 |
| L0_5 | `main_big` | 1 | 0.965 | 0.929 | 0.913 | 0.982 | 0.934 | 0.965 | 0.948 | 0.929 | 0.931 | 0.994 |
| L0_5 | `main_big` | 2 | 0.964 | 0.945 | 0.904 | 0.987 | 0.944 | 0.965 | 0.943 | 0.903 | 0.943 | 0.995 |
| L0_5 | `main_big` | 3 | 0.960 | 0.934 | 0.890 | 0.985 | 0.943 | 0.952 | 0.933 | 0.915 | 0.930 | 0.995 |
| L0_5 | `money_div100_big` | 1 | 0.972 | 0.967 | 0.937 | 0.983 | 0.957 | 0.977 | 0.975 | 0.944 | 0.961 | 0.995 |
| L0_5 | `money_div100_big` | 2 | 0.980 | 0.958 | 0.956 | 0.992 | 0.979 | 0.988 | 0.966 | 0.947 | 0.962 | 0.996 |
| L0_5 | `money_div100_big` | 3 | 0.967 | 0.921 | 0.911 | 0.986 | 0.934 | 0.974 | 0.968 | 0.918 | 0.939 | 0.995 |
| L1 | States | | 2,201 | 1,418 | 1,356 | 4,367 | 2,059 | 1,992 | 2,241 | 1,314 | 1,407 | 21,645 |
| L1 | `main_big` | 1 | 0.966 | 0.925 | 0.896 | 0.976 | 0.956 | 0.942 | 0.947 | 0.887 | 0.917 | 0.992 |
| L1 | `main_big` | 2 | 0.965 | 0.917 | 0.896 | 0.972 | 0.939 | 0.937 | 0.941 | 0.886 | 0.907 | 0.992 |
| L1 | `main_big` | 3 | 0.978 | 0.948 | 0.895 | 0.978 | 0.935 | 0.956 | 0.961 | 0.891 | 0.899 | 0.991 |
| L1 | `money_div100_big` | 1 | 0.983 | 0.955 | 0.932 | 0.983 | 0.982 | 0.991 | 0.981 | 0.932 | 0.957 | 0.994 |
| L1 | `money_div100_big` | 2 | 0.971 | 0.941 | 0.929 | 0.978 | 0.980 | 0.976 | 0.968 | 0.934 | 0.946 | 0.989 |
| L1 | `money_div100_big` | 3 | 0.977 | 0.951 | 0.935 | 0.988 | 0.987 | 0.982 | 0.971 | 0.938 | 0.949 | 0.989 |

**(b) Closed loop on the held-out cohort, greedy, per seed.** Bands as declared: `wait`
99 steps or fewer, `energy` 100 to 180, `partial` 181 to 999, `cap` 1,000.

| Level | Run | Seed | `wait` | `energy` | `partial` | `cap` | Min steps | Median | Mean steps | Mean extrinsic return | Agreement on the states it visited |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L0_5 | `main_big` | 1 | 0 | 0 | 26 | 14 | 201 | 728 | 708.7 | 467.3 | 0.876 |
| L0_5 | `main_big` | 2 | 0 | 5 | 21 | 14 | 114 | 601.5 | 624.7 | 416.6 | 0.883 |
| L0_5 | `main_big` | 3 | 0 | 1 | 28 | 11 | 166 | 638 | 663.2 | 439.5 | 0.884 |
| L0_5 | `money_div100_big` | 1 | 0 | 0 | 4 | 36 | 297 | 1000 | 962.6 | 664.2 | 0.967 |
| L0_5 | `money_div100_big` | 2 | 0 | 0 | 4 | 36 | 321 | 1000 | 965.1 | 664.2 | 0.973 |
| L0_5 | `money_div100_big` | 3 | 0 | 0 | 7 | 33 | 234 | 1000 | 932.8 | 636.2 | 0.935 |
| L1 | `main_big` | 1 | 0 | 4 | 23 | 13 | 147 | 493 | 580.1 | 374.7 | 0.840 |
| L1 | `main_big` | 2 | 0 | 4 | 22 | 14 | 137 | 422 | 573.9 | 374.9 | 0.832 |
| L1 | `main_big` | 3 | 0 | 7 | 20 | 13 | 131 | 525.5 | 591.9 | 384.3 | 0.850 |
| L1 | `money_div100_big` | 1 | 0 | 0 | 6 | 34 | 281 | 1000 | 939.2 | 631.3 | 0.959 |
| L1 | `money_div100_big` | 2 | 0 | 1 | 6 | 33 | 170 | 1000 | 944.5 | 632.2 | 0.942 |
| L1 | `money_div100_big` | 3 | 0 | 0 | 13 | 27 | 229 | 1000 | 906.5 | 608.7 | 0.949 |

Every network departed from the teacher at least once in every held-out world episode.
The earliest first departure was at step 67 to 72, and the teacher's decision at the
first departure was most often `to_bed` or `idle`. On the states the network itself
visited, `main_big` agreed with the teacher on `to_work` in 0.41 to 0.55 and on
`to_doctor` in 0.46 to 0.64; `money_div100_big` agreed on 0.71 to 0.89 and 0.70 to 0.91.
Agreement on `sleep_low` in the network's own visited states was 0.985 to 1.000 for both.
These are round 0 values.

### Correction rounds

Step 3 applies by the letter to `money_div100_big` only. It was also run on `main_big`,
and rounds 2 and 3 used a larger correction cohort than declared. Both changes were
written down before they were run, in the two notes above, and both were made after
held-out results had been seen. Round 1 is the only round run as first declared.

Held-out world episodes at the cap, of 40, and median steps:

| Level | Run | Round | Correction states added | Held-out agreement | At the cap | Median steps | Rule |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| L0_5 | `main_big` | 0 | none | 0.978 / 0.979 / 0.977 | 14 / 14 / 11 | 728 / 601.5 / 638 | partial |
| L0_5 | `main_big` | 1 | 42,057 to 47,362 | 0.976 / 0.977 / 0.974 | 9 / 19 / 13 | 543.5 / 993.5 / 564.5 | partial |
| L0_5 | `main_big` | 2 | 229,918 to 240,259 | 0.974 / 0.975 / 0.976 | 20 / 21 / 16 | 996 / 1000 / 576 | partial |
| L0_5 | `main_big` | 3 | 425,526 to 449,854 | 0.974 / 0.974 / 0.974 | 12 / 18 / 12 | 577 / 802.5 / 571 | partial |
| L0_5 | `money_div100_big` | 0 | none | 0.985 / 0.988 / 0.980 | 36 / 36 / 33 | 1000 / 1000 / 1000 | partial |
| L0_5 | `money_div100_big` | 1 | 60,939 to 62,877 | 0.986 / 0.986 / 0.985 | 35 / 36 / 32 | 1000 / 1000 / 1000 | partial |
| L0_5 | `money_div100_big` | 2 | 311,020 to 313,653 | 0.984 / 0.987 / 0.984 | 34 / 37 / 36 | 1000 / 1000 / 1000 | partial |
| L0_5 | `money_div100_big` | 3 | 559,905 to 567,456 | 0.984 / 0.987 / 0.985 | 35 / 38 / 39 | 1000 / 1000 / 1000 | partial |
| L1 | `main_big` | 0 | none | 0.970 / 0.968 / 0.971 | 13 / 14 / 13 | 493 / 422 / 525.5 | partial |
| L1 | `main_big` | 1 | 31,009 to 41,456 | 0.969 / 0.966 / 0.970 | 17 / 11 / 9 | 857 / 384.5 / 356 | partial |
| L1 | `money_div100_big` | 0 | none | 0.984 / 0.977 / 0.981 | 34 / 33 / 27 | 1000 / 1000 / 1000 | partial |
| L1 | `money_div100_big` | 1 | 59,630 to 62,823 | 0.979 / 0.977 / 0.979 | 29 / 25 / 26 | 1000 / 1000 / 1000 | partial |

"Correction states added" is the total across the rounds so far. No round passed, so
the stopping rule never fired and all three rounds ran on L0_5. On L1 only round 1 ran;
rounds 2 and 3 were not run, to keep within the usage budget.

Round 1 as declared moved the count at the cap by -8 to +5 per seed: down in 8 of the 12
run-seeds, level in 1 and up in 3. On L1 the diagnostic was lower in every seed after
round 1. These runs do not show that correction rounds help. In round 3 of the diagnostic on L0_5 two seeds were over the pass mark and
one was a single world episode under it.

### Money

| Level | Run | Round | Money pairs | Both members right | Same action on both | Largest first-layer weight on money | Largest shift of a first-layer unit for one wage |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| L0_5 | `main` | 0 | 7,371 | 0 / 0 / 0 | 7,370 / 7,371 / 7,367 | 8.4 / 6.8 / 5.2 | 1.9e-04 / 1.5e-04 / 1.2e-04 |
| L0_5 | `main_long` | 0 | 7,371 | 1 / 1 / 1 | 7,366 / 7,367 / 7,368 | 24.8 / 26.1 / 23.2 | 5.6e-04 / 5.9e-04 / 5.2e-04 |
| L0_5 | `main_big` | 0 | 7,371 | 2 / 2 / 2 | 7,368 / 7,365 / 7,365 | 40.4 / 30.3 / 31.6 | 9.1e-04 / 6.8e-04 / 7.1e-04 |
| L0_5 | `main_big` | 3 | 7,371 | 3 / 9 / 1 | 7,363 / 7,361 / 7,369 | 46.7 / 43.1 / 46.9 | 1.1e-03 / 9.7e-04 / 1.1e-03 |
| L0_5 | `money_div100` | 0 | 7,371 | 406 / 362 / 364 | 6,009 / 5,920 / 5,980 | 2.1 / 2.3 / 2.1 | 0.47 / 0.51 / 0.48 |
| L0_5 | `money_div100_long` | 0 | 7,371 | 751 / 882 / 961 | 5,394 / 5,028 / 5,027 | 4.7 / 6.9 / 8.5 | 1.1 / 1.5 / 1.9 |
| L0_5 | `money_div100_big` | 0 | 7,371 | 3,035 / 3,259 / 2,566 | 3,091 / 2,873 / 3,507 | 10.0 / 7.9 / 10.6 | 2.2 / 1.8 / 2.4 |
| L0_5 | `money_div100_big` | 3 | 7,371 | 4,084 / 3,944 / 4,550 | 2,163 / 2,276 / 1,972 | 10.2 / 10.6 / 9.2 | 2.3 / 2.4 / 2.1 |
| L1 | `main` | 0 | 8,530 | 0 / 0 / 0 | 8,528 / 8,527 / 8,528 | 6.7 / 8.2 / 6.7 | 1.5e-04 / 1.8e-04 / 1.5e-04 |
| L1 | `main_long` | 0 | 8,530 | 1 / 1 / 0 | 8,526 / 8,528 / 8,528 | 20.2 / 23.0 / 27.4 | 4.5e-04 / 5.2e-04 / 6.2e-04 |
| L1 | `main_big` | 0 | 8,530 | 2 / 1 / 3 | 8,525 / 8,525 / 8,525 | 35.6 / 37.9 / 37.3 | 8.0e-04 / 8.5e-04 / 8.4e-04 |
| L1 | `main_big` | 1 | 8,530 | 6 / 3 / 3 | 8,518 / 8,525 / 8,525 | 37.2 / 39.3 / 41.9 | 8.4e-04 / 8.8e-04 / 9.4e-04 |
| L1 | `money_div100` | 0 | 8,530 | 229 / 220 / 151 | 7,323 / 7,356 / 7,455 | 2.3 / 2.5 / 2.4 | 0.52 / 0.56 / 0.54 |
| L1 | `money_div100_big` | 0 | 8,530 | 4,112 / 3,759 / 3,906 | 3,031 / 3,243 / 3,066 | 12.4 / 13.2 / 13.2 | 2.8 / 3.0 / 3.0 |
| L1 | `money_div100_big` | 1 | 8,530 | 3,209 / 2,754 / 3,585 | 3,417 / 3,930 / 3,290 | 10.4 / 13.3 / 10.3 | 2.4 / 3.0 / 2.3 |

The mean absolute first-layer weight on the other inputs was 0.13 to 0.26 in these fits.

- **The money criterion was met in no run**, with or without the rescaling.
- **With money as declared the network's action did not change when money alone
  changed.** It answered at least 7,361 of 7,371 pairs and 8,518 of 8,530 pairs with the
  same action on both members. Its agreement on the money-gated types (0.88 to 0.99 on
  the larger set) therefore comes from other inputs that go with money along the
  teacher's path, not from the money input (inferred from the pairs).
- **The fit pushed the money weights up and they stayed far too small.** They grew to
  30 to 47 on the larger set, against 0.13 to 0.26 for other inputs. One wage (22.5)
  changes the money input by 0.0000225, so the largest weight moves a first-layer unit
  by about 0.001. A shift of 1 for one wage needs a weight of about 44,000 (arithmetic
  on the declared scale). Adam moves a weight by roughly its learning rate per step at
  most, which caps the travel in these fits near 84 (inferred from the update rule, not
  measured as a bound). Weights of the needed size may exist; this fit did not reach
  them, and a longer fit at these rates would need of the order of tens of millions of
  steps (inferred).
- **With the money input rescaled the network read money in part.** Both members were
  right on 32% to 62% of the pairs on the larger set, against the 90% the criterion asks.
  The copy in a pair can be a state the teacher never visits, so this measure is harder
  than play.

### Verdict under the declared rule

| Level | Declaration as first written (`main`, 256 world episodes) | Larger fit set, money as declared (`main_big`) | Larger fit set, diagnostic (`money_div100_big`) |
| --- | --- | --- | --- |
| L0_5 | **Fail.** 0 of 40 at the cap in every seed; medians 115.5 / 122 / 134 | **Partial.** 14 / 14 / 11 at the cap; rounds 1 to 3 between 9 and 21 | **Partial.** 36 / 36 / 33; rounds 1 to 3 between 32 and 39 |
| L1 | **Fail.** 0 of 40 at the cap in every seed; medians 119.5 / 113 / 111 | **Partial.** 13 / 14 / 13 at the cap; round 1: 17 / 11 / 9 | **Partial.** 34 / 33 / 27; round 1: 29 / 25 / 26 |

The level's verdict is read from the run with money as declared. It is a fail under the
first declaration and a partial under the amended one, on both levels. The verdict on
the larger set was reached only on that set.

**Which kind of failure.**

- **The first declaration's fail is a shortage of fit data** (step 2). It is a limit of
  the first design.
- **On the larger set the rule's own attribution is "unexplained".** The rule attributes
  a failure to covariate shift only if correction rounds turn it into a pass, and to
  money's scale only if the diagnostic is a pass while the main fit is not. Neither
  happened.
- **It is not under-training in the plain sense for the diagnostic**: its fit, validation
  and held-out sets are all high. For `main_big` the fit set itself is short on
  `to_work`, the loss at the higher rate changed by less than 0.006 over its last 2,500
  steps in every seed (it stood at 0.079 to 0.100), and the diagnostic removes the
  shortfall. Under step 1 that is "not fitted by this optimiser in this budget",
  explained by the money diagnostic. `main_big` was not refitted at more steps, so its
  under-training check rests on the loss curve alone.
- **What the numbers do support (inferred).** Rescaling money is the one change between
  `main_big` and `money_div100_big`, and it moves the count at the cap from 11 to 14 up
  to 33 to 36 on L0_5 and from 13 to 14 up to 27 to 34 on L1, in every seed. Most of the
  shortfall of the fit with money as declared therefore goes with money's scale. The
  remainder, 4 to 13 world episodes per seed short of all 40 on the diagnostic, is not
  explained: agreement on teacher-visited states is high, the network's errors are on
  its own visited states (`to_work`, `to_doctor`, `to_bed`), and the correction rounds
  run here did not remove them.

### Secondary: the declared evaluation exploration

Held-out cohort at exploration 0.01, with the evaluator's sampler, for the last round
run of each of these fits. World episodes at the cap, of 40, and median steps:

| Level | Run | Round | At the cap | Median steps | Mean extrinsic return |
| --- | --- | ---: | --- | --- | --- |
| L0_5 | `main` | 0 | 0 / 0 / 0 | 114 / 120 / 140.5 | 84.3 / 84.9 / 93.4 |
| L0_5 | `main_long` | 0 | 0 / 0 / 0 | 124.5 / 118.5 / 170 | 102.2 / 106.0 / 114.6 |
| L0_5 | `main_big` | 3 | 18 / 21 / 12 | 779.5 / 1000 / 684 | 459.5 / 465.0 / 425.7 |
| L0_5 | `money_div100_big` | 3 | 37 / 37 / 37 | 1000 / 1000 / 1000 | 662.5 / 650.2 / 656.3 |
| L1 | `main` | 0 | 0 / 0 / 0 | 111.5 / 113.5 / 104.5 | 76.4 / 76.0 / 77.8 |
| L1 | `main_long` | 0 | 0 / 0 / 0 | 128.5 / 140 / 147 | 84.0 / 83.7 / 89.1 |
| L1 | `main_big` | 1 | 16 / 8 / 11 | 604.5 / 405 / 332 | 413.6 / 335.0 / 327.2 |
| L1 | `money_div100_big` | 1 | 25 / 26 / 30 | 1000 / 1000 / 1000 | 543.7 / 545.8 / 576.2 |

The rule is declared on greedy rollouts, so the three 37s on L0_5 are not a pass.

### What these results do and do not show

- **They show (measured)** that weights of the declared network exist under which the
  declared greedy rule, reading the declared observation with money as declared, goes to
  the bed, sleeps when energy is low and lasts beyond 180 steps in 33 to 40 of 40
  held-out world episodes per seed, reaching the cap in 11 to 14. A supervised fit on
  1,280 world episodes finds them.
- **They show (measured)** that this fit, with money as declared, does not make the
  network's choice depend on the money input, and that with the input rescaled the same
  fit comes within 0 to 9 world episodes of the pass mark.
- **Inferred.** The observation and the network's capacity are not what keeps the
  study's policies waiting: the part of the strategy those policies lack, going to the
  bed and sleeping, is fitted here without any use of money.
- **They do not show that the declared learner would find these weights.** No
  reinforcement learning was run. The fit used the teacher's actions as labels, a
  learning rate ten times the learner's for most steps, and a cross-entropy loss.
- **They do not show that the network can represent the strategy's action values.** The
  fit asks only that the right output be the largest.
- **They do not show that the declared network cannot use money at its declared scale.**
  They show that this optimiser at these rates did not get there in 120,000 steps. No
  run used the declared learning rate of 1e-4, a different optimiser, or a
  hand-constructed weight.
- **They do not show that rescaling money would help the learner**, or that it is the
  right change. The rescaling was applied to the network's input inside the script.
  Nothing in a pack, a level or `src` changed.
- **They do not give a pass.** "Close to the pass mark" is not the declared rule, and
  the best single result (35 / 38 / 39) came in a round whose cohort was chosen after
  held-out results had been seen.
- **Nothing here is about CUDA.** Every run was on CPU.

### Changes made after the pre-declaration, and what had been seen

| Change | What had been seen when it was made | Held-out results seen first? |
| --- | --- | --- |
| Larger fit set, `main_big` and `money_div100_big` at 120,000 steps | Every 30,000-step fit on both levels with its held-out agreement, closed loop and money pairs, and both controls. No 120,000-step result | Yes, of the 30,000-step fits. The stated reasons were the validation gap and the loss curves |
| Correction rounds on `main_big` although its `to_work` agreement was under 0.90 | Round 0 of both larger-set runs on L0_5, held-out included, and `main_long` on L0_5. No larger-set result on L1, no correction round | Yes, on L0_5 |
| Rounds 2 and 3 on a correction cohort of 256 world episodes in place of 64 | Held-out round 1 for four of the six L0_5 runs. No round 1 result on L1 | Yes, on L0_5. Rounds 2 and 3 are not a clean pre-declared test |

The decision rule, the bands, the conventions, the held-out cohort, the seeds and the
controls were not changed.

### Limits and what was not done

- **L1 correction rounds 2 and 3** were not run.
- **`money_div100_long` on L1** was not run. One seed was cut off by a restart of the
  machine and the run was not started again.
- **No fit at the declared learning rate**, no other optimiser, batch size or loss, and
  no hand-built weights. The statement about money is about this fit.
- **Three seeds per fit.** Counts at the cap differ by up to 10 world episodes between
  seeds and rounds of one run, so differences of that size between runs carry no weight.
- **One held-out cohort of 40 world episodes** per level, read many times across runs
  and rounds. The amendments above were made after reading it.
- **The teacher is one policy.** Another capable policy could be easier or harder to fit.
- **The money pairs include states the teacher never visits.**
- **Fits are deterministic for a seed on one machine.** They were not repeated on a
  second machine.

### Budget and wall time

- **Data.** Fit set 256,000 states, larger fit set 1,280,000, validation 64,000 and
  held-out 40,000 per level, plus up to 567,456 correction states. Collecting the
  teacher's states took 1,799 s on L0_5 and 2,002 s on L1.
- **Fits.** 69 fits. A 30,000-step fit took 222 to 267 s. A 120,000-step fit on the
  larger set took 646 to 725 s in round 0 and up to 1,198 s in later rounds, when the
  machine was busier. Fits with their measures summed to 41,693 s.
- **Rollouts.** 117 rollouts, summed 13,472 s. A 40-episode held-out rollout of
  `money_div100_big`, which mostly reaches the cap, took 134 to 244 s.
- **Total.** 58,966 s summed over all processes, with up to four at once on a 4-core
  machine that other jobs also used. One torch thread per process. The seconds per
  process are in [`representation_timings.txt`](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/scripts/teaching_quality_213/results/representation_timings.txt).

### Suggested next step

The check that this one could not make is whether the declared learner's own update can
move the money weights at all, and whether the money-gated choices matter to the
learner before it has learned to sleep. Both can be read without a training run from
the study's recorded values if they are available: the learner's first-layer weights on
the money input, and how often its replayed states include a money-gated choice. That is
a suggestion, not something done here.
