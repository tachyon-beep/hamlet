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
