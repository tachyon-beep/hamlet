# Execution and training gap analysis

**20 December 2026 · [0.2.1 on main](README.md#two-streams-of-work) · `9febd1e72c8`**
· [Design review](execution-review.md) · [Audience effects](execution-audience-matrix.md) · [All findings](GAP_ANALYSIS.md)

**One world changed a decision in another.** Both used a frozen
checkpoint. I extended the first world by one tick and the other
switched from ADVANCE to WAIT in its next episode. I traced the
change to the random stream used for dropout during evaluation.

| Operator’s question | [Release finding](openspec-guide.md#how-to-record-gaps) | Map |
| --- | --- | --- |
| [Can I trust an isolated evaluation?](#one-more-tick-in-another-world) | **Divergent** · The same run repeats exactly. A world can move another world’s dropout draws. | EX3, OB4–5 |
| [Can I save after transaction 62?](#stopping-at-transaction-62) | **Partial** · Shutdown and resume recovered the same learning state by repeating 30 transactions. Saving the open episode is missing. | EX1, EX3, TR1 |
| [Can I diagnose a failed tick?](#a-bad-reward-on-transaction-63) | **Partial** · An invalid payment halted training and preserved the last good save. Finding the offending transaction and counter value needed instrumentation. | AU4, EX3, TR1 |
| [Can the bank agent learn without resets?](#one-stream-or-four-short-episodes) | **Partial** · Flat replay can train within one finite episode. The recurrent learner needed a completed history. | BR2, BR14–15, EX1, EX7 |
| [Can I play the same list of transactions?](#the-same-events-with-different-actions) | **Partial** · Four values worked as hand-written rules. The declared recording reader and its position are missing. | AU3, WO7, EX3, TR1 |
| [Can I define what counts as an event?](#which-events-count) | **Partial** · VFS counted qualifying actions. A curriculum cannot yet use that count to ramp a reward weight and rescore replay. | EX2, EX5, EX7, TR1 |
| [How much training actually happened?](#a-completed-run-with-no-work) | **Partial** · The runner counts work. The comparison omitted the difference between zero and eight updates. | AU7, BR2, OB4–5 |
| [Does the result survive retraining?](#three-seeds-two-rewards) | **Partial** · I paired six runs using three comparisons. A general trial declaration is missing. | EX8, OB4–5 |
| [Can Hamlet select a save on validation worlds?](#which-checkpoint-was-best) | **Missing** · Comparing supplied checkpoints works. Separate validation and automatic candidate selection need support. | OB6, TR1 |
| [Can different students advance independently?](#what-the-old-curriculum-did) | **Missing** · An earlier trainer advanced and retreated within an episode. A later tracker chose separate stages, but the shared environment used the first difficulty. Today the trainer has a static stage. | BR8, EX4–5 |
| [Can a studio keep training?](#the-same-weights-with-a-different-input) | **Partial** · Three recipients trained inside Hamlet. A changed observation scale passed strict transfer. | AU7, TR2–4 |
| [Where is repeated work going?](#work-without-a-live-decision) | **Partial** · Inactive rows still reached the network. Saving less often left replay copying at every batch. | AU5, EX3, TR1 |

[The decisions](execution-review.md#decisions-from-this-review) describe the
target. A missing feature can be a new commitment. Historical evidence
below identifies where a related capability actually ran.

**First repair to investigate.** The isolation fault affects a supported
two-world evaluation with one agent in each. It can change which action
a researcher attributes to the policy. It needs no new multi-agent
feature. [The exit review](recovery-exit.md#3-keep-independent-worlds-independent)
places this repair among the first three.

## One more tick in another world

Use a temporary copy of [the goal pack](../../configs/test/terminal_goal/).
Set encoder dropout to 0.5. Train `L0_goal` on one CPU thread with seed
42 for five episodes. The second save followed 20 vector ticks and 13
updates. Evaluate that one save on `eval0` and `eval1` for two episodes,
seed 1042, epsilon zero. In `mc_dropout`, random masks remain active.

**Control the first episode only.** Let the selector compute its choices
on every tick, then direct both agents to ADVANCE. In B only, make
`eval0` WAIT once before advancing. Both versions of `eval1` achieve
the goal on tick three. In episode two let the policy choose freely.

| Treatment | Length of episode one in eval0 | First WAIT score in eval1, episode two | ADVANCE score | Choice |
| --- | ---: | ---: | ---: | --- |
| A | 3 | −0.07429 | −0.05062 | ADVANCE |
| B | 4 | −0.16434 | −0.18977 | WAIT |
| B, restore only A’s CPU dropout generator state at the start of episode two | 4 | −0.07429 | −0.05062 | ADVANCE |
| Greedy control, either length | 3 or 4 | −0.01400 | −0.23891 | WAIT |

The opening observation and legal choices in `eval1` matched. Restoring
the generator alone reproduced both worlds’ episode-two records. An
ordinary repeat also matched each original condition. The saved file
stayed byte-identical. Both versions of `eval1` ran out of fuel in
episode two. The changed decision is the finding.

**Why it happens.** The [evaluator](../../src/townlet/demo/policy_evaluation.py#L100-L118)
keeps stepping until the last world finishes. The server [creates one
stream](../../src/townlet/demo/live_inference.py#L456-L465) and
[activates it for each selection](../../src/townlet/demo/live_inference.py#L858-L864).
[Dropout](../../src/townlet/demo/evaluation_view.py#L126-L156) advances that
stream during a [batched forward pass](../../src/townlet/population/vectorized.py#L1826-L1842).
A later episode inherits the extra draw. The [epsilon draws](../../src/townlet/population/vectorized.py#L2068-L2083)
already follow individual worlds. Preserve the same independence for
policy randomness, including when the execution plan packs active rows.

**A second check without forced actions.** For the transaction example
below, train with encoder dropout 0.5. Evaluate one save twice over
two episodes per world. Reverse the two evaluation IDs and compare by
ID. All 128 amounts matched. Under dropout, 12 of 64 choices changed
for `eval0` and 11 for `eval1`. Greedy and uniform legal controls
preserved their per-world records. Reordering changes the declared
protocol. The fixed-order trial above establishes the isolation fault.

## Stopping at transaction 62

The following bank checks use temporary copies of
[transaction alerts](examples/transaction-alerts/README.md). Unless
stated otherwise, use one training world, seed 42, three episodes of
32 transactions, checkpoint interval one, uniform replay capacity 256,
minimum and batch size four, and an update opportunity every four ticks.
These are diagnostic settings.

| Run | Processed before stopping | Retained transitions | Retained updates | Committed batches |
| --- | ---: | ---: | ---: | ---: |
| Uninterrupted | 96 | 96 | 24 | 3 |
| Request shutdown after transaction 62 | 62 | 32 | 8 | 1 |
| Resume that run | 64 more | 96 | 24 | 3 |
| Set a live transition budget of 62 instead | 62 | 62 | 15 | 2 |
| Continue the budgeted run without the limit | 32 more | 94 | 23 | 3 |

The interrupted learner had performed 15 updates. Only eight belonged
to the saved state. On resume the first 30 amounts, rewards, ending
flags and clock readings matched the discarded suffix. The final
network, optimiser, replay, exploration, curriculum, counters and VFS
random state matched uninterrupted training using the [existing state
comparison](../../tests/test_townlet/regressions/bac/test_shutdown_discards_open_episode.py#L132-L147).

The [shutdown path](../../src/townlet/demo/runner.py#L2037-L2062) abandons
the open batch. A budget cut commits a nonempty prefix and closes it.
The next episode starts from a reset. [Publishing manually](../../src/townlet/demo/runner.py#L1067-L1086)
writes the last retained boundary. The [capture path](../../src/townlet/demo/runner.py#L952-L978)
accepts initial and completed batches only. These operations cannot
supply a [completed-tick save](execution-review.md#save-the-turn-you-just-finished).

### A bad reward on transaction 63

Use the same bank trial. Add a persistent counter
`position_in_stream` starting at zero and increment it once in
`next_transaction`. Make the reward term unconditional and change
its expression to `1.0 / (63.0 - position_in_stream)`.

The pack compiled. Step instrumentation showed world `w0` entering
transaction 63 at counter 62 after 30 steps in its second episode.
The increment left a zero denominator. [Reward evaluation](../../src/townlet/universe/compilers/rewards.py#L202-L224)
raised `NonFiniteRewardError` naming L0, `alert_value`, lane 0 and
an undefined value. The exception and Python stack alone did not
identify the transaction or the operands.

The [runner](../../src/townlet/demo/runner.py#L2297-L2333) discarded the
open episode. The store retained just the save after 32 transitions
and the database showed only the first capped episode. Resuming began
at counter 32. It made 31 attempts before the same error recurred.
Other exception paths can report a confirmed prefix. A diagnostic
prefix needs a clear failed status and cannot count as a completed
training sample.

A future save after transaction 62 should survive the same fault.
Show the relevant values, expression, source, world, tick and stack
together. Keep transaction 63 out of valid replay and new saves. A
different formula is a design edit with its own compatibility checks.

## One stream or four short episodes

Keep the total at 32 transactions. Compare the original memoryless
brain with a single-layer LSTM of width 16, dropout zero. Use sequential
uniform replay, four-step full windows, whole-episode retention and
a window mean for the LSTM. Keep the replay minimum and batch size at four.

| Episodes × length | Flat updates | Recurrent updates | First recurrent update | Transactions starting at the fixed amount of 60 |
| --- | ---: | ---: | --- | --- |
| 1 × 32 | 8 | Compile refused | None possible | 1 in the flat run |
| 2 × 16 | 8 | 4 | Tick 20 | 1, 17 |
| 4 × 8 | 8 | 6 | Tick 12 | 1, 9, 17, 25 |

The [compiler](../../src/townlet/universe/validation/semantics.py#L534-L567)
correctly diagnosed `RECURRENT_REPLAY_UNTRAINABLE`. The
[learner](../../docs/config-schemas/learner.md#replay) sees the
completed sequence only after its final tick’s training opportunity.
A new episode resets customer fatigue, changes the transaction sequence
and advances exploration decay. Even the flat learner ended at different
exploration rates of 0.995, 0.990025 and about 0.98015.

The [level](../../src/townlet/config/level_config.py#L52-L64) and
[run](../../src/townlet/config/run_config.py#L20-L29) require positive
limits. Increasing them postpones a reset. A [continuing world](execution-review.md#learn-without-resetting-the-world)
also needs bounded access to completed portions of an open history.

## The same events with different actions

I encoded four amounts as ordinary VFS state in the bank pack. Start
at 60. Add an unexposed episode counter starting at zero. In the same
phase that saves the current amount, increment the counter and set
the next amount from the old counter. Stop after four transactions.

```text
where(position_in_stream == 0.0, 12.0, where(position_in_stream == 1.0, 95.0, 34.0))
```

| Directed responses | Amounts seen | Fatigue after the third response | Reward on transaction three |
| --- | --- | ---: | ---: |
| Alert every time | 60, 12, 95, 34 | 0.75 | 0.20 |
| Stay silent twice, then alert twice | 60, 12, 95, 34 | 0.25 | 0.70 |

Replaying the original customer fatigue with the amounts would have
erased the effect of the new decisions. A formula with a case per row
also couples the size of the rule to the length of the recording.
The [declaration registry](../../src/townlet/universe/families.py)
offers no general recorded-event source with typed fields and a position
that advances with its world. Preserve [event identity and timing](execution-review.md#give-the-world-a-recording)
while computing consequences from current state.

## Which events count?

I ran the same four transactions again with two named VFS conditions
in the [bank pack](examples/transaction-alerts/world.yaml). For each
condition, add a private scalar counter starting at zero. In
`next_transaction`, add 1 to each counter when its condition holds.
At this phase `amount` still holds the amount the agent saw and
`alerted` reflects the action just taken.

| VFS condition | Count after each response if always alerting | Count if silent twice, then alerting twice |
| --- | --- | --- |
| `amount >= 50.0` | 1, 1, 2, 2 | 1, 1, 2, 2 |
| `amount >= 50.0 and alerted > 0.0` | 1, 1, 2, 2 | 0, 0, 1, 1 |

Both counters worked. The payments matched the run without counters.
This distinction matters for [decision 6](execution-review.md#a-reward-change-without-an-episode-ending).
The first condition gives both policies the same schedule on these
inputs. Under the second, a policy that stays silent can stop its own
schedule from advancing.

**What remains missing.** The [training counters](../../src/townlet/training/clock_ledger.py#L12-L26)
track fixed units of work. The [drive declaration](../../src/townlet/config/drive_config.py#L34-L66)
accepts a VFS value for each term. An author could use a counter in
that value to change future payments. The curriculum still needs to
track a declared change, restore it and [rescore old experience by term](GAP_ANALYSIS.md#when-the-reward-changes-during-a-run).

For example, suppose the fatigue weight later reaches 1.5 for both
learners. Rescoring transaction three would give `0.95 − 1.5 × 0.75`
= −0.175 and `0.95 − 1.5 × 0.25` = 0.575. Those are design calculations.
The amounts actually paid remain 0.20 and 0.70.

## A completed run with no work

Set four training worlds, replay minimum and batch size eight, 20 declared
episodes, a one-batch launch and a final fatigue measure averaged over
worlds. Use the original alert formula with an explicit multiplier of
1.0 on fatigue. Set evaluation epsilon to zero.

| Transition budget | Used | Batched ticks | Updates | Saved next episode | Runner status |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0 | 0 | 0 | 0 | completed |
| 5 | 4 | 1 | 0 | 1 | completed |
| 128 | 128 | 32 | 8 | 1 | completed |

The [budget rule](../../src/townlet/demo/runner.py#L171-L190) requires
room for all live worlds on a tick. At five, one transition remained
unused. Both nonempty runs decayed epsilon to 0.995. The
[zero-update check](../../src/townlet/demo/runner.py#L928-L948)
at the declared horizon did not apply to these shorter launches.

Every save could be evaluated. All three policies stayed silent for
every held-out transaction. Both comparisons against the longest run
reported zero difference in final fatigue and no changed family.
The [comparison](../../scripts/compare_runs.py#L42-L75) identifies the
policies and training seeds but omits budgets, steps and update counts.
Keep the option to test a fresh brain. Label the amount of learning
behind each result, including zero.

## Three seeds, two rewards

Train the bank agent from scratch twice for each seed. In both variants
pay only on an alert. Use the transaction amount divided by 100 less
the fatigue charge. A charges fatigue once. B charges it twice.
Record final fatigue as a measure, with lower preferred, and count
alerts separately. Use the same two held-out worlds, seed 1042, two
episodes each and greedy evaluation with epsilon zero.

| Training seed | Alerts in A out of 128 | Alerts in B | Mean final fatigue A | Mean final fatigue B |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0 | 0 | 0 | 0 |
| 43 | 85 | 0 | 0.625 | 0 |
| 44 | 68 | 0 | 0.5 | 0 |

All six runs completed 24 updates each. [Pairing the checkpoints](../../docs/config-schemas/comparison.md#read-the-json)
identified only a changed drive within each pair. Seed 42 alone hides
the differences at 43 and 44. Silence minimises this measure while
missing every important transaction. [Count missed alerts as well](uac-examples.md#one-bank-agent-without-a-map)
before interpreting the result. No training quality claim follows.

I arranged the six runs and three comparisons separately. The
[release study](../../scripts/learning_check/PROTOCOL.md#training)
has a purpose-built script for four variants and three seeds, including
[restart accounting](../../scripts/learning_check/PROTOCOL.md#outputs-and-recovery).
The [ordinary comparison](../../scripts/compare_runs.py#L90-L113)
describes two checkpoints. Neither provides the general declared
[trial plan](execution-review.md#run-a-set-of-trials).

**Must someone keep a viewer open?** The [study worker](../../scripts/learning_check/train_worker.py#L13-L41)
trains without one. It accepted the four-world pack with budgets of
five and 128. At a budget of one it returned status 2 with an
interruption record even though the runner reported completion with
zero steps. The [demo launcher](../../src/townlet/demo/unified_server.py#L215-L251)
starts an inference process alongside training. Its source treats an
unexpected inference exit as an error and initiates shutdown. A browser
disconnect and a failed inference process are different events.
We did not induce a server failure.

### Try the seed 43 pair

Use Bash, the active project environment and `jq` from the repository
root. Prepare two scratch copies. Leave the original pack intact.

```bash
study=$(mktemp -d)
for side in a b
do
  cp -R openspec/recovery/examples/transaction-alerts "$study/$side"
done
printf 'Edit the two packs under %s\n' "$study"
```

Edit only the copies. In both `levels/L0/level.yaml` files, set
`run.identity.seed` to 43, `episodes` to 3 and the checkpoint interval
to 1. Keep one world. In each `learning.yaml`, set evaluation epsilon
to 0.0, replay capacity to 256 and both batch size and minimum to 4.
Use `handled_amount / 100.0 - 1.0 * fatigue` in A and
`handled_amount / 100.0 - 2.0 * fatigue` in B. Add this top-level
measure to both copies of `learning.yaml`.

```yaml
measures:
  fatigue_end:
    source: {variable: fatigue, stat: final}
    select: "true"
    perspective: actor
    aggregate: {over: worlds, by: mean}
    empty: null
    better: lower
```

In the same shell, train each copy once and compare the final saves.

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
  for side in a b
  do
    python scripts/learning_check/train_worker.py --pack "$study/$side" \
      --level L0 --episodes 3 --out "$study/run-$side"
    jq '{world_steps, optimizer_updates}' "$study/run-$side/train_summary.json"
  done
  python scripts/compare_runs.py \
    --a "$study/a" L0 "$(jq -r .final_checkpoint "$study/run-a/train_summary.json")" \
    --b "$study/b" L0 "$(jq -r .final_checkpoint "$study/run-b/train_summary.json")" \
    --measure fatigue_end --episodes 2
)
```

On the review installation both training summaries reported 96 steps
and 24 updates. The comparison gave `mean_a_minus_b` of 0.625.
Only `drive_hash` differed in `family_differences`. Keep separate
output directories for each fresh pair. Reusing a run can resume it.

## What the old curriculum did

**Required before exit.** John chose [automatic progression and retreat](recovery-exit.md#7-restore-lost-training-controls)
for a single learner using a declared measure. The broader curriculum can follow.

**The trainer really did change difficulty.** During the exit review I ran
the earlier `DemoRunner` from `35b5ed16e9e` on CPU with one learner.
I used `configs/level_1_1_integration_test.yaml`, Python and Torch seeds
42, two episodes, a curriculum horizon of 20, advance and retreat
thresholds 0.2 and 0.1, minimum four steps at a stage and entropy
gate 5. The horizon scales the tracker. The runner’s loop allowed 500
steps. These deliberately permissive settings test reachability.

| First episode, decision number | 1 | 6 | 10 | 14 | 18 | 22 | 26 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage at the environment call | 1 | 2 | 3 | 2 | 3 | 2 | 1 |
| Depletion multiplier passed to the world | 0.2 | 0.5 | 0.8 | 0.5 | 0.8 | 0.5 | 0.2 |

Both episodes together took 249 steps. Changing only the entropy gate
to zero kept the learner at stage one throughout. The runner updated
the tracker after each step (`35b5ed16e9e:src/townlet/demo/runner.py:303–311`).
The controller read survival, changing average reward and action scores
(`35b5ed16e9e:src/townlet/curriculum/adversarial.py:184–230`).
The environment scaled depletion (`35b5ed16e9e:src/townlet/environment/cascade_engine.py:141–156`).
This proves automatic progression and retreat for one learner. It says
nothing about teaching quality, independent students or safe resume.

**A partial replacement already works.** On the merge I tried a fixed
[Schoolyard](examples/schoolyard/) rule. A persistent, engine-only scalar
starts at 1 with bounds 1–3. At `tick`, tiredness grows by 0.01 times that
scalar. At `after_effects`, add one for RIGHT or DOWN and subtract one
otherwise. Start at (0,0), with Job at (4,4) and Bed at (3,4). Use seed
42, three five-tick episodes, save every episode and set uniform replay
capacity to 256 with minimum and batch size four.

In the first episode the scalar ended successive ticks at 2, 3, 3, 3, 2.
Tiredness reached 0.12. The next episode began at difficulty 2 and the
first tick cost 0.02. Relaunching after episode one reproduced all 15
readings and the [compared learning state](../../tests/test_townlet/regressions/bac/test_shutdown_discards_open_episode.py#L116-L147)
after three updates. VFS can already vary a cost as the worker acts.
That experiment never consulted the learner’s scores, recorded a
training stage change or selected the next lesson.

**How the connection broke.** At `d1cad1c0910:src/townlet/demo/runner.py:716–726`
the update ran at episode closure with every row marked done. The
tracker in that revision zeroed
completed step counts before calculating survival
(`d1cad1c0910:src/townlet/curriculum/adversarial.py:85–118,252–265`).
A fresh learner needed survival strictly above a nonnegative threshold.
Here a passing test of the tracker alone could miss a dead control.

**What still worked in isolation.** The pre-removal factory
accepted an adaptive curriculum
(`6530a73502d^:src/townlet/curriculum/factory.py:48–70`).
We ran the earlier tracker, state handling and tensor calculation in
isolation on CPU. Use two rows, a ten-step maximum, eight steps as the
minimum time at a stage and increasing counts from one through eight
without an ending. Vary only which row has strongly separated action scores.

| Scores in each row | Stages selected | Intended multipliers | Result after applying the old shared rate to starting values of 1 |
| --- | --- | --- | --- |
| [12, 0] and [0, 0] | 2 and 1 | 0.5 and 0.2 | 0.5 and 0.5 |
| [0, 0] and [12, 0] | 1 and 2 | 0.2 and 0.5 | 0.8 and 0.8 |

A saved tracker restored both stages. Eight one-step completions brought
both back to stage one. The [release factory](../../src/townlet/curriculum/factory.py)
creates only the static curriculum. Preserve individual progression,
retreat and the reason for each change.

The old controller computed separate stages
(`6530a73502d^:src/townlet/curriculum/adversarial.py:239–265,294–378,453–475`).
The population took the **first** multiplier
(`6530a73502d^:src/townlet/population/vectorized.py:759–791`).
Applying that scalar at unit rate reproduced the last column
(`6530a73502d^:src/townlet/vfs/vtc_kernels.py:13–23`).
These component trials do not establish a successful historical run.
[Q19 and q45](../../docs/architecture/RUNTIME.md#7-learner-cadence-and-the-completion-clock) now require
progress from declared measures and a compiled curriculum.
[Q51](../../docs/architecture/CAC.md#8-where-cac-sits-among-the-others)
protects the fixed rules. A stage cannot rewrite the world’s physics.

## Which checkpoint was best?

The 2025 trainer chose the first agent and requested the best five
checkpoints by total reward
(`4c6a1c55353:src/hamlet/training/trainer.py:59–67,179–181,354–378`).
We ran the old ranking function with a callback that recorded the
choices without deleting anything. For scores 10, 50, 20, 80, 30
and a limit of three, it kept episodes 1, 3 and 4 by reward or 2, 3
and 4 by recency, counting from zero
(`4c6a1c55353:src/hamlet/training/checkpoint_manager.py:231–269`).

`7faf4f1b58a` removed the manager. A later manual still advertised it
as available (`a800da6a:docs/manual/TRAINING_SYSTEM.md:3–24`).
**The trainer also used that ranking.** I exercised the historical
trainer’s save and final-metrics methods with the real checkpoint
manager in an empty temporary directory. A stand-in agent wrote the
episode number as its weights. A logging callback checked the directory.
With rewards −200, 10, 50, 20, 80, 30 and 70, take periodic saves at
episodes 1–6. The manager retained 2–6. The final save at 7 used the
mean of seven rewards instead of the latest episode’s reward. It had
already disappeared when the trainer tried to log it. See
`4c6a1c55353:src/hamlet/training/trainer.py:125–135,340–378,417–438`.
This checks file retention with supplied readings. It does not establish
a complete historical training run. Preserve the ability to find and
retain useful candidates separately from the latest safe save.

The [current store](../../docs/config-schemas/run.md#checkpoints-and-recordings)
identifies saves by publication and next episode. The [release study](../../scripts/learning_check/PROTOCOL.md#training)
chose the final checkpoint in advance. Neither supplies a general
selection rule for an author’s chosen measure. Keep the most useful
candidate distinct from the last safe point for recovery.

## The same weights with a different input

Start with [the token transfer pack](../../configs/test/token_transfer_a/)
on CPU, seed 42. The donor completed 16 ticks and two optimiser updates.
Use three separate recipients under `strict_complete` and `fresh_target`.
Keep the first unchanged. In the second, double the [normalisation
maximum for energy](../../configs/test/token_transfer_a/groups.yaml#L11-L22).
In the third, change only the discount from 0.99 to zero.

| Check | Observed in Hamlet |
| --- | --- |
| Transfer report | All six action heads matched in all three. All 30 named parameter tensors loaded. |
| Starting checkpoint | Both online and target tensors matched the donor’s online values exactly. The recipients had zero updates. |
| Train for one episode | Each ran for 61 ticks and 13 updates. All 30 online tensors changed. Target tensors stayed fixed with a sync interval of 100. |
| Changed scale | Raw energy 1 produced 0.5 instead of 1 at index 16 of 34. All six scores changed under the donor. The top action stayed the same. |
| Changed discount | The [bootstrap calculation](../../src/townlet/training/q_targets.py#L110-L131) now gives future value zero weight. No potential shaping term used the discount. |

The [transfer identities](../../src/townlet/training/transfer.py#L131-L165)
changed at the execution and universe level in both edited cases. The
[parameter check](../../src/townlet/training/transfer.py#L439-L473)
accepted both. A studio needs to see the changed input meaning or
learning assumption explicitly. Preserve deliberate reuse while
checking the [game interface](../../docs/architecture/EXPORT.md#the-contract-an-outside-game-must-meet)
separately. The [earlier transfer checks](GAP_ANALYSIS.md#e-what-can-travel-between-runs)
already established that two recipients could train after installation.
These trials expose changes that strict transfer does not explain.
The documented external handoff remains missing.

## Work without a live decision

**Inactive worlds.** In the [episode fixture](../../tests/test_townlet/regressions/fixtures/episode_lanes.py#L155-L195)
use 32 worlds, a 33-tick cap and a replay minimum of 1,025 so no update
runs. Let 31 worlds finish on tick one. The last waits until ending
on tick 32. Count rows reaching the [policy forward pass](../../src/townlet/population/vectorized.py#L1826-L1842).

| Schedule | Live decisions | Rows computed |
| --- | ---: | ---: |
| All finish on tick 1 | 32 | 32 |
| All finish on tick 32 | 1,024 | 1,024 |
| One lasts until tick 32 | 63 | 1,024 |

Skipping 961 inactive rows may help. Starting fresh episodes in those
rows changes the experience and update schedule. Keep the same work
for each live decision when comparing execution plans. Check
[batching and private state](compiler-directed-batching.md#three-decisions-the-compiler-must-keep-separate)
before selecting an implementation.

**Checkpoint copies.** In the five-episode goal trial the interval
was five. Only the initial and final saves were published. The runner
[retained each completed boundary](../../src/townlet/demo/runner.py#L952-L978).
The [uniform replay serializer](../../src/townlet/training/replay_buffer.py#L395-L413)
copied 0, 4, 8, 12, 16 and 20 rows. That is 60 row copies for 20
transitions. The last call alone cloned 1,460 bytes of tensors.
Measure capture separately from file writes. Any optimisation must
preserve clean interruption and exact continuation. Both experiments
count work. Neither measures a speedup.

## Scope of the checks

The review used temporary CPU packs, an earlier trainer and selected historical functions.
The training examples are small controls for specific questions.
The 388 targeted tests passed across episode handling, learning,
evaluation, comparison, checkpoint recovery and transfer. The trials
in this report were additional checks. No GPU timing, external game
integration, long-running service trial or full repository gate was run.
