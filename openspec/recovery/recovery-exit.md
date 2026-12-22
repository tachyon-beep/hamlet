# What had to work before Hamlet left recovery

**Recovery is over.** John declared it on 23 December 2026, after the
[exit check](#what-the-exit-check-found). The rest of this page is the plan as
it stood, kept as a record.

**Why recovery was needed.** On [0.2.1, `9febd1e72c8`](README.md#two-streams-of-work),
renaming a file changed the job a worker took. Naming a calculation
changed the answer. Extending one world changed a frozen policy’s next
decision in another. Any one of these can invalidate a comparison.

**Status, 23 December 2026.** All eight repairs are built. The exit check
[found further defects](#what-the-exit-check-found), which are corrected. That
section says what was tested and on which commit.

**John’s ruling, 20 December 2026.** Fix the defects we find and restore
demonstrably lost author and operator capabilities before exit. Skip
work a replacement will overtake. Keep the replacement responsible for
the outcome. Previously unwired designs and extensions can follow unless
a current experiment needs them. [Two workers in one world](README.md#first-milestone-after-recovery)
come first after exit.

**Also required before exit.** A trainer must move one learner forward and
back through [compiled stages](#7-restore-lost-training-controls). This was
built on 22 December. Check again on the exit candidate that the lesson changes
and the learner can resume from the new stage.

[Repair order](#repair-order) · [Recovered capabilities](#what-we-need-to-get-back) ·
[Candidate checks](#the-exit-decision) · [All 60 capabilities](recovery-scope.md) ·
[Evidence by subsystem](GAP_ANALYSIS.md)

## How to apply the ruling

These are engineering recommendations applying the ruling to the seven
reviews. Each of the eight areas has **open work** on the comparison baseline.
The examples are ways to tell whether a repair worked. A failed example
can expose a general defect. Passing it covers only the behaviour tested.

- **Fix a wrong answer even in an unusual pack.** This includes broken
  paths, ignored settings and false claims in the documentation. Accept
  intentional asymmetry, masked inputs and poor strategies. An author
  can want a weak opponent. See [the project’s standard](../../docs/vision.md#what-it-refuses-to-be).
- **Recover the outcome in ordinary declarations.** Keep the authored
  rule, generalise its smallest missing operation and check the work it
  requires. A privileged example or per-scenario Python fails this test.
- **Avoid a throwaway fix.** Name the replacement, what it preserves and
  where to check it. A design sketch alone leaves a current failure open.
  For example, use one decision record for training, checkpoint play
  and replay. Three independent corrections to browser labels could
  still describe the wrong turn.
- **Keep the scope narrow.** [Approved](openspec-guide.md#how-to-record-gaps)
  describes intent. A component test shows what that component did.
  Treat an untested alternative as an investigation until the smallest
  discriminating check settles it.

## Repair order

| When | Repair | A result that would change the exit decision |
| --- | --- | --- |
| Start together | [1 · Declarations](#1-run-the-declarations-the-author-meant) | Renaming a file keeps Job in place and the worker earns the same pay. |
| Start together | [2 · VFS](#2-give-a-reusable-rule-one-meaning) | A named fraction and an inline fraction take the same branch after restocking. |
| Start together | [3 · Isolation](#3-keep-independent-worlds-independent) | One more tick in one simulation leaves its neighbour’s policy draws intact. |
| Use those guarantees | [4 · World and objects](#4-preserve-space-time-and-the-chosen-object) | A different origin preserves reach. The opening clock and action mask agree. |
| Use those guarantees | [5 · Outcomes](#5-separate-the-event-the-payment-and-the-result) | The author can cap the delivered total and record an ending without judging it. |
| Follow the same decision through the system | [6 · Training and comparisons](#6-make-training-failure-and-comparison-intelligible) | A zero-update run is identifiable, a failed tick is diagnosable and transfer discloses changed inputs. |
| Follow the same decision through the system | [7 · Training controls](#7-restore-lost-training-controls) | A lesson changes in both directions. Choosing a candidate leaves recovery intact. |
| Follow the same decision through the system | [8 · Viewer](#8-let-a-spectator-see-what-happened) | A spectator follows real training and sees the right action, payment and ending. |

The sequence is a recommendation. Review [recurring costs](#costs-that-affect-exit)
with each repair. The detailed sections below link back to the evidence.

**Follow-up on `2ce7dbc0e27`.** The [six VFS risks](vfs-remediation.md#1-correct-existing-behaviour)
concern isolation (3), replacement timing and draws, effect counters (4)
and interaction reporting (6 and 8). All six were [repaired on 22 December](../changes/archive/2026-12-23-correct-vfs-lifecycle-outcomes/design.md#what-the-evidence-established).
Check them again on the exit candidate. [Training controls and observation](vfs-remediation.md#4-restore-training-controls-and-observation-in-parallel)
were built alongside them. The wider library design remains outside the
exit criteria unless a current capability depends on it.

### Working on the first three repairs in parallel

The [integration review](first-three-repairs.md) covers the three changes
tested together in the main checkout. The repairs are on
[`land/recovery-1-3` at `39d876df33f`](https://github.com/tachyon-beep/hamlet/commit/39d876df33f6ea42cbe0ab31a8fe0587fac6826e).
The 0.2.1 gap analyses remain the original comparison.

| Proposal | Responsibility | Work |
| --- | --- | --- |
| [1 · Preserve declarations](../changes/archive/2026-12-21-preserve-declaration-semantics/proposal.md) | Resolve order and origins, protect the published experiment and report diagnostics. | [Compiler tasks](../changes/archive/2026-12-21-preserve-declaration-semantics/tasks.md) |
| [2 · Correct expression reuse](../changes/archive/2026-12-21-correct-vfs-expression-reuse/proposal.md) | Bind reads to the right state and rebuild the same evaluation plan on load. | [VFS tasks](../changes/archive/2026-12-21-correct-vfs-expression-reuse/tasks.md) |
| [3 · Isolate randomness](../changes/archive/2026-12-21-isolate-world-randomness/proposal.md) | Identify each draw and preserve it through sampling, rollback and resume. | [Isolation tasks](../changes/archive/2026-12-21-isolate-world-randomness/tasks.md) |

The [combined test](../../tests/test_townlet/integration/test_ordered_sampling.py)
renames a fragment and compares fresh, cached and reloaded experiments in
spatial and aspatial worlds. The diagnostic follows the file. Draws, saved
readings, effective identities and action effects stay the same.

### Working on repairs 4 to 6 in parallel

**Implemented together in the main checkout on top of `39d876df33f`.**
The [integration review](repairs-4-to-6.md) follows a worker who earns 10
in the world, receives 2 as reward and still misses a savings target. It
also covers the bank's interrupted run and the [format changes](repairs-4-to-6.md#format-changes).

| Proposal | Owns | Supplies to the others |
| --- | --- | --- |
| [4 · World interactions](../changes/archive/2026-12-21-preserve-world-interactions/proposal.md) · [tasks](../changes/archive/2026-12-21-preserve-world-interactions/tasks.md) | Space, clocks, placement, interaction resolution, object lifetimes, storage and observation layouts | Entry tick, permitted view, legal mask, attempted action, actual subject, progress and successor facts |
| [5 · Events, rewards and measures](../changes/archive/2026-12-21-separate-events-rewards-and-measures/proposal.md) · [tasks](../changes/archive/2026-12-21-separate-events-rewards-and-measures/tasks.md) | Event and stop resolution, BAC delivery, term evidence in replay, sample eligibility and outcome fields | All matching facts, selected stop, learner bootstrap eligibility, payment breakdown and measure samples |
| [6 · Training and comparisons](../changes/archive/2026-12-21-explain-training-and-comparisons/proposal.md) · [tasks](../changes/archive/2026-12-21-explain-training-and-comparisons/tasks.md) | Launch and stop reporting, safe saves, error diagnostics, comparison and transfer | Exact retained work, failure context, identities, paired inputs and changes in meaning |

Use world ID, actor, episode sequence and decision tick to match records.
The entry mask identifies choices at selection. The successor mask
governs the next decision and any learning target that uses it.

**Repeat these checks on the recovery candidate.**

1. In a [Schoolyard](../../examples/schoolyard/README.md) variant, put Job and
   Bed together and work a three-tick shift without a calendar. Interrupt,
   refund once and restart. Award 10 in wages and 2 in external reward on
   completion. Add the actual novelty reading and cap delivery at 2. Match
   the resolved job and final tick to the state change, reward breakdown,
   replay sample, reloaded save and measured outcome. Use the separate
   [first-visit control](../../tests/test_townlet/regressions/test_dac_reward_defects.py)
   for an exact novelty of 1. Repeat visits can earn a different bonus.
2. Use [transaction alerts](../../examples/transaction-alerts/README.md) with
   separate exact and coarse publications. Verify both checkpoints and
   pair the same seeded inputs. Change a physical rule and require the
   paired claim to fail. In separate copies, compare shutdown at 62,
   a budget of 62 and a fault at 63 against uninterrupted training.
3. Repeat across fresh compilation, cache and reload. Reorder two
   independent worlds. With the same actions, the unchanged world’s
   simulation and draws must remain bitwise identical. When comparing
   [policy decisions](../../docs/architecture/RUNTIME.md#3-the-s1-model-and-what-it-means-for-every-structure), also
   hold inputs, weights, memory, mode, exploration settings, lesson and
   selection streams fixed. Run the [local and CUDA checks](../../CONTRIBUTING.md#the-local-gate)
   together on one revision and identify any unverified path.

[Training controls](#7-restore-lost-training-controls) and
[watching real training](#8-let-a-spectator-see-what-happened) were built
afterwards, on 22 December. Check them separately on the exit candidate.

### 1. Run the declarations the author meant

- [Rename Job’s file](compiler-gap-analysis.md#a-rename-changed-the-experiment)
  within the same scope. Keep seeded placement, action meanings and the
  first interaction unchanged. Preserve explicit order where it matters.
  Make any ambiguous priority visible to the author.
- [Protect the compiled experiment](compiler-gap-analysis.md#one-identity-two-views).
  An edit that hides both targets must fail or produce a distinct effective
  experiment. Fresh compilation, cache use and reload must agree. Show
  [which brain the level selected](GAP_ANALYSIS.md#b-the-brain-changed-before-training),
  actions, rule order, seed, limits and where overrides came from.
- [Align the schema and runtime](compiler-gap-analysis.md#what-the-editor-can-explain).
  Reject Boolean seeds and episode lengths at the offending field.
  Name each affected source when errors share a line. Refuse inert
  behaviour and expose implicit choices. Keep purposeful metadata
  identifiable [as metadata](../../docs/experiments/required-field-consumers-159.md).
- Give [statically known warnings](compiler-gap-analysis.md#what-the-compiler-could-have-told-me)
  at compilation and repeat relevant ones at trainer pre-run, including
  hidden clipping, [indistinguishable items](vfs-gap-analysis.md#which-object-does-the-reading-describe)
  and resource cost. Label sampled suspicions with the sample. Keep
  deliberately unusual experiments possible.

### 2. Give a reusable rule one meaning

After an earlier phase raises stock from 2 to 8, [the named and direct
fractions](vfs-gap-analysis.md#which-stock-did-the-rule-read) must both
give 0.8 and take the same branch. In the same-phase control both read
0.2. Preserve a Boolean saved earlier, a deliberate lag and a random
sample. Recheck after serialisation. Distinguish a reusable expression
from an assignment and fold only what is known at compile time.

[Eight doublings](vfs-gap-analysis.md#what-one-rule-costs) took 255 additions
inside one rule on 0.2.1. The [local repair](first-three-repairs.md#vfs)
takes eight on one snapshot. Vary the phase and active rows to catch
invalid reuse. Preserve [conditional masking](vfs-gap-analysis.md#can-the-worker-see-a-coarser-report).
A valid scaled value still has to be legal for its recipient.

The [sparse membership check](first-three-repairs.md#an-editable-set-of-sparse-codes)
found a remaining primitive gap. Three widely separated IDs consumed
8,000,032 bytes per world in a dense table. The sparse alternatives repeat
work for each member. [`one_of`](../../docs/config-schemas/expressions.md#logic-and-masks)
closes the gap. It prepares one integer set and tests exact membership with
one search. Recheck it in a signal and a rule, with codes above 2⁵³. Mutable
collection reads stay separate.

### 3. Keep independent worlds independent

Use [the frozen two-world evaluation](execution-gap-analysis.md#one-more-tick-in-another-world).
One extra step in the first world must leave the second world’s draws,
scores and actions bitwise unchanged, including dropout. Check by world
identity with rows reordered. Keep the intentionally
[shared learner or shared curiosity](GAP_ANALYSIS.md#c-what-an-update-can-change)
distinct from accidental influence. Preserve independent resources.

[Add a draw](vfs-gap-analysis.md#yesterday-and-the-next-draw) to one
command. Unrelated random sites must keep their draws. Record deliberate
shared sequences and restore their state. Do this before changing batching
or skipping inactive rows.

### 4. Preserve space, time and the chosen object

- [Translate a five-unit trip](strata-gap-analysis.md#five-units-from-work).
  Movement, reach and bounded observations must still agree. Keep
  [tick 16,777,217](strata-gap-analysis.md#which-tick-opens-the-job)
  distinct in clocks, rules, masks and replay. Refuse genuinely
  unrepresentable values with a precise explanation before launch.
  Clipping the display cannot repair a wrong decision.
- Admit [one-way and stationary play](strata-gap-analysis.md#a-one-way-course)
  when legal actions exist. Fix [false spawn refusals](strata-gap-analysis.md#where-the-worker-starts)
  where a cell is guaranteed free. Preserve deliberate constraints and
  seeded placement. An [elapsed-time job](uac-gap-analysis.md#an-interrupted-shift)
  should work without a calendar and still distinguish completion,
  interruption, refund and restart.
- Preserve explicit target priority and identify [which offer fired](uac-gap-analysis.md#which-target-did-the-worker-choose).
  Check that permitted [effects](uac-gap-analysis.md#temporary-effects-and-their-targets)
  identify their actual subject and item readings follow the same live
  instance through movement, expiry and slot reuse. Test with two tools
  and different wear. A hidden subject must stay hidden.
- [Vary a connection outside sight](strata-gap-analysis.md#two-visible-ends).
  For a local view, preserve all permitted readings including grouping,
  masks and order. Show when whole-region identity, distances or other
  channels disclose more. An intentionally published instrument can
  reveal a distant target. A facing filter on one channel alone does
  not hide the [ordinary target rows](visualisation-gap-analysis.md#turn-in-place).

### 5. Separate the event, the payment and the result

Let the author [stop at 500 or wait until 503](uac-gap-analysis.md#who-decides-when-to-stop),
record a fact without ending play, measure health without a ranking and
choose the last payment independently. The same ending can pay opposite
rewards. Drop compulsory world verdicts, automatic survival judgements
and accidental changes in payment when an author changes only stopping.

Apply the [delivered reward rule](uac-gap-analysis.md#what-was-removed-from-reward)
in BAC through VFS. For 2 from work plus 1 from curiosity, a declared
cap of 2 must pay 2 in the world, experience and reports. Preserve the
original contributions and payment through replay and checkpoint reload.
Compute novelty and random terms once. Warn when the final calculation
loses the shaping guarantee. Keep transformations of learning targets separate.

[Count the right outcomes](architecture-review.md#changing-the-denominator-changes-success--ex1-ob3).
A saver, a cap and a budget interruption give one saver in two eligible
episodes. Include the last step. Label duration among savers separately
from duration across everyone. A valid terminal on the final tick wins
precedence over a cap.

### 6. Make training, failure and comparison intelligible

- [Report requested and actual work](execution-gap-analysis.md#a-completed-run-with-no-work).
  On four live worlds a budget of one ran zero transitions. Five ran four.
  Report unused budget, ticks, updates, interruptions and the checkpoint
  behind every comparison. Align the runner and launcher status when
  [no work fits the budget](execution-gap-analysis.md#three-seeds-two-rewards).
  Detect [provably untrainable runs](compiler-gap-analysis.md#one-episode-with-no-learning)
  early. Allow an intentional evaluation of a fresh policy.
- [Fail on transaction 63](execution-gap-analysis.md#a-bad-reward-on-transaction-63).
  Show the offending expression, operands, source, stack, world, actor,
  tick and last safe save. Keep failed work out of valid experience.
  Also test [no legal choice](GAP_ANALYSIS.md#d-why-an-action-was-excluded).
  Preserve exact episode recovery after an ordinary stop. A budget cut
  that changes the training result must remain distinguishable.
- Preserve [paired reward comparisons](execution-gap-analysis.md#three-seeds-two-rewards)
  on one held-out set. Label training seeds separately from repeated play.
  For [publication alone](vfs-gap-analysis.md#same-transactions-two-different-reports),
  pair the exact amount and flag views when inputs and world rules match.
  Reject changes to physical rules, draws or evaluation horizon. Retain
  separate checkpoint identities and access checks for each experiment.
- [Show changed meanings before transfer](execution-gap-analysis.md#the-same-weights-with-a-different-input).
  Doubling an input scale changes the decision problem. Zeroing the
  discount changes learning. Report each explicitly. Verify compatible
  reuse updates inherited weights and leaves the donor intact. Preserve
  deliberate partial transfer with clear limits on the claim.

### 7. Restore lost training controls

**Built on 22 December 2026.** See the [evidence and limits](../changes/archive/2026-12-23-connect-training-controls-and-observation/design.md#what-the-evidence-established).
The text below states the outcome to check again on the exit candidate.

**Keep the useful save.** Recover [selection by a recorded training
result](execution-gap-analysis.md#which-checkpoint-was-best) through an
authored criterion. Pick a candidate other than the latest, retain
its identity and reason, then resume from the latest safe boundary.
Protect that save even when it scores poorly. A training score is
in-sample evidence. [Separate validation matches](execution-review.md#choose-which-save-to-test)
and final held-out evaluation serve different purposes.

**John’s second ruling.** Restore automatic progression and retreat
before exit. [The earlier trainer](execution-gap-analysis.md#what-the-old-curriculum-did)
could change difficulty during an episode. A VFS rule can already change
costs as the worker acts. Recovery also needs the trainer to select the
next lesson using evidence about the learner. Reuse the
[existing progress samples](../../docs/architecture/RUNTIME.md#7-learner-cadence-and-the-completion-clock).
Current curiosity annealing can adjust a weight while the curriculum
stays at stage zero. A cut lane supplies no new progress sample.
Other lanes that finished can still supply eligible results.

1. Compile two compatible stages and a VFS condition over a declared
   training measure for one learner. Keep world definitions and the
   brain interface fixed under [q45, q47 and q51](../../docs/architecture/CAC.md).
2. At a declared boundary, drive the measure through advance, hold
   and retreat. Verify an observable change in a permitted setting,
   such as which declared practice task is active. Verify both directions
   and the unchanged case. A stage counter alone cannot pass.
3. Record the learner, measure, value, rule, boundary and old and new
   stage. Resume from the higher stage with any history the condition
   needs. The same subsequent evidence must yield the same transition,
   work and learning state as the uninterrupted run.
4. Apply the [approved replay rule](../changes/archive/2026-12-23-connect-training-controls-and-observation/specs/practice-progression/spec.md).
   Keep the same reward in both stages. In one pack admit compatible
   examples from both tasks and keep priorities and scale. In another
   select only the active task in VFS. Demonstrate the difference on
   promotion and retreat, preserving original payments and draws.
   Restore the same eligible examples and next update under each policy.
   Neither rule can revive expired access.

Use controlled readings to exercise the decision and an ordinary
training run to verify the connection. Keep timing and settings explicit.
This check needs no change to reward weights, world physics or a
second learner. The [broader curriculum](recovery-scope.md#training-observation-and-handoff)
can follow.

### 8. Let a spectator see what happened

**Built on 22 December 2026** with repair 7. The same
[evidence](../changes/archive/2026-12-23-connect-training-controls-and-observation/design.md#what-the-evidence-established) covers it.

- Restore [actual training observation](visualisation-gap-analysis.md#what-live-means)
  of a selected world and its occupancy. Match the training actions and
  payments. Pausing the display must leave the learner running unchanged.
  Bound capture work, report lag and gaps and distinguish training,
  new checkpoint play, a fresh policy and a recording.
- Publish the [entry observation, legal mask and scores](visualisation-gap-analysis.md#the-action-that-looked-impossible)
  with each decision. Keep the resulting state and next mask distinct.
  All four alternating decisions must look legal. Four consecutive
  alerts must count four times at every playback speed. Show the actual
  target’s availability. Clearing the alert log cannot change current
  readings. Let the user inspect [all six stores](uac-gap-analysis.md#what-the-viewer-can-hide),
  including zero visits, and distinguish visits from purchases.
  Never turn rescaled scores into confidence.
- For the same scripted decisions [label 0.35 external and 1.35 total](visualisation-gap-analysis.md#two-readings-for-the-same-payment).
  A healthy worker who saved 10 reached `saved_up`. Remove the death
  certificate and arbitrary ratings. Use declared presentation in
  exports instead of assigning colours by scenario names.
  Restore [dependency hints](visualisation-gap-analysis.md#what-ended-the-shift)
  from declarations. Distinguish potential dependencies from recorded causes.
- [Join late, pause, step and seek](visualisation-gap-analysis.md#three-spectators-one-cursor).
  Preserve source, episode, world, participant and tick. Keep spectator
  positions independent and clear stale history on a switch. A single
  step must advance exactly one decision tick in the chosen stream.
  Report [coordinates for supported spaces](visualisation-gap-analysis.md#a-position-without-a-map)
  without inventing a map. Honour the selected view in the payload.
  The [extra replay fields](visualisation-gap-analysis.md#what-the-recorder-keeps)
  were observed in a browser message. Policy access was never established.

### How repairs 7 and 8 meet

The [walkthrough](execution-review.md#one-decision-through-recovery)
uses one batch for promotion and selection. Attribute the candidate to
the completed task, record the next task, then publish and protect the
latest continuation independently. Interrupt an open batch and separately
interrupt publication of accepted work. A returning spectator must be
able to reconcile the displayed payments to the same retained range as
the learner. Resume with matching cuts and interventions, and compare
the next replay sample, update and retreat. Include the [interrupted
job](vfs-remediation.md#1-correct-existing-behaviour) with zero completions.
The [change](../changes/archive/2026-12-23-connect-training-controls-and-observation/proposal.md)
connected existing obligations. Its example thresholds and cadences are
author choices.

## What we need to get back

| Previous outcome | Minimum recovery and what replaces the old route |
| --- | --- |
| [Different distances to one target](strata-gap-analysis.md#two-distances-to-the-same-target) | Preserve both readings and check threshold decisions using the same displacement. Keep Strata in charge of reach. Reconstructing from a unit direction changed one comparison. |
| [Sparse placement](strata-gap-analysis.md#where-the-worker-starts) | A few draws in a large empty grid should avoid ranking every cell. Preserve the distribution, deterministic world identity and genuine no-space failures. |
| [Combined payment](uac-gap-analysis.md#what-was-removed-from-reward) and [replay detail](GAP_ANALYSIS.md#when-the-reward-changes-during-a-run) | Recover the final calculation and identifiable contributions once in 5. Store enough detail for individual terms so the future ramp can rescore them. The old three subtotals could not do that. |
| [Automatic training changes](execution-gap-analysis.md#what-the-old-curriculum-did) and [candidate retention](execution-gap-analysis.md#which-checkpoint-was-best) | Use the declared controls in 7. Restore automatic advance and retreat now. Discard the old assumptions that one row sets everyone’s difficulty and high reward always marks the best save. |
| [Watching training](visualisation-gap-analysis.md#what-live-means), [occupancy](visualisation-gap-analysis.md#four-ticks-two-arrivals) and [dependencies](visualisation-gap-analysis.md#what-ended-the-shift) | Use 8. Four occupied ticks and two arrivals must be distinguishable. Count the selected world, including when it is not lane zero. Synthetic novelty scores establish no visits. |

## Costs that affect exit

**Correct the demonstrated constraints.** Alongside repeated arithmetic
and sparse placement, fix [one bag reserving space for 512](vfs-gap-analysis.md#how-much-space-does-one-bag-need).
Four worlds failed the storage guard despite only one eligible bag per
world. Preserve the author’s owner, capacity, access, expiry and reuse.
Check the same operations on a request queue. Keep genuine budgets and
explain [technical limits](GAP_ANALYSIS.md#changing-the-size-of-the-world)
on rank, movement count, [history and storage](vfs-gap-analysis.md#yesterday-and-the-next-draw).
Remove arbitrary limits on otherwise supported experiments. A fixed constant alone
does not justify refusal.

**Resolve the remaining cost questions where the work occurs.** A
[63-decision run evaluated 1,024 rows](execution-gap-analysis.md#work-without-a-live-decision).
Twenty transitions caused 60 replay row copies. The [recorder](visualisation-gap-analysis.md#what-the-recorder-keeps)
captured 20 frames to publish eight. Cumulative rewards repeatedly
scanned each prefix. Compare equivalent workloads on the intended
device. Preserve exact resume, draw order and promised capture. Remove
avoidable material costs or show what requires the work. Counts alone
cannot predict speedups. Give recurring work priority over [startup scans](compiler-gap-analysis.md#what-does-launch-repeat).

## What the exit check found

The check ran on `b8667226900` on 23 December 2026. All four
[candidate exercises](#the-exit-decision) completed. They exposed these
defects, which are corrected.

| Area | What was wrong | What happens now |
| --- | --- | --- |
| Integer codes | Testing a code against a sparse set needed storage up to the largest code. | [`one_of`](../../docs/config-schemas/expressions.md#logic-and-masks) stores only the members. |
| Independent worlds | `agent_id` read as a number, so a world's position in the batch could change its play. | It is a [reference](../../docs/config-schemas/variables.md#references). A pack can store it or compare it with another, but cannot calculate with it. |
| Numbers | `true` in a number field became 1. | Number fields [refuse Booleans and quoted numbers](../../docs/config-schemas/declarations.md#numbers) at their own line. |
| Size limits | Fixed ceilings refused worlds that the device could hold. | A launch [compares declared storage with free memory](../../docs/config-schemas/declarations.md#resource-estimates). |
| Transfer | A changed movement function or trait went unreported. | A changed move is refused as a different action. Other [changed meanings](../../docs/config-schemas/brain.md#read-the-plan-before-installation) are listed. |
| Migration | The 0.2.0 converter refused every pack. | It writes the converted pack and [lists what the author must settle](../../scripts/migration_0_2_1/README.md#what-the-full-conversion-writes-and-what-it-leaves-to-you). |
| Paired comparison | Trials of different lengths were refused. A random value caused by an action passed as a shared input. | [Shared decisions are compared](../../docs/config-schemas/comparison.md#which-random-values-must-match), and draws that play can change are named. |
| Watching | Checkpoint play could not be reached from training. A finished run looked like a lost connection. | Both work, and a refusal gives its reason. |
| Recordings | Playback had no occupancy, and the participant view named offers the agent had not seen. | Recordings store where each episode began, so every arrival is counted. Unseen names are withheld. |

**Left as it is.** A formula with no declared bounds gives no clipping warning,
because its range is unknown. A space with ten or more axes prints a Python
warning about its number of actions.

**What ran on the corrected code.**

- The full CPU suite and the CUDA suite ran on `513b2e4b601`, as single-process
  parts and not as one `-n auto` run. Three test files still expected the old
  rules. They pass on `52a6ab9d358`, which changes only tests. Six other tests failed
  because of how the run was set up, and pass when run again.
- The rest of the local gate and the README quick start pass on `52a6ab9d358`.
- On CUDA, the dispatcher comparison ran. A launch declaring 186 GB of replay was
  refused at its own line before allocating anything. Saving every episode of a six-batch
  run made no measurable difference (47 seconds with it, 45 and 48 without).
- Three recordings exported to MP4 with one frame per step.

## The exit decision

**John declared recovery over on 23 December 2026.** The work reached `main`
in [pull request 218](https://github.com/tachyon-beep/hamlet/pull/218), at
`23f0de1a4b6`. GitHub CI passed on that content. [Two workers in one
world](README.md#first-milestone-after-recovery) come next. These were the
terms of the decision.

Use one final candidate commit. Reuse existing tests and the trials
above where they distinguish a real failure. Run through ordinary
author and operator paths. The following small experiments cover
different risks.

| Candidate exercise | What must survive |
| --- | --- |
| [One-worker Schoolyard](../../examples/schoolyard/README.md) | Edit wages, opening and visibility. Follow one legal shift through payment and display. Interrupt and restart a job. Check the same seeded result after reload. |
| [Transaction alerts](../../examples/transaction-alerts/README.md) | No map or universal winner. Repeat, interrupt, resume, diagnose a failing transaction and compare the authorised views. |
| [Zyjkl, Dispatch A/B and the solo economy](../../configs/reference/README.md) | Ten pushes, one common measure across reward variants and independent galaxies. Preserve the [reference commitment](recovery-scope.md#the-first-milestone) without claiming the empires met. |
| [Collections](../../examples/collections/README.md), [two-world evaluation](execution-gap-analysis.md#one-more-tick-in-another-world) and [transfer](GAP_ANALYSIS.md#e-what-can-travel-between-runs) | References stay local, other worlds keep their decisions and a compatible recipient can continue training. |

Check the affected manuals, architecture claims, pack schemas and
[public status](../../GAP_ANALYSIS.md) against the exit candidate.
Keep the [existing local, CI and CUDA
checks](../../CONTRIBUTING.md#the-local-gate) and [pull request checks](../../CONTRIBUTING.md#pull-requests).
Report what ran, on which revision and device, and any missing evidence.
An old passing suite cannot certify a repaired tree.

**Exit when** the current defects are closed, the required outcomes
work through generic primitives at practical cost, and every material
loss has a working replacement or explicit owner disposition. Record
the candidate and link the checks that changed the decision. Leave
recovery open if a failure or material loss remains unexplained.
Exit carries no release, 1.0 or learning-quality claim.
