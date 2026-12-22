# Hamlet gap analysis

**20 December 2026 · [0.2.1 on main](README.md#two-streams-of-work) · `9febd1e72c8`**

For the later static comparison against `2ce7dbc0e27`, see the
[VFS gaps and remediation plan](vfs-remediation.md). The findings below
describe the original baseline, except where one says otherwise.

**Built since the baseline · 23 December 2026.** The [eight repairs](recovery-exit.md#repair-order)
are built. A stop no longer carries a verdict and a [measure](../../docs/config-schemas/measures.md)
can leave its preference null. The trainer [changes lessons](../../docs/config-schemas/practice.md)
in both directions, [keeps a candidate](../../docs/config-schemas/candidate.md) and shows
[one world while it trains](../../docs/architecture/VISUALISATION.md#the-training-feed).
Packs declare [execution limits](../../docs/config-schemas/effects.md#execution-limits)
and [movement functions](../../docs/config-schemas/movement.md). The [exit check](recovery-exit.md#what-the-exit-check-found)
found further defects, which are corrected. The CPU and
CUDA checks pass, and the exit decision is John’s.

**[One worker runs](uac-gap-analysis.md#one-worker-from-declarations-to-training).**
The author can vary wages, visibility and opening hours. On the baseline,
even with one worker, the compiler required a verdict for every declared
terminal and a preference for each measure. An [aspatial bank agent](uac-gap-analysis.md#a-stream-with-no-verdict)
trained without declaring either. The compiler rejects a second worker before any
question of competition, teaching or shared resources arises.

**John placed [two workers in one world](README.md#first-milestone-after-recovery)
first after recovery on 20 December.** The limitation stays visible.
It does not hold up exit. This decision covers the same-world milestone
only. A missing feature that also affects one worker needs its own assessment.

This pass covers [Brain as Code](capability-map.md#brains),
[Universe as Code](uac-gap-analysis.md), [VFS](vfs-gap-analysis.md),
[Strata](strata-gap-analysis.md), [the compiler](compiler-gap-analysis.md),
[execution and training](execution-gap-analysis.md), [visualisation](visualisation-gap-analysis.md) and
[Schoolyard](schoolyard.md).
[Design and implementation statuses](openspec-guide.md#how-to-record-gaps)
are independent. **Approved** records intended behaviour. The
[recovery exit review](recovery-exit.md) identifies what must work
before leaving recovery. The [scope review](recovery-scope.md) separates
repairs, restorations and extensions across the 60 capabilities.

| Start with the question you care about | Finding at this revision |
| --- | --- |
| Could the [trainer change difficulty](execution-gap-analysis.md#what-the-old-curriculum-did) as someone learned? | An earlier run advanced and retreated in the first episode. Current VFS rules can vary difficulty with activity, but the trainer has one static stage. |
| Can a worker [measure two distances](strata-gap-analysis.md#two-distances-to-the-same-target) at once? | A VFS construction recovered 7 and 5. Rounding then changed a threshold decision in a different placement. |
| Was the [worker’s choice legal](visualisation-gap-analysis.md#the-action-that-looked-impossible)? | The bank agent made four legal decisions. The viewer paired each choice with the next turn’s permissions, making all four look unavailable. |
| Did [the worker collapse](visualisation-gap-analysis.md#what-ended-the-shift)? | The worker reached the saving goal in full health. The browser issued a death certificate. |
| Can a worker [look behind itself](visualisation-gap-analysis.md#turn-in-place)? | Two VFS readings followed the worker’s facing. Separate target rows still supplied both positions. |
| Can [another world change my policy’s decision](execution-gap-analysis.md#one-more-tick-in-another-world)? | Yes. Under evaluation with dropout, an extra tick in one world changed another’s first action from ADVANCE to WAIT. Restoring the random stream alone reversed the change. |
| Does [pausing a long run](execution-gap-analysis.md#stopping-at-transaction-62) lose learning? | A stop at transaction 62 recovered exactly by repeating 30 transactions. A budget cut at 62 closed the episode and changed the training result. |
| Can [a single continuous stream](execution-gap-analysis.md#one-stream-or-four-short-episodes) train a recurrent learner? | A single 32-step episode was refused. Two 16-step episodes allowed four updates but changed the input sequence. |
| Does [the same result hold across training seeds](execution-gap-analysis.md#three-seeds-two-rewards)? | Two bank policies tied at seed 42. Retraining at seeds 43 and 44 exposed differences. The study script can organise one specific comparison. |
| Can I [rename a file](compiler-gap-analysis.md#a-rename-changed-the-experiment) without changing the rules? | Moving Job after Bed in filename order swapped their locations. In the aspatial version the first interaction changed from working for 10 to resting for 0. |
| Can I [run a compiled experiment](compiler-gap-analysis.md#running-without-the-original-pack) on its own? | The engine ran both Schoolyard levels and reproduced 32 bank responses without the original packs. The launcher still requires a directory. |
| Can a tool [change a compiled world](compiler-gap-analysis.md#one-identity-two-views) without changing its identity? | Editing the compiled settings in memory hid both targets. The recorded level and resume identities stayed fixed. Reloading the file restored both targets. |
| Can a learner [finish successfully without learning](compiler-gap-analysis.md#one-episode-with-no-learning)? | The saving condition fired on the first tick. The checker reported a saving rate of one. The trainer stopped with zero updates. |
| Can I [add five burger stores](uac-gap-analysis.md#one-burger-store-or-six) and watch? | Six separate declarations worked. The observation width changed from 29 to 54. The viewer’s favourites list shows only three. |
| Did adding stores [change the worker’s start](strata-gap-analysis.md#where-the-worker-starts)? | Eight of 32 starts moved because the worker avoided occupied cells. Reordering the same worlds changed none. |
| Can the worker [choose a continuous burst](strata-gap-analysis.md#choosing-a-move)? | The brain picks from a menu. A full lap charged the authored cost and reported zero velocity. |
| Does the [choice of origin](strata-gap-analysis.md#five-units-from-work) matter? | A five-unit trip became eight in the runtime representation. The observation exceeded its bound and Job went out of reach. |
| Can a worker [infer a hidden connection](strata-gap-analysis.md#two-visible-ends)? | Joining two walls beyond sight changed the report even with identical visible cells. |
| Can a worker [miss an opening](strata-gap-analysis.md#which-tick-opens-the-job)? | A seven-tick day worked. At a large tick the VFS clock rounded down and the job stayed unavailable. |
| Can I [stop at 500 turns or wait for a condition](uac-gap-analysis.md#who-decides-when-to-stop)? | Both rules worked. A terminal also changed the last payment unless its term preserved it explicitly. |
| Can I [observe without ranking](uac-gap-analysis.md#can-i-just-observe-the-world)? | A worker with no movement can still act. Even a report-only health reading requires a preference. |
| Can I [change the total reward a brain receives](uac-gap-analysis.md#what-was-removed-from-reward)? | Earlier code could cap the sum. Today's learner cap leaves replay and reports unchanged. |
| Can I [refund an interrupted job](uac-gap-analysis.md#an-interrupted-shift)? | Yes, using remembered progress. The three-tick interaction also required a day clock. |
| Can I [move an object between lists](uac-gap-analysis.md#creating-and-carrying-objects)? | Yes. Creating a new object directly in an inbox still depends on ground capacity. |
| Can I [play with what a worker knows](#what-a-worker-can-know-about-closing-time)? | Yes. One VFS calculation can determine availability and reveal different amounts of information. |
| Can I [trust a named formula](vfs-gap-analysis.md#which-stock-did-the-rule-read)? | A stock calculation returned 0.8 directly and 0.2 by name. Both read the same phase in the control. |
| What does [VFS reuse cost](vfs-gap-analysis.md#what-one-rule-costs)? | Eight doublings required 255 additions in one rule. A [single container](vfs-gap-analysis.md#how-much-space-does-one-bag-need) reserved space against every item row. |
| Can I [compare two views of the same job](vfs-gap-analysis.md#can-these-results-be-paired)? | Approved under explicit checks. The current comparison rejects a change to publication. |
| Can I [run a tournament](#the-second-worker)? | The pack called L5 runs isolated worlds. The old [claim tests](#who-gets-the-last-unit) explain why that distinction matters. |
| Can I [trust the brain I was given](#b-the-brain-changed-before-training)? | The checkpoint loader warns about a level override. Pack inspection missed the same change. |
| Can I [change the reward for old experience](#when-the-reward-changes-during-a-run)? | Replay preserves the total. The older buffers also kept three subtotals. Neither supplies each authored reward term. |
| Can I [train a copy in a different setting](#e-what-can-travel-between-runs)? | Two recipients in Hamlet updated inherited weights. The external handoff remains missing. |
| Could I [run a 100D experiment](#changing-the-size-of-the-world)? | An older substrate moved on axis 100. Its pack compiler already rejected the grid. |
| Which [brain capabilities](#brain-as-code) are available? | Six are partial and ten are missing for the stated comparisons. Each row links to the evidence. |

## What a worker can know about closing time

**WO1, WO4, AG3 · Approved · Verified for one recurring interval and one worker.**
In [the design example](schoolyard.md#the-job-closes-at-five), the worker is
one step away at tick 16. Moving and interacting take separate turns.
Can the worker tell whether it will arrive in time?

I used copies of the [action masking pack](../../configs/test/action_masking/).
I fixed the spawn at `[2, 3]`, one step from Job at `[3, 3]`, waited 16
ticks, moved onto Job and read the action mask. I changed only the
closing time within each pair. Both jobs open at 9 on a 24-tick clock.

| What the author exposes | Tick 16, closes at 17 / 21 | Tick 17, closes at 17 / 21 | Can the worker interact on arrival? |
| --- | --- | --- | --- |
| No schedule | Identical observations | Identical observations | No / yes |
| Open now | 1 / 1 | 0 / 1 | No / yes |
| Ticks remaining | 1 / 5 | 0 / 4 | No / yes |

The hidden and open-only pairs gave identical observation tensors **before
the move**. Only the last pair distinguished the deadlines then. At 17,
the later job accepted `INTERACT` and reported a successful Job interaction.
The earlier job excluded it from the legal actions. These observations
establish what a policy could see. No policy was trained to exploit it.

**One source for enforcement and visibility.** In `variables.yaml` I used
a hidden world scalar `closing_tick` initialised to 17 or 21 and a hidden
tick expression `job_remaining`. These are the expressions from the run.

| Declaration | Expression |
| --- | --- |
| `job_remaining` | `where(time_in_window(tick, 9, closing_tick), closing_tick - (tick % 24), 0.0)` |
| Job's `available_when` | `job_remaining > 0.0` |
| Optional exposed scalar for open now | `where(job_remaining > 0.0, 1.0, 0.0)` |
| Alternative exposed scalar for remaining time | `job_remaining` |

The table shows values before normalisation. The subtraction assumes a
window within one day. A window spanning midnight needs different arithmetic.
The [clock function](../../src/townlet/world/expression/functions.py#L1368-L1396)
and [action mask](../../src/townlet/environment/action_mask_builder.py#L80-L112)
already support this example. The [affordance token](../../src/townlet/universe/dto/token_spec.py#L342-L348)
doesn't automatically publish the rule. Preserve that choice. Reuse the
world expression when adding workers and check whether its evaluation scales
with workers. This run established no performance bound.

## The second worker

**AG1 · Partial overall. The second worker is Deferred · Missing.**
The first milestone after recovery keeps the shared brain.
Both [L5](../../configs/L5_multi_agent/)
and [Dispatch A](../../configs/reference/dispatch_a/) compiled unchanged.
I compiled fresh copies with caching disabled, varying only `groups.yaml`.

| Declaration | Result in both packs |
| --- | --- |
| One agent group with capacity 1 | Compiled |
| Change that capacity to 2 | Stage 1 rejected the group with “Exactly one agent per world is supported.” |
| Add a second capacity-1 agent group | Stage 1 rejected the list with “Declare exactly one agent group”. |

Capacity is an upper bound. Increasing it alone needn't spawn a worker.
These [capacity](../../src/townlet/config/groups_config.py#L128-L136)
and [group count](../../src/townlet/config/groups_config.py#L190-L202)
checks prevent even reserving room. The [L5 test](../../tests/test_townlet/integration/test_l5_multi_agent_config.py#L15-L33)
steps North, Central and South in three independent worlds. The
[runner](../../src/townlet/demo/runner.py#L1599-L1611) takes its agent
count from the world count. A collection can hold another object,
but the object gains no policy call, legal actions, reward or episode state.

**What would close this gap.** Follow [the authorised first step](../../docs/architecture/AGENTS.md#5-the-path-from-s1-a44-built-multiple-agents-pending).
Declare one shared brain, reserve capacity and change only the active
count from one to two. Each worker needs its own observation, acting
memory, legal choices, reward and termination within one world. Keep
the other world independent. Then let both workers request the
[same last unit](schoolyard.md#two-requests-for-one-unit) under an authored
rule. Inspect both outcomes and the remaining stock. No particular winner
or trained strategy is required.

Q54 puts separate networks after this step and requires a clear refusal
until they are available. The current refusal occurs earlier, at the agent
declaration. [Teaching quality](../../docs/architecture/OPEN_QUESTIONS.md#step-b-and-teaching-quality)
is a separate investigation.

## Who gets the last unit

**AG2 · Partial overall. Same-world contention is Deferred · Missing.**
A working claim operation survived.
Its old way of picking a winner would break world isolation today.
I ran the corresponding tests against four historical snapshots with
each snapshot's own compiler, packs and test fixtures, then against 0.2.1.

| Revision | What the step actually did |
| --- | --- |
| `9afa4184517` | Two rows requested one bed. Row 0 became the sole holder. The capacity test separately filled two free slots from three requests in row order. |
| `c76c1bedb4a` | The same claim tests still passed. The commit message says the claim operations were deleted and raised `NotImplementedError`. That description conflicts with the executed action path. |
| `d3de07e88be` | The world isolation fix gave each world its own bed. The two holders became `[0, 1]`, one per world. |
| `9ae68e1ceeb` and `9febd1e72c8` | The two independent claims still worked immediately before and after 0.2.1 landed. Neither run placed two workers at one bed in one world. |

Compare `tests/test_townlet/unit/vfs/test_occupancy_wiring.py` at
`9afa4184517:88–110` and `d3de07e88be:88–111` with
[the current test](../../tests/test_townlet/unit/vfs/test_occupancy_wiring.py#L93-L109).
The companion [capacity test](../../tests/test_townlet/unit/vfs/test_vtc_affordance_occupancy.py#L89-L117)
checks the first free slot. [Current claims](../../src/townlet/vfs/vtc.py#L1149-L1209)
select a **slot** for one claimant per world. Selecting a **claimant**
from simultaneous requests is the missing operation in this example.

Keep the world boundary. [Q38](../../docs/architecture/CHANGES.md#open-questions-for-john-grouped-52-here-66-with-the-updates-above-all-66-decided)
calls for a declared, seeded and recorded tie-break. Group requests by
world and target. Resolve once, then let the author apply the result to
stock, pay and tiredness. Check the case where the same holder asks again.
The stored holder can stay unchanged after a
[failed attempt](../../tests/test_townlet/unit/vfs/test_affordance_scope_per_world.py#L272-L296).
Ownership alone cannot say whether the claim succeeded **this turn**.
Whether existing primitives can carry a fresh result efficiently once
multiple actors exist remains open.

**WO3 · Disputed design text · Verified for the tested phase order.**
A rule reading the result must run after the phase that commits it.
The [phase runner](../../src/townlet/vfs/transition_schedule.py#L112-L148)
gives rules and action writes the same starting snapshot. In the
[tests](../../tests/test_townlet/unit/universe/test_verify_r12_repairs.py#L312-L403),
the simultaneous read saw the old positive value even though the action
drained it to zero. Applying +0.8 and −0.8 together at the upper bound
matched the unchanged control. The bound applied after combining the writes.
This resolves [what 0.2.1 does](architecture-review.md#changing-order-changes-the-experiment--wo3-ag2).
The conflicting design text still needs reconciliation. A [named fraction](vfs-gap-analysis.md#which-stock-did-the-rule-read)
can still read stale state even in the later phase.

## What the old message tests covered

**BR10 · Approved · Missing for addressed communication.** At
`9afa4184517`, the L5 test read a three-by-three trust array initialised
to 0.5. The message test allocated two slots of width five for each of
three rows. An action-write test put a value into the first empty slot
of **the writer's own row**. These were real, executable capabilities.
None of those checks chose a different recipient or read a delivered
value from another brain.

The [history of the scopes](architecture-review.md#a-message-needs-a-recipient--ag3-ag4-br5)
records their removal. The relevant historical tests are
`integration/test_l5_multi_agent_config.py:10–36`,
`unit/vfs/test_message_variables.py:33–43` and
`unit/vfs/test_vtc_action_writes.py:338–368` under `tests/test_townlet/`.
The first meaningful comparison is A sending once to B while C is
nearby. Check what B and C can each read before and after delivery.
Recover the behaviour through ordinary primitives. There is no evidence
here that restoring the old storage format would achieve it.

## Changing the size of the world

**WO1, AU5, BR1, TR2–3 · Approved · Divergent on the fixed ceiling.**
[Decision 12h](bac-review.md#how-many-dimensions-can-a-world-have)
allows any finite dimensionality that the available resources can support.
I varied the rank and matching arena coordinates in
[`gridnd_4d_pack`](../../configs/test/gridnd_4d_pack/) and a
[`continuous1d`](../../configs/test/action_space/continuous1d/) copy
using `continuousnd`. Each successful case took a `WAIT` step on CPU.

| Axes | GridND and ContinuousND | Movement commands | Index of INTERACT |
| --- | --- | ---: | ---: |
| 4 | Compiled and stepped | 8 | 8 |
| 8 | Compiled and stepped | 16 | 16 |
| 9, 10 and 100 | Both rejected at parsing, maximum 8 | — | — |

**What actually worked before the restriction?** I ran the two 100D
factory cases in `636192e0294:tests/test_townlet/integration/test_substrate_factory_nd.py`.
Both factories warned about cost and produced 200 movement actions.
Starting at the origin, `DIM99_POS` changed only the final coordinate
to 1 on the grid and approximately 0.01 in continuous space.

I then changed the grid pack's axes, fixed placements and position
variable together. At that same revision the full compiler accepted
4D and 8D. It rejected 9D at token compilation and 100D at the grid
size check. The next revision, `f3a6d115a2d`, rejected both at parsing.
This identifies a lost ability to construct and move on those substrates
directly. It also explains why reverting the parser change would still
leave the author unable to run those packs.

**A compatible encoder alone cannot make the policy portable.** In both
[grid](../../src/townlet/substrate/gridnd.py#L116-L139) and
[continuous](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/substrate/continuousnd.py#L295-L318)
worlds, action 8 becomes movement on the fifth axis. Preserve the action
meaning checks when transferring a policy. A feature that still has the
same meaning may be reusable independently.

**Three constraints need different remedies.**

1. The [declaration](../../src/townlet/config/stratum_config.py#L11-L35)
   and [position encoding](../../src/townlet/universe/dto/token_spec.py#L310-L336)
   share the eight-axis limit. Widening every token to 100 still imposes
   a ceiling and increases work in small worlds.
2. The [grid limit](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/universe/validation/limits.py#L137-L145)
   separately admitted 10⁴ cells and refused 11⁴. At eight axes it admitted
   3⁸ and refused 4⁸. The [300-action check](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/universe/validation/limits.py#L45-L60)
   counts custom and item declarations. It excludes generated movement.
3. [Grid placement](../../src/townlet/environment/arena_placement.py#L68-L124)
   can draw a simple spawn by axis, but constructs flat strides first.
   On a two-cell-per-axis 100D grid, the first stride would be 2⁹⁹,
   beyond a signed 64-bit integer. Some placement rules also
   [rank every cell](../../src/townlet/environment/arena_placement.py#L27-L34)
   in every world. The grid contains 2¹⁰⁰ cells even with a single worker.

The last case is a source-based cost calculation. Parsing stopped the
100D run. Separate sparse placement from cases that really require
enumeration. Show the author the work implied by the chosen rules before
running. Preserve the seed and sampling behaviour when changing the plan.

## Brain as Code

The [sixteen requirements](capability-map.md#brains) below use the
[recovered decisions](bac-review.md) and [audience matrix](bac-audience-matrix.md).
Each row assesses the named experiment. A working part of a larger
experiment gets its own scope. The letters in the evidence column link
to the observations and sources below.

**What disappeared?** The [original BAC proposal](bac-review.md#historical-sources)
at `3191cd90c89` illustrates a rollout depth at line 126 and learning
from recorded examples at lines 250–253. It lists switching off the
world model as an unchecked acceptance scenario at line 863. I found
design evidence for both experiments and no corresponding historical
run establishing delivery. Their omission from later designs matters
even if a working implementation was never removed. The claim and
[replay history](#when-the-reward-changes-during-a-run) have stronger
evidence of specific behaviour that did run.

| Requirement | Design | Implementation | What an author can do and what remains | Evidence |
| --- | --- | --- | --- | --- |
| BR1 · Define a decision maker | Approved | Partial | Compose and train a neural brain. A rule alone cannot control a worker as a brain without a network and learner. A level can replace the pack brain without a notice in inspection. | [A](#a-what-a-brain-can-control), [B](#b-the-brain-changed-before-training) |
| BR2 · Control learning | Approved | Partial | Configure DQN, exploration, replay and curiosity. The learner lacks independent teaching objectives, component weights, freezes and permissions for training through another brain. | [C](#c-what-an-update-can-change) |
| BR3 · Constrain and explain | Approved | Partial | Legal masks restrict exploration and empty live choices can halt. A brain still needs its own conditional veto, permitted default and trace from proposal to execution. | [D](#d-why-an-action-was-excluded) |
| BR4 · Bind brains | Approved | Missing | A level selects one brain. An author cannot bind B to East, switch to West or seed a draw of workers for B. | [AG1](#the-second-worker), [A](#a-what-a-brain-can-control) |
| BR5 · Cooperate or compete | Approved | Missing | Even with one worker there is no way for two brains to submit simultaneous proposals and let an arbiter choose with or without seeing them. | [A](#a-what-a-brain-can-control) |
| BR6 · Draw a frozen opponent | Approved | Missing | Earlier checkpoints can be evaluated. The author cannot draw one of the last N as a seeded rival in the live world. | [AG1](#the-second-worker), [E](#e-what-can-travel-between-runs) |
| BR7 · Vary foresight | Approved | Missing | An author can publish time remaining. The same trained policy cannot independently invoke an authored or learned model to compare possible futures. | [A](#a-what-a-brain-can-control), [F](#f-observations-estimates-and-forecasts) |
| BR8 · Learn from a rule-based policy | Approved | Missing | The evaluation baselines cannot supply demonstrations or experience to a student. Training on the teacher's proposal and execution with distinct weights needs both records. | [A](#a-what-a-brain-can-control), [C](#c-what-an-update-can-change) |
| BR9 · Predict rivals | Approved | Missing | No rival can act alongside the worker. There are no independent learned, authored or disabled action and goal predictors for the nine-way comparison. | [AG1](#the-second-worker), [F](#f-observations-estimates-and-forecasts) |
| BR10 · Signal | Approved | Missing | A stored value or delayed event lacks a second acting recipient here. The 48-way experiment needs recipient choice, sending, interpretation, action cost and delivery time to vary separately. | [AG1](#the-second-worker), [F](#f-observations-estimates-and-forecasts) |
| BR11 · Learn from imagined experience | Approved | Missing | The learner scores recorded transitions. It cannot select a separate training world model, generate counterfactual lessons and weight them independently of planning during play. | [C](#c-what-an-update-can-change), [F](#f-observations-estimates-and-forecasts) |
| BR12 · Estimate the present | Approved | Missing | The matched comparison needs an explicit estimate from permitted evidence, interchangeable with a learned estimate or switched off while foresight stays fixed. | [F](#f-observations-estimates-and-forecasts) |
| BR13 · Select inputs | Approved | Partial | An author can hide or transform a world observation. Independently routing observations and beliefs to each component of a compatible brain remains unavailable. | [Clock](#what-a-worker-can-know-about-closing-time), [F](#f-observations-estimates-and-forecasts) |
| BR14 · Control memory | Approved | Partial | Choose no recurrent memory or an LSTM. Authors cannot independently keep, transform, clear or reassign selected memories across episodes and swaps. | [G](#g-memory-in-play-and-in-replay) |
| BR15 · Choose learning history | Approved | Partial | Train over real prefixes and choose which steps count in the loss. Recorded versus reconstructed starting memory and the gradient span per component remain separate unmet choices. | [G](#g-memory-in-play-and-in-replay) |
| BR16 · Choose teaching sources | Approved | Missing | Replay cannot follow East, B or B-while-controlling-East separately across a swap and retain the original pairing for earlier lessons. | [C](#c-what-an-update-can-change), [G](#g-memory-in-play-and-in-replay) |

### A. What a brain can control

The [brain declaration](../../src/townlet/config/brain_config.py#L84-L127)
requires an encoder, memory selection and Q or duelling Q head.
[Training and resume](../../tests/test_townlet/integration/test_brain_slots.py#L97-L158)
worked with the tested combinations. The [population](../../src/townlet/population/vectorized.py#L411-L472)
builds an online network, a target copy used for learning and one learner.
[Selection](../../src/townlet/population/vectorized.py#L1842-L1876) produces
one action per eligible row. The target copy never plays an opponent.

Two alternatives matter. A rule that makes only one action legal also
restricts everyone subject to that world rule. A [constant or uniformly
legal baseline](../../src/townlet/config/evaluation_config.py#L38-L55)
can act in [held-out evaluation](../../tests/test_townlet/integration/test_held_out_evaluation.py#L84-L159).
Neither lets the author assign a rule to one worker while a student
chooses freely under the same world rules. Test that distinction first
with one rule-based worker and no neural training machinery.

The [teaching study](../../scripts/teaching_quality_213/policies.py#L68-L145)
also has policies that move towards a target, remember a situation or
check affordability. Those choices are written in Python for the study.
Recreating one through the same configuration primitives available to
every author would be useful. Promoting the study's shopping or sleeping
strategy into the engine would leave BR1 open.

### B. The brain changed before training

**AU3, BR1, TR2 · Approved · Partial.** The
[original decision](bac-review.md#show-a-different-brain-before-someone-uses-it--au3-br1-tr2)
requires a visible notice before use. The [checkpoint loader](../../src/townlet/training/checkpoint_utils.py#L579-L603)
retains the warning that disappeared from the guide. The
[lineage test](../../tests/test_townlet/unit/training/test_brain_lineage_legibility.py#L17-L56)
exercised the warning and rejection of an unstamped checkpoint.

I repeated the fixture's edit in a copy of `configs/test/model_config`.
Level `L0_test` replaced the pack's encoder widths `[256, 128]` with
`[64, 64]`. The compiled level changed `brain_replaced` from false to true
and its effective hash differed from the pack hash. Both versions passed
`validate` and `compile`. Neither the table nor JSON from
[`inspect --level L0_test`](../../src/townlet/universe/__main__.py#L355-L395)
identified the override. Surface the level and the two identities at
inspection. Keep the checkpoint warning. Other entry points need their
own checks before calling the notice universal.

### C. What an update can change

**BR2, EX2, EX3 · Approved · Verified for the tested curiosity scopes.**
The [private and shared tests](../../tests/test_townlet/regressions/bac/test_pw_private_isolation.py#L200-L339)
exercise real updates. With private curiosity, changing A's experience
leaves B's local novelty and reward intact under matched conditions.
Sharing curiosity allows A to change B's novelty. In either case one
policy can learn from both worlds. Preserve that distinction when
[several workers share a learner](schoolyard.md#who-learns-from-four-workers).

Three superficially similar weights have different effects.

| Weight | Where it acts | Consequence |
| --- | --- | --- |
| [L5 intrinsic weight](../../configs/L5_multi_agent/levels/L5_multi_agent/learner.yaml#L1-L8) | A VFS expression scales a contribution to reward. | Setting it to zero still leaves the rest of the reward. |
| [Replay weight](../../src/townlet/training/dqn_learner.py#L219-L252) | A detached sampling weight scales a unit of DQN loss. | The [batch](../../src/townlet/training/replay_contract.py#L1039-L1072) requires positive finite weights. It carries one action per step. |
| [Teaching weight](bac-review.md#does-zero-teaching-weight-pause-the-optimiser) | The author weights each objective for each component independently, including zero. | Missing. A freeze must independently prevent changes to the component and its training state. |

The [learner](../../src/townlet/config/learner_config.py#L189-L217) has
one DQN objective path. It cannot combine imitation of the original
proposal with imitation of the executed action or give only one student
permission to train the teacher through the loss. Preserve both action
identities and the actual agent and brain at decision time before adding
source selection. One recorded action cannot recover a discarded proposal.

#### When the reward changes during a run

**EX2, EX5, EX7, BR2, TR1 · Approved · Missing for rescoring old experience.**
The [curriculum ruling](../../docs/architecture/OPEN_QUESTIONS.md#a-the-two-proposals-both-accepted-by-john-12-dec-2026)
lets the author change the weight of a reward term during training.
This differs from changing [how strongly to imitate a teacher](bac-review.md#changing-the-balance-during-training)
or starting a [new learner under a different reward](#e-what-can-travel-between-runs).

At `d1cad1c0910:src/townlet/population/vectorized.py:811–833`, training
passed the total and three subtotals into replay. I ran the uniform and
prioritised buffer component tests at that revision. They included
storage and checkpoint round trips. The cleanup in `6530a73502d`
removed the component fields. The [current regression](../../tests/test_townlet/regressions/test_dac_reward_defects.py#L381-L445)
verified that a reward of 2 plus a curiosity bonus of 1 left just 3 in
the sampled reward and the replay checkpoint. This held for flat and
recurrent replay with uniform and prioritised sampling.

**Why the older fields still fall short.** Give Schoolyard two external
reward terms, both initially weighted 1. Each of the following moves
earned 1. Assume zero curiosity and shaping.

| Recorded move | Work term | Rest term | Old external subtotal | Once the work weight reaches 2 |
| --- | ---: | ---: | ---: | ---: |
| Work | 1 | 0 | 1 | 2 |
| Rest | 0 | 1 | 1 | 1 |

The old subtotals cannot distinguish the two contributions. Preserve the
reward actually paid and retain enough information per declared term to
rescore both experiences. [Q55's safeguards](../../docs/architecture/CAC.md#scheduled-reward-changes)
keep the term list fixed and judge progress by a separate measure.
Record the gradual change over completed batch episodes in episodic runs.
In continuing worlds, [decision 6](execution-review.md#a-reward-change-without-an-episode-ending)
allows ticks or events defined through VFS. The bank learner already
[counts qualifying events](execution-gap-analysis.md#which-events-count)
with ordinary rules. A scheduled change must preserve whose events
count, the count so far and the current weights on resume.

Account for storage per retained transition and term before settling the
layout. The author shouldn't have to replay the whole world to train
on one previously recorded step.

### D. Why an action was excluded

**BR3, OB2 · Approved · Partial.** A closed job excludes a world action.
A worker may also decline a legal job because its own rule forbids it.
To tell the difference, keep the world open and the legal set fixed.
Apply the veto to only one brain. Check normal choice, exploration and
the author’s named default against that veto.

The [selection tests](../../tests/test_townlet/regressions/bac/test_learner_legality.py#L936-L1022)
verify eligibility and refuse an empty live mask before drawing a random
choice. The [successor check](../../src/townlet/environment/vectorized_env.py#L1606-L1617)
reports the pack, level, tick and affected rows. Preserve those checks.
The [brain declaration](../../src/townlet/config/brain_config.py#L121-L127)
cannot attach a separate veto or [default](bac-review.md#an-author-specified-default-action).
The failed-choice trace still needs the active conditions, attempted
default, relevant state and call stack. An always-legal wait would change
the experiment and could hide an error.

### E. What can travel between runs

**TR2 · Approved · Partial.** [Transfer tests](../../tests/test_townlet/regressions/bac/test_transfer_cli.py#L89-L182)
installed compatible donor weights before the first checkpoint. Changing
an action or changing reward under partial transfer prevented creation of
the receiving run. [Compatibility checks](../../src/townlet/training/transfer.py#L439-L474)
precede the parameter selection. Keep the refusals for policy transfer.

[Decision 13](bac-review.md#what-can-a-new-learner-inherit-when-the-reward-changes)
also permits starting a new learner under a different reward. The author
needs to retain a compatible encoder and choose fresh or inherited action
scores. Disclose the old reward before use. The tested partial transfer
path cannot do this. An intentional weak player remains a valid experiment.

**Can a recipient keep learning?** The installation test stops before
the recipient updates its weights. I ran the [training command](../../scripts/run_demo.py#L129-L146)
through one receiving episode on CPU. The donor trained in
`configs/test/token_transfer_a` for 16 environment steps and made two
optimiser updates. Each recipient had its own run ID and fresh learner
state. I compared every parameter named as loaded in the transfer report
against the donor, first at installation and then after the episode.

| Recipient | At installation | After one receiving episode |
| --- | --- | --- |
| Another copy of A, strict transfer | All copied parameters matched | The learner updated inherited weights. |
| `token_transfer_c`, partial transfer | All copied parameters matched | 13 updates changed 23 inherited parameter tensors, including the action head's final bias. |

The donor checkpoint was byte-identical after both runs. This verifies
continued training within Hamlet for those two cases. It says nothing
about improved play, copying only a world model or combining two donors.

The [execution review](execution-gap-analysis.md#the-same-weights-with-a-different-input)
also found strict transfer accepted an energy scale change. The same
physical reading became 0.5 instead of 1. All six action scores changed.

**TR3 · Approved · Partial. TR4 · Approved · Missing for the documented
handoff.** The [transfer record](../../src/townlet/training/transfer.py#L108-L168)
identifies token types, action meanings, groups and the effective brain.
The [receiving path](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/policy_transfer.py#L35-L51)
uses a compiled Hamlet pack. I found slot indices and token context in
the donor network's buffers that were absent from its saved parameter
dictionary. The [encoder](../../src/townlet/agent/networks.py#L194-L230)
and [input assembly](../../src/townlet/agent/token_input.py#L71-L93)
rebuild them from the compiled description.

The [export design](../../docs/architecture/EXPORT.md#scope) still needs
a way to hand over a trainable network with the information to reconstruct
its inputs and action meanings. Keep the transfer checks. A developer
should be able to reproduce a decision on a known observation, feed in
one new game transition and update the inherited weights through their
own plugin. No external plugin was exercised. The packaging format and
whether to carry historical optimiser state remain open.

### F. Observations, estimates and forecasts

The [clock experiment](#what-a-worker-can-know-about-closing-time)
supplies a fact that the author chose to disclose. A worker estimating
when the job closes from an earlier report may be wrong. A worker
forecasting a rival's arrival needs a prediction about the future.
Giving either worker the answer through a world variable would change
the information available to it.

An author can already calculate values with VFS. The missing connection
is the ability to supply those values or learned alternatives to specific
parts of a brain and use their results independently for play and training.
The [network choices](../../src/townlet/config/brain_config.py#L121-L127)
and [training targets](../../src/townlet/training/dqn_learner.py#L155-L196)
provide no such bindings. A target Q value scores the stored successor.
It cannot simulate an unchosen move. Keep authored computations reusable
and test a single worker's forecast without changing the real world
before adding predictions about rivals or messages.

### G. Memory in play and in replay

**BR14–15 · Approved · Partial.** [Live memory](../../src/townlet/population/vectorized.py#L1807-L1836)
persists during play and clears on reset.
[Training tests](../../tests/test_townlet/integration/test_recurrent_bptt_runtime.py#L93-L216)
showed that learning reaches recurrent weights and preserves live memory
during an episode. [Telemetry](../../tests/test_townlet/integration/test_bac_telemetry.py#L310-L325)
measures the hidden state before clearing it.

Replay [offers a choice of scoring rules](../../src/townlet/config/learner_config.py#L132-L180).
The [learner](../../src/townlet/training/dqn_learner.py#L155-L196)
initialises both networks' hidden states and reconstructs history over
real steps. The [prefix test](../../tests/test_townlet/regressions/bac/test_learner_legality.py#L668-L737)
checks which losses and priorities count. Scoring only the final step
can still teach the model how earlier observations shaped memory.

Keep the scored step fixed. Vary [where memory comes from](schoolyard.md#replaying-a-decision-after-the-brain-has-changed)
and [how far its training signal travels](schoolyard.md#teaching-a-worker-what-to-remember)
separately. Neither choice should force an acting memory reset. A
replay unit ID also cannot identify who controlled East before a swap.
