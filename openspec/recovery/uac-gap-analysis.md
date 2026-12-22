# Universe as Code gap analysis

**20 December 2026 · [0.2.1 on main](README.md#two-streams-of-work) · `9febd1e72c8`**

[Decisions](uac-review.md) · [Audience trade-offs](uac-audience-matrix.md)
· [All recovery findings](GAP_ANALYSIS.md) · [Try Schoolyard](../../examples/schoolyard/README.md)

**A world can run with no winner.** The [bank agent](#a-stream-with-no-verdict)
trained without any declared ending or measure. Adding either exposes
a problem. An aspatial worker had one legal action and no movement.
I could report its health only by choosing whether higher or lower
was better. The release also required every declared terminal to mean success or
failure. We need to separate the result under the rules, the reward
a brain receives and what the observer wants to know.

## Findings by capability

The [status vocabulary](openspec-guide.md#how-to-record-gaps) separates
intent from evidence. Each assessment covers the comparison in its row.
An approved capability can still need a decision on delivery order.

| Capability and comparison | Design | 0.2.1 evidence |
| --- | --- | --- |
| AU1–3 · [Start with a named, editable example](#one-worker-from-declarations-to-training) | Approved | **Partial.** A complete pack runs. Authors still supply the expanded files. |
| AU4–5, AU7 · [Check an experiment before training](#one-worker-from-declarations-to-training) | Approved | **Partial.** Validation, schema access and sampling work. The sample warns without rejecting a reachable ending. A warning for the new reward calculation remains outstanding. |
| WO2–3 · [Apply one worker’s rules in order](#one-worker-from-declarations-to-training) | Approved | **Verified** for work, rest, exhaustion and simultaneous endings in this example. |
| WO4, AG1, AU2 · [Add five burger stores](#one-burger-store-or-six) | Approved for reusable composition | **Partial.** Six separate targets worked. A single group with capacity six failed. |
| WO1, BR2, EX1 · [Train with no outcome](#a-stream-with-no-verdict) | Approved | **Verified** for one aspatial actor with a state-based reward and a sampling limit. |
| EX1 · [Stop on a count or a VFS condition](#who-decides-when-to-stop) | Approved | **Partial.** Both predicates worked, coupled to a compulsory verdict and terminal payment. |
| EX1, AG5, OB3 · [Describe results and observe without ranking](#can-i-just-observe-the-world) | Approved | **Divergent.** Named facts coexist with compulsory verdicts and directions. Group-wide play remains unverified. |
| EX2, BR2, EX5 · [Change the delivered sum](#what-was-removed-from-reward) | Approved | **Missing.** An earlier implementation transformed the sum. A learner transform leaves the paid reward unchanged. |
| WO4, AG3 · [Choose between two open targets](#which-target-did-the-worker-choose) | Approved | **Partial.** Eligibility works. The generic interaction offers a single choice when both qualify. |
| WO1, WO4 · [Interrupt and restart](#an-interrupted-shift) | Approved for commitment and refunds | **Verified** for a three-tick job with a day clock. **Partial** for elapsed time alone. |
| WO5, AG3–4 · [Disclose which object has an effect](#temporary-effects-and-their-targets) | Approved | **Partial.** Effect lifecycles work. The environment supplies no target slot on the path reviewed. |
| WO6, AG4 · [Move a reference without enumerating slots](#creating-and-carrying-objects) | Approved | **Verified** for a single lunchbox, with storage costs to investigate. |
| WO6 · [Create directly in a collection](#creating-and-carrying-objects) | Proposed | **Missing** on the available creation path. The candidate operation is creation without ground placement. |
| AG1–2 · [Share an object in one world](#what-the-old-sharing-tests-show) | Deferred | **Missing.** The second worker comes [first after recovery](README.md#first-milestone-after-recovery). Isolation remains essential. |

## One worker from declarations to training

I translated the [Schoolyard sketch](../../docs/architecture/REFERENCE_EXPERIMENTS.md#1-schoolyard)
into [four editable files](../../examples/schoolyard/). They contain 17 top-level
declarations, including a small learner, run and evaluation settings.
The draft uses bounded group members and phase rules. Its five actions
are the four orthogonal moves and `INTERACT`. There is no wait action.
The compiler reported 25 cells, two targets and 24 observation values.

**Try it before training.** Follow the [two commands](../../examples/schoolyard/README.md).
With seed 42, `check` saw no `saved_up` in 200 ticks and warned about
float rounding near zero health. I then used the [manual episode helper](../../tests/test_townlet/helpers/manual_episode.py)
to choose legal actions in the compiled world. On the first layout,
the worker started at `[3, 0]`, the job at `[4, 1]` and the bed at `[4, 3]`.

| Trial | Observed result |
| --- | --- |
| Walk to the job and work ten times | Saved 100 at tick 12 with health 0.86 and reward +1. Rest was unnecessary. |
| Change only the pay from 10 to 5 and repeat until paid 100 | Reached 100 at tick 22 with health 0.66 and the same reward +1. |
| Work three times, walk to bed and rest | Money stayed at 30. Tiredness went from 0.67 to 0.18 including that tick’s increase. |
| Always take the first legal movement | Collapsed at tick 131 with reward −1. |
| Start on Job with money 90, health 0.01, tiredness 1 and a one-tick limit | Both endings fired. The first declared condition selected `saved_up`. Only +1 was paid. |
| Keep the one-tick limit without meeting either condition | Training recorded zero reward. The [cap tests](../../tests/test_townlet/integration/test_episode_measures.py) check how such episodes count. |

**Training check.** Six CPU training episodes made 110 updates. All six
ended in collapse with reward −1. In one evaluation of that checkpoint
on the two declared held-out worlds, one collapsed at tick 131 and the
other saved 100 at tick 230. This shows the path through training and
evaluation. It cannot establish learning, balance or a reliable success rate.

**Authoring gap.** [Zyjkl and Dispatch](../../tests/test_townlet/integration/test_run_comparison.py)
also ran. The former reached ten in ten pushes, with no need for a
survival problem. The [authoring API](../../src/townlet/universe/authoring.py#L49-L81)
exposes declaration schemas. The [CLI](../../src/townlet/universe/__main__.py#L25-L68)
does not expand a named starter or write its editable files as q17
requires. The [reference catalogue](../../configs/reference/README.md)
still awaits Schoolyard. This draft sits outside the [pack validation
set](../../scripts/validate_compiler_cli.py). It cannot satisfy q22's
reference requirement on its own.

## One burger store or six

I added a store to a temporary [Schoolyard](../../examples/schoolyard/) and
then added five more. Each store required 2 in money, charged 2 and
reduced tiredness by 0.1. I fixed the existing positions. With a single
worker, one move to Job, one shift, one move to the first store and
one purchase left money 8, tiredness 0.14 and health 1 in both versions.

| Edit | Compiled observations | What the author had to do |
| --- | ---: | --- |
| Add one store | 29 values | Give the store a group, interaction, enabled name and position. |
| Set its group capacity to six | Refused | The [group schema](../../src/townlet/config/groups_config.py#L128-L136) limits each affordance group to one instance. |
| Supply six named stores | 54 values | Repeat those declarations for each name. The five action choices stayed the same. |

The brain definition and token type hashes matched between the first
and third rows. The layout hashes differed. The draft uses a positional
network. Never promise that a saved worker can use the extra inputs
unchanged. Check compatibility before offering a replay. The [player's
question](uac-examples.md#schoolyard-with-two-workers) needs a way to
compare one and six stores without an unannounced change of policy.

I also tried changing the actual Schoolyard agent capacity to two.
Stage 1 refused it, matching the [two earlier packs](GAP_ANALYSIS.md#the-second-worker).
The purchase trials used one worker. Shared play remains untested.

## A stream with no verdict

The [transaction alert pack](../../examples/transaction-alerts/README.md)
compiled with zero spatial coordinates, no targets, no terminals, no
measures and no selected progress measure. The compiler listed seven
observation values and three action slots. The [action compiler](../../src/townlet/universe/compilers/actions.py#L69-L87)
disabled `INTERACT`. Only `ALERT` and `SILENT` were legal.

- I stepped 32 transactions each with all alerts, all silence and
  alternating responses. The seeded amounts matched across all three
  runs. Each payment used the amount shown before the choice and the
  fatigue left by that choice. See the [third transaction](uac-examples.md#inspect-the-third-transaction).
- With alerts on every step, changing only the fatigue coefficient in
  the reward from 1 to 0.25 preserved every amount and fatigue reading.
  The payment for the third transaction changed sign.
- A short CPU run of 24 episodes made 68 optimiser updates. Its checkpoint
  produced 15 alerts and 17 silences in each of two held-out worlds.
  Both reached the 32-step limit with no terminal ID or outcome. The
  evaluator still printed zero success and failure rates. No learning
  quality or real-world usefulness follows from this run.

This narrows the gap. A world can run with no declared winner today.
The [forced judgments](#can-i-just-observe-the-world) appear when the
author wants a named ending or a descriptive measure.

## Who decides when to stop?

The [author's rule](uac-examples.md#what-makes-an-experiment-stop)
can use facts that the world already produces. I tried two temporary
versions of the bank pack. Both counted completed responses in a hidden
episode scalar, used a 600-step safety limit and sent alerts on turns
498 through 500, staying silent otherwise.

| VFS terminal predicate | Fatigue at turn 500 | Last turn |
| --- | ---: | ---: |
| `turns >= 500.0` | 0.75 | 500 |
| `turns >= 500.0 and fatigue <= 0.0` | 0.75 | 503 |

**Verified** for a fixed count and a state-dependent ending with one
actor. To run either, I had to supply a verdict (`success` in these
copies) and a terminal payment. In 0.2.1 the [environment](../../src/townlet/environment/vectorized_env.py#L1574-L1578)
sets `done` when a terminal matches. It cannot treat that same terminal
as a fact to report while continuing play. A VFS variable can instead
record the fact without declaring a terminal.

**Changing the stopping rule can also change the payment.** With a zero
terminal payment, the same alert on turn 500 paid zero in the first
version and −0.31034 in the second. [Step terms](../../docs/config-schemas/drive.md#2-semantics)
skip terminal transitions. Repeating the same guard and value as a
terminal term restored −0.31034 in both. A [time cap](../../docs/architecture/RUNTIME.md#6-one-batch-episode-and-lane-outcomes)
has different learning semantics again. Show the author the final payment,
the reason for stopping and whether the learner can use the successor.

Independent participant endings, a report-only result and a requested
stop waiting on an authored guard remain separate checks. The two
predicates above establish none of those on their own.

### One condition for reward and stopping

**EX1, EX2 · Approved · Verified for one actor.** I kept the same alert
history, preserved the ordinary payment on the last turn and added a
bonus of 1. I defined `ready` as `turns >= 500.0 and fatigue <= 0.0`.
It first became true on turn 503 and stayed true through turn 505.

| What earns the bonus? | What ends play? | Turn 503 | Turn 504 |
| --- | --- | ---: | ---: |
| The named ending `finished` is selected | `ready` | +1 | Episode over |
| The same ending with an explicit `ready` guard | `ready` | +1 | Episode over |
| Each ordinary step while `ready` | 505 turns | +1 | +1 |
| Each ordinary step when `ready` first becomes true | 505 turns | +1 | 0 |

The first case already shares the logic by referring to the ending.
The second guard is redundant here. The last two cases use the
[same stored fact](../../examples/transaction-alerts/README.md#read-one-fact-in-several-ways)
without ending the episode at that point. The last case uses a derived
VFS variable with [`rising_edge(ready)`](../../docs/config-schemas/variables.md#history-operators).
The need for separate step and terminal terms to preserve ordinary
payments is distinct from the ability to reuse a condition.

### The rule and its saved answer

**WO2–3 · Approved · Verified for an agent Boolean.** I kept the named
predicate `ready` and added a stored Boolean `saved_ready`. In this
variant the agent stayed silent, so fatigue remained zero. I let the
experiment run past turn 500 and wrote `ready` into `saved_ready` every
turn at `after_effects`. Only the counter's update phase differed.

| When the count advances | Count at the end of turn 500 | `ready` | `saved_ready` | First saved true |
| --- | ---: | --- | --- | ---: |
| `after_effects`, alongside the copy | 500 | true | false | 501 |
| `after_tick`, before the copy | 500 | true | true | 500 |

The [phase rules](../../docs/config-schemas/variables.md#transition-phases-and-evaluation-order)
explain the difference. In the first version, the copy saw 499 on
entry. The final expression evaluation saw 500. In the second version,
both saw 500. This is useful when an author wants a deliberate snapshot.
The compiler must preserve the sampling point even when both names
often yield the same answer.

Trying to overwrite `ready` itself failed with `UAC-STATIC-WRITE`.
The [compiler](../../src/townlet/universe/validation/static_access.py#L132-L142)
identified both the rule and expression declaration. A derived value
can change as its inputs change. A [runtime constant](../../docs/config-schemas/variables.md#resolution-access-and-artifacts)
keeps its initial value. The trial covers
[both uses of the predicate](../../examples/transaction-alerts/README.md#remember-an-earlier-reading)
within one pack. It establishes no cross-pack library support.

## What the viewer can hide

These findings come from source inspection. The user journeys still
need to be exercised in the viewer.

- **Where did the workers go?** [Live inference](../../src/townlet/demo/live_inference.py#L1076-L1079)
  sends interaction counts. [Favourites](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/components/AgentBehaviorPanel.vue#L399-L403)
  shows only three. The player needs all six locations, including those
  with no visits, and a distinction between visits and completed purchases.
- **Did the agent interrupt three times?** The [mapless view](../../frontend/src/App.vue#L99-L110)
  has a [history watcher](../../frontend/src/components/AspatialView.vue#L115-L134)
  keyed to changes in the selected action. Consecutive identical decisions
  can disappear. Compare by event and step, preserving repeated actions.
- **Could it have chosen differently?** [Decision scores](../../src/townlet/demo/live_inference.py#L930-L944)
  come from before the step. [Action masks](../../src/townlet/demo/live_inference.py#L1062-L1064)
  are read afterward. Test an action that spends the last available money
  before using the displayed alternatives to explain a purchase.
- **Can I add a leaderboard?** The [measure schema](../../src/townlet/config/measures_config.py#L17-L69)
  summarises worlds. A [refused rank normalisation](../../src/townlet/universe/dto/token_spec.py#L1049-L1057)
  would compare unrelated worlds. A [within-world social observation](../../docs/architecture/VFS.md#52-normalisation)
  is a separate use of rank. A spectator should be able to order
  participants by an authored VFS criterion without giving their rank
  to the agents. Same-world comparison is still blocked by population.

## Can I just observe the world?

**The question can be neutral.** I removed the arena and chose the
aspatial substrate in a copy. The only action was `INTERACT`. It was
legal and paid 10 in money. The worker had no spatial move and could
act. Neither observation tells us whether it was alive. That requires
the author's definition. See the [population example](uac-review.md#a-question-with-no-preferred-answer).

| Question | What happened on the integrated version |
| --- | --- |
| Can I record checkmate without a universal verdict? | Omitting `outcome` failed at parse time. Both `draw` and `neutral` failed the [binary declaration](../../src/townlet/config/terminals_config.py#L7-L22). Naming a condition `draw` would still force a verdict. |
| Can I ask for final health with no preference? | Adding a final health reading while leaving `saved` as progress compiled with `better: higher`. Removing `better` or setting it to `neutral` failed the [measure schema](../../src/townlet/config/measures_config.py#L17-L69). |
| Can I ask how long saving up took? | `ticks` averages all eligible durations. A ten-step success and a 50-step cap average 30. Time among savers is 10. The [sampler](../../src/townlet/measures.py#L97-L109) offers no general selection predicate. |
| Does a report imply a preferred outcome? | The [policy evaluator](../../src/townlet/demo/policy_evaluation.py#L309-L320) always includes success, failure and mean survival. The [viewer](../../frontend/src/components/StatsPanel.vue#L90-L102) calls the longest episode “Best Survival”. I checked the evaluator in both runs below and the viewer in source. |

**Hold the ending fixed and reverse the reward.** In two copies of
the aspatial world I started the worker at health 0.01, money 0 and
tiredness 1. The only action paid 10 in money and exhaustion took
health to zero. I added an `observed_collapse` measure counting that
ending. I changed only the reward term `collapsed_pay` between the runs.

| Both evaluation worlds | Ending | Mean delivered reward | Observed collapse rate | Evaluator’s failure rate |
| --- | --- | ---: | ---: | ---: |
| Discourage collapse | `collapsed` | −1 | 100% | 100% |
| Reward collapse | `collapsed` | +1 | 100% | 100% |

The release already lets the reward differ from the recorded result.
The extra judgment comes from requiring the author to label collapse
a success or failure before any observer has asked a question. Flipping
that label would impose the opposite judgment on every observer.
In the [chess example](uac-review.md#2-name-the-ending-and-let-the-author-judge-it),
the loss can be an objective result of play. Whether it was good teaching
remains a separate question.

**What to preserve.** The [terminal resolver](../../src/townlet/universe/compilers/terminals.py#L42-L82)
retains all matches and selects the first matching condition per world.
Here “winner” identifies the selected condition. In a shared world, defeating
one opponent may leave everyone else playing. Keep the subjects of
that result distinct from whoever controls them and from world closure.
An author can define victory under the rules. The world needs no opinion
on whether that victory served a brain's training goal.

[Measured progress](../../tests/test_townlet/integration/test_measured_clock.py)
can already follow a lower final value independently of success.
Preserve q19's explicit progress selection. A ranking or progress consumer
needs an ordering. A diagnostic reading can stand alone. Keep the
[cap and interruption rules](architecture-review.md#changing-the-denominator-changes-success--ex1-ob3)
visible in any aggregate.

## What was removed from reward

**An implemented capability was cut.** At
`20e9c12696e:src/townlet/environment/dac_engine.py:740–749`, the program
could apply a hyperbolic tangent and then clip the combined ordinary
reward. Terminal payments bypassed that calculation. I reran the earlier
composition and replay cases in
`tests/test_townlet/regressions/test_dac_reward_defects.py`.
They covered both the total and what reached stored experience.

`99a1b70b1ec` removed the block. The [recorded reason](../../docs/concepts-index.md#removed)
was that no pack used it and transforming the sum can invalidate the
policy guarantee of potential shaping. Both replacement suggestions
leave a distinct gap. Capping one term cannot cap a later sum including
novelty. In the [current learner test](../../tests/test_townlet/regressions/bac/test_reward_transform_resume.py#L72-L101),
clipping changed a target from −7 to −2. Replay kept three payments of
−7 and the episode and evaluation totals stayed at −21.

[John's ruling](uac-review.md#1-define-reward-in-bac-with-vfs) restores
control of the delivered result through BAC and VFS with a warning.
The old spelling and its terminal exception have no special standing.
The [current compiler](../../src/townlet/universe/compilers/rewards.py)
produces a level reward program. Moving `drive` beside the brain in
a YAML file leaves that scope intact. Preserve separate individual and
team credit, the original payments and the [information needed to
rescore experience](GAP_ANALYSIS.md#when-the-reward-changes-during-a-run).

## Which target did the worker choose?

**The same action can conceal two offers.** I ran three aspatial
Schoolyard variants with no travel, two available targets and exactly
one action. Both targets accepted the worker except in the last case.

| Declarations | Action taken | Recorded interaction |
| --- | --- | --- |
| Job then Bed | `INTERACT` | Job |
| Reverse both target lists | `INTERACT` | Bed |
| Job then Bed, require positive money for Job | `INTERACT` with zero money | Bed |

The [mask](../../src/townlet/environment/action_mask_builder.py#L93-L104)
combines available targets. The [executor](../../src/townlet/environment/action_executor.py#L188-L205)
checks requirements and [consumes the choice](../../src/townlet/environment/action_executor.py#L281-L296)
as it visits the targets. An ordered fallback can be exactly what the
author wants. It cannot express the worker choosing either of two open
offers on this tick.

Separate custom actions could reproduce the immediate changes to money
and tiredness. They would also have to preserve the intended target,
progress, completion and interaction facts used by other rules and
rewards. A preparatory choice can cost an extra tick. Try binding the
chosen target to an action and carrying that same reference through
resolution before adding any new interaction machinery.

## An interrupted shift

**A refund is expressible today.** In a temporary variant I gave the
worker 20, charged a deposit of 2 on starting and 1 per tick worked,
refunded the deposit on interruption and paid 10 on completion. A
finished job kept the deposit. I set Job to `multi_tick` for three ticks
with a day length of 24.

| Action from the job | Interact | Interact | Step away | Return | Interact | Interact | Interact | Step away |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Money | 17 | 16 | 18 | 18 | 15 | 14 | 23 | 23 |
| Progress after the action | ⅓ | ⅔ | 0 | 0 | ⅓ | ⅔ | 0 | 0 |

A direct charge in `on_start` failed [stage validation](../../src/townlet/config/affordances_config.py#L137-L147).
The working version used an engine-only episode scalar `unfinished`,
initially zero. It kept the preceding tick’s progress.

1. In `per_tick`, set money to `money - where(unfinished > 0.0, 1.0, 3.0)`.
   In `on_completion`, add 10.
2. In `after_interactions`, refund 2 when
   `unfinished > 0.0 and not interacted("Job")`.
3. In that same phase, set `unfinished` to `interaction_progress("Job")`.
   Both rules read the previous value on entry to the phase.

This covers deliberate disengagement and restarting the same job.
It leaves forced closures, simultaneous reservations, repeated charges
across several jobs and automatic continuation open. Check the cost
of remembering prior state per commitment before hiding that work in a
template. The refund is the author's policy.

**A clock is still compulsory.** With temporal support enabled but no
active day, the [compiler](../../src/townlet/universe/validation/semantics.py#L654-L674)
reported `MULTI_TICK_REQUIRES_TEMPORAL`. Activating the clock requires
a [day length](../../src/townlet/config/level_config.py#L117-L126).
A custom counter would also need to preserve the interaction facts.
The timing of a three-tick commitment alone supplies no reason for a day.

**Where the historical claims stop.** The old design at
`3191cd90c89:docs/architecture/UNIVERSE_AS_CODE.md:469–490` described
`continuous` work while present and `dual` work with a first step.
Lines 799–812 also described repeated interaction. I reran both
clock cases in `test_affordance_interaction_gating_runtime.py` there.
`dual` compiled without a day and `multi_tick` already failed. This says
nothing about whether automatic continuation worked. `c6c6b52473b`
removed the indistinct `dual` mode. Before `5fb089ccec3`, the validator
at `1164a6776b7:src/townlet/config/affordances_v2_config.py:152–167`
already rejected nonempty early-exit and failure stages. A deleted field
alone would overstate the loss.

## Creating and carrying objects

**A change of membership works.** In a copy of
[Lunchbox](../../configs/reference/lunchbox/), I added a three-slot
`locker` to the actor and a `STORE` action reading the bag with
`slot: null`. It required space and excluded a duplicate. The program
inserted the item into the locker’s first free slot and removed its
bag reference. After `GET` then `STORE` the bag was empty and the locker
held the original instance. Its attachment to the actor was unchanged.
That covers one eligible object. It leaves simultaneous exchange and
selection among several eligible objects untested.

**Creation still depends on a place.** I adapted the
[printer experiment](../../tests/test_townlet/integration/test_collection_authorship.py#L13-L66).
A printer already stood on the ground. It had two empty inbox slots,
space in the stamp group and one free object row. Its program creates a
stamp, puts it in the inbox, attaches it to the printer and increments
an energy counter on success. Only the ground limit changed.

| Ground limit | Was PRINT legal? | Objects after PRINT | Energy change |
| --- | --- | ---: | ---: |
| 1 | Yes | 1 | 0 |
| 2 | Yes | 2 | +1 |

The [spawn command](../../src/townlet/effects/executor.py#L443-L459)
first finds a position. The [manager](../../src/townlet/items/manager.py#L449-L468)
can refuse creation before the program gets the reference. This makes
sense for an author who wants a ground spawn. For a ticket that begins
in an inbox, investigate creating a live unplaced object with a bound
reference. Check a stack split as a second example. Preserve capacity
checks and the ability to distinguish admission from refusal.

**When a container expires, what remains reachable?** The
[attachment test](../../tests/test_townlet/unit/items/test_spatial_attachments.py#L94-L110)
keeps a second reference to a surviving descendant. Removing a parent
[detaches its children](../../src/townlet/items/manager.py#L577-L596).
Whether an author can recover or deliberately destroy a surviving child
after the last reference disappears is **Unknown**. A live row can still
occupy capacity. Check which lifecycle facts the author receives while
there is still a reference to act on.

### The cost of a single inbox

I called [CollectionLayout](../../src/townlet/vfs/collections.py#L54-L87)
with one 64-slot item collection, no static slots and 64 object rows.
Even if only one printer can exist, every row reserves the largest
owner width. Each row needs 64 reference pairs plus an identity pair.

| Worlds | Elements requested | Layout result |
| ---: | ---: | --- |
| 120 | 120 × 64 × 65 × 2 = 998,400 | Accepted |
| 121 | 121 × 64 × 65 × 2 = 1,006,720 | Refused at the [million-element limit](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/vfs/limits.py#L1-L3) |

The [runtime](../../src/townlet/vfs/collections.py#L112-L119) allocates
that shape. [Removal](../../src/townlet/vfs/collections.py#L274-L289)
scans the world's references. The layout establishes storage demand. Throughput remains untested.
First try planning storage from declared owner capacities,
with stable object identity across reuse. Compare recurring memory and
removal cost before changing the language. A warning alone leaves this
allocation unchanged.

## What the old sharing tests show

At `cfee624cb12:tests/test_townlet/unit/items/test_item_sharing.py:51–108`
two handler rows could refer to the same placed object on successive
ticks and release their references independently. The exclusive case
removed the object from the ground. I reran those cases and the
isolation correction at `de821e29d54`. A hand-built handler with two
indices cannot establish that a complete shared-world simulation ran.

The [current cases](../../tests/test_townlet/unit/items/test_item_sharing.py#L7-L36)
separate moving an object from recording membership and reject access
from another world. Keep those guarantees. At the [two-worker milestone](README.md#first-milestone-after-recovery)
let two actors in **one** world independently refer to one placed object,
then release either reference. Repeat with another world present.
The author supplies any exclusive claim or allocation rule.

## Temporary effects and their targets

**Working behaviour.** I ran the [effect lifecycle tests](../../tests/test_townlet/unit/effects/),
including duration, reapplication, interruption, cancellation and
admission. [Delayed commands](../../tests/test_townlet/unit/environment/test_delayed_commands_without_effects.py)
also work without an active effect declaration. Keep a scheduled event
distinct from an effect someone can interrupt or renew.

**A document trails the code.** [UAC](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/docs/architecture/UAC.md#52-parses-but-inert)
says `for_each: all_agents` is the only route from a global effect to an
agent. The [working global effect](../../tests/test_townlet/unit/effects/test_effects_per_world.py#L196-L262)
both writes `money` directly and iterates. Its changes stay in one world.
With one actor, those routes cannot tell us how a second actor would be
selected. Require an explicit subject where that would be ambiguous.

**A target can disappear from the observation.** A
[publisher test](../../tests/test_townlet/unit/environment/test_token_publishers.py#L726-L743)
supplies an owner slot. The [environment](../../src/townlet/environment/vectorized_env.py#L1262-L1314)
supplies −1 for every observable effect slot. The [group design](../../docs/design/a44-groups-and-capacity.md#62-pre-measurement-run-for-this-plan)
left item effects outside its scope. Run the [two-tool comparison](uac-review.md#follow-a-temporary-effect)
with authorisation to see the target. Verify any alternative binding
before declaring the whole capability missing. Hidden targets must
stay hidden.

The [compiler](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/universe/validation/limits.py#L125-L131)
also caps declared active effects at 64 per scope. Separate the author's
budget from the compiler ceiling. Apply the [cost guidance](design-review.md#when-a-valid-experiment-is-expensive)
to the true storage and execution requirements. Both this cap and the
million-element limit have since been removed. A launch now
[compares its storage with the memory free](../../docs/config-schemas/declarations.md#resource-estimates).

## What to carry into the VFS review

- Can a VFS condition express the operator's stopping rule independently
  of rewards and rankings? When would a result apply to one actor, a
  contest, an episode or the whole run?
- Can one participant or group be the subject of a rule or result while
  the rest of the world continues? Can the same reference survive a
  change of controller? For 500 players, inspect the cost of a local
  result before considering any representation that visits every pair.
- Can the author ask whether everyone is alive and mobile, choose the
  population and sampling time, and publish the answer without ranking
  it or giving it to a policy? Check removed participants and empty sets.
- Can a chosen target, progress and completion be used together without
  duplicating state for every possible target? Can an interruption be
  distinguished from a completion even when both reset progress?
- Can an object be created and referenced without requiring placement?
  Can the compiler avoid reserving a full collection on non-owners?
- Can a BAC expression use the actual contributions to a brain's reward,
  including novelty, without evaluating them twice or drawing again?

Those are checks on general operations and cost. A primitive for chess,
inventory, a living agent or a refund would pre-empt the author's rules.

## Evidence limits

I ran 283 selected passing CPU cases on the integrated release and 16
passing cases from the four older revisions above in isolated copies
using the installed environment. The older runs emitted warnings. I also
compiled and stepped the examples described here. The viewer and effect
target path received source review only. The full release suite,
GPU behaviour and recovery exit remain outside this comparison.
