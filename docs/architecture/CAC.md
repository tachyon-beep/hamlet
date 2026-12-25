# Curriculum as Code (CAC): the drift plan

CAC controls how an experiment changes during a run.
[UAC](UAC.md) defines the world. [BAC](BAC.md) defines how a brain acts
and learns. [Experiments](EXPERIMENTS.md) supplies the measures by which
an author can judge progress. CAC gives a learner different practice when
the declared evidence warrants it.

## Status

| Scope | What it means |
| --- | --- |
| Available today | One selected level, per-world progress samples and optional curiosity annealing. One learner advances, holds and retreats between compatible stages. An author can declare a [practice plan](../config-schemas/practice.md) and a [training candidate](../config-schemas/candidate.md). At each accepted batch, training scores the candidate and then chooses the next stage. Both survive a restart. Evaluation plays a named stage with the latest learner or a candidate. |
| Further design | More learners, population changes, self-play, manual interventions, new lessons, scheduled reward changes and continuing worlds. |

The [decisions](DECISIONS.md) cover q19, q45–51, q55 and q62.
The [later amendments](DECISIONS.md#later-amendments) cover automatic
advance and retreat for one learner, which is built, and extend the design. The full plan structure
below goes further than the [`practice`](../config-schemas/practice.md) declaration.

## 1. Why a subsystem

An author may want to open a harder exercise, return to an earlier one,
rotate a brain between workers or add a frozen opponent. Each needs
a condition, a change at a known boundary and a way to resume without
making the choice twice. Q45 gives CAC its **own compilation step and
record**. Every stage must compile. The runner needs to know which
transitions between stages are permitted.

A VFS condition can already change the cost of an action with the
state of the world. A curriculum can use evidence about a learner
to choose its next lesson. A rise in a progress counter by itself
does neither.

### 1.1 What "curriculum" means today

Q46 folded the earlier level settings into one
[`level` declaration](../config-schemas/declarations.md#level-settings)
under each `levels/<id>/`. The shipped packs use `level.yaml`. The wrapper
and directory determine its identity. Today the compiler resolves
`day_length.period_of` against declared variables and checks the link
again on load. Q62 prevents a stage from changing vision or rewriting
the world's time rules. In the target, authors compose [dates and time of day](DECISIONS.md#clocks-and-dates)
from VFS primitives, optionally through a library. Advancing an
authored date, counting elapsed ticks and judging learning progress are
three different operations.

A run of [default_curriculum](../../configs/default_curriculum/) selects
one level. It declares no practice plan. [StaticCurriculum](../../src/townlet/curriculum/static.py)
stays at stage zero. The [completion clock](../config-schemas/measures.md#measure-progress)
tracks the previous sample, signed improvement, running total and count
for each world with a selected directed measure. An eligible authored
stop or time cap can supply a reading. In a retained batch, each lane
cut short by the budget supplies none. Shutdown discards the open batch.
Adaptive curiosity can use accepted samples while the lesson stays fixed.
Under a practice plan it keeps its window and weight
[through each change of stage](../config-schemas/practice.md#pay-curiosity-and-movement-after-a-change).

<a id="2-the-drift-plan-target-not-built"></a>
## 2. The drift plan

**What exists.** A [`practice` declaration](../config-schemas/practice.md) names the
stages of one learner on one level, the world settings each stage fixes, a window of
progress samples and the ordered conditions that move between stages. It also holds
the replay rules of §6. The compiler lowers it to a
[program](../../src/townlet/curriculum/practice_program.py) that evaluates these rules
and keeps no state. The runner keeps the window and the counts. At each accepted batch
it adds the batch's eligible samples, takes at most one transition and applies the plan's
replay rules to the learner. The next batch practises the chosen stage. The batch receipt
records the evidence, the rule and the outcome. At reset the world receives a stage, writes its settings before
anything reads them and holds them for the episode. Every world of a batch gets the
same stage.

**What does not.** One plan controls one learner through one window on one level. More
learners, several controls and stages that span levels remain the target. The rest of this
section describes both.

A full plan names **stages** and **controls**. A stage describes an
allowed configuration. A control names the learner, evidence, VFS
condition, boundary and change. The plan makes any sharing of progress
between learners explicit. One learner advancing must never silently
alter another learner's world.

[The first required case](../design/execution-and-training.md#change-the-lesson-or-the-population)
can use one learner and two already declared practice tasks.

1. Compile both stages and the VFS condition over a directed training
   measure. Keep the world definitions and brain interface fixed.
2. Drive the condition through advance, hold and retreat at the declared
   boundary. Check which task the learner actually practises after each
   choice. Include the case with no new eligible progress sample.
3. Resume from the higher stage. Feed the same subsequent evidence to
   both runs and compare the chosen task, transitions, work and learning
   state. Exercise controlled inputs and the ordinary training path.

For example, use the last ten eligible `goal_rate` samples for one
learner. At each committed batch, append new samples in roster order.
With a full window, advance from the easier task on eight or more
successes and retreat from the harder task on three or fewer. Otherwise
hold. In this example a batch with no new sample holds, and a task
change clears the window so the next decision needs ten new samples.
These are illustrative choices. Declare the population, ordering,
minimum practice, missing-data rule and when to reset the history.
An empty report value supplies no practice.

This case needs neither a second agent nor a reward change. Later
controls can vary presence within capacity, rotate bindings or freeze
a brain for self-play. For q43,
draw uniformly from the last declared N frozen checkpoints using a
recorded seed. Selection of a useful training save is a
[separate operation](EXPERIMENTS.md#4-comparing-experiments).

### Two tasks in one run

**First case.** The pack [practice_counters](../../configs/test/practice_counters/)
declares it, and its inspection names the counter each stage opens. Use one level, one learner and one worker
in each world. Place two service counters, one near the start and one
farther away. The author declares a practice selection with two possible
values. Each counter has a fixed VFS availability predicate that reads
the selection. Both counters, their locations, the cost of service,
the reward for completion and the meaning of `INTERACT` stay fixed.
After promotion only the far counter accepts service. On retreat only
the near one does. Inspect the first changed availability and actual
service on the next batch. A changed stage label alone proves nothing.

The selection belongs to the learner's plan. Bind it for the next batch
before initial observations and keep it fixed throughout that batch.
World rules read only that authorised setting. The condition itself runs
at batch acceptance with the learner's directed training samples,
current stage and declared history. It cannot inspect held-out cases,
future readings or an unrelated learner's history. The author can
express the condition in VFS without adding a counter-specific control.

Keep the selected level's run, seed, world roster, horizon, learner and
replay geometry throughout. A flat encoder can retain its positional
layout. No policy transfer occurs. A future plan spanning levels must
identify the governing run and compatible effective products for every
stage before the compiler can admit it.

The [worked example](../design/execution-and-training.md#one-decision-through-a-restart)
follows this worker through a retry, both lesson changes and a save
selected on an earlier task.

<a id="3-what-can-drift-the-limits-target-not-built"></a>
## 3. What can drift: the limits

**What exists.** A stage can set only declared global variables that last one episode.
Vision, exposure, clocks, geometry and capacities take literal values, so no stage can
reach them. A reward term, the curiosity weight or a movement function can read such a variable. Its
value then changes at once with the stage, and the compiler
[warns](../compiler-diagnostics.md#practice-changes) about retained examples.

**What does not.** No stage changes the number of present instances. No plan declares a schedule
for a drive term's weight, with a ramp and rescoring. Those rows below, and plans that span
levels, are the target.

A plan is a user setting. Q47 and q51 apply together. A control must
stay within the compiled limits, preserve the brain's contract and
leave every define unchanged. A fixed definition can read a changing
value. A worker's experience may unlock a task in that world. Using a
measure of experience to choose the learner's next lesson requires a
separate [progress rule](VFS.md#experiment-values).

| Proposed change | Decision |
| --- | --- |
| Vary the number of present instances | Only within compiled capacity, with compatible bindings, permissions and observations. |
| Change which declared task is active | Check both endpoints and the permitted setting. Preserve the action vocabulary and what each choice means. |
| Change exposure, vision or the world’s time rules | Exposure belongs to the experiment (q29). A stage cannot rewrite defines (q62). Use a separately compiled experiment. |
| Add a new input type, change action meanings or move a flat input | Refuse the stage. Check token schema, action schema and positional layout where applicable. |
| Let a fixed reward, curiosity weight or movement function read a setting | Allowed, with a warning. The value changes at once and old payments stay as they were. |
| Schedule a drive term's weight | Only through the declared q55 schedule below. The term list stays fixed. |
| Edit epsilon in the pack and resume | The learner identity already covers the behaviour schedule. A schedule advancing as declared differs from editing its declaration. |

**Equal hashes can still conceal a forbidden change.** In the demonstration
pack, [L1](../../configs/default_curriculum/levels/L1_full_observability/level.yaml)
and [L2](../../configs/default_curriculum/levels/L2_partial_observability/level.yaml)
share token type, layout, action and brain hashes, yet the move to partial
vision changes a define. They cannot form this stage transition. A new run
can request [transfer](BAC.md#210-transfer) only if it independently
qualifies. The demonstration's flat encoder does not qualify.

### Scheduled reward changes

Q15 and q16 put the drive's term list in the define tier and weights in
the user tier. A weight expression that returns different values on
different states is already possible, and that state can be a practice
setting. **Changing the weighting rule during training** requires a named
CAC step under q55, with the ramp and rescoring below.

- Ramp the weight over a declared number of completed batch episodes.
  Judge progress by a declared measure. The meaning of return can
  change during the ramp. Warn when changing a shaping weight loses
  the policy-invariance guarantee.
- [Replay today](../config-schemas/learner.md#replay) keeps the original
  fired flags, eligible values, realised weights and payments, even for
  zero-weight terms, along with novelty and delivery inputs. The learner
  still uses the original delivery. Scheduled rescoring remains to build.
- For rescoring, apply the new weights to the saved term evidence.
  Rebuild the affected component sums and combined total in their
  declared order, then reapply `drive.delivery`. In the [capped payment](BAC.md#21-the-authoring-surface),
  two units of work and one of novelty pay two. Setting the work weight
  to zero gives a rescored payment of one. Keep eligibility, recorded
  draws, realised novelty and any other captured inputs from that
  transition. Never consult the current world for a past quote. Keep
  the original payment for reports and apply the learner's target
  transform separately.
- In [continuing worlds](../design/execution-and-training.md#a-reward-change-without-an-episode-ending),
  the author can instead count ticks or VFS events. Specify the read
  phase, whose events count and which schedule advances. Two workers
  completing together can mean two completions or one qualifying tick.
  Reading the event again in a report or replay adds no occurrence.
  Restore the count and current weight together.

A [teaching weight](../design/brains.md#weighting-an-example-when-it-is-reused)
changes how much an example contributes to an objective. It leaves the
original payment intact.

## 4. Capacity: declared maximum or created at run time

Q6 and q48 fix the maximum at compile time. Derive the required capacity
from every stage. Five workers at the start and twelve later require room
for twelve from the start. Changing presence keeps storage and replay
shapes stable. Check that the maximum fits each explicit
[group or pool bound](DECISIONS.md#a44-groups-and-capacity).
A full pool cannot silently discard the next instance.

Estimate storage and repeated work at the maximum. Include the cost of
observations, eligibility checks and replay. Check binding limitations
such as `sums_only` as groups grow. Report risks when known at compilation
and again with actual launch limits. A correct but expensive experiment
can proceed within the declared budget and technical constraints.

<a id="5-the-compiler-checks-every-stage-target-not-built"></a>
## 5. The compiler checks every stage

**What exists.** On one level the compiler checks each stage's settings against the
declared variables and refuses any other write to them. It refuses a transition to an
unknown stage or to its own stage, a stage that no transition can reach and two
transitions from one stage with the same order. Each condition can read only its
training record. A name or formula in a fixed field is refused there, with the path from
the setting through each formula. Loading an artifact repeats these checks.

Inspection lists every reader of a setting, including reward terms, the curiosity weight and
movement functions. The compiler [warns](../compiler-diagnostics.md#practice-changes) when a
change of stage can change one of those three. It also warns when a transition's condition is
false for every count that the window, the worlds and the episodes allow.

**What does not.** Stages that span levels, capacity derived across stages, several
controls at once, manual entry and lessons supplied later are the target described below. No
check covers a condition that needs an impossible `window_sum`.

[Compilation](COMPILER.md) already emits one `CompiledUniverse` with all
levels addressable by name. Separate successful level compilations give
no guarantee that the same learner can move between them.

Under the [constant design](COMPILER.md#constants-and-level-overrides),
a level can override a constant used by a level-scoped product. A
shared product needs explicit specialisation before it can vary by
level. Resolve each effective value before checking capacity and
compatibility. A lesson can activate workers within the compiled bound.
Raising that bound, resizing a network or replacing a rule requires a
new compilation. Passing admission checks never authorises a live change
to those definitions.

A proposed implementation of q45 would compile the stages, derive
capacity, then check **every directed transition**, including retreat
and any manual entry. Resolve each trigger against the evidence available
at its source. Check the destination's settings, bindings, permissions,
types, units, action meanings and required history. Include the plan and
its permitted inputs in identity. Explain an unreachable trigger or a
likely loss of information separately from an invalid transition.

Check **what a control may write** separately from what a fixed rule
can observe. Follow the control through constants, library arguments
and named expressions. An indirect change to a vision setting, exposure
grant or clock definition is still forbidden. A change to what is in
view when a worker walks farther under unchanged rules is expected.
Report the path from the control to any forbidden use. A compatible
layout alone cannot settle this question.

Resolve simultaneous controls from the same evidence. The proposed
rule combines independent changes and requires an authored resolution
for conflicting changes to one target. Never use file order as a silent
tie-break. In a shared world, changing a common opportunity is a
declared change for everyone affected. A private learner control has no
authority to make that change.

For lessons supplied later, the compiler can check the contract in
advance and check the material when it arrives (§7). No change may bypass
the existing compiler or checkpoint checks.

<a id="6-provenance-resume-and-comparison-target-not-built"></a>
## 6. Provenance, resume and comparison

**What exists.** `practice_hash` gates resume. `candidate_hash` is recorded and does not.
A plan must say which examples are eligible after a change, and what happens to
priorities and the reward scale where the learner has them. Each world's episode
reservation carries its stage.

Each accepted batch first scores the lesson that finished, which can select a
[candidate](../config-schemas/candidate.md#after-a-restart). It then decides the next stage and
applies the replay rules once. One checkpoint holds the batch and both answers. A restart
continues from the latest save with its stage, window, counts and candidates, so it takes the
same decisions again. A completion that fails and is retried keeps its first answers.

An [evaluation](../config-schemas/evaluation.md) records the
stage it played with its settings, and the candidate if one played. A [comparison](../config-schemas/comparison.md) pairs
two results only when the stage and its settings match. It does not match the candidate. Each side plays the
latest learner, the candidate or a baseline, and the report names it.

**What does not.** Manual interventions, scheduled reward changes, rescoring and saves
inside an episode are not built. The rest of this section includes that target.

Record the learner, measure, reading, rule, boundary, prior and resulting
stage. Preserve any history needed by the next condition, schedule
counters, draws, binding changes and lesson position. Restore the
accepted choice exactly once. A retry must neither apply a change twice
nor lose the evidence that would cause a later retreat.

The [progression contract](../../openspec/specs/practice-progression/spec.md)
distinguishes the stage that produced the sample from the next stage.
Bind every control input and its dependencies to continuation identity.
Keep a separate record for candidate selection. A measure used only for
display can change without affecting practice. Reclassify it when the
author makes a decision depend on it.

**[Approved replay policy](DECISIONS.md#changing-lessons), built as [`replay` rules](../config-schemas/practice.md#replay-after-a-change).**
A plan that changes tasks defines in VFS which examples can be sampled
and how applicable replay priorities and scaling history respond. Keep the
collection task, original payment and realised draws with each retained
example. Applying a stage change once must also apply its treatment of
learning state once. Resetting a progress window has no implicit effect
on the replay buffer.

| Authored policy for the two counters | After A advances to B | When B retreats to A |
| --- | --- | --- |
| Admit compatible examples from either task. Keep priorities and running scale. | Eligible A examples can still teach the learner on B. | Eligible A and B examples remain usable. |
| Require the collection task to equal the active task. Retain examples and keep priorities and scale. | Only B examples can teach the learner. An empty eligible set supplies no update from this replay. | Surviving A examples can teach again. B examples stay out of the sample. |

The first row is the agreed example for an unchanged reward. Both
policies use ordinary VFS. Enforce retention limits and current access
before evaluating the predicate. Recurrent windows must respect
trajectory boundaries and have permitted context. A rule cannot recover
expired data. Resume must reproduce the next sample and update, including
draw positions. If a later plan [rescores a payment](#scheduled-reward-changes),
reject unavailable operands and specify how priorities, scaling and
target updates respond to the changed objective.

The [runner today](RUNTIME.md) admits the selected level and its
checkpoint identity at a safe boundary.
The [completed-turn save design](../design/execution-and-training.md#save-the-turn-you-just-finished)
will also have to preserve active learning and curriculum state within
an episode. Saving, measuring progress and resetting the world have
independent timing in the [continuing design](../design/execution-and-training.md#learn-without-resetting-the-world).

Compare the declared plans and disclose their actual paths, including
interventions. Two policies can take the same course at different speeds.
A changed plan or manual lesson matters when attributing an outcome.

## 7. Changing a run by hand

Q49 permits a **logged manual stage** and requires the run to be marked
hand-steered. A curriculum whose demonstrations and order were selected
before launch remains an ordinary declared plan.

For [a new lesson during training](../design/compiler.md#a-new-lesson-during-training),
the operator can offer a recording to a learner already practising.

1. Match the compiled recipient, objective, observation rights, units,
   targets, action meanings, context and capacity before changing state.
   An executed wait alone cannot teach a teacher's vetoed proposal.
2. Apply an accepted lesson at a recorded boundary. Preserve the exact
   material, source, selection, recipient, order and time. Refusal leaves
   the previous lesson intact.
3. Restore the material, position and draws on resume. A file with the
   same name and different contents cannot stand in for the original.
   To distribute the intervention as part of a fresh experiment, include
   it in a new plan and compile the fork. A new objective, reader or
   interface outside the approved choices also needs new compilation.

## 8. Where CAC sits among the others

| Subsystem | Responsibility |
| --- | --- |
| [UAC](UAC.md), [Strata](STRATA.md), [VFS](VFS.md) | World definitions, space, state, events and ordered stops. VFS supplies expressions for conditions. |
| [BAC](BAC.md), [agents](AGENTS.md) | Brain and reward bindings, permitted teachers, memory, learner ownership and agent assignments. |
| [Experiments](EXPERIMENTS.md) | Measures, comparison and selection operators. CAC may schedule a generation boundary (q50). |
| [Compiler](COMPILER.md) | Compile stages and validate all permitted changes and lesson inputs. |
| [Runtime](RUNTIME.md) | Apply changes at declared boundaries and restore the accepted state with its record. |

## 9. Decisions on lesson changes

Apply the [replay decision](DECISIONS.md#changing-lessons) to
both directions in the first automatic plan. Later, if an automatic
retreat and a manual intervention target the same setting, the author
must define how to combine them or the compiler must refuse the conflict
(§5). A manual edit cannot silently replace the active sampling policy.

## 10. Related

- [Next milestone](../roadmap.md#two-workers-in-one-world)
- [Manual curricula](../design/authoring-from-primitives.md#manual-curricula)
- [Reward and learner transforms](../config-schemas/learner.md#reward-transforms)
