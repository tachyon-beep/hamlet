# Curriculum as Code (CAC): the drift plan

**21 December 2026.** CAC controls how an experiment changes during a run.
[UAC](UAC.md) defines the world. [BAC](BAC.md) defines how a brain acts
and learns. [Experiments](EXPERIMENTS.md) supplies the measures by which
an author can judge progress. CAC gives a learner different practice when
the declared evidence warrants it.

## Status

| Scope | What it means |
| --- | --- |
| Available today | One selected level, a static stage, per-world progress samples and optional curiosity annealing. The compiler already builds every level in one artifact. |
| [Required before recovery exit](../../openspec/recovery/recovery-exit.md#7-restore-lost-training-controls) | One learner advances, holds and retreats between two compatible stages. Practice changes and the decision survives resume. |
| Further design | More learners, population changes, self-play, manual interventions, new lessons, scheduled reward changes and continuing worlds. |

The [owner rulings](OPEN_QUESTIONS.md) cover q19, q45–51, q55 and q62.
The [recovery decisions](OPEN_QUESTIONS.md#recovery-decisions) specify
the first increment and extend the design. The proposed plan structure
below is independent of the eventual YAML spelling.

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
the world's time rules. In the target, authors compose [dates and time of day](OPEN_QUESTIONS.md#clocks-and-dates)
from VFS primitives, optionally through a library. Advancing an
authored date, counting elapsed ticks and judging learning progress are
three different operations.

A run of [default_curriculum](../../configs/default_curriculum/) selects
one level. [StaticCurriculum](../../src/townlet/curriculum/static.py)
stays at stage zero. The [completion clock](../config-schemas/measures.md#measure-progress)
tracks the previous sample, signed improvement, running total and count
for each world with a selected directed measure. An eligible authored
stop or time cap can supply a reading. A budget or shutdown cut supplies
none. Adaptive curiosity can use these samples while the lesson stays fixed.

## 2. The drift plan (target, not built)

A proposed plan names **stages** and **controls**. A stage describes an
allowed configuration. A control names the learner, evidence, VFS
condition, boundary and change. The plan makes any sharing of progress
between learners explicit. One learner advancing must never silently
alter another learner's world.

[The first required case](../../openspec/recovery/execution-review.md#change-the-lesson-or-the-population)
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
controls can vary presence within capacity, activate a declared
affordance, rotate bindings or freeze a brain for self-play. For q43,
draw uniformly from the last declared N frozen checkpoints using a
recorded seed. Selection of a useful training save is a
[separate operation](EXPERIMENTS.md#4-comparing-experiments).

## 3. What can drift: the limits (target, not built)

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
| Change a drive term's weight | Only through the declared q55 schedule below. The term list stays fixed. |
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
different states is already possible. **Changing the weighting rule
during training** requires a named CAC step under q55.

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
- In [continuing worlds](../../openspec/recovery/execution-review.md#a-reward-change-without-an-episode-ending),
  the author can instead count ticks or VFS events. Specify the read
  phase, whose events count and which schedule advances. Two workers
  completing together can mean two completions or one qualifying tick.
  Reading the event again in a report or replay adds no occurrence.
  Restore the count and current weight together.

A [teaching weight](../../openspec/recovery/bac-review.md#weighting-an-example-when-it-is-reused)
changes how much an example contributes to an objective. It leaves the
original payment intact.

## 4. Capacity: declared maximum or created at run time

Q6 and q48 fix the maximum at compile time. Derive the required capacity
from every stage. Five workers at the start and twelve later require room
for twelve from the start. Changing presence keeps storage and replay
shapes stable. Check that the maximum fits each explicit
[group or pool bound](OPEN_QUESTIONS.md#a44-groups-and-capacity).
A full pool cannot silently discard the next instance.

Estimate storage and repeated work at the maximum. Include the cost of
observations, eligibility checks and replay. Check binding limitations
such as `sums_only` as groups grow. Report risks when known at compilation
and again with actual launch limits. A correct but expensive experiment
can proceed within the declared budget and technical constraints.

## 5. The compiler checks every stage (target, not built)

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

For lessons supplied later, the compiler can check the contract in
advance and check the material when it arrives (§7). No change may bypass
the existing compiler or checkpoint checks.

## 6. Provenance, resume and comparison (target, not built)

Record the learner, measure, reading, rule, boundary, prior and resulting
stage. Preserve any history needed by the next condition, schedule
counters, draws, binding changes and lesson position. Restore the
accepted choice exactly once. A retry must neither apply a change twice
nor lose the evidence that would cause a later retreat.

The [runner today](RUNTIME.md) admits the selected level and its
checkpoint identity at a safe boundary. It has no stage transition log.
The [completed-turn save design](../../openspec/recovery/execution-review.md#save-the-turn-you-just-finished)
will also have to preserve active learning and curriculum state within
an episode. Saving, measuring progress and resetting the world have
independent timing in the [continuing design](../../openspec/recovery/execution-review.md#learn-without-resetting-the-world).

Compare the declared plans and disclose their actual paths, including
interventions. Two policies can take the same course at different speeds.
A changed plan or manual lesson matters when attributing an outcome.

## 7. Changing a run by hand

Q49 permits a **logged manual stage** and requires the run to be marked
hand-steered. A curriculum whose demonstrations and order were selected
before launch remains an ordinary declared plan.

For [a new lesson during training](../../openspec/recovery/compiler-review.md#a-new-lesson-during-training),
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

## 9. Open questions for John (collected)

The scope, fixed limits, hand-steering and reward rules above are settled.
Two implementation choices still affect learning outcomes.

- When the practice task changes, which old examples remain eligible?
  How should priorities and running reward-scale history respond to a
  rescore? Compare the next sampled batch and target under each choice.
- When several controls fire together, which changes compose and which
  conflict? Check a simultaneous retreat and manual lesson against the
  same evidence after resume.

## 10. Related

- [Recovery scope and first milestone](../../openspec/recovery/recovery-scope.md#the-first-milestone)
- [Manual curricula](../../openspec/recovery/design-review.md#manual-curricula)
- [Reward and learner transforms](../config-schemas/learner.md#reward-transforms)
