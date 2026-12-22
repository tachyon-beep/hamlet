# Execution and training recovery review

**20 December 2026** · [Capability map](capability-map.md) · [Three audiences](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-audience-matrix.md)
· [0.2.1 findings](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md)

**The bank learner has seen 62 transactions.** You want to stop for
lunch, come back and train on transaction 63. Another operator wants
to end training after 62 decisions and score the result. A third
wants to check the last 30 alerts while training continues. All three
look at the same instant. Only one intends to finish training.

The execution layer runs the compiled rules, records what each
participant could see and do, and delivers experience to the right
learner. It must explain what changed between two decisions, including
what the learner changed in itself. The [release trials](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#stopping-at-transaction-62)
show why a pause, a budget cut and a measurement need separate meanings.

## Decisions from this review

| John’s decision | Consequence | Map |
| --- | --- | --- |
| [1 · Save after a complete tick](#save-the-turn-you-just-finished) | Offer both tick and episode saves. Warn about the cost of saving a live world. | TR1, EX3 |
| [2 · Run a declared set of trials](#run-a-set-of-trials) | Launch variations and training seeds together. Report each attempt and the variation across independent training runs. Primarily for studios and researchers. | EX8, OB4–5 |
| [3 · Support continuing worlds](#learn-without-resetting-the-world) | Train and report over bounded windows while the world continues. A recurrent learner can use completed history before the world ends. | EX7, BR2, BR14–15 |
| [4 · Admit recorded external events](#give-the-world-a-recording) | Declare a typed source. VFS uses the arriving events. Preserve their identity, timing and position. | WO7, EX3, TR1 |
| [5 · Select a checkpoint on validation trials](#choose-which-save-to-test) | Authors can test candidates on practice worlds. Protect the latest recovery save and reserve the common held-out worlds for final comparison. | OB6, OB4–5, TR1 |
| [6 · Define what counts as an event in VFS](#a-reward-change-without-an-episode-ending) | In a continuing world, advance a gradual reward change over a declared number of ticks or events. The author defines the event and whose activity counts. | EX2, EX5, EX7, TR1 |

These are design commitments. The examples illustrate their consequences.
The [exit review](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md) identifies the parts required for recovery.
The [second worker in one world](../roadmap.md#two-workers-in-one-world)
still comes first after recovery.

**21 December 2026 amendment.** The [approved choices](../architecture/OPEN_QUESTIONS.md#decisions-from-the-three-audits)
below refine the design of training, comparison and handoff. Authors
define experiment behaviour in VFS. Execution enforces ownership,
permissions, compatibility and evidence requirements.

## Save the turn you just finished

**Decision 1.** A completed-tick save at transaction 62 must allow
the next process to begin with transaction 63. The current clean
shutdown [repeats 30 transactions](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#stopping-at-transaction-62)
to reach the same state. For a long simulation the cost of that
repetition can exceed the cost of a larger save.

An earlier design illustrated a checkpoint at step 500
(`a800da6a:internal/docs/architecture-archive/hld/03-run-bundles-provenance.md:239–297`).
[Q34](../architecture/RUNTIME.md#85-rng-custody) preserved live
random state. This decision extends **where a save can be taken**.

- A request during a tick waits for a consistent boundary. Finish
  the decisions, rule effects, experience and learning due on that
  tick. Identify the last completed work and the next work due.
- Include active and already finished worlds, private memories, pending
  messages, effects, open commitments, unclosed sequences, partial
  measures, replay, learners, random streams and input positions.
  Retain the exact [lesson admitted during training](compiler.md#a-new-lesson-during-training).
- Resume without reapplying an action, scoring a shift twice, consuming
  another event or advancing a schedule. Never manufacture an ending
  to make a save possible. A crash can only recover the last durable
  save. Keep the lighter episode save available.
- Check compatibility before mutation. [Retry and rewind](brains.md#what-survives-a-retry--tr1-ex3)
  remain distinct. A rewind can discard later results. Show that cost
  before proceeding. Identify changes to the compiled design as a fork.

**If transaction 63 fails**, halt with the failed expression, stack,
world, tick and relevant values. Preserve the save at 62. A [failure
report](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#a-bad-reward-on-transaction-63)
can explain what happened without crediting the failed turn to the
learner or counting it as a valid result.

**Acceptance example.** Save a yard with one worker partway through
a shift and a second waiting for a delayed signal. Compare the next
payment, delivery, sample and update against uninterrupted play.
Repeat with one independent world already finished. Match the actual
state and draw sequence under the same execution conditions. A
recording alone cannot supply the optimiser and pending work.

## Learn without resetting the world

**Decision 3.** A world can continue for as long as the experiment
allows. The author can still [stop on a VFS condition](worlds.md#3-define-stopping-conditions-through-vfs)
or impose a resource budget. A continuing bank customer can accumulate
fatigue across days. Measuring one day must leave the next transaction,
the policy’s memory and the customer’s state intact.

| Boundary | What can change | What stays independent |
| --- | --- | --- |
| A worker leaves | Presence and the worker’s final experience under q7 | Other workers can continue, and a whole world need not end. |
| A declared terminal fires | Record the event and close the affected trajectory. For a true terminal there is no future value to learn from. | BAC calculates reward. Measures decide what was desirable. |
| A time cap truncates play | Close the sample and retain the real successor for learning where applicable. | A cap carries no verdict. A separate run interruption supplies no invented progress reading. |
| A reporting window closes | Publish eligible readings and their denominators. | No automatic update, reset, new random stream or change of lesson. |
| A learning window becomes ready | Use eligible history and score only the selected examples. | A learner can retain context across windows. A window end supplies no terminal signal. |
| A save completes | Record what can resume. | Schedules advance only on their own declared events. |

If the last participant leaves without a world stop, require an
[explicit VFS rule](../architecture/OPEN_QUESTIONS.md#evaluation-and-participant-decisions)
for unattended advancement and how the world ends or admits another
participant. A tick with no decisions supplies no invented actions.

A learner with memory may need observations preceding the first scored
turn. Preserve [history and its starting state](brains.md#which-memory-should-the-learner-start-from)
and the authorised reach of training through that history. Overlapping
windows may share context. Reusing a scored example for an update
requires the declared sampling rule. A decision today cannot use
tomorrow’s events. Bound working history independently of the life
of the world. [Splitting the bank stream](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#one-stream-or-four-short-episodes)
into shorter episodes changes both the inputs and learning opportunities.

**Later scheduling contract.** Each control names its clock, owner,
initial reading, cadence and behaviour on interruption. For example,
advance exploration on decisions by this policy, replay importance
correction on successful updates, and curiosity on eligible samples.
A lesson can read a declared window of those samples. Save publication
and opponent refresh can have different cadences. These choices are
illustrative. Diagnose an episode-only schedule in a mode with no such
boundary. Preserve the next due reading and any unfinished window on
restore. Extending a report must never extend a discount interval.

## Give the world a recording

**Decision 4.** A studio can replay arrival times from a match. A bank
prototype can read a fixed sequence of amounts. Declare the fields,
units, source, order and timing of events. Bind the current event to a
permitted VFS input. Keep the source and position with the run.
A shared recording may feed several worlds. Each has its own cursor.

In the [four-transaction example](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#the-same-events-with-different-actions),
both policies see 95 on transaction three. One has already alerted twice.
It earns 0.20 while the other earns 0.70. Replay the amount. Recalculate
fatigue and reward from each policy’s actions.

For a paired claim, identify which external facts the author holds fixed.
An arrival that depends on a previous purchase is a consequence to
recompute unless the experiment explicitly imposes the recorded arrival.
Label that intervention. Compare the actual consumed records by source,
position and decision. Report different stopping points and unmatched
suffixes. Do not pass a shared seed or a common prefix off as a complete
matched trial. The [current information comparison](../config-schemas/comparison.md#compare-what-a-policy-sees)
requires the common inputs to match.

| What an author supplies | How to use it |
| --- | --- |
| A match log containing arrivals and recorded sales | Offer the arrivals as inputs. Recompute purchases if they depend on the new policy. |
| A recorded teacher response | Check the student’s [teaching input](compiler.md#a-new-lesson-during-training) and objective. A label for training need never enter the acting brain’s observation. |
| An exact recording for a spectator | Show the recorded result within the captured detail. New actions would produce a different trial. |

Check a known mismatch before launch. Halt with the source, record,
world, tick and stack if a mismatch emerges later. Make exhaustion of
the source explicit. Never silently repeat the last row. A standalone
experiment that depends on a recording must [account for that input](compiler.md#what-the-recipient-gets).
This ruling covers recorded events. It gives Hamlet no responsibility
for a live game adapter or production data service.

For human teaching examples, use the [separate demonstration recorder](visualisation.md#show-a-student-how-to-do-a-shift).
A [live training feed](visualisation.md#follow-a-world-while-it-trains)
can show a completed tick of a continuing world without ending its episode.

## Run a set of trials

**Decision 2.** This mainly serves game developers and researchers.
A studio can try two incentives in its miniature, retrain both and
identify a promising candidate before committing time in the real game.
A researcher can tell which variation came from training and which
came from playing a saved policy again. An enthusiast can still press
play on one world.

The earlier comparison design proposed a declared cohort and spread
across seeds (`16bc0b2b981:docs/architecture/EXPERIMENTS.md:180–209`).
[Q20](../architecture/EXPERIMENTS.md#4-comparing-experiments)
settled the minimum comparison between two runs. Now the experiment
can also say which runs Hamlet should carry out.

1. **Declare the differences.** Name the alternatives, shared inputs,
   training seeds, starting models, budgets, evaluation conditions
   and measures. Expand the trial list before launch. Two rewards
   and three training seeds make six training runs.
2. **Show the cost.** Estimate work and storage for the whole list,
   including validation. Show parallelism, hardware and actual limits
   again before running. Executing two jobs at a time leaves six jobs.
   Sharing a learner between jobs would change the experiment.
3. **Keep each attempt identifiable.** Record effective settings,
   parent saves, counts of decisions, transitions and updates, cuts,
   failures and operator interventions. Resume
   or retry under the original identity checks. Report missing pairs
   and changed conditions, including manual lessons.
4. **Pair only what matches.** Compare the same measure on matching
   conditions. Show per-world readings, differences within each
   training seed and spread across seeds. Replaying one policy 100
   times still gives one trained policy. A [change in published
   information](variables.md#what-did-the-worker-learn) requires its
   own label. A change in physical rules may require a common test
   problem before the results can be paired.

In the [six-run example](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#three-seeds-two-rewards)
the two policies for seed 42 never alerted. The other pairs differed.
A low fatigue score alone rewards silence. Show missed important
transactions alongside fatigue if those are the operator’s concerns.
[Try one pair in the current release](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#try-the-seed-43-pair).
A predeclared set of trials needs no automatic search or choice of winner.

## Choose which save to test

**Decision 5.** A studio training a weak chess opponent might prefer
a model that gives a child winnable positions over one that wins every
game. Let the studio choose a measure, test candidate saves on declared
validation worlds and keep the one that fits. The [older trainer](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#which-checkpoint-was-best)
ranked by total reward. That hard-coded preference can answer the
wrong question.

| Use | What determines the choice |
| --- | --- |
| Recovery | The latest safe save, or a deliberate rewind to a verified one |
| Candidate selection | An authored validation rule applied to named candidates, including how to handle ties and missing readings |
| Self-play | [Q43](../architecture/BAC.md#44-cooperating-and-competing-brains) draws uniformly from the last declared number of frozen checkpoints, with a recorded seed |
| Final evaluation | [Q56](../architecture/OPEN_QUESTIONS.md#a-the-two-proposals-both-accepted-by-john-12-dec-2026) keeps one shared held-out set, separate from training and validation |

For each candidate, keep the checkpoint identity, validation inputs,
score, selection rule and outcome. A selection should never delete
the only resumable save. Validation runs should leave the original
learner, replay and random streams untouched. Preserve a frozen baseline
so the author can see whether changes in the test itself explain the result.

Use [VFS definitions](authoring-from-primitives.md#experiment-values) for the
measurement and selection criteria. State which population contributes,
when each reading is taken, how to combine readings and what an empty
sample means. Averaging every shift and giving each worker equal weight
can select different candidates. Preserve counts, exclusions and the
effective rule. A useful candidate and the latest safe recovery point
can be different saves.

If the operator turns a failed test into a new lesson, preserve that
choice. The example is now practice for that student. Disclose the
reuse and obtain fresh, disjoint evidence before claiming performance
on unseen cases. [Matching world IDs](../config-schemas/evaluation.md#pairing-and-isolation)
alone cannot establish that the underlying examples were unseen.

**[Inherited exposure](../architecture/OPEN_QUESTIONS.md#evaluation-and-participant-decisions).**
Suppose a policy's donor trained on the first evaluation case and an
earlier donor has incomplete records for the second. Keep an otherwise
valid descriptive pair. Report overlap on the first case and unknown
exposure on the second. Neither supports an unseen-case claim. Require
verified disjoint histories on both sides for that claim, including
relevant training, teaching and selection evidence through the donor
chain. A VFS rule can narrow the population using authorised evidence.
It cannot assert disjointness where the evidence is missing.

## Who learns on this tick?

Return to [two workers asking for one shift](schoolyard.md#two-requests-for-one-unit).
In one yard the workers can compete. In a second copy of the yard a
worker cannot lose its shift to someone in the first. The two yards
may still deliberately contribute experience to one learner.

1. **Read and decide.** Bind world, agent, brain copy, model version
   and memory owner. Use only permitted observations. Training-only
   information stays outside the acting path. A participant without a
   turn has no decision due. If a decision is due and no legal action
   survives, follow the [authorised default and failure rules](brains.md#an-author-specified-default-action).
2. **Resolve the turn.** Preserve proposal, filters, arbitration,
   attempted action, execution, outcome and delivered reward. Apply
   contention once within the world. Stop the [movement path](space.md#passing-the-job)
   when the rules require it. Deliver signals on their declared ticks.
   Finish a participant’s final transition once and exclude later
   inactive rows.
3. **Route the experience.** Keep identity at collection time and
   permission at sampling time. One student can imitate a proposal,
   another can learn from the executed action. A third can study saved
   examples with the teacher absent. Count that work in examples and
   updates without inventing world actions. A [constrained objective](brains.md#which-choices-can-teach-a-value)
   values only legal successor choices permitted by the brain.
   Declare any unrestricted estimate over legal choices as a separate
   objective. It grants no right to act against a veto.
4. **Update the right components.** Evaluate each authorised VFS weight
   at its declared time. [A freeze](brains.md#does-zero-teaching-weight-pause-the-optimiser)
   holds learning state even when momentum might still move a component
   with zero teaching weight. Preserve independent opt-ins for training
   through a weight and into another learner. Initially require [one
   accountable updater](../architecture/OPEN_QUESTIONS.md#later-learning-choices)
   per live parameter set. Record actual updates.
5. **Explain the result.** A learner that received no examples, one
   still waiting for replay, a deliberately frozen model and a trained
   model that chose to wait are four different outcomes. A spectator
   needs the version actually used at the decision.

### Count the right work

[Today’s clocks](../../src/townlet/training/clock_ledger.py#L12-L34)
distinguish batched ticks, eligible transitions, optimiser updates,
completed batches and curiosity work. With four worlds, a single
batched tick can supply four transitions. An update every four ticks
therefore has a different meaning from an update every four examples.
An [unused budget](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#a-completed-run-with-no-work)
should be visible. Preserve the declared unit for exploration, target
updates, scheduling, self-play and progress. A change in batch size
can change learning.

The [current learner](../config-schemas/learner.md) supports
DQN and Double DQN, flat or sequential replay and uniform or prioritised
sampling. Preserve legal successor masks and the distinction between
delivered rewards and [target transforms](../config-schemas/learner.md#reward-transforms).
The [earlier targets](../architecture/BAC.md#24-the-learner) include
returns over several steps, gradual target updates and other learner
families. [Direct continuous control](space.md#how-hard-to-push)
needs a learner that can produce that action. No particular replacement
algorithm follows from the requirement.

Keep [world draws private](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#one-more-tick-in-another-world)
even with a shared policy. Change one world’s actions and hold the others
fixed. Every other simulation and its draws must remain bitwise identical.
[Check selection separately](../architecture/RUNTIME.md#3-the-s1-model-and-what-it-means-for-every-structure).
Decisions must also match with the same observations, masks, model,
memory, mode, exploration settings, lesson and private draw streams.
Name any influence through a [shared learner or novelty calculation](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/architecture-review.md#conflicting-instructions),
progress or lesson assignment. A declared training dependency gives
simulation rules no direct access to another world.

### Change the lesson or the population

[An earlier trainer](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#what-the-old-curriculum-did)
advanced and retreated within one episode. **John requires automatic
progression and retreat for one learner [before recovery exit](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#7-restore-lost-training-controls).**
Compile compatible stages, use general conditions and declared measures,
and verify that the actual lesson changes and survives resume. Record
who progressed and why. Make shared progression explicit. A student
changing stage cannot quietly change everyone’s physics. Keep the [compiled curriculum and manual
changes](authoring-from-primitives.md#manual-curricula) visible to replay and resume.

For example, a VFS predicate can use declared measures of worker
experience and recent completions to decide when to advance. A separate
predicate can request retreat. Record the sample window, time in the
lesson, decision and effective boundary, including sufficient state to resume.

A [level constant override](compiler.md#level-overrides) happens
during compilation. A lesson can activate workers within compiled
capacity. A larger bound or different brain interface requires a new
compilation. Admission checks cannot authorise a live resize or an
[incompatible stage](../architecture/CAC.md#5-the-compiler-checks-every-stage).

[Q21 and q50](../architecture/EXPERIMENTS.md#6-evolution-in-the-box-target-not-built)
put evolution after per-brain learners. A curriculum can schedule a
generation. The author supplies fitness separately from teaching reward.
Retain seeded tournaments or selection by rank, elites and weight noise.
Authors define the selection and [inheritance rules](../architecture/OPEN_QUESTIONS.md#later-product-scope)
in VFS. Require a decision for each applicable component, including
online and target parameters, optimiser state, replay, memory and
progress. Check the [replacement](../architecture/RUNTIME.md#134-the-runtime-side-of-evolutionary-primitives-target-not-built)
before installation. For example, copying compatible weights can
succeed where a request for the parent's private replay must fail.
Refuse the latter plan without silently resetting its replay or
installing part of the replacement. Record parents, recipients,
component choices, selection evidence and draws.
If the compiler cannot make that composition efficient,
investigate the [smallest reusable operation](authoring-from-primitives.md#when-a-primitive-is-missing)
that removes the cost.

### One decision through recovery

**Example for [repairs 7 and 8](../../openspec/changes/archive/2026-12-23-connect-training-controls-and-observation/proposal.md), built on 22 December 2026.**
This example connects the [curriculum](../architecture/CAC.md#two-tasks-in-one-run),
the [useful candidate](../../openspec/changes/archive/2026-12-23-connect-training-controls-and-observation/specs/training-candidates/spec.md)
and the [training feed](../../openspec/changes/archive/2026-12-23-connect-training-controls-and-observation/specs/training-observation/spec.md).
A small form of it runs as
[`configs/test/practice_counters`](../../configs/test/practice_counters), and the
[evidence](../../openspec/changes/archive/2026-12-23-connect-training-controls-and-observation/design.md#what-the-evidence-established) lists what was checked. Its numbers are no new default.

Use one learner and ten worlds with one worker in each. Each worker
practises at a near counter (A) or a far counter (B). Both
already exist in one level. Only the selected counter takes requests.
Start on A. Use the illustrative [ten-sample rule](../architecture/CAC.md#2-the-drift-plan).
Append eligible completions in roster order. Clear the window on a
change. Score candidates separately on each batch with eligible results.
For this example the author explicitly ranks both tasks by the same
completion fraction, retains the earliest tie and skips missing scores.
Such a ranking does not establish equal difficulty.

**[Approved replay rule](../architecture/OPEN_QUESTIONS.md#changing-lessons).**
The author specifies eligibility in VFS and declares what happens to
priorities and scaling history. In this fixed-reward example, retain
compatible authorised examples from A and B with their original task,
payment and draws. Keep priorities and the running scale across both
changes. Clearing the progress window leaves this replay policy intact.
Recheck sampling permission and required context at use. As a second
authored case, restrict eligibility to the current task. A retained A
sample cannot teach B under that rule even when its shape still fits.

| Point in this run | What the learner and operator can establish |
| --- | --- |
| A spectator follows world 1 | Show the entry view, mask, scores, choice and resolved payment. Identify the acting model. The step is visible before acceptance. Its payment is provisional. |
| Shutdown discards the open batch | The discarded tick supplies no candidate, progress sample or retained payment. A retry at the same logical tick has a different attempt identity. A disconnected spectator can reconcile the range on return. |
| Ten eligible samples on A, eight successes | Assume this batch has the best score so far and periodic publication is not due. Select the parameters captured at this boundary for the work on A. Record B as next. Capture does not imply that these parameters performed every earlier action. |
| An accepted cut on B supplies no eligible samples | Hold on B with an empty window. Preserve A's candidate. A later verified save can resume B even though the best score came from A. |
| Ten more eligible samples on B, three successes | Retreat once to A. Keep the earlier candidate. A repeated acknowledgement must leave both decisions unchanged. |
| Restore the higher-stage save and repeat the last batch | With the same cut history, inputs and interventions, recover the same task, sampled experience, update, draws and retreat. A viewer reconnecting after rewind sees only one retained history. |

**Interrupt publication separately.** Start with a safe save before
promotion. Accept the improvement, then lose the process before publishing
its continuation. On restart, admit the verified save first. Reconcile
the selection record, training evidence and any provisional viewing
range to that save. An orphaned capture has no standing in the restored
history. A display outage alone leaves accepted training
intact. A later lower score must never evict the latest safe continuation.

Use the learner's accepted evidence once. A single boundary can produce
both a candidate for the completed task and a different next task.
If only periodic saves are eligible in another experiment, an intervening
peak cannot win. Distinguish such a rule from a failure to capture an
eligible candidate. A recording offered later as teaching material is
a separate, authorised intervention.

### A reward change without an episode ending

**Decision 6.** Keep [q55’s completed batch episodes](../architecture/CAC.md#scheduled-reward-changes)
for episodic runs. A continuing world can advance a scheduled reward
change over a declared number of ticks or events. **The author defines
what counts as an event through VFS.** The event can come from the
simulation itself, even when the experiment reads no recording.

Suppose the cost of alert fatigue rises gradually as the learner gains
experience. What experience counts? In the [same four transactions](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#which-events-count),
both policies handle two amounts of at least 50. Count only those that
prompted an alert and one policy advances twice, the other once. The
second rule lets the policy influence how quickly its own costs rise.

- Name the [VFS condition](variables.md#one-event-with-several-readers),
  when to read it and whose events count toward which schedule. For
  example, count each completed shift by this worker. Two workers
  finishing together could advance a shared count twice. A rule that
  counts ticks with any completion would advance it once.
- Count every match or just the onset. Specify whether readiness
  already present at reset counts on the first transition. Reuse the
  chosen occurrence for payment and reporting without counting it again.
- For a linear increase from 1 to 2 over 10,000 qualifying events,
  the weight is 1.5 after 5,000. Save and restore that count and weight.
  An interrupted turn, a report, a validation trial or a replay sample
  contributes no new training event. Report the count alongside ticks
  so operators can explain why two policies reached different weights.

Keep the named curriculum stage, fixed terms, per-term replay and
independent progress measure. Warn when changing a shaping weight
removes its guarantee. To rescore, retain eligibility, quoted values,
realised draws and novelty from the transition. Apply the new weights,
rebuild the component sums and combined total in order, then reapply
[delivery](worlds.md#1-define-reward-in-bac-with-vfs) to those totals.
Keep the original payment for reports. A [weight on a learning
objective](brains.md#changing-the-balance-during-training) can
already vary per example under the design. It changes the strength of
a lesson and leaves the payment alone.

## Hand the model to a developer

A studio can [copy a trained network and update it inside Hamlet](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#the-same-weights-with-a-different-input).
To move from a miniature to a full game, the studio needs the actual
observation meanings, normalisation, masks, timing, memory rules and
action interface. Include [authored sensors and direct controls](../architecture/EXPORT.md#authored-sensors-and-direct-controls)
when present. Report every change that affects interpretation.
A smaller prototype can still teach reusable features when action
heads need to change.

The original studio requirement named normalisation and cadence
(`a800da6a:internal/docs/product/decisions/0119-the-exit-door-is-load-bearing-train-here-deploy-there.md:15–35`).
The [developer owns the plugin](../architecture/EXPORT.md#scope).
Hamlet owes the developer a trainable model, its contract and a guide.
The [approved first profile](../architecture/EXPORT.md#which-combinations-can-travel)
uses a stateless token-set encoder, a finite menu, a Q head and one-step
vanilla DQN. Trace the authored VFS inputs, legal mask, reward and
ending through one new transition in the game. Check the successor
choices and target, then show that the new experience changes an
inherited parameter while the source publication stays intact.
Refuse incompatible action meanings or rewards under the
[transfer checks](../architecture/BAC.md#210-transfer)
before installation. Exact restoration of a Hamlet run inside the game
remains a separate question.
