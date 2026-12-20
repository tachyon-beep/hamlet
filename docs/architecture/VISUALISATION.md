# Visualisation

**21 December 2026.** Current behaviour below refers to `2ce7dbc0e27`.
The [recovery decisions](OPEN_QUESTIONS.md#recovery-decisions) include
[six commitments for visualisation](../../openspec/recovery/visualisation-review.md#decisions-from-this-review).
[Recovery scope](../../openspec/recovery/recovery-scope.md#training-observation-and-handoff)
separates what must work before exit from the longer design.

Suppose a worker waits beside a job. Was the job visible? Was it open?
Could the worker afford the deposit? Did the policy prefer waiting?
Answering those questions takes the **decision at entry**, the **result
after resolution** and the **source of the evidence**. Looking at the
worker's balance after the turn can give the wrong answer to all three
questions about eligibility.

## 1. Know which run you are watching

[Decision 1](../../openspec/recovery/visualisation-review.md#follow-a-world-while-it-trains)
requires following a selected participant in real training. Each source
below answers a different question.

| Source | What the evidence establishes | Current support |
| --- | --- | --- |
| Training feed | What the learner actually tried in a named world, with exploration, policy version and updates | **Required before recovery exit.** Training produces metrics and optional recordings. A selectable stream of completed training ticks is missing. |
| Checkpoint play | How an identified policy behaves in another simulation under the selected viewer settings | **Built.** The server projects the training roster into a separate process in the unified launch. The display follows its first lane. |
| Recording | What happened in a particular run, world and episode, within the detail captured | **Built in part.** Periodic recordings of one selected lane are indexed by the run. They need the run for interactive playback. |
| Validation and final evaluation | How a named candidate scored under a declared protocol and measure | **Built in part.** The [evaluator](RUNTIME.md#10-evaluation-and-serving) reports held-out results. Separate validation trials to choose candidates come later. |

The [live server](../../src/townlet/demo/live_inference.py) checks for
a checkpoint on startup. A viewer can refresh manually or enable
automatic checks between episodes. With fresh curiosity it can also play
before any save exists. A checkpoint progress bar reports training work
at a publication. It says nothing about whether the actions on screen
trained that model. Distinguish fresh, pending, failed and installed
models, show the selected version and identify switches. Keep a result
inspectable with its original model.

**Before exit**, capture completed training work without changing decisions,
random streams or update order. Bound the work queued for display and
report lag, dropped intervals and the retained range. A pause holds the
spectator's view while learning continues. A gap in a promised recording
or lesson must remain explicit and preclude uses requiring the lost detail.
[Continuing worlds](../../openspec/recovery/execution-review.md#learn-without-resetting-the-world)
extend the same contract beyond episode boundaries.

### What survives a retry?

In the [proposed training feed](../../openspec/changes/connect-training-controls-and-observation/specs/training-observation/spec.md)
a spectator can see a payment before the learner accepts the batch.
Show how far the run has reached at each boundary.

| Boundary | What the spectator can count |
| --- | --- |
| Observed | A completed step can be shown provisionally. Abandoning the open batch withdraws that attempt. |
| Accepted | The learner counts the accepted batch once. Disconnecting a spectator leaves this work intact. |
| Retained on save | A verified continuation establishes what survives restart. Restore or rewind withdraws later attempts, including accepted work beyond the restored frontier. |

Identify the logical decision by run, level, world, episode or
continuing sequence, participant lifetime and entry tick. Distinguish
each attempt at it, including after rewind. Keep this distinction out
of the simulation’s draw keys. Publish the authoritative range and
affected attempts so paused or returning viewers can remove discarded
payments and count a retry once. Mark any missing history. See
[one decision through recovery](../../openspec/recovery/execution-review.md#one-decision-through-recovery).

## 2. Follow one decision

Use the same [sequence of facts](../../openspec/recovery/visualisation-review.md#follow-one-choice)
in the viewer, recording and report. Labels may change. The underlying
decision must remain identifiable.

| Question | Producer and meaning | Evidence at this revision |
| --- | --- | --- |
| Who acted and when? | [Runtime](RUNTIME.md#5-one-tick-end-to-end) identifies the source, run, level, world, episode sequence, participant, decision tick and resulting tick. With several controllers retain the brain copy, policy version and memory owner at decision time. | The event record names world, actor and both ticks. A lane index is meaningful only with its roster. The live step counter starts at one and the replay index at zero. |
| What could it know? | [VFS](VFS.md) publishes the permitted entry observation. Keep absence, delay, masking and transforms. [Strata](STRATA.md#7-the-observation-seam) supplies spatial relations. | The recording holds position and stored agent scalars after stepping. These cannot reconstruct every entry token or its visibility. |
| What could it do? | [UAC](UAC.md) supplies the compiled vocabulary, enabled choices and entry legality. [BAC](BAC.md) supplies action values and the selection rule. | Both streams carry entry and successor masks separately. Use the entry mask with the recorded scores, action and decision clock. The successor mask belongs to the next choice. |
| What happened? | Preserve attempted action, resolved target, progress, interruption, completion and resulting state. Later filters, arbitration and simultaneous claims need their own evidence. | Interaction and event facts identify the actual subject. An attempted interaction can resolve to nothing. |
| What did it receive? | The [reward ledger](../config-schemas/drive.md) separates ordinary reward, novelty, shaping, delivery adjustment and rounding. Learner target transforms occur later. | The viewer carries term inputs and delivered totals. Live play can also select a component as its metric. Replay selects the recorded total. The [measure](../config-schemas/measures.md) has its own perspective, eligible count and exclusions. |
| Did it learn from this? | The learner owns sampling and update records. Future teaching links identify the example, student, component, objective and freeze state. | A recorded action establishes a choice. A learner may never sample that example. |

### A worked transition

In the [seven-turn Schoolyard check](../../openspec/recovery/repairs-4-to-6.md#what-happened-in-the-two-experiments),
Job and Bed share a square. On decision tick 6 the worker completes Job.
The balance becomes 23, the successor matches `shift_end` and a delivery
cap holds payment to 2 despite a novelty bonus. The run reports seven ticks
and zero savers. A map marker, successful interaction, payment, stop and
measure each describe a separate fact. These are results of that fixture.

### What the viewer still gets wrong

The [episode summary](../../frontend/src/components/EpisodeSummaries.vue)
now shows the declared stop or closure reason, the delivered reward,
events, measure perspective and inclusion counts. This fixes part of
the [older viewer diagnosis](../../openspec/recovery/visualisation-gap-analysis.md#what-ended-the-shift).
The decision display and exported video still have gaps.

The [viewer exit checks](../../openspec/recovery/recovery-exit.md#8-let-a-spectator-see-what-happened)
include the following cases. The two component checks below used Vue Test
Utils and jsdom with synthetic inputs at the revision above.

* **Scores.** With two legal actions and ε = 0, both `[0, 0.000001]` and
  `[-50, 100]` rendered as 0% and 100% with “100% Very confident”.
  [AgentBehaviorPanel](../../frontend/src/components/AgentBehaviorPanel.vue)
  rescales legal Q-values by their range and multiplies the gap by
  `1 − ε`. With exactly two distinct legal scores, the gap spans
  the range. More choices can change that ratio. Show the signed
  values, chosen action, legality and exploration rate separately.
  Label [normalised full-vocabulary Q softmax entropy](RUNTIME.md#9-telemetry-metrics-and-recording)
  as a score statistic. It ignores masks and exploration. Neither
  measure establishes confidence or action probabilities.
* **Actions and targets.** Four consecutive WAIT decisions produced four
  trail icons and one entry in [AspatialView](../../frontend/src/components/AspatialView.vue).
  That log watches changes of action ID and labels every listed target
  “Ready”. [App.vue](../../frontend/src/App.vue) tries to infer the
  target from grid coordinates even on a mapless level. Count decisions
  by their identity, show entry availability for each offer and read
  the resolved subject from the interaction record. An open offer can
  fail its requirements and a later one succeed. Explain the fallback
  only where evidence and access permit. List all deployed targets, including
  ones with zero visits. Distinguish occupying a place, arriving, trying
  to use it and completing a transaction.
* **Completions.** The [training log](../../src/townlet/demo/runner.py)
  divides interaction ticks by duration. Two interrupted two-tick attempts
  at a three-tick job would count as one completion. [Live activity](../../src/townlet/demo/live_inference.py#L973)
  counts interaction ticks. The [proposed reporting repair](../../openspec/changes/correct-vfs-lifecycle-outcomes/specs/interaction-reporting/spec.md)
  counts four ticks, two interruptions and zero completions. Use
  committed outcomes for the resolved offer in the selected world.
* **Alerts.** The browser suppresses repeated alerts for the same meter
  for five seconds of wall time. Keep notifications, threshold crossings
  and qualifying simulation ticks distinct. Changing playback speed or
  clearing the log must preserve the underlying counts and current values.
* **Presentation.** The [video renderer](../../src/townlet/recording/video_renderer.py)
  still assigns colours by names such as Bed and Job. Use declared
  presentation or a neutral style. A name alone supplies no meaning.
* **Explanations.** Restore possible dependencies from compiled declarations.
  A rule that could write a variable differs from a recorded write on this
  tick. A fuller inspector can later show conditions, operands, phase,
  combination and bounds. Label reconstructions and missing evidence.

## 3. One observer contract across transports

**Today** the [compiler](COMPILER.md#9-identity-and-hashes) supplies the selected
level's action names and labels, bar roster and optional
[presentation](../config-schemas/presentation.md). The
[bar roster](../../src/townlet/demo/presentation.py) accepts only stored,
bounded agent scalars. Without a presentation it selects exposed ones.
Use canonical names for identity and declared labels for display.
Editing a label invalidates the source cache while leaving simulation
and resume identity intact.

**Target.** Bind each reading to a named [VFS value](VFS.md#experiment-values)
or recorded fact, its subject, sampling phase and permitted audience.
A worker might see a countdown while an operator sees both schedules.
Use the same bindings in live frames, recordings and video. Preserve
the sample tick on delayed readings. Distinguish a reported zero, an
absent input and a missing sample without disclosing private data.
Authors define what counts as overtime. Presentation chooses how to
draw attention to it, with explicit units, labels and colours. A
variable name alone supplies none of these meanings.

**Clocks and dates.** The current [time bar](../../frontend/src/components/TimeOfDayBar.vue)
derives a day count from the decision tick and `day_length`, then
projects the phase onto 24 hours for colour. The live frame carries
the entry hour when the [current calendar path](RUNTIME.md#5-one-tick-end-to-end)
is active. In the intended design authors compose
[clocks and dates](PRIMITIVES.md#clocks-and-dates) in VFS, optionally
through a library. Display the permitted readings and units they
declare. A periodic value alone implies no day, sunrise or date.
Live inference calls steps divided by the evaluation episode cap
`lifetime_progress`. Label that fraction as progress towards the cap.
Keep authored age and training progress separate.

The [WebSocket protocol](../manual/REPLAY_USAGE.md#state-updates) is
`5.0.0`. [Recording format 10](../../src/townlet/recording/data_structures.py)
is a separate contract. [Live and replay frames](../../src/townlet/demo/live_inference.py)
use the same display shape. The live bar payload selects the bar roster.
Replay currently sends the entire recorded scalar roster, even when a
panel draws fewer fields. An operator record cannot establish which
values reached the actor. Check policy inputs, training-only readings
and spectator access separately. Apply the selected view before
delivery, including effects, labels, ordering and derived totals.
Keep the [selected recording lane](RUNTIME.md#9-telemetry-metrics-and-recording)
distinct from the database’s lane-zero summary and batch totals.

**Playback before exit.** Preserve source, world, participant and tick on
late join and seek. Clear stale history on switches. Each spectator needs
an independent cursor. A single step advances exactly one decision.
Currently the server shares a replay manager and broadcasts frames to
all clients. A live `step` starts a whole episode. Pausing live inference
can let the rest of that episode run without the display delay. Exercise
two viewers while a third joins mid-replay and verify each displayed
identity and position.

**Cost.** [Score copies](../../src/townlet/population/vectorized.py#L2407)
can include every row. The [recorder](../../src/townlet/recording/recorder.py#L332)
can buffer an episode before deciding to keep it. Select eligible
capture rows and intervals before preparing optional display data.
Bound preparation work, bytes per frame, queued frames and retained
history separately. Preserve the numerical inference batch.

Live totals and [replay seeks](../../src/townlet/recording/replay.py)
sum a prefix through the current frame. One seek costs work linear
in that prefix. Watching T frames in order visits
T × (T + 1) / 2 contributions per accumulated channel. A faster path must
match [ledger arithmetic](../../src/townlet/environment/reward_ledger.py)
on random seeks and cancellation as well as forward playback. Include
capture and storage in estimates before enabling richer traces.

**Editing comes later.** The [authoring design](../../openspec/recovery/visualisation-review.md#make-an-edit-and-check-it)
opens an editable copy and shows the primitives behind a template.
Use the [compiler’s diagnostics and inspection](COMPILER.md#compiler-quality)
to trace a reading to its definition, consumers and effective level
settings. Preview changes to observation contracts, compatibility and
cost before launching the copy. Preserve the source experiment and its
recorded evidence.

## 4. Teaching and sharing are separate uses

**[Decision 2 · Human demonstrations](../../openspec/recovery/visualisation-review.md#show-a-student-how-to-do-a-shift)
is later work.** A person acts in a separate session under the selected
role's observations, timing and legal choices. Keep the source of each
request, any intervention, execution, consequences and enough preceding
context for the chosen lesson. Leave machine scores absent. A spectator
cannot take over a training action. Human play against a model stays
deferred. [BAC](BAC.md) and [CAC](CAC.md) govern which compatible student
may learn from which part of the example.

**[Decision 3 · Standalone interactive replay](../../openspec/recovery/visualisation-review.md#share-the-view-you-intended)
is later work.** Choose participants, interval, fields, permitted
transforms and perspective. Include the authorised context, timing,
units, action meanings and source identity so the recipient can inspect
the clip without the original pack, model or database. Apply visibility
at capture time to values, derived statistics, labels and images. Check
the actual file after projection. A video fixes one view. A resumable
save has a different purpose. A shareable clip does not confer teaching
permission. Event-triggered capture with bounded lead-up is a proposal.

## 5. Space, synthetic inputs and sensors

**[Decision 4 · Explore space](../../openspec/recovery/visualisation-review.md#find-the-worker-in-space).**
Today only rank-two grids carry a drawable grid and support video export.
Aspatial worlds use an event and meter dashboard. Other spaces have no
map renderer. The frame builder drops the agent position when `grid`
is null and emits named target coordinates only for ranks two and three.
Check the original recording before reporting a missing coordinate.
Before exit, preserve the complete permitted coordinates for supported
spaces even without a renderer. Keep an aspatial participant mapless.
Later, show lines and planes, movable 3D views and slices. At higher rank
select displayed axes and name the fixed coordinates or aggregation on
the others. A graph layout must preserve authored connections and costs.

**[Decision 5 · Probe a frozen brain](../../openspec/recovery/visualisation-review.md#ask-a-frozen-brain-a-question)
is later work.** Declare the model, variable inputs, fixed context,
memory source, legal set and draws. Validate each synthetic input and
its permissions. Label unreachable combinations. Leave the original
world, model, memory, curiosity, learning and random streams untouched.
A grid of hypothetical answers cannot establish visitation frequency.
Count occupancy and arrivals from actual trajectories, stating whose
activity, over what interval and with what denominator.

**[Decision 6 · Give an agent eyes](../../openspec/recovery/visualisation-review.md#give-an-agent-eyes)
is later work.** A spectator moving a camera must change no policy input.
An authored sensor runs with the browser closed. VFS binds its frame,
orientation, attachment, phase, delay, range, filtering and recipients.
Strata supplies geometry and visibility. BAC consumes permitted structured
readings, images, both or neither. Image inputs require the projection,
resolution, channels, appearance and preprocessing in the compiled
contract, compatibility checks, replay and [external handoff](EXPORT.md#authored-sensors-and-direct-controls).
Check that a worker turning in place changes an attached view while a
fixed camera stays fixed. A report reaching an aspatial recipient gives
that recipient no position.
