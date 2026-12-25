# Visualisation

The training feed, server and viewer described below use viewer
protocol 7.1.0. The [replay guide](../manual/REPLAY_USAGE.md) lists its messages and commands.
The wider design rests on
[six commitments](../design/visualisation.md#decisions-from-this-review).
Parts marked as later work are not built. The [roadmap](../roadmap.md) covers what comes next.

Suppose a worker waits beside a job. Was the job visible? Was it open?
Could the worker afford the deposit? Did the policy prefer waiting?
Answering those questions takes the **decision at entry**, the **result
after resolution** and the **source of the evidence**. Looking at the
worker's balance after the turn can give the wrong answer to all three
questions about eligibility.

## 1. Know which run you are watching

[Decision 1](../design/visualisation.md#follow-a-world-while-it-trains)
requires following a selected participant in real training. Each source
below answers a different question.

| Source | What the evidence establishes | Current support |
| --- | --- | --- |
| Training feed | What the learner actually tried in a named world, with exploration, policy version and updates | **Built.** A launch with `--watch-world` writes the decisions of one named world to a [bounded feed](#the-training-feed). One world is shown at a time. |
| Checkpoint play | How an identified policy behaves in another simulation under the selected viewer settings | **Built.** The unified launch plays saves in a separate process. Each connection chooses its world. Before the first save it plays the fresh policy, as a source of its own. |
| Recording | What happened in a particular run, world and episode, within the detail captured | **Built in part.** Periodic recordings of one selected lane are indexed by the run. They need the run for interactive playback. They hold no entry observation, refused offers or acting model version, and playback says so. |
| Validation and final evaluation | How a named candidate scored under a declared protocol and measure | **Built in part.** The [evaluator](RUNTIME.md#10-evaluation-and-serving) reports held-out results. Separate validation trials to choose candidates come later. |

The [live server](../../src/townlet/demo/live_inference.py) checks for
a checkpoint on startup. A viewer can refresh manually or enable
automatic checks between episodes. With fresh curiosity it can also play
before any save exists. A newer save is a new source, so results stay
with the model that produced them. A checkpoint progress bar reports training work
at a publication. It says nothing about whether the actions on screen
trained that model.

A save is checked before it replaces the policy on screen. It can be damaged,
still arriving, in another format or from another experiment. The viewer then
says which save cannot be served and why, and goes on with the policy and the
episode it has. It says so once for each such save, and leaves the message up
until a newer save loads. It reads that file again only when the file changes.
A file still being copied therefore loads when it is complete. A viewer that is
only starting has nothing to go on with, so it reports the fault and stops. An
error in the engine itself still stops the command or the policy play.
A save on its way is not shown yet.

### The training feed

The [feed](../../src/townlet/demo/training_feed.py) is one file beside the
metrics database, of a fixed size chosen at launch. The trainer copies each
decision of the followed world off the device once, after the step, and the newest
decisions replace the oldest. It never waits for a reader or learns that
one exists. A failure to write is logged and counted, and training goes on.
Learner inputs, draws, updates and saves are bitwise the same without a
feed, with one, and with a stalled or killed reader.

The viewer also reads the metrics database, which can matter to the trainer once, when
it closes. If a process is stopped in the middle of a read then, the trainer waits
up to five seconds for each database, logs a warning and leaves the write-ahead log beside the file.
The run keeps its status and results. The next launch and the readers of
a stopped run use the log. A reader that needs a closed database refuses it and gives the
command that closes it.

A decision that was overwritten or could not be recorded is a **gap**, and
the server reports it with its cursors. It never fills one in. A pause holds the
spectator's view while learning continues. A gap in a promised recording
or lesson must remain explicit and preclude uses requiring the lost detail.

An operator can ask for another world. The trainer changes at its next
batch, and followers receive a new source. The request is refused while
another connection on the same server follows the current world. If the
new feed cannot be opened, the trainer logs that and stays with the present world.

**How a source ends.** The trainer holds a lock on the feed file for as long as
it lives. Readers only test it.

| `source.ended` | Meaning |
| --- | --- |
| `complete` | The trainer closed the feed. |
| `unrecorded` | The trainer goes on, but could no longer write its decisions. It still tells what becomes of those already shown. |
| `unknown` | The lock is free and the feed was never closed, so the trainer was killed or crashed. The open attempt keeps its last standing, because only the next launch settles what became of it. |

A change of world or a new launch can leave an attempt unsettled in the old
feed. The server then looks it up in the run database after the next save or launch
and sends its standing to those who were shown it.

[Continuing worlds](../design/execution-and-training.md#learn-without-resetting-the-world)
extend the same contract beyond episode boundaries.

### What survives a retry?

A spectator can see a payment before the learner accepts the batch.
Each decision therefore states how far its attempt has got. The contract is in
[training observation](../../openspec/specs/training-observation/spec.md).

| Boundary | What the spectator can count |
| --- | --- |
| `observed` | A completed step is shown provisionally. Abandoning the open batch withdraws that attempt. |
| `accepted` | The learner counts the accepted batch once. Disconnecting a spectator leaves this work intact. |
| `retained` | A published save holds the attempt, so it survives a restart. A rewind below it withdraws it again. |
| `withdrawn` | Nothing. A shutdown, a failure, a crash or a rewind discarded the attempt, including accepted work that no save held. |

A logical decision is named by run, level, world, world episode, actor and
entry tick. Every try at a batch also has a random attempt ID, which takes no
part in the simulation's draw keys. The [run database](../../src/townlet/demo/attempts.py)
keeps each attempt's standing and why it was withdrawn. A repeated
acknowledgement changes nothing. When a batch is played again its decisions keep
their names and have another attempt, so a spectator who returns later can still
tell the two apart. Every change of standing names the world episode and, for the
operator, why an attempt was withdrawn. A connection that joins training is told of the last 20
withdrawn attempts, and a gap without cursors says if there were more. `totals` places the episode's delivered payment under one
standing at a time and leaves withdrawn payment out. See
[one decision through a restart](../design/execution-and-training.md#one-decision-through-a-restart).

## 2. Follow one decision

Use the same [sequence of facts](../design/visualisation.md#follow-one-choice)
in the viewer, recording and report. Labels may change. The underlying
decision must remain identifiable.

| Question | Producer and meaning | Evidence today |
| --- | --- | --- |
| Who acted and when? | [Runtime](RUNTIME.md#5-one-tick-end-to-end) identifies the source, run, level, world, episode sequence, participant, decision tick and resulting tick. With several controllers retain the brain copy, policy version and memory owner at decision time. | The event record names world, actor and both ticks. A lane index is meaningful only with its roster. Every frame names its decision, and its cursor within the source starts at zero. |
| What could it know? | [VFS](VFS.md) publishes the permitted entry observation. Keep absence, delay, masking and transforms. [Strata](STRATA.md#7-the-observation-seam) supplies spatial relations. | Training and policy play send the entry observation, position, scores, exploration rate and acting model version, apart from the successor readings. A recording holds where the episode began, and the position and stored agent scalars after each step. That gives every entry position but cannot reconstruct the entry tokens. |
| What could it do? | [UAC](UAC.md) supplies the compiled vocabulary, enabled choices and entry legality. [BAC](BAC.md) supplies action values and the selection rule. | Both streams carry entry and successor masks separately. Use the entry mask with the recorded scores, action and decision clock. The successor mask belongs to the next choice. |
| What happened? | Preserve attempted action, resolved target, progress, interruption, completion and resulting state. Later filters, arbitration and simultaneous claims need their own evidence. | Interaction and event facts identify the actual subject. An attempted interaction can resolve to nothing. Training and policy play also name the offers that refused first and, for the operator, why. |
| What did it receive? | The [reward ledger](../config-schemas/drive.md) separates ordinary reward, novelty, shaping, delivery adjustment and rounding. Learner target transforms occur later. | The viewer carries term inputs and delivered totals. Live play can also select a component as its metric. Replay selects the recorded total. The [measure](../config-schemas/measures.md) has its own perspective, eligible count and exclusions. |
| Did it learn from this? | The learner owns sampling and update records. Future teaching links identify the example, student, component, objective and freeze state. | A recorded action establishes a choice. A learner may never sample that example. |

### A worked transition

In the [seven-turn Schoolyard check](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/repairs-4-to-6.md#what-happened-in-the-two-experiments),
Job and Bed share a square. On decision tick 6 the worker completes Job.
The balance becomes 23, the successor matches `shift_end` and a delivery
cap holds payment to 2 despite a novelty bonus. The run reports seven ticks
and zero savers. A map marker, successful interaction, payment, stop and
measure each describe a separate fact. These are results of that fixture.

### What the viewer shows

Component tests with synthetic protocol messages cover these rules. The
[viewer guide](../../frontend/README.md#read-a-decision) explains the screen.

* **Scores.** The [decision panel](../../frontend/src/components/AgentBehaviorPanel.vue)
  shows signed Q-values, entry legality, the chosen action and the exploration
  rate separately. It derives no confidence and names no favourite. Label
  [normalised full-vocabulary Q softmax entropy](RUNTIME.md#9-telemetry-metrics-and-recording)
  as a score statistic wherever it appears. It ignores masks and exploration.
* **Decisions.** The [history](../../frontend/src/stores/history.js) keeps one
  record for each attempt at a decision. Four WAIT decisions in a row are four
  entries at every playback speed. A seek that delivers a decision again adds
  nothing. A withdrawn attempt stays, marked, and leaves the totals.
* **Targets.** The target is the recorded resolved subject. Offers that were
  open and refused are listed before it, with their reason or a statement that
  it is withheld.
* **Offers.** The [offers table](../../frontend/src/components/OfferTable.vue)
  lists every deployed offer, including those never visited, with its availability
  at entry. Occupied ticks, arrivals, interaction ticks, interruptions and
  completions are separate columns. Two interrupted two-tick attempts at a
  three-tick job read as four, two and zero. A recording is counted by the same code as
  live decisions, from its recorded start and positions.
* **Alerts.** Each decision with a meter past a declared threshold is one entry
  for that meter. Wall-clock time suppresses nothing. Clearing the log changes no
  reading or count.
* **Sources.** A change of source clears every history. Messages still arriving
  from the source that was left are ignored.
* **Discarded work.** The source panel names each episode that training discarded, with
  the reason where the view has one, and says whether the page has seen it played again.
  This includes work discarded before the page connected, which leaves the current totals
  alone. The list stays until the source changes.
* **Withheld readings.** Null means that a view withholds a reading and an empty list
  means that there is none. The panels, the map and its label say "not supplied" for the
  first and give no count.
* **Endings.** An ended source is called complete, says that the trainer stopped
  without saying how its work ended, or says that training goes on unrecorded. None
  changes the standing of a decision. If the server then closes with code 1001 or 1012,
  the page keeps the last evidence, removes its controls and does not reconnect. Unless
  the source was complete, it says that there may be decisions it never showed. Any other
  close is retried ten times and then reported.
* **Stages.** An operator sees the name of the practice stage each decision was collected
  in, on the decision and in the log. Levels without practice show none. A participant's page never mentions a stage.
* **Colours.** The viewer and the [video renderer](../../src/townlet/recording/video_renderer.py)
  take an affordance's colour from the declared
  [presentation](../config-schemas/presentation.md) or draw a neutral marker. An
  offer named Bed or Job gets no colour from its name.
* **Explanations.** [Possible writers](../../src/townlet/universe/inspection.py)
  come from compiled declarations, with the variables that each reads. The viewer calls
  them possible causes that were not observed. A fuller inspector can later show conditions, operands, phase,
  combination and bounds. Label reconstructions and missing evidence.
* **Positions.** The protocol carries the actor's entry and successor positions
  and every offer's position at any rank. Where no map shows the actor, the
  decision panel gives the entry position as numbers or says none was reported.
* **Totals and playback.** The payment totals, pause state and speed are the
  server's. The page keeps no count or guess of its own.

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
The protocol calls steps divided by the evaluation episode cap
`lifetime_progress`. The viewer labels it progress to the step cap.
Keep authored age and training progress separate.

The [WebSocket protocol](../../frontend/src/stores/protocol.js) is
`7.1.0`. [Recording format 11](../../src/townlet/recording/data_structures.py)
is a separate contract. Training, policy play and recordings are described by
[one frame builder](../../src/townlet/demo/viewer_frames.py). Null marks a reading
that the source does not hold. Playback of a recording sends its entire recorded
scalar roster to the operator, even when a panel draws fewer fields. An operator
record cannot establish which values reached the actor. Keep the
[selected recording lane](RUNTIME.md#9-telemetry-metrics-and-recording)
distinct from the database’s lane-zero summary and batch totals.

**Who is watching** is chosen when the server starts, and no command widens it.

| View | What leaves the server |
| --- | --- |
| `operator` | Everything, including hidden variables, effects, reward terms, scores, reasons for refusals and the [declared possible writers](../../src/townlet/universe/inspection.py) of each variable. |
| `participant` | What the agent itself may know in the one watched world: its entry inputs, legal actions, choice, payment and public results. Every object is rebuilt from named fields, so a new field stays withheld until someone allows it. `source.withheld` says that something is missing, without naming it. An observation row about something unseen carries its slot's number. Where a whole list is withheld, such as the walls and offers under partial vision, it is null. An empty list says that there are none. Recordings can be filtered only by what their rows show. |

**Playback.** [Each connection](../../src/townlet/demo/viewer_sessions.py) has its own
source, cursor, speed and pause, and one task that sends to it. A client that stops
reading holds up only itself. `follow` changes the source, `pause`, `resume`, `step`,
`seek` and `speed` move within it. Following the present source again moves nothing.
When the server itself changes the source, for example after a change of world, the
connection starts at the new one's first decision. Whatever it will not receive is a gap. A step is exactly one decision in every kind of source.
Policy play takes a decision only when somebody asks for one that has not been shown,
and everyone who follows the same world shares it. `refresh_checkpoint` and
`toggle_auto_checkpoint` concern the whole server. `list_recordings` answers only the
connection that asks. A command that
cannot be carried out is answered with a reason.

When training completes, each connection is told what is already known, with the
remaining training decisions unless it is paused, and is then closed with code 1001.
This takes two seconds at most. A client that does not read is not waited for longer.

**Known limits.**

- Policy play and checkpoint loading run on the server's event loop. A slow decision
  or load briefly delays other connections. It cannot delay the trainer.
- All training spectators of a launch share the one followed world.
- Ctrl+C stops the viewer before the trainer has withdrawn its open batch, so
  spectators do not see that change. The run database records it.
- The lock behind `source.ended` needs a file system that supports `flock`.

**Cost.** [Score copies](../../src/townlet/population/vectorized.py)
can include every row. The [recorder](../../src/townlet/recording/recorder.py)
can buffer an episode before deciding to keep it. The feed copies one
world's readings per tick and logs its total capture time when it closes.
Select eligible capture rows and intervals before preparing optional display data.
Bound preparation work, bytes per frame, queued frames and retained
history separately. Preserve the numerical inference batch.

Live totals grow by one decision at a time. Opening a recording adds up its
decisions [once, in order](../../src/townlet/demo/viewer_sessions.py), and a seek
reads the total stored for its frame. `RunningTotal` in the
[ledger](../../src/townlet/environment/reward_ledger.py) equals a fresh sum
over the same decisions to the bit, on random seeks and cancellation as well as
forward playback. Include
capture and storage in estimates before enabling richer traces.

**Editing comes later.** The [authoring design](../design/visualisation.md#make-an-edit-and-check-it)
opens an editable copy and shows the primitives behind a template.
Use the [compiler’s diagnostics and inspection](COMPILER.md#compiler-quality)
to trace a reading to its definition, consumers and effective level
settings. Preview changes to observation contracts, compatibility and
cost before launching the copy. Preserve the source experiment and its
recorded evidence.

## 4. Teaching and sharing are separate uses

**[Decision 2 · Human demonstrations](../design/visualisation.md#show-a-student-how-to-do-a-shift)
is later work.** A person acts in a separate session under the selected
role's observations, timing and legal choices. Keep the source of each
request, any intervention, execution, consequences and enough preceding
context for the chosen lesson. Leave machine scores absent. A spectator
cannot take over a training action. Human play against a model stays
deferred. [BAC](BAC.md) and [CAC](CAC.md) govern which compatible student
may learn from which part of the example.

**[Decision 3 · Standalone interactive replay](../design/visualisation.md#share-the-view-you-intended)
is later work.** Choose participants, interval, fields, permitted
transforms and perspective. Include the authorised context, timing,
units, action meanings and source identity so the recipient can inspect
the clip without the original pack, model or database. Apply visibility
at capture time to values, derived statistics, labels and images. Check
the actual file after projection. A video fixes one view. A resumable
save has a different purpose. A shareable clip does not confer teaching
permission. Event-triggered capture with bounded lead-up is a proposal.

## 5. Space, synthetic inputs and sensors

**[Decision 4 · Explore space](../design/visualisation.md#find-the-worker-in-space).**
Today only rank-two grids carry a drawable grid and support video export.
Aspatial worlds use an event and meter dashboard. Other spaces have no
map renderer. Every decision still carries the agent's full position and each
offer's coordinates where a renderer is missing. A 4D pack sends its
position with `grid` set to null, and the viewer lists the numbers.
An aspatial participant has no position.
Later, show lines and planes, movable 3D views and slices. At higher rank
select displayed axes and name the fixed coordinates or aggregation on
the others. A graph layout must preserve authored connections and costs.

**[Decision 5 · Probe a frozen brain](../design/visualisation.md#ask-a-frozen-brain-a-question)
is later work.** Declare the model, variable inputs, fixed context,
memory source, legal set and draws. Validate each synthetic input and
its permissions. Label unreachable combinations. Leave the original
world, model, memory, curiosity, learning and random streams untouched.
A grid of hypothetical answers cannot establish visitation frequency.
Count occupancy and arrivals from actual trajectories, stating whose
activity, over what interval and with what denominator.

**[Decision 6 · Give an agent eyes](../design/visualisation.md#give-an-agent-eyes)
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
