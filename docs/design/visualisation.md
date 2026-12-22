# Designing the viewer

[Capability map](capability-map.md#observation-and-comparison) · [Viewer architecture](../architecture/VISUALISATION.md)

This page covers what a person can watch, inspect, share and ask of an
experiment. The [decisions](#decisions-from-this-review) say what is built.

**The worker walks past five new burger stores.** Stop on the last
turn before the nearest store closes. Can you see what the worker
saw, whether it could buy anything and which choice the brain made?
Turn the worker around. Now turn your own camera. Only one of those
changes should be able to change the worker’s next observation.

A player should be able to answer the first question by inspecting
one turn. A studio needs the same information to reproduce the input
in a game. A researcher needs to know which runs, policies and
observations support any broader claim about learning.

<a id="decisions-from-this-review"></a>

## Decisions

| John’s decision | What the author can do | Map |
| --- | --- | --- |
| [1 · Follow real training](#follow-a-world-while-it-trains) | Watch completed ticks of a selected training world, including a world that never resets. Keep checkpoint play and replay available. | OB1, EX7 |
| [2 · Record a human demonstration separately](#show-a-student-how-to-do-a-shift) | People operate experiments and watch agents. Collect human examples in a separate recorder. General play against a model stays deferred. | EX9, BR8, BR16 |
| [3 · Share an interactive replay](#share-the-view-you-intended) | Send a standalone recording containing only the selected, authorised information. Inspect it without the original run, pack or model. | OB7, AG3 |
| [4 · Explore space](#find-the-worker-in-space) | Use both a movable 3D camera and slices. Select axes and inspect hidden dimensions in larger spaces. | OB8, WO1 |
| [5 · Test a frozen brain](#ask-a-frozen-brain-a-question) | Vary authored inputs in isolation and distinguish the answers from actual experiences. | OB9, BR1 |
| [6 · Give an agent eyes](#give-an-agent-eyes) | Compose a sensor from VFS declarations, attach it to a face or another viewpoint and publish structured readings, images or both. | AG6, AG3, BR13, TR3 |

These are design commitments. The examples and checks below apply them
alongside earlier rulings. They set no release deadline.

**Built today:** a [feed of one training world](../architecture/VISUALISATION.md#the-training-feed),
checkpoint play, playback of recordings, the permitted entry view and
hints about what could change a reading. **Not built:** a world that never
resets, the demonstration recorder, standalone replay, 3D views and slices,
questions to a frozen brain and camera sensors. The editor and
event-triggered recording are later work. The
[viewer design](../architecture/VISUALISATION.md) applies VFS readings and
compiler diagnostics to these decisions.

## Follow a world while it trains

**Decision 1.** Choose a world and a participant. A bank learner has
just handled transaction 62. Stop watching, let it process 30 more,
then return. The next screen should say how far behind you are. You
can catch up within retained history or jump to the latest completed
tick. A gap in coverage should stay visible.

| What I opened | What I am looking at | What a pause means |
| --- | --- | --- |
| Training feed | Completed work in a named training world, including exploration, the policy version used and any update due | Hold my display. Learning can continue. |
| Checkpoint play | New decisions in a separate simulation using an identified model and selection settings | Hold this demonstration. Show when a newer save exists and identify any switch. |
| Recording | Captured facts from a particular run, world and interval | Stay on this frame. Step or seek within the recorded detail. |
| Validation or final evaluation | A named trial, checkpoint, measure and protocol | Inspect the trial without advancing the training schedule. Keep [practice and final evidence](execution-and-training.md#choose-which-save-to-test) separate. |

Make it possible to stay with the exact checkpoint behind a result.
Show a fresh model, declared baseline, pending load, failed load or
older save accurately. Pending and failed loads are not shown yet.
A display of training progress beside checkpoint
play does not establish that these actions trained the learner.

**Cost and control.** Offer the real feed explicitly. The built feed has
a fixed size and never waits for a reader. Bound the work
queued for watching, disclose omissions and preserve the trainer’s
random streams and update order. A slow browser must never set the
pace of training. A promised recording or a lesson has a different
obligation. Report incomplete capture and refuse any use that needs
missing data. [Warn before running](authoring-from-primitives.md#warnings-before-a-run)
about expected processing, device transfers, storage and actual limits.

Each spectator [pauses and seeks independently](../architecture/VISUALISATION.md#3-one-observer-contract-across-transports).
Identify any shared presentation to everyone following it. In the design
an operator can separately pause training,
[save a tick](execution-and-training.md#save-the-turn-you-just-finished) or
change a declared lesson. Record interventions as such.

### Three spectators and a retry

Follow [one decision through a restart](execution-and-training.md#one-decision-through-a-restart)
in the [training feed](../../openspec/specs/training-observation/spec.md).
Select the second lane by its world identity. The first spectator
pauses on a completed decision with a provisional payment. The second
follows live. A third joins late. Check the displayed world, actor,
attempt and tick on each screen. Stepping the first viewer advances
one decision within that history. A slow client that exceeds the
buffer sees the missing interval.

1. Discard the open batch and retry. When the paused spectator returns,
   identify the withdrawn payment and the replacement attempt at the
   same logical decision. Repeated notifications leave totals unchanged.
2. In a separate run, accept the batch and disconnect a viewer before
   a save. Reconnecting to the running learner shows the accepted payment
   once. Losing that connection cannot undo the update.
3. Restart from a verified save preceding the batch. Reconcile each
   cursor and total to the [restored history](../architecture/VISUALISATION.md#what-survives-a-retry).
   Mark gaps where evidence has expired. Replaying a model to fill a
   gap would answer a different question.

Compare the same training work with no spectators. Preserve the
decisions, draws, updates and saves. Measure preparation and transfer
per watched row, queue sizes and seek costs as history grows.

## Follow one choice

**Start from the author’s question.** In [Schoolyard](schoolyard.md#the-job-closes-at-five),
did a worker miss the job because it was closed, hidden or vetoed? Follow
one decision through the same stages in the viewer, recording and report.

| Inspect | Evidence needed for this turn |
| --- | --- |
| Who acted? | Run, world, episode or continuing tick, agent, controlling brain copy, policy version and relevant memory owner. Preserve the identity at the time of the choice. |
| What reached the brain? | Show the permitted input before the decision, including absent, transformed and delayed readings. Separate the spectator’s view, beliefs, forecasts and any training-only information. |
| What could it choose? | Show the legal actions at entry, targets and exclusions, values in their actual units, filters, arbitration, exploration and any authored default. Preserve an empty set and the failure details. |
| What did it do? | Keep proposal, attempted and executed action, target, simultaneous claims and result distinct. A repeated action still occupies another turn. A brain’s [own account](schoolyard.md#why-did-the-worker-wait) is a separate report. |
| What changed? | Follow the writes, state after resolution, contributions to delivered reward and the choices available next. Explain any adjustment to the learner’s target. |
| What did it learn from? | Follow examples to update, student, source, component, effective objective weights and any freeze. Separate a captured action from evidence that a learner sampled it. |

A trace can establish that a worker chose to wait. It may also show
the competing scores. Those alone cannot establish why a neural model
preferred waiting. Keep model confidence, uncertainty, exploration
probability and scores separate. A missing reading stays unavailable.
The [four bank responses](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/visualisation-gap-analysis.md#the-action-that-looked-impossible)
demonstrate how taking a correct reading one step late can reverse the
explanation. The viewer carries the entry and successor masks separately.

**Try a closing shift.** At entry the worker sees one tick left. The
job closes during resolution. Seek back to the decision and check the
same countdown, legal attempt, resolved subject, outcome and next mask.
Use the recorded publication. Rechecking the schedule after the write
can reverse the answer. If pay was agreed earlier, distinguish that
captured rate from a rate read at completion. Report missing evidence.

**Try two offers.** Keep both open at entry. Let the first fail its
requirement and the second complete. Show the resolved subject and
only the permitted reasons. In another lane interrupt the first offer
twice after two ticks of a three-tick job. [Count](../../openspec/specs/interaction-reporting/spec.md)
four ticks of effort, two interruptions and zero completions there.
Compare each recording with the summary for its own world. Keep the
counts unchanged across playback speeds, repeated actions and seeks.

### What changed this value?

Start from a reading such as tiredness. Use the compiled dependencies
to show which declarations **could** change it. For a particular tick,
show which conditions fired, the values they read, their phases, writes,
combination and bounds. Link back to the author’s rule. In a [one-shift
trial](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/visualisation-gap-analysis.md#what-ended-the-shift), seven moves
left tiredness at 0.07. The shift added 0.20 and the tick added 0.01.
The new reading was 0.28. Merely listing Job and Bed cannot explain it.
Today the viewer lists the declared [possible causes](../../frontend/README.md#read-a-decision)
of a change. It does not show which rules fired on a tick.

An older inspector draft sought agreement
between live and saved evidence (`a800da6a:internal/docs/architecture-archive/hld/07-telemetry-ui-surfacing.md:97–109,135–146`).
Keep that property for the same facts under the same permissions.
If the operator omitted detailed writes to save space, disclose that.
Label any later reconstruction with its inputs and assumptions.

### Make an edit and check it

[Q52](../architecture/COMPILER.md#125-the-authoring-format-q52) expects the web
front end to write most declarations. Let a person open an editable
copy, inspect the primitives behind a template, add stores, adjust
visibility, see the cost, fix an invalid rule and run the changed copy.
Keep [the original fixed](compiler.md#what-a-fork-changes).
Compile the same declarations as the command line.
Use the [compiler’s authoring queries](compiler.md#compiler-quality)
for the unsaved copy. Offer names valid for this reader, phase and type.
Show independent errors together with their codes, the offending use,
the supplying definition and any suggested fix. Keep compiler failures,
invalid declarations, advisories and sampled outcomes distinguishable.

Trace a changed constant through its uses. Allow a level override only
for level-scoped products or shared products explicitly specialised by
level. Show any affected layout, identity, transfer eligibility and
recurring cost before launch.

Use [presentation](../config-schemas/presentation.md) to
choose labels, units and visual cues. Changing a warning colour should
leave pay unchanged. Changing the [VFS rule](../architecture/VFS.md#experiment-values)
that defines overtime can affect both pay and the warning. Count
matching turns, threshold crossings and visible notifications
separately. Changing playback speed must leave world
events, [authored measures](worlds.md#a-question-with-no-preferred-answer)
and leaderboard rankings unchanged.

## Show a student how to do a shift

**Decision 2.** The person normally watches, designs or operates the
experiment. An **additional demonstration recorder** lets a person
supply choices in a separate session. A possible future interface for
playing against a model stays deferred. A spectator cannot take a
worker’s turn in the running experiment.

1. Choose the role and starting conditions. See the authorised inputs
   at each decision and use the declared actions, timing and constraints.
   A human can turn to look for the job if the role permits it.
2. Record who supplied each choice, the available information, the
   request, any intervention, the executed action and the consequences.
   Keep enough preceding context for the intended student. Leave
   machine-only facts such as the demonstrator’s Q-values absent.
3. Select the example and its allowed use. One student can imitate
   the human’s request. Another can learn from [the consequences](brains.md#one-teacher-two-learning-objectives).
   Neither has to see more at decision time than its own role permits.
4. Use the [same lesson checks](compiler.md#a-new-lesson-during-training)
   as for a recorded teacher. Preserve the original and record the
   addition to a running curriculum. A new input contract requires
   compilation. A demonstration is evidence of one attempt, with no
   guarantee it was good or represents how a person would react later.

## Share the view you intended

**Decision 3.** A worker walks past the last vacancy. Send a friend
an interactive clip from the worker’s perspective. Let them pause,
scrub, compare turns and inspect what it knew. Retain the rival’s
private reasoning in the operator’s own trace if authorised.

- Choose the source, participants, interval, fields and permitted
  transformations. Apply visibility at the time of each observation.
  A masked signal must stay masked in labels, derived statistics,
  images and any other data the recipient receives.
- Include the required context, units, action meanings, timing, source
  identity and presentation in the standalone replay. Explain gaps and
  exclusions without revealing hidden values. Check the contents the
  recipient actually receives. Hiding a panel leaves its data in the file.
- Export a video when a fixed view suffices. A recording can support
  more inspection. A [compiled experiment](compiler.md#what-the-recipient-gets)
  can produce new outcomes. A save supports continuation. Offering any
  material as a lesson still requires permission and compatible evidence.

**Two views of [one settlement](schoolyard.md#two-requests-for-one-unit).**
If A may see only its own refusal, omit B’s receipt and the private
priority order from A’s live payload and any later shared clip. Check
labels, reason codes, event order and totals for the same disclosure.
An operator may have richer evidence. The recording alone cannot
establish what A knew at entry.

**Catching a surprise.** [Recording today](../../src/townlet/config/run_config.py)
selects a lane and a periodic episode interval. The recommendation is
to add a bounded history. Queue size, compression and file location
remain operational choices.

An earlier recording plan (`a800da6a:internal/docs/archive-2025/plans/archive/2025-11-03-episode-replay-recording-design.md:506–541`)
wanted to preserve the lead-up to a change. Apply the general VFS
event rule. An author might ask for ten turns before two workers claim
the last shift and five after. Allow a declared amount of recent history
to be retained for this purpose. Show the cost even if the event never
fires. Include the trigger, actual interval and any unavailable lead-up.
Check whether the choice of interval itself reveals a private event
before sharing the clip.

Periodic samples, selected turns and a recording of a whole episode
serve different questions. Continuing worlds need no artificial ending.

## Find the worker in space

**Decision 4.** A worker and a job have the same first two coordinates.
From above they overlap. Select the worker’s floor, then orbit the scene.
The job is upstairs. A burst might cross the floor below it without
reaching it. Show the path, crossing events and stop, respecting
[the timing of decisions](space.md#passing-the-job).

| World | What to preserve |
| --- | --- |
| Aspatial | Use an event timeline, values, relations and actions. Never give the bank agent a fictional location. |
| One or two axes | Show position on a line or plane, continuous or discrete movement, bounds, wrap, obstacles and range. Separate a nearby target from an eligible one. |
| Three axes | Offer a rotatable 3D camera and selectable slices. Let a person inspect occluded objects within the selected perspective. |
| More axes | Choose displayed axes and identify the fixed coordinates, ranges or aggregation for the others. Inspect the complete permitted coordinates. Avoid enumerating every cell. |
| Authored network | Show directions, route and cost. [Moving two dots together](space.md#which-places-connect) changes no journey. |
| Mixed participation | Show an aspatial dispatcher beside the yard. Give it no invented marker, viewpoint or reach. |

A spectator following an agent can still see a different view from
the one given to its model. Rotating the spectator camera, switching
floors and changing zoom have no effects in the experiment.

## Ask a frozen brain a question

**Decision 5.** Take one frozen bank model. Hold the amount at 50.
Change only fatigue. [In a CPU check](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/visualisation-gap-analysis.md#nine-questions-for-one-network)
the preferred action changed from alerting to staying silent.
This describes the model at three chosen inputs. It says nothing
about how often the bank customer encountered those combinations.

Declare the model, inputs, legal choices, fixed context, source of
memory and treatment of random draws. Vary only the named values.
Preserve valid types, masks and permissions. Label a synthetic
combination even if its individual values are valid. An input may
be impossible to reach by playing the world. Record the settings and
cost of the requested combinations. Never advance the original
brain, world, curiosity model, random streams or learning state.

### What does a heat map count?

A worker arrives at a store, stays two more ticks, leaves and returns
once. That is four occupied ticks and two arrivals. [Historical checks](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/visualisation-gap-analysis.md#four-ticks-two-arrivals)
show why neither answers how novel a visit was. The viewer counts
occupied ticks and arrivals separately. It draws no heat map.

- Label the quantity, subject, interval, denominator, grouping, scale
  and missing coverage. Show actual curiosity scores and delivered
  bonuses separately. A fresh test on a frozen model belongs in its
  own view. Unvisited and zero are different.
- Apply the same operations to amount and fatigue in an aspatial world.
  A table can show crossings, a time series can show fatigue and an
  authored grouping can compare alerts by amount.
- A graph of successive interactions describes observed order. A
  network of routes describes possible travel. To claim that a
  routine was learned, compare with a suitable baseline under
  [matching conditions](execution-and-training.md#run-a-set-of-trials).

## Give an agent eyes

**Decision 6.** A camera used as a sensor is part of the experiment.
Give it a position, orientation, field of view and range through VFS.
An author can bind its position and direction to an agent’s face,
mount it on a moving object or leave it fixed. Looking left while
standing still should work. A spectator’s browser can be closed.

| Choice | Consequence |
| --- | --- |
| Structured readings | Publish permitted features such as relative direction, range or shape. The author decides whether identity is disclosed. |
| Image | Supply the image to a compatible model. A model can learn from appearance without being told what an object is. |
| Both | Bind both outputs to their source and sampling time. A caption or object label in one channel may give away what the other was meant to test. |
| No feed | A compatible brain can use other observations or memory. Disabling new readings leaves the [declared memory rules](brains.md#what-happens-to-information-already-remembered) in force. |

**Turn in place.** [On the 5 × 5 board](../../examples/schoolyard/README.md#turn-in-place),
Job is to the right, Bed to the left. Two authored readings there turn
with the worker, while its ordinary observations still show both targets.
In the design a camera attached to the worker
turns with it. A fixed camera stays pointed at Job. Repeat with a wall
in front of Job. Let the author decide what blocks sight or movement.
An aspatial dispatcher can receive a permitted camera report without
occupying the camera’s position.

**Preserve the observation contract.** Specify the frame of reference,
attachment, sampling phase, delay, range, visibility, filtering and
recipients. For images, specify the projection, resolution, channels,
scene appearance and preprocessing that affect model inputs. A change
to those inputs must be visible to compilation, compatibility checks,
replay and the [studio’s integration guide](../architecture/EXPORT.md#authored-sensors-and-direct-controls).
Keep observer-only labels, highlights and free camera movements out of
the model’s input. Keep this an optional input alongside structured observations.
The [earlier representation decision](2026-08-22-token-observation-representation-design.md#invariants)
retired a fixed spatial grid imposed on unrelated observations.

**Check the whole path.** A camera can hide Job while another input
still names its position. Inspect object rows, masks and derived readings
together. Show the author how an entry mask can disclose a hidden
condition before an attempt. The author may intend that clue. Compare two copies
of a compatible brain in one world, one getting the unmodified feed and
the other a masked version. A change of viewing angle or sensor range
changes the experiment itself. A permitted change to publication alone
can use the [information comparison](variables.md#what-did-the-worker-learn).

**Check efficiency before committing to a representation.** Try the same
pose and visibility calculation for a lookout and a moving agent. Plan
common work once where source, timing, access and draws match. Avoid
rendering images for a structured-only sensor. Estimate views × samples
× pixels × channels, including any history and copies for training.
For example, 48 cameras each producing 256 × 256 RGB bytes produce
9 MiB per sample before any history. The experiment must work headlessly.
Preserve the seeded input under the stated execution conditions and
report whether a replay image was captured or reconstructed.
