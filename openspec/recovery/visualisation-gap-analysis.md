# Visualisation gap analysis

**20 December 2026 · [0.2.1 on main](README.md#two-streams-of-work) · `9febd1e72c8`**
· [Design review](visualisation-review.md) · [Audience effects](visualisation-audience-matrix.md)
· [All findings](GAP_ANALYSIS.md)

These findings describe the release. Source line links open that revision.
The [integrated repairs](repairs-4-to-6.md) now show the selected and
delivered payments separately and replace the death certificate with
the recorded ending and authored measures. The [spectator work](recovery-exit.md#8-let-a-spectator-see-what-happened)
remains open.

**The bank agent had one legal action. The viewer marked it unavailable.**
The agent alerted on 60. The browser showed 40, labelled ALERT
unavailable and highlighted SILENT at 100%. Both live inference and
recorded training made every choice in a four-turn run look impossible.

| Operator’s question | [Release finding](openspec-guide.md#how-to-record-gaps) | Map |
| --- | --- | --- |
| [Could it take that action?](#the-action-that-looked-impossible) | **Divergent** · The display combines the scores for the decision with the next state’s legal choices. | OB1–2, AG3 |
| [How much did it earn?](#two-readings-for-the-same-payment) | **Divergent** · A payment of 1.35 appeared as 35% Low or 135% Excellent. | EX2, OB2–3 |
| [What ended the shift?](#what-ended-the-shift) | **Divergent** · A healthy worker earning the saving goal received a death certificate. | EX1, OB2–3, OB10 |
| [Did that happen four times?](#count-events-in-the-world) | **Divergent** · Four alerts produced one history entry. Display speed changed the number of warnings. | OB1–3 |
| [Which world am I watching?](#what-live-means) | **Partial** · The current viewer plays a separate simulation or a saved recording. An earlier server broadcast training directly. | OB1, EX7 |
| [Whose controls moved my display?](#three-spectators-one-cursor) | **Partial** · Seek works. Every viewer jumped together. A late joiner lacked the recorded world’s identity. | OB1, OB7 |
| [Can I share only one perspective?](#what-the-recorder-keeps) | **Missing** · Replay depends on the original run and serves additional fields outside the drawn set. | OB7, AG3 |
| [Can I demonstrate a choice myself?](#teaching-and-authoring) | **Missing** · Manual test sessions can step a world. A no-code human lesson recorder is absent. | EX9, BR8 |
| [Can I edit what I just watched?](#teaching-and-authoring) | **Partial** · Compiler queries and pack editing work separately. The web app lacks the authoring path. | AU1, AU4, AU8 |
| [Where is the agent?](#a-position-without-a-map) | **Partial** · Rank-two grids and aspatial readings work. Three other spatial cases lost the agent’s coordinates in the frame. | OB8, WO1 |
| [Can I turn my head?](#turn-in-place) | **Partial** · Two authored readings turn with the worker. Ordinary target rows still reveal both sides. A general image sensor is missing. | AG3, AG6 |
| [Did it visit or find something novel?](#four-ticks-two-arrivals) | **Missing** · Earlier occupancy and synthetic novelty calculations answered different questions. The current viewer offers neither map. | OB3, OB8–9 |
| [What would this model do?](#nine-questions-for-one-network) | **Partial** · The network answered nine controlled inputs through a test harness. The operator cannot declare that comparison in the viewer. | OB9, BR1 |

**Investigate the first three before deciding recovery exit.** They
affect an existing one-agent experiment and can invert what someone
learns from it. This is a review recommendation. New commitments such
as an image sensor and rotatable 3D view have no assigned release here.

## The action that looked impossible

Start from a copy of [transaction alerts](../../examples/transaction-alerts/).
In [world.yaml](../../examples/transaction-alerts/world.yaml), set
`ALERT.when` to `amount >= 50.0`, `SILENT.when` to `amount < 50.0`
and the next amount to `100.0 - amount`. Keep the initial 60.
Use four turns, one world, seed 42, a checkpoint every episode and
[periodic recording](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/config/run_config.py#L32-L60)
of lane 0 every episode. I used a two-episode budget, stopped after
one, and set replay minimum, batch size and training frequency to four.

Inspect the legal choices immediately before each decision, then open
the checkpoint and the original recording separately. The two games
have the same forced responses. INTERACT is always unavailable.

| Decision | Amount seen | Only legal action and actual choice | Amount in the returned frame | Viewer marks as available |
| --- | ---: | --- | ---: | --- |
| 1 | 60 | ALERT | 40 | SILENT |
| 2 | 40 | SILENT | 60 | ALERT |
| 3 | 60 | ALERT | 40 | SILENT |
| 4 | 40 | SILENT | 60 | ALERT |

**Control.** Change only the next amount to `amount`. Both paths
showed all four ALERTs as legal. The alternating case also failed with the original
200-episode horizon and a one-episode launch too short for the first
learning update. A world where eligibility never
changes can pass a superficial check.

**Where the readings diverge.** The [selector](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/population/vectorized.py#L2206-L2219)
uses the entry mask and [retains the scores](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/population/vectorized.py#L2383-L2389).
The [recorder](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/runner.py#L1997-L2028) asks
the environment for a mask after the step. [Live inference](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L925-L944)
also steps before [reading the mask](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L1055-L1093).
[Replay](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L1389-L1414) uses the
stored mask. The same ordering existed at
`a800da6a:src/townlet/demo/live_inference.py:710–745,801–805`.

Preserve the actual entry inputs, legal choices and scores together.
Keep the successor mask for the next choice and learning. Repeating
the neural calculation for display can advance recurrent memory twice.

## Two readings for the same payment

Repeat the alternating run. Add one term to `drive.shaping` in
[learning.yaml](../../examples/transaction-alerts/learning.yaml).

```yaml
- {id: pace, kind: step, when: "true", value: "1.0"}
```

The first alert earns 0.60 − 0.25 plus 1.00. The [live server](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L958-L989)
labels the selected measure and the delivered total separately.
[The browser](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/stores/simulation.js#L376-L413)
keeps the selected number. The [reward bar](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/components/ProjectedRewardBar.vue#L58-L99)
assumes a 0–1 scale and chooses a verdict.

| Path | Selected value on first step | Total delivered on first step | Browser | Selected sum after four | Total paid |
| --- | ---: | ---: | --- | ---: | ---: |
| Checkpoint play, extrinsic selected | 0.35 | 1.35 | 35% Low | 0.70 | 4.70 |
| Recorded training, total selected | 1.35 | 1.35 | 135% Excellent | 4.70 | 4.70 |

These are separate simulations under the same forced sequence. Label
the metric, retain each term and give any judgement to the author’s
[measure](uac-review.md#a-question-with-no-preferred-answer).

**An estimate dressed as confidence.** In the built app, I substituted
two legal scores of 0.500001 and 0.5 with exploration off. The result
was 100% Very confident. Scores of 100 and −100 gave the same reading.
For three legal scores of 1, 2 and 3 the bars read 0%, 50% and 100%.
With no scores the label became 0% Very uncertain.
[The calculation](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/components/AgentBehaviorPanel.vue#L307-L381)
rescales the extremes and discounts the resulting spread by exploration.
It cannot establish the likelihood of a choice or a model’s confidence.

## What ended the shift?

In a temporary [Schoolyard](../../examples/schoolyard/) copy, reduce the
saving threshold to 10. Use one training episode with a 16-turn limit,
then direct checkpoint play toward Job. Starting at (3, 4), move
left three times and up four to (0, 0), then interact. This route
was directed to test reporting. It makes no claim about learned play.

- The worker had health 1, money 10 and tiredness 0.28. The server
  reported `saved_up`, `success` and reward 1.
- The browser displayed **Death Certificates**, a trophy for episode
  1 and 8 steps. Episode Info simultaneously displayed episode 2.
  The [store](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/stores/simulation.js#L415-L488)
  creates a certificate on every ending. The [award](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/components/DeathCertificates.vue#L103-L129)
  favours duration. [Episode Info](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/components/StatsPanel.vue#L142-L145)
  increments the already numbered live episode.

**What was lost.** The old meter panel named possible dependencies
(`07b865072b9:src/townlet/demo/presentation.py:34–57`).
The earlier tests included a link from vigor to Coins
(`07b865072b9:frontend/src/components/MeterPanel.test.js:77–81`). The move to
bounded variables removed those hints. The [current roster](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/presentation.py#L54-L64)
leaves the explanation open. Recover the ability to find dependencies
and separately show [what actually fired](visualisation-review.md#what-changed-this-value).

## Count events in the world

- **Repeated actions.** In the bank pack make SILENT unavailable with
  `amount < 0.0`. Four consecutive ALERTs produced only “Step 1 ALERT”.
  [Recent Actions](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/components/AspatialView.vue#L114-L136)
  watches changes in action ID. In the alternating case, entering replay
  appended step 0 to the same list as live steps 1–4. The previous
  certificate also remained. Separate sources, track decision identity
  and rebuild the visible interval on a seek.
- **Availability.** In [the aspatial pack](../../configs/aspatial_test/)
  make Bed available only at `money > 0.0`. With zero money, after WAIT
  the INTERACT mask was false. The card still said Ready, just as in
  the control where INTERACT was legal. [The card](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/components/AspatialView.vue#L30-L42)
  renders a layout entry. Preserve availability and the resolved target.
- **Alerts.** With `critical_above` set to 0.4, send fatigue readings
  0.50, 0.25, 0.50. At 200 ms spacing the mounted app reported one
  critical meter. At three seconds it reported two. Even three identical
  0.50 readings gave the same difference. A [five-second suppression](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/App.vue#L231-L268)
  changes the number of entries [counted as meters](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/components/CriticalEventLog.vue#L82-L115).
  Clearing the log produced “All meters healthy” while fatigue was 0.50.

## What live means

**Recovered behaviour.** At `f053fa28a6b:src/hamlet/web/training_server.py:149–179,209–245`
the server broadcast selected training episodes. We exercised that code
on CPU with the historical model and environment, seed 42, every episode
selected, batch size four and zero display delay. All twelve state updates
to an in-memory receiver matched the training actions and payments.
The learner updated nine times. A display delay would have made the
training loop wait. The old operator controls also affected training
(`4c6a1c55353:src/hamlet/web/training_server.py:430–472`).
The server was removed in `7faf4f1b58a`.

**Proposal.** Despite its subject, `0854812bf36` changed only the task
document. The plan called for a queue of completed episodes, allowing
drops for slow spectators
(`a800da6a:internal/docs/archive-2025/tasks/TASK-007-LIVE-TRAINING-VISUALIZATION.md:15–30,451–460`).
A continuing world needs delivery before its first ending.

**Today.** The [viewer process](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/inference_worker.py#L1-L8)
protects training state and plays a separate policy. The alternating bank
recording was episode 0. The fresh game from the save was episode 1
on world sequence 2. With an empty checkpoint directory, the server
reported checkpoint `None` and still played four decisions with a
fresh policy. Expose the distinction even when both games look alike.

The [live step command](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L724-L745)
ran an entire four-turn episode. Pausing on turn one of the next
[episode](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L823-L855) still emitted
turns two to four. In replay, load, step, seek to 3 and reset delivered
frames 0, 1, 3, 0. The first response is numbered 1 in live play and
0 in the recording. A replay frame index needs a separate world tick.

**A continuing-world cost.** The [live path](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L958-L970)
and [replay path](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/recording/replay.py#L301-L304)
sum payment history through the current frame. Reading T successive
prefixes visits T × (T + 1) / 2 contributions per channel. Preserve
the accumulation order, support seeks and bound repeated work.

## Three spectators, one cursor

Using the server’s WebSocket endpoint in process, I tested two bank
worlds and recorded lane 1. A loaded its first episode. Both A and B
received frame 0. B sought to frame 3. Both jumped to 3. C joined.
The [handshake](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L660-L682)
identified replay mode and a checkpoint, with no current recording,
lane or frame. A reset playback. All three received frame 0 labelled
`agent_0`, with no world on that frame. C could not identify `w1`.

The [selection](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L1271-L1304)
and [cursor](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L1322-L1345)
belong to one server. Give late joiners the active source and position.
The browser and backend must agree on protocol version. The
[guide](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/docs/manual/REPLAY_USAGE.md#state-updates) describes
2.0.0, while the [frames](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L56-L56)
used 4.0.0.

## What the recorder keeps

**What worked.** Recordings identify the run, lane and episode.
[Replay](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/recording/replay.py#L31-L115) checks the
indexed file and the [server](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L1234-L1274)
checks the substrate before playing. A video export exists for
rank-two grids. Its [colour table](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/recording/video_renderer.py#L21-L31)
still recognises names such as Bed and Job. Preserve the live app’s
[authored presentation](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/components/MeterPanel.test.js#L20-L75)
in exports too.

**What reached the browser.** For the first alert the live frame carried
`amount` and `fatigue`. The recording retained `handled_amount` and
`alerted` too. Both engine-only values appeared in the replay message.
[Live readings](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L319-L324)
follow the bar roster. [Replay](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L1389-L1400)
sends the stored state. This checks the payload. It does not establish
that the browser drew the extra readings or that a policy saw them.
A [restricted standalone replay](visualisation-review.md#share-the-view-you-intended)
must select the fields before distribution.

**What triggered capture.** The November plan proposed performance
extremes and windows before and after stage changes
(`a800da6a:internal/docs/archive-2025/plans/archive/2025-11-03-episode-replay-recording-design.md:506–541`).
Request the top 10% of a ten-episode window. Set the bottom fraction
to zero and turn periodic recording off. Given rewards 1 through 10,
the criteria class picked 10. The actual writer picked nothing. Compare
`a800da6a:src/townlet/recording/criteria.py:152–193` with
`a800da6a:src/townlet/recording/recorder.py:241–275`.
With two episodes requested before and after an unexpected stage
change on episode 4, the separate selector picked 4 and 5. The writer
picked none. Compare `34738e9a340^:src/townlet/recording/criteria.py:55–100,214–224`
and `34738e9a340^:src/townlet/recording/recorder.py:493–502`.
The cleanup in `34738e9a340` removed an unwired route.

Today [one lane and an interval](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/config/run_config.py#L32-L60)
can be declared. Across five four-turn episodes at interval four we
counted 20 captures and five selection checks. The [writer](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/recording/recorder.py#L338-L376)
published episodes 0 and 4, eight frames. Investigate avoiding known
unnecessary work before adapting it to expensive image streams.

## Teaching and authoring

A [manual test session](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/tests/test_townlet/helpers/manual_episode.py#L42-L84)
can step legal actions with normal world effects. The [browser](../../frontend/src/App.vue)
and [commands](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L703-L792)
control viewing. They offer no separate way to take the worker’s role
and produce a teaching example. A spectator recording can omit the
inputs or proposals needed to [train a student](visualisation-review.md#show-a-student-how-to-do-a-shift).
General human play remains deferred by decision 2.

[Q52](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/docs/architecture/COMPILER.md#L643-L662) and the earlier
workbench entry (`a800da6a:internal/docs/product/roadmap.md:110–113`)
describe more than a viewer. The [compiler queries](compiler-gap-analysis.md#what-the-editor-can-explain)
can find names and errors. The web app lacks the authoring workflow
to fork a pack, add five stores, inspect the resulting declarations
and launch a comparison. A successful viewer build establishes none
of those actions.

## A position without a map

I started the live server in process on copies of three test packs
with fresh policies and the declared rosters. After one move the engine
had a valid position in each. The [frame builder](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/live_inference.py#L1134-L1184)
placed agent coordinates only in the rank-two grid. In all three cases
the built browser showed [“No grid view for this substrate.”](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/frontend/src/components/Grid.vue#L101-L104)

| Pack | Geometry | What survived in the message |
| --- | --- | --- |
| [Continuous line](../../configs/test/action_space/continuous1d/) | One axis | Substrate and Bed name. No coordinate for Bed or the agent. |
| [Cubic yard](../../configs/test/substrate_variants/cubic_partial/) | Three axes | Affordances carried x, y and z. The agent position was absent. |
| [Four axes](../../configs/test/gridnd_4d_pack/) | Four axes | Sizes and boundaries without the agent position. |

Stored positions can preserve more than this display path. Retain
[the distinction](../../docs/manual/REPLAY_USAGE.md#storage-format)
when adding projections. The 2025 plan proposed floors and an optional
camera (`a800da6a:internal/docs/archive-2025/tasks/TASK-006-SUBSTRATE-AGNOSTIC-VISUALIZATION.md:104–139,228–230`).
[Decision 4](visualisation-review.md#find-the-worker-in-space) requires both.

## Turn in place

**What an author can do today.** Follow [these Schoolyard edits](../../examples/schoolyard/README.md#turn-in-place)
on a 5 × 5 clamped board. Place the worker at (2, 2), Job at (4, 2)
and Bed at (0, 2). Select partial vision of 0.8. Give the worker a
private scalar `facing` starting at +1, bounded by −1 and +1.
Add and enable TURN, a custom action that overwrites `facing` with
`-facing` after interactions. Make two exposed tick readings using
[these spatial functions](../../docs/config-schemas/expressions.md#affordance).
The first expression is below. Substitute Bed for Job in the second.

```text
where(in_range("Job", 2.0) and facing * gather(direction_to_affordance("Job"), 0) > 0.0, 1.0, 0.0)
```

I read the compiled observation at reset and after each TURN. The
worker never moved. I repeated with one blocked cell at (3, 2).

| Facing | Authored Job reading | Authored Bed reading | Job present in ordinary observation | Bed present in ordinary observation |
| --- | ---: | ---: | --- | --- |
| Right at reset | 1 | 0 | Yes | Yes |
| Left after one turn | 0 | 1 | Yes | Yes |
| Right after two | 1 | 0 | Yes | Yes |

Both boards produced this table. The wall added a structure token,
changing the compact observation width from 30 to 40. The agreement here
covers the displayed readings. The expressions implement a
half-plane test for two named targets. [Ordinary visibility](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/substrate/base.py#L423-L443)
uses distance. The [publisher](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/environment/token_publishers.py#L458-L487)
still supplied both targets. Blocking movement alone makes no promise
about line of sight. A successful test of direction leaves several
[design requirements](visualisation-review.md#give-an-agent-eyes) open.

- **Control.** Keep the position fixed and change the direction or
  range. Attach a second viewpoint to an object. Let the operator move
  the spectator camera independently with no change to policy inputs.
- **Disclosure.** Check whether another permitted channel still exposes
  the target. Compare a transparent wall with one authored to block
  sight. Test before and after a turn, including with the viewer closed.
- **Scale.** A separate expression for each named target is poor evidence
  for a crowd or a scene of changing objects. Look for the smallest
  reusable spatial query and projection that serve a fixed and a moving
  observer. Check the cost with both structured readings and images.
- **Images.** The [token layout](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/universe/dto/token_spec.py#L938-L968)
  carries structured values. Screen rendering and video export cannot
  supply a declared camera image as input to a learning model.

## Four ticks, two arrivals

The [old training feed](#what-live-means) counted positions after
each step, including waits. At step 12, (2, 7) had been occupied on
steps 8, 9, 10 and 12. It was entered twice. The displayed value was
1.0, the maximum. Two occupancies at (4, 4) displayed as 0.5. The
historical grid drew both intensities in a separate component test.

An older curiosity helper answered a different question
(`4c6a1c55353:src/townlet/exploration/rnd.py:144–162,212–241`).
With a fresh model on CPU, torch seed 42, it produced 64 distinct
scores on an 8 × 8 map before any visit. At row 2, column 7, setting
all six invented meter values to 0, 0.5 and 1 gave 0.006134, 0.007381
and 0.009409. The map always chose 0.5. These were prediction errors
on constructed inputs.

At `a75c5d63c9f:frontend/src/App.vue:115–131` the UI still expected
a heat map and a novelty overlay without corresponding senders in
the active runtime. The later removal in `2002cf30406` left the
general design open. The old interaction diagram also assumed four
specific targets (`2002cf30406^:frontend/src/components/AffordanceGraph.vue:80–88`).
The [runner](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/runner.py#L1922-L1935) counts
successive interactions per lane. [Storage](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/demo/runner.py#L2153-L2158)
takes the transitions of lane zero even when a different lane is recorded.
Preserve the source world and counted event when [showing a pattern](visualisation-review.md#what-does-a-heat-map-count).

## Nine questions for one network

I trained the original bank task with seed 43, one world, three
32-turn episodes, replay capacity 256, minimum and batch size four
and one update every four ticks. After 24 updates I copied the
checkpoint’s feedforward network in evaluation mode. I generated nine
initial observations from temporary copies of the pack, varying only
starting amount and fatigue. Each copy had the same observation layout
and the same two legal actions.

Each cell gives the preferred legal action without exploration and
the difference `Q(ALERT) − Q(SILENT)`, rounded to five decimal places.

| Amount | Fatigue 0 | Fatigue 0.5 | Fatigue 1 |
| ---: | --- | --- | --- |
| 5 | Alert +0.08527 | Silent −0.01602 | Silent −0.09441 |
| 50 | Alert +0.13504 | Alert +0.05856 | Silent −0.01021 |
| 95 | Alert +0.19190 | Alert +0.12364 | Alert +0.05598 |

Changing one input changed one encoded value. The copied parameters
still matched the source after all nine calls. The harness ran no new
episode to obtain a consequence. This establishes sensitivity at these
points for one checkpoint. It establishes neither a general threshold
nor that training improved the policy. The [declared inspection](visualisation-review.md#ask-a-frozen-brain-a-question)
would also have to handle memory, masks, access and random state.

## Scope of these checks

CPU probes used temporary pack copies. Browser checks passed captured
server messages through an in-memory WebSocket substitute to a production
Vue build in Chromium. The score substitutions were deliberate controls.
The shared-cursor check exercised the server endpoint separately. The
history and warning checks also used mounted components. No networked
multi-user or GPU performance claim follows.

The focused Python suites covering live inference, recording, replay,
presentation and related integrations passed 512 tests. The MP4
integration test skipped because the required FFmpeg executable was
unavailable. The production frontend built and all 58 Vitest tests
passed. These checks leave the discrepancies above reproducible.
