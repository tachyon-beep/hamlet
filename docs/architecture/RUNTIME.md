# Runtime: how one training run executes

This page follows one training run through launch, ticks, episodes,
saves and evaluation. It describes what the code does. Passages marked
target, proposed or later are not built. They include the
[six execution commitments](../design/execution-and-training.md#decisions-from-this-review).
The [roadmap](../roadmap.md) covers planned work.

A world reaches a stop while another keeps going. Which action earned
the payment? Can the learner sample it? Which state will return after a
restart? Answer these at three different boundaries. A **tick** commits a
transition, a **batch episode** accepts the outcomes of the participating
worlds, and a **published checkpoint** identifies recoverable work.

## 1. Status

| Boundary | Built | Planned |
| --- | --- | --- |
| Simulation | One agent in each of N independent worlds, a per-episode layout, an entry decision and a committed successor | The next milestone adds a second worker to the same world with a shared brain (§13). |
| Training | One DQN or Double DQN learner, flat or sequential replay, optional curiosity, finite episodes and an optional [practice plan](../config-schemas/practice.md) that advances and retreats one learner (§7) | Continuing worlds and scheduled rescoring come later. |
| Resume | Resume the initial or a completed batch boundary with the original streams, or deliberately rewind. Each save can also hold a [candidate](../config-schemas/candidate.md) (§10) | Completed-tick saves come later (§8). |
| Evidence | Per-world outcomes, term payments, run receipts, periodic recordings, a [feed of one training world](VISUALISATION.md#the-training-feed), held-out evaluation and restricted paired comparisons | Validation trials and declared trial sets come later. |
| Reuse | Transfer compatible trainable parameters to another run inside Hamlet | [External handoff](EXPORT.md#scope) and typed recorded inputs (§12) remain separate design commitments. |

## 2. Purpose and boundaries

[Launch resolution](../../src/townlet/config/resolved_launch.py) compiles
the whole pack once and selects a level. There is no primary level. The
runtime uses that level's compiled rules, observation layout, action
vocabulary, brain bindings, learner and [run](../config-schemas/run.md).
Read the identities for the **operation** being attempted.

**Training, evaluation and the live server need Linux.** They rely on its
file locks, folder handles and extended attributes. On any other system each
command stops at the start and says so, even when asked for its help. Checking
a pack with `python -m townlet.universe` needs none of them. See
[where Hamlet runs](DECISIONS.md#where-hamlet-runs).

| Question | Evidence to use |
| --- | --- |
| Which world is this? | Expand `run.identity.worlds` once, in numeric order from `w0` (q58). `inspect`, `<metrics-db>.run.json` and the checkpoint identify the roster. A row points into that roster. |
| Which training run can continue? | Check the selected level, effective seed, ordered roster, horizon, learner, brain, observations and all [resume-gating identities](COMPILER.md#9-identity-and-hashes). Keep recording and publication settings in `run.envelope`. |
| What work was requested? | Retain declared, overridden and effective limits and seed. A shorter launch can stop before the declared horizon. Use the [receipt](../config-schemas/run.md#launch-overrides) for the work actually retained. |
| What can be compared? | Check each save against its own experiment. Compare matching measures on matching evaluation inputs and show the declared difference (§10). Neither equal tensor widths nor a seed alone suffices. |

`--run-seed` creates a launch view with the effective seed and run hash.
A pack declaring the same seed has the same seed identity. All other
checks still apply. Training, resume and viewers need the effective seed
at launch. Evaluation and transfer read the recorded training seed from
the donor save. Evaluation uses its own seed to generate the test worlds.
[Seed handling](../config-schemas/run.md#which-tools-are-told-the-seed)
details the entry points.

## 3. The S1 model and what it means for every structure

Today row *i* is the sole agent in world *i*. To check isolation, hold
the other actions fixed and change world 0's actions. The simulations and
draws of worlds 1 through N−1 must remain bitwise identical, including
global state, placement, items and effects. The [neighbour and world-order checks](../../tests/test_townlet/integration/test_schoolyard_shift.py)
exercise this boundary.

Check [selection](../../openspec/specs/world-randomness/spec.md#requirement-independent-policy-selection)
separately. Decisions must match when the observation, legal mask,
model, memory, selection mode, exploration settings, lesson and private
draw streams are fixed. A shared learner or novelty predictor can deliberately
carry learning across worlds. In the [target design](../design/brains.md#calculating-teaching-weights-with-vfs),
shared progress can change exploration even at fixed network weights.
Worlds in one training batch do not count as independent training runs.

| State | Owner and shape |
| --- | --- |
| Global and agent variables | One global row and one agent row per world. [VFS](VFS.md) owns lifetime, access and publication. |
| Space | [Strata](STRATA.md) supplies the geometry. Agent positions use `[N, rank]` and target positions `[N, slots, rank]`. Aspatial offsets have zero width. |
| Objects, collections and effects | Each world owns an item arena. A collection stores instance IDs per owner with `-1` for vacancy. Effects attach to a particular target (§11). |
| Actions, rewards and endings | One per world, plus separate `[N, A]` entry and successor masks for A compiled choices. |
| Learning | Every world contributes to one online network, target network, optimiser, replay and epsilon schedule. `learner.intrinsic.scope` selects shared or per-world curiosity. |

**Each world owns its simulation draws.** The simulation seed, roster ID
and accepted episode sequence bind the world independently of its row.
[VFS draws](../config-schemas/variables.md#random-draws) also use the tick,
site and element. [Commands](../config-schemas/effects.md#command-draws)
use `townlet.simulator.command-draw.v2` and a separate invocation count per
operand and bound subject within that tick. One scratch generator per drawing
world serves the ordered calls in each operand. It is reseeded at the next
operand. The item manager retains its own stream for placement and appearance.
Exploration draws use the decision tick. Shared learning can still change
the policy or a shared curiosity bonus between decisions.

**Placement belongs to reset.** The environment takes the compiled
placement rules and derives each episode's layout from the simulation
seed, world ID and accepted sequence. A later episode can start elsewhere.
Resume reconstructs the next layout from the saved cursors. [Placement
measurements](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/repairs-4-to-6.md#space-and-placement)
include a 100-axis example and the cost of indexing walls. A change in
empty area need not require one random priority per cell.

## 4. Process map

```
DemoRunner (demo/runner.py)            owns the loop, sinks, checkpoints, the boundary authority
  ├─ VectorizedHamletEnv (environment/) N worlds: registry, positions, affordances,
  │    ├─ ActionExecutor, AffordanceEngine    action executor, effects, items, terminals,
  │    ├─ EffectManager, Scheduler (effects/) reward program, token encoder,
  │    ├─ ItemManager (items/)                delayed commands
  │    └─ RewardCalculator, CompiledTerminals (compiled)
  ├─ VectorizedPopulation (population/) one brain: online/target net, optimizer, replay,
  │                                     DQNLearner, ClockLedger, lane outcomes
  ├─ ExplorationRuntime (config/exploration_policy.py) epsilon selector + CuriosityBank
  │    └─ CuriosityBank (exploration/scoped_curiosity.py) shared or per-world providers
  ├─ StaticCurriculum (curriculum/)     the completion clock
  ├─ PracticeState (curriculum/)        the active practice stage, if a plan is declared
  ├─ CandidateState (training/candidate.py) the best models kept, if a rule is declared
  ├─ TrainingFeed (demo/training_feed.py) one world's decisions for viewers, with --watch-world
  └─ sinks: metrics DB (demo/database.py), TensorBoard (training/tensorboard_logger.py),
            event files, EpisodeRecorder (recording/)
```

At launch the runner binds these components to the same run and
accepted boundary. The population owns decisions and training. The
environment owns physical execution. A restore checks both before
installing state (§8).

## 5. One tick, end to end

The [population](../../src/townlet/population/vectorized.py) calls
the [environment](../../src/townlet/environment/vectorized_env.py) once
per vector tick. Follow a decision from tick *k* to tick *k + 1*.
`active_on_entry` identifies the worlds that owe a transition, including
those about to finish. A completed world still occupies a physical row.

**Decide at entry.**

1. Build and validate the **entry mask** from the compiled vocabulary,
   enabled choices, movement, object selection, action `when` and target
   `available_when`. A live row without a legal choice raises
   `NoLegalActionError`. An interaction attempt can be legal even if
   no target will satisfy `requires` at resolution.
2. Evaluate the online network over the **full batch** (§6). Mask
   inactive recurrent updates. Choose epsilon-greedily among legal
   actions for live rows with their own selection draws. Preserve the
   observation, scores, mask and actual decision.
3. Suppress illegal custom writes. Capture entry availability, action
   facts, bound item selections and any entry potential Φ(s) before
   clearing tick-scoped state.

**Resolve and commit.**

4. Run `before_movement`, then the [move function](STRATA.md#61-move-functions)
   attached to each live agent's command. Strata resolves the vector it
   returns and the attached after-move function sees the result. Each
   distinct function runs once over the batch, and each of the two hooks commits once.
   Execute custom commands and object programs, then run
   `after_movement`. A custom command
   sees an action write from the first phase. Rules and action writes
   within a phase read one snapshot. A later phase sees the committed
   result. An ordered command list has its own sequential reads.
   [Independent branches](UAC.md#independent-branches) share entry
   values and keep their own intermediate state private to each branch.
5. Resolve interactions once. Among reachable candidates in declaration
   order, the first available **at entry** satisfying `requires` at resolution
   gets the attempt. No match means no target. Preserve the attempted
   action, resolved subject, progress, interruption and completion
   separately. [Interaction resolution](../../openspec/specs/interaction-resolution/spec.md)
   covers two targets sharing one place.
6. The [interaction hooks have already committed](VFS.md#62-the-phase-graph-and-the-order-of-a-step).
   Run five fresh snapshots after resolution, in order.
   `resolve_affordance_access_and_occupancy`, `after_access`,
   `advance_interaction_progress`, `after_interactions` and
   `after_completions` all see the engine result. Then run `tick`
   and `after_tick`. Movement charges, prices, depletion and recovery
   exist only through authored rules, conditions or commands.
7. For worlds live at entry, run due delayed commands, tick active
   effects and drain zero-delay work they scheduled. Within a due tick
   keep enqueue order. New zero-delay children follow ready siblings.
   Check subjects again at delivery. Account for cumulative work per
   world across both drains, including reapplications and fan-out. On
   exhaustion stop with the world, tick and call path before publishing
   a step, training example or checkpoint. The [commit](../../src/townlet/vfs/registry.py)
   bounds affected registry and item values before `after_effects`.
   Run `clamp_and_validate` and [bound items again](../../src/townlet/environment/vectorized_env.py).
8. Publish the next integer tick to the registry. Age and expire items,
   clearing their live memberships (§11). Evaluate global then agent expressions
   and commit history once. A stored collection count now reflects expiry.
9. Record all [matching events](../config-schemas/terminals.md) in
   declaration order. The first match in `terminals.stops` selects
   the ending. Count the live transition. Respawns read the committed
   expressions.
10. Evaluate the [drive](../config-schemas/drive.md) bound to the
    brain. Compose `(extrinsic + intrinsic) + shaping` and apply
    delivery once. Keep realised term inputs, adjustment and rounding.
    Inactive rows receive zero. A true terminal sets successor potential
    to zero. Learner target transforms are a separate operation.
11. Pin final readings and cancel pending work for newly terminal agents.
    Encode the successor and build its **own** mask. Only a completed
    row may lack legal successors.

**Admit the result.** Check the returned transition against the accepted
decision. Admit only live rows, either to flat replay or to the world's
open recurrent trajectory. Keep successor legality and payment evidence.
Service curiosity, advance the ledger, train if due and ready, then
finalise the authored endings. An authored stop wins over a coincident
time cap. A survivor at a cap bootstraps from the actual successor
observation and legal set.

**Reusing a calculation (target).** Bind each
[VFS read](VFS.md#experiment-values) to a subject, permitted reader and
snapshot. Two terms can use one recorded completion. A command that
changes the price separates two live reads of that price. A bonus
based on the original agreement needs the captured rate even after
the quote changes. Preserve the draw, event identity and failing source
location for each use. A read unavailable at the requested phase needs
a diagnostic.

**Time has several meanings.** The simulation tick is an exact `int64`
counter starting at zero on reset. Rules in the transition read *k*.
Successor expressions and events read *k + 1*. The shared tick is
published even to rows that ended earlier. Their final samples stay
pinned. Use eligible counts for duration and the [training ledger](#7-learner-cadence-and-the-completion-clock)
for learner schedules.

Today `level.active_temporal` together with enabled
`stratum.temporal_support` activates a special `day_length` path.
The [compiler](../../src/townlet/universe/clocks.py) can take the period
from a declared cyclical variable. `time_in_window` and the displayed
entry hour still depend on that path. The environment switches its
derived hour after reward and before selecting the next action.

**The intended design** builds time of day, dates and opening windows
from ordinary [VFS primitives](PRIMITIVES.md#clocks-and-dates). An optional library can
expand to the same declarations. Calendar rules and display fields
belong to the author. Preserve the entry and successor readings when
removing native calendar handling. Keep the scheduler's independent
`stratum.temporal_support` gate for [delayed work](../config-schemas/effects.md#delayed-work).
A three-tick job needs no calendar.

## 6. One batch episode and lane outcomes

A **batch episode** starts with one reset of all N worlds.

1. Reserve the world IDs and next episode sequences. Bind the population
   to that reservation and begin the batch with its planned horizon.
2. Reset the worlds and curiosity for the episode, preserving state
   with the appropriate lifetime. Activate the batch. The ordinary
   runner starts every declared world.
3. Step until all finish, `level.episode.time_limit` is reached or
   the remaining step budget cannot pay for the next complete live set.
   An early finish creates no later decisions or training examples.
4. Close any survivors with the reason `cap` or `budget`. Accept
   one `LaneOutcome` per world. Commit the batch once, advance
   `completed_batch_episodes`, decay epsilon and record outcomes for
   curiosity and curriculum.
5. At a complete, uncut training horizon, report failure if no
   optimiser update ever ran. Publish accepted results and checkpoint
   when due.

**Lane outcomes.** A `LaneOutcome` carries the batch index, world ID,
episode sequence, planned horizon, reward totals, [Q entropy](#9-telemetry-metrics-and-recording) and an
`EpisodeCompletion`. The completion records the reason, live transition
count, final observation and state. An `authored_terminal` identifies the
stop selected in declaration order. The event history retains all matches.
`cap` records a time limit. The author selects and interprets samples with
[measures](../config-schemas/measures.md). A budget cut leaves an
unfinished world unscored.

**Retained cut.** Suppose one world has finished and another is still
working when the transition budget runs out. Keep eligible results from
the first. [Close the second](../../src/townlet/population/vectorized.py) (`_finalize_episode`)
with its nonempty prefix, including recurrent replay, and preserve the
actual terminal flags. A committed batch advances the batch clock and
its exploration and prioritised replay schedules. Record the cut in the
[launch evidence](../config-schemas/run.md#what-a-save-represents). Match the sequence
of cuts when comparing continuations. Cutting and then extending a run
can change both learning and future practice.

**Interrupted episodes.** A shutdown discards the open batch. On failure,
`DemoRunner._report_failed_episode` can retain confirmed lane endings
privately for diagnosis. Already finished worlds keep their original ending.
An unfinished lane with confirmed steps records `shutdown` after a keyboard
interrupt or `failure` after other errors. The runner discards the
uncommitted batch from training history, published recordings, progress
and scores. A completed batch whose observer failed after acceptance keeps
its original result. Operator diagnostics identify the last published
save, which may predate the latest completed batch.

**Training view and curriculum.** Each decision has a logical key and a
distinct attempt. A viewer can see a provisional payment
twice across a retry. Only one accepted outcome can change the score,
the [next lesson](../config-schemas/practice.md) or the
[candidate](../config-schemas/candidate.md). On restart all three return to
the admitted save, and the [feed](VISUALISATION.md#the-training-feed) reports
the discarded attempts as withdrawn, including accepted work lost since
publication. [One decision through a restart](../design/execution-and-training.md#one-decision-through-a-restart)
follows a retry, promotion and rewind.

**Orderly stop requests (target).** The [current signal handler](../../src/townlet/demo/runner.py) (`_handle_shutdown`)
sets a shutdown flag. An [authored stop request](EXPERIMENTS.md#2-episode-boundaries)
needs its own pending state. Record when the request arrived, whose
work must finish, the predicate reading and the boundary that honoured
it. Restore any outstanding request on continuation. A request to stop
training alone supplies no terminal for replay. A fault, hard limit or
forced shutdown can still interrupt the work.

**Decisions and physical rows.** In a 32-world control, 31 worlds finished
on tick one and one finished on tick 32. The learner saw 63 eligible
transitions in 32 ticks. The policy computed 1,024 rows to preserve exact
scores. Gathering only the live rows changed every single-world result on
both tested devices. Only live decisions enter training. A fixed mask keeps
inactive recurrent states unchanged without gathering or scattering those
rows. See [timing, memory and exactness checks](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/repairs-4-to-6.md#policy-work-after-worlds-finish).

---

## 7. Learner cadence and the completion clock

**One clock per unit.** Only the population advances the
[clock ledger](../../src/townlet/training/clock_ledger.py). Four active
worlds give four eligible transitions in one vector tick. Changing the
batch width can therefore change the learning schedule.

| Ledger field | Advanced by | Read by |
| --- | --- | --- |
| `vector_ticks` | One vector step | `learner.update.train_frequency` |
| `eligible_transitions` | Number of live rows at entry | Conservation checks and the step budget |
| `optimizer_updates` | Successful Q updates | Target sync, learning-rate schedule and horizon verdict |
| `completed_batch_episodes` | Committed batches | Epsilon decay, prioritised replay beta and checkpoint interval |
| `predictor_*` | Curiosity receipts | Predictor admission and service accounting |

`validate_settled` checks the units against each other. For example,
admitted predictor rows cannot exceed eligible transitions.

**Launch accounting.** Replay feasibility uses the strongest proved
episode bound, sample availability and update cadence. After overrides
and resume, preflight narrows the remaining opportunity to the accepted
boundary and requested limits. Each live vector step must fit as a whole.
A positive budget below the first step produces `no_work` with reason
`no_fitting_tick`. A shorter run can retain replay without an update.
The [training receipt](../config-schemas/run.md)
specifies the reason, limits and counters. `attempted` and `retained`
measure this launch. `lifetime` describes the identified checkpoint.
Use that checkpoint's evidence when comparing runs, including earlier saves.

**Memory check.** Before it opens any output or allocates tensors, a launch
adds up the [declared storage](../config-schemas/declarations.md#resource-estimates)
of the selected level: its worlds and what training holds beside them. It
compares the total with the memory free on the device.
[`require_storage`](../../src/townlet/universe/storage.py) refuses the launch
if the total is larger. The message gives the total, the free memory and the
largest tensors, each with the declaration that sets its size. Building an
environment checks the worlds' part again. Temporary results, training
batches and device overhead are not counted, so a launch that passes can
still run out of memory.

**The learner.** [DQN and Double DQN](../../src/townlet/training/dqn_learner.py)
compute targets from the stored successor legality mask. The learner
waits for both enough retained transitions and enough sampleable units.
`uniform` and `prioritized` replay hold flat transitions.
`sequential_uniform` and `sequential_prioritized` hold complete
episodes for recurrent brains. Every world writes to the same replay
under S1. [BAC](BAC.md) owns the network, memory and update contract.

**Hard vetoes (target).** For a constrained objective intersect the
successor's legal mask with the choices permitted by the brain being
valued. In Double DQN restrict online selection before evaluating
the chosen action on the target network. [An additional unrestricted
objective](../design/brains.md#which-choices-can-teach-a-value)
must be declared separately. It cannot expand acting permissions.

**Reusing predictions (target).** [Batching calls, sharing parameters
and reusing a result](../design/compiler-directed-batching.md#three-decisions-the-compiler-must-keep-separate)
are separate choices. A prediction can serve several permitted
objectives when the inputs, memory, masks, draws, model version and
execution mode agree. Preserve each objective's gradient permissions.
Apply [teaching weights](BAC.md#values-at-a-learning-update) per
example before reduction. Refresh live predictions after an update.
Replaying the example leaves the saved decision and payment intact.

**The completion clock (q19).** `level.progress_measure` selects one declared
[measure](../config-schemas/measures.md#measure-progress) or `null`. The population
records the sample alongside each lane's outcome. Before accepting the batch the
runner checks those samples against the episode readings. A retry uses the same
completion. The completion clock records one value per
eligible world completion. Its progress field reports signed improvement from the
previous sample. Cut lanes contribute no value. There is no implied score for duration.

**Curiosity annealing.** `learner.intrinsic.strategy: adaptive_rnd` requires the
named measure. Each provider accumulates eligible individual values, in accepted
lane order for shared providers. The [annealing rule](../config-schemas/learner.md#annealing)
compares the full window's mean and sample variance to the declared target and
threshold. The checkpoint includes history and current weight. Reporting a batch
mean does not turn that mean into a training sample.

**The learning check.** The [protocol](../../scripts/learning_check/PROTOCOL.md)
trains three seeds per level and evaluates the final checkpoint against the declared
uniform and constant policies. In the [held-out study of 0.2.1](../experiments/learning-0.2.1.md)
the primary measure is episode length on two held-out worlds (q19, q56). L0_0
reached the cap, L0_5 gained 1.18 steps over WAIT and L1 lost 2.15. In a separate check
with exploration turned off, L0_5 and L1 always chose WAIT. The earlier
study in #125 used extrinsic return on the training roster.

**Automatic progression.** A [practice plan](../config-schemas/practice.md)
advances, holds or retreats one learner. [CAC](CAC.md) compiles its stages with
the world and brain interface fixed. When a batch is accepted, a VFS
condition reads the window of progress samples and chooses the stage of the
next batch. The batch receipt records the learner, measure, window, rule and stage change.
Every checkpoint holds the stage and window, so the next decision survives
resume. Changing a curiosity weight alone leaves the stage unchanged.

[The plan’s VFS replay rule](CAC.md#6-provenance-resume-and-comparison)
applies before sampling under the new stage. Each example keeps its
collection stage and payment. A restart restores the policy, usable context,
priorities, scale and sampling streams together and does not repeat a
change that the save already contains.

**Later · continuing worlds.** [Decision 3](../design/execution-and-training.md#learn-without-resetting-the-world)
separates reporting and learning windows from a world ending. A report
publishes eligible values and counts without resetting memory, changing
lessons or consuming a draw. A recurrent learner can train on completed
history while the world continues. Bound the history, preserve its
starting state and distinguish context, scored examples and how far
gradients may travel. A window boundary alone supplies no terminal.

**Later · changing the reward.** [Decision 6](../design/execution-and-training.md#a-reward-change-without-an-episode-ending)
keeps completed batch episodes for episodic ramps (q55). In continuing
worlds use declared ticks or VFS events. Specify the read phase, whose
events count and which schedule advances. Two simultaneous completions
can count twice or as one tick with a completion. Choose whether to count
every match or just the [onset](../design/variables.md#one-event-with-several-readers).
Retain the count, weight and named stage. Reports, interrupted turns,
validation and sampling add no occurrences.

To [rescore](CAC.md#scheduled-reward-changes), keep the original term
list, eligibility, term values, quotes, realised draws and novelty. Apply
the new weights, rebuild the component sums and combined total in order,
then evaluate `drive.delivery` on those totals. Reports retain the original
payment. Judge progress by the independent measure. Warn if a shaping
guarantee no longer holds.

## 8. Custody and resume

### 8.1 What is promised

On the same execution profile, resuming an accepted save must reproduce
the result of uninterrupted training. A crash can lose work after that
save. The [determinism checks](../../tests/test_townlet/integration/test_determinism.py)
compare traces under controlled conditions. A retry must avoid duplicate
credit. A deliberate rewind can discard later results. A changed training
design starts a different run.

The **execution profile** is what must match, beside the pack and the seed,
for two runs to give identical results. Version 1 has these parts:

| Part | Why it matters |
| --- | --- |
| Hamlet version | The engine's own rules and arithmetic. Commits between two releases share a number, so name the commit too when you share a recipe from one. |
| Python, PyTorch and NumPy versions | They do the calculations and make the random draws. |
| Device type and model | A CPU and a CUDA card round differently, and so can two models of either. |
| CUDA and cuDNN versions | They do the arithmetic on a card. On a CPU both read `not used`. |
| CPU instruction set | PyTorch chooses its CPU routines by it. |
| CPU thread count | PyTorch divides a sum between threads, and the order of the additions can change the last digits. |

Hamlet reads the thread count on the thread that trains and never sets it.
It comes from `MKL_NUM_THREADS`, then `OMP_NUM_THREADS`, or else from
PyTorch's default. Hamlet sets no PyTorch determinism option either, so the
profile lists none. It holds no host name, user name, path or serial number.

The [profile](../../src/townlet/training/execution_profile.py) is a record.
No identity hash reads it.

- **Each save and the run database** list the profiles that the run was
  trained under, each with the first batch episode that used it. One entry
  means that the whole run kept one profile. A later entry marks where
  exact continuation stopped being promised.
- **An evaluation report** has the profile of the evaluation itself, and
  the list from the save that it played.

A resume on the recorded device compares its own profile with the last one
in the save. It prints a line for each difference before the first new batch,
adds an entry and continues. It prints nothing when they match. A rewind also
removes the entries of the work that it discards. A resume on another device
is still [refused](#84-restore-and-its-refusals).
See [an example](../config-schemas/run.md#continue-with-another-version-or-machine).

### 8.2 Checkpoints are taken only at batch-episode boundaries

Today `INITIAL` and `COMPLETED` describe the initial state and a
committed batch boundary. Publication follows the recording of accepted
work and the [checkpoint schedule](../config-schemas/run.md#what-a-save-represents).
The next batch starts clean. Save the network, optimiser, scheduler,
replay, ledger, curiosity bank, curriculum, persistent variables,
each world's next episode sequence and process random state. An open
trajectory or an active effect partway through an episode cannot be
resumed in place.

Checkpoint format 43 records the command draw domain, verified work
counters, transfer report digest where applicable, replay payment evidence,
practice position, selected candidates and [execution profiles](#81-what-is-promised). Keep older saves with the
version that wrote them. The loader checks the episode binding, counters and generator state before installation. A
recipient checks its own [transfer report](../config-schemas/brain.md#transfer-a-trainable-policy-inside-hamlet)
before resuming. In one 96-decision run, shutdown after decision 62 meant
62 attempted transitions and 15 updates but 32 retained transitions and
eight updates. Resume reproduced the uninterrupted 96 transitions and 24
updates. A deliberate budget of 62 retained 62 transitions and 15 updates.

Capturing a recoverable boundary differs from publishing a file. For flat
uniform replay, each capture owns independent blocks of new rows. A
[five-episode run](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/repairs-4-to-6.md#retaining-a-boundary-and-publishing-a-save)
made 20 transitions and 13 updates. Six captures copied 20 replay rows
instead of 60, reducing replay traffic from 9,420 to 3,140 bytes. The final
publication also assembled 3,140 bytes in ring order. Other replay modes
retain complete snapshots.

The filename encodes both the publication sequence and next batch
episode. Save 1 after 14 completed episodes is
`checkpoint_save00001_next00014.pt`. The matching digest appends `.sha256`.
Publication and cleanup check both numbers under the same store lock.

### 8.3 The checkpoint is the authority

The [runner](../../src/townlet/demo/runner.py) holds the database
and checkpoint writer locks while selecting a verified save and
checking the recorded frontier. A database entry can reveal a missing
publication. A newer verified file takes precedence. Validate the
boundary before changing any output. Restore retained rows and truncate
excess metrics, recordings, event files and staging to that boundary.
Recover recording roots admitted by the database before binding a new
envelope. `--rewind-to-sequence` deliberately selects an older verified
save and removes newer work.

### 8.4 Restore and its refusals

One [restricted reader](../../src/townlet/training/save_reader.py) opens every save as data
and runs no code from it. See
[what that protects against](../../SECURITY.md#trust-boundaries).
It names the content that it refuses, and the version of an older save.
Publication applies the same check, so a run never writes a save that it
could not read. The file digest detects damage. It does not show who
made the file.

[Admission](../../src/townlet/training/checkpoint_utils.py) prepares
all components before installing them under one restore attempt. Refuse
a wrong file digest, malformed nested state, mismatched level or
resume-gating family, changed curiosity scope, wrong effective seed or
roster, incompatible device profile or a step budget below work already
retained. A refused launch leaves run data unchanged apart from lock
files. [Transfer](../config-schemas/brain.md#transfer-a-trainable-policy-inside-hamlet)
checks the donor separately. [DemoRunner](../../src/townlet/demo/runner.py) (`_require_fresh_transfer_run`)
starts a new learner. The [lower-level operation](BAC.md#210-transfer)
can preserve compatible state of an existing recipient at a settled
boundary. Neither imports the donor's replay.

### 8.5 RNG custody

**Q34 as revised on 13 December retains live generator state.**
[Process-wide custody](../../src/townlet/exploration/rng_custody.py)
coordinates consumers of Python, NumPy and Torch random generators,
including device state. A participant runs draws inside an admitted
operation and can capture and restore its state in isolation. A prepared
restore token tracks that participant's membership and devices. An
unrelated participant joining or leaving cannot invalidate it.
Per-world curiosity retains its own state. Re-deriving world streams at
episode boundaries (§3) coexists with capture and restore. Every new
stateful learner and input source must participate.

### 8.6 What custody costs

The work includes checking each transition, retaining independent
replay state, preparing restores and publishing durable files. Measure
these separately. In particular, the flat replay saving in §8.2 says
nothing about the cost of copying a live world.

**Later · completed-tick saves.** [Decision 1](../design/execution-and-training.md#save-the-turn-you-just-finished)
adds a choice of tick or episode saves. Show the extra memory, storage
and time before launch. A request during a turn waits until decisions,
effects, experience and all learning due for that turn finish. A save
after turn 62 must resume with turn 63. Never end an episode to save it.

Keep the accepted lesson, active and finished worlds, instance identities,
timers, effects, delayed commands, pending messages and commitments,
private memories, open trajectories, partial measures, learners, replay,
schedules, random streams and external input cursors. Identify the next
work due. A failure on turn 63 leaves the earlier save usable. Compare
the next payment, delivery, sample, update and draws with uninterrupted
play, including one worker partway through a job and a world already
finished.

## 9. Telemetry, metrics and recording

**Telemetry.** The [accumulator](../../src/townlet/training/telemetry.py)
collects learner, brain, replay, drive and curiosity statistics for
batch publication. Learner, brain and drive statistics stay on the device
until then. Replay and curiosity readings are host values. [TensorBoard tags](../manual/TENSORBOARD_INTEGRATION.md)
are one consumer. The rest of the step still performs host transfers.

**Read the normalised score entropy carefully.** The [population](../../src/townlet/population/vectorized.py)
takes the last eligible step for each lane, applies softmax to **all**
Q-values and divides the resulting entropy by the log of the full
action count. A singleton vocabulary gives zero. Neither legality nor
epsilon enters that calculation. This describes the spread of network
scores. It cannot establish uncertainty about which action will execute.

In a one-step CPU check on a copy of `configs/test/action_space/aspatial`
with items removed, WAIT disabled by its condition and the WAIT baseline
removed, `torch.manual_seed(42)` produced scores near `[-0.00756, -0.60222]` with
`[true, false]` and ε = 1. Only INTERACT could execute. The lane
reported `0.938942` while the action distribution had zero entropy.
Label this diagnostic as normalised full-vocabulary Q softmax entropy.
Any separate behaviour-policy metric must use the actual masked
selection probabilities.

**Metrics database.** In the run's SQLite database (`demo/database.py`), the `episodes` table
records slot zero's live transition count, completion reason, selected terminal ID
and delivered ledger alongside the batch totals. `system_state` also retains
matched events and the effective measurement declarations, samples, aggregates
and exclusions for each committed batch.
The owned batch in `system_state` records each lane. Export validates the
completion reason in both records, including lanes beyond slot zero. Resume
uses the checkpoint frontier in this database and checks only the rows it
will keep.

**Recording.** `run.envelope.recording` selects one lane and a
periodic interval or is null. [Format 11](../manual/REPLAY_USAGE.md#storage-format)
carries state, action, both masks, Q-values, terms, realised novelty,
delivery, interaction and event facts, active effects and, when enabled,
the entry hour. A bounded background drain writes selected episodes and
the database indexes them. Video export supports rank-two grids. A
[viewer recording](VISUALISATION.md) and learner replay have different
consumers, permissions and retention needs.

**Proposed capture rule.** To record the first interrupted night
shift, evaluate an authorised predicate on the interruption and the
relevant shift reading. Bound any retained lead-up and mark gaps.
Keep the actual entry observation and mask, resolved subject, action,
outcome, payment inputs and successor distinct. An earlier balance
cannot in general be recovered from the resulting one. Queue limits,
encoding and destinations remain operational settings.

**Where to reduce cost.** The population copies active flags and entropy
to the host each step and builds CPU lists of all Q-values even with
recording off. When recording is enabled the runner prepares frames for
the selected lane before the [recorder](../../src/townlet/recording/recorder.py)
applies the periodic persistence decision. A bounded queue alone does
not cap the size of a buffered episode. Consider deciding capture before
materialising optional fields and transferring only the needed rows.
Preserve required validation, accepted receipts, error reporting and
same-seed results. Measure device synchronisation and peak memory with
recording off, sparse and dense.

## 10. Evaluation and serving

**Evaluator.** `scripts/evaluate_policy.py` verifies a published checkpoint in `inference`
mode. It scores the network (`greedy_eval` or `mc_dropout`) or a declared baseline
(`uniform_legal` or `constant`). All choices use the same physical action masks and
[declared protocol](../config-schemas/evaluation.md). Each world contributes its own
actions, duration, end reason, reward by drive term and any declared measures. A report
describes one policy. A learning claim requires a comparison.

**Events and measures.** The [episode results](../config-schemas/evaluation.md#episode-results)
identify each world's matches, selected stop and closure reason. A cap supplies
a duration and a real final state. Each declared measure has its own perspective
and filter. Empty selections display their authored empty result with zero
samples. Only a selected directed measure can advance the curriculum clock
or curiosity schedule. The viewer shows the selected reward metric alongside
the delivered amount, including the adjustment and rounding ledger.
Failed work stays outside ordinary episode rows and recordings.

**Held-out worlds (q56, #88).** A single pack-level `evaluation_worlds.world_ids`
declaration fixes the ordered roster. The compiler checks it against every training level.
The evaluator verifies the original source geometry before constructing fresh worlds,
persistent state and episode cursors. Physical draws use the evaluation seed, world ID
and world episode sequence, starting at 1. Changing a run's training width or training
history leaves these inputs intact. For a per-world curiosity snapshot the caller names
one training source per held-out ID. Each evaluation world receives its own copy. The
checkpoint viewer runs a separate simulation with the training roster.
Observing the decisions that trained the model requires the [training
view](VISUALISATION.md).

For [Monte Carlo dropout](../config-schemas/evaluation.md#pairing-and-isolation),
the viewer and evaluator key each layer, call boundary and feature to the evaluation seed,
world ID, episode sequence and that world's eligible selection count. The
viewer or evaluator computes the masks on device and selects the batch in a
stable world order. A second request on the same tick gets a new mask. A
diagnostic read leaves the count unchanged. Training retains native dropout.

**Pairing today.** [Compare runs](../../scripts/compare_runs.py)
verifies each save against its own pack, plays its latest learner, its
candidate or a declared baseline, refuses the same policy on both sides and
identifies the effective seeds, retained work, cuts and updates.
The [pairing contract](../../openspec/specs/paired-evaluation/spec.md)
allows a reward comparison or a labelled difference in permitted
publication with its necessary metadata. Match the physical rules,
rights, vision, input generation, evaluation cap, ordered held-out
trials, protocol and selected measure. [Information comparisons](../config-schemas/comparison.md#compare-what-a-policy-sees)
also fix reward, brain, learner, training seed, training horizon,
requested limits, completed batches, prior cuts and the transfer
report digest. A reward comparison can admit other training differences.
Inspect those differences before
attributing an effect to reward alone. Report both eligible
counts and exclusions. Withhold the difference when the common problem
cannot be established. Keep individually valid results. In the [transaction
example](../../tests/test_townlet/integration/test_run_comparison.py)
one worker sees an amount and the other a flag on the same 64 events.
This pairing grants no permission to serve or resume either policy in
the other experiment.

**Built · retain candidates.** An authored [training criterion](../config-schemas/candidate.md)
keeps a useful earlier model and its reason inside every save.
Resume still follows §8 and continues the latest learner. The training
result is in-sample evidence. It is labelled with the practice that earned
it, even when the same boundary selects a different task for the next batch.

**Later · validation.** [Decision 5](../design/execution-and-training.md#choose-which-save-to-test)
adds selection among named saves on separate practice worlds. Retain
the rule, scores, tie and missing-data handling, identities and frozen
baseline. Leave learner state, replay and streams untouched. Self-play
(q43) separately draws uniformly from the last declared number of frozen
saves with a recorded seed. Reserve the common held-out worlds for the
final comparison. A test turned into a lesson becomes practice. Disclose
reuse and obtain fresh evidence for any claim about unseen examples.
Account for donor training, teaching and selection history too.
Unknown or overlapping exposure permits an otherwise valid descriptive
comparison. It precludes an [unseen-case claim](DECISIONS.md#evaluation-and-participant-decisions)
for the affected cases. A VFS inclusion rule may narrow the population.

**Later · sets of trials.** [Decision 2](../design/execution-and-training.md#run-a-set-of-trials)
expands alternatives, starting models, training seeds, budgets, shared
inputs, controls and evaluation conditions before launch. Show total
work, validation, storage, device limits and concurrency. Two rewards
by three training seeds give six training runs even if only two execute
at once. Record attempts, parent saves, interventions, missing pairs
and failures. Show differences within seeds and spread across independent
training seeds. Replaying the same model adds no training seed.

**Serving.** The [unified server](../../src/townlet/demo/unified_server.py)
isolates checkpoint play in a child process. The [viewer](VISUALISATION.md#1-know-which-run-you-are-watching)
starts on the first world, or on the one that `--watch-world` names. Each
connection can [follow another](VISUALISATION.md#3-one-observer-contract-across-transports),
unless the server runs the participant view. The viewer can refresh manually
or opt into checks between episodes. It can also play recorded training frames. A launch with
`--watch-world` lets it follow [one training world](VISUALISATION.md#the-training-feed)
as the learner trains.

## 11. Effects and items at runtime

These are the current execution paths. The [inventory decision](DECISIONS.md#what-belongs-in-a-vfs-library)
puts item policies in authored VFS. The runtime can allocate instances,
schedule due work and maintain indexes while the pack defines the rules.
The specialised manager below still makes some of those decisions.

[UAC](UAC.md) describes what authors can declare. At execution the
runtime keeps target capacity, item identity, placement and collection
membership separate.

- **Effects.** The [four budgets](../config-schemas/effects.md#max_active_effects-mapping-required-for-a-nonempty-catalog)
  apply per target. All effects on one world, agent, item or affordance
  share that target's budget, including hidden effects. Multiply each
  budget by its target capacity and sum to get reserved effect slots
  per world. **More than 64 slots triggers a warning.** A declared
  spawn into zero capacity fails compilation. Separate technical shape
  limits still apply. At runtime, a full target refuses an additional
  instance, including a stack, in `info["effect_spawn_refusals"]`.
  Renew, merge and replace on an existing instance need no extra slot.
- **Order.** Scopes tick in the order `global`, `agent`, `item`, `affordance`.
  Within a scope, a world's effects tick oldest first by their instance
  number, across all its targets. A renewal or merge keeps the number. A
  replacement takes a new one. The walk covers the effects present when it
  starts and skips any that has gone before its turn. An effect started
  during the walk of its own scope waits for the next tick. One started for
  a later scope ticks in this one. The runtime keeps the effects in this
  order as they start and end, so no tick sorts them. See the
  [example](../config-schemas/effects.md#tick-order).
- **Admission and bounds.** A denied immediate cascade rolls back
  [registry, scheduling, items, collections and command draws](../../src/townlet/effects/admission.py),
  including invocation counts. Ordinary execution commits delayed and
  effect writes before `after_effects`. Item bounds apply at this
  commit and at the final clamp (§5).
- **Items** occupy the world's pooled arena. The [item manager](../../src/townlet/items/manager.py)
  checks each group's live limit, the ground limit, cooldown and free rows.
  Each live instance counts once, regardless of membership or location. A
  successful spawn takes the lowest free row. The step's
  `info["item_group_capacity_refusals"]` gives group-limit refusals by world
  and group. Episode logs also include refusals during initial placement.
- **Selection and commands.** An [object action](../config-schemas/items.md#actions)
  declares the source, predicate and program to run. The action mask and
  execution use the same selection rule. The first matching instance that
  provides the program becomes `self` and `item`. The actor is `target`.
  The pack can insert or discard a reference, place an object on the
  ground, attach it to a spatial parent or clear its placement. All
  preserve its arena row. Inside `spawn_item.do` each successful creation
  binds the new instance as `item` and `target`. A refusal skips that body.
- **Removal and expiry** unregister the item from VFS, clear live collection
  memberships and spatial attachments, discard its effects, cancel its delayed work and return
  the row to the pool. The item's cooldown and the appearance rule's respawn
  schedule apply. Work already in progress checks that the original instance
  still owns the row. A newly allocated item cannot inherit the old one's
  commands. A raw `item_ref` can still name the reused row. A refused
  immediate effect cascade rolls back item removal as
  well as spawning, including collection contents, attachments and timers.
- **Iteration** over a named collection captures its live members in slot
  order. Each body binds `target` and `item` to that instance. The original `self` stays separate. If that owner
  disappears, commands requiring it stop affecting the world. Other live
  targets can still be processed. A loop over an `agent_ref` visits the agent
  it names, or nobody when it is null. See the [command reference](../config-schemas/effects.md#for_each-command).
- **Publication.** Check the declared visibility of the item and
  [effect subject](../config-schemas/effects.md#subject_disclosure-required)
  independently. Join an item's `item_slot` to its `variable_element`
  rows through their `owner_slot`. The item's own `owner_slot` can
  identify a projected collection slot. A slot index alone cannot prove
  the same instance still occupies it.

## 12. Known gaps and orphaned code

**A job can outlive a turn.** Preserve progress and interruption
evidence through the [declared observation](../config-schemas/variables.md#observe-an-unfinished-interaction),
decision, resolution and recording. The [seven-turn example](../../tests/test_townlet/integration/test_schoolyard_shift.py)
checks two targets on one square, a refund exactly once and a later
completion. Distinguish the actor's published inputs from the richer
operator record. No special meter, price or survival rule belongs in the
engine.

The console summary counts completions and interruptions from the
[resolved decisions](../../src/townlet/environment/action_executor.py) (`_resolve_interactions`).
Two interrupted attempts of two ticks at a three-tick job report no
completion. The drive can read the same facts with `completed`.

**An interface can describe future work.** The [population base](../../src/townlet/population/base.py)
mentions evolution. The running [population](../../src/townlet/population/vectorized.py)
trains one shared learner. Check callers before removing apparently
unused paths. [Manual physical execution](../../src/townlet/environment/manual_physical.py),
for example, can exercise world rules without establishing that a human
demonstration recorder exists.

**What to measure next.** Compare recording costs (§9) and
[playback costs](VISUALISATION.md#3-one-observer-contract-across-transports)
against decision throughput. Include [collection storage](VFS.md#91-capacity-and-storage)
and payment evidence in replay when estimating many worlds or long
histories. At 1,024 retained rows that evidence adds [84 KiB for three
ordinary terms and 548 KiB for 32](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/repairs-4-to-6.md#what-retaining-the-payment-costs).
An optimisation must preserve exact values, chronology, errors and private draws. The cost
of evaluating finished rows (§6) illustrates why fewer rows alone can
be a misleading success criterion.

**Later · recorded external events.** [Decision 4](../design/execution-and-training.md#give-the-world-a-recording)
admits typed inputs with declared source, fields, units, order and
timing. Bind the current event to permitted VFS inputs. Keep source
identity and an independent cursor per world, including on resume.
Replay a transaction amount and recalculate the consequences of the
new policy's decision. Reject known mismatches before launch. Otherwise
stop at a mismatch with the source, record, world, tick and stack.
Handle exhaustion explicitly. A teaching example and a spectator's
recording have separate permissions and meanings.

## 13. Several agents per world and several brains (target, not built)

The [next milestone](../roadmap.md#two-workers-in-one-world)
keeps world count fixed and changes the active count in a group with
room for two. Both workers act under one shared brain. Q54 requires
`per_agent: shared` for that first step and refuses `separate` until
the next step. Separate learners follow, then cooperating and competing
brains in one agent. The [binding design](AGENTS.md) keeps these choices
explicit. [Teaching quality](DECISIONS.md#step-b-and-teaching-quality)
is a separate question.

### 13.1 What changes, structure by structure (target, not built)

| Structure | Required change |
| --- | --- |
| Agent state and position | Address each live instance within its world. Distinguish identity, presence and storage slot through removal and reuse. |
| Decision | Bind world, participant, policy copy, version and memory owner. Participants with no turn have no choice due. Keep proposals, filters, arbitration and attempted action separate. |
| Resolution | Apply contention once within a world. Two workers can request the last unit. The author supplies the rule. Seed and record any tie-break (q38). Preserve the actual outcome and isolate another copy of the yard. |
| Endings | Finish a participant's last transition once while others can continue. Keep participant endings and whole-world stops distinct. |
| Replay and outcomes | Preserve decision-time identities on examples, updates and participant outcomes. Keep world-level readings for declared group measures. |

For [two requests for one unit](../design/schoolyard.md#two-requests-for-one-unit),
record each attempt, grant, delivery and resulting settlement separately.
Resolve the competing requests before running grant-dependent hooks.
Copying the single-worker order in [§5](#5-one-tick-end-to-end) for
each worker would let both start before the occupancy phase. The author
determines which event incurs each charge and what follows a failed
delivery. Neither an old holder nor a missing payment proves who won.

A [skipped turn](../design/schoolyard.md#a-skipped-turn)
advances the world without inventing a WAIT decision. A required turn
with no legal action is an error. Track elapsed ticks, due decisions
and learner updates separately. Record the reward interval and discount
unit used to connect decisions. When the last participant leaves,
honour a world stop. Otherwise require a [VFS policy for unattended
work](../design/schoolyard.md#after-the-last-worker-leaves)
that specifies advancement and closure or admission. Advance only
the applicable clocks. No absent actor consumes a decision draw.

### 13.2 Per-brain selection and replay ownership (target, not built)

A random assignment declares `per_run` or `per_episode` (q2).
Both modes must be supported, seeded and recorded. Save the bindings
and private selection streams. Preserve the assignment rule and seed
separately from each realised assignment. Associate draws with the
participant's lifetime and decision, and record the actual controller
and parameter version. A possible execution plan groups
compatible decisions for forward passes, then returns their choices to
the original worlds for a single resolution. Validate numerical parity
before changing batch shape (§6).

[Who acted](../design/execution-and-training.md#who-learns-on-this-tick)
and [who can learn](../design/brains.md#who-learns-from-whom-during-play)
are separate. Each learner needs identified replay, clocks, optimiser
and target state wherever applicable. One authorised example may feed
several students. Copying weights confers no access to private examples.

Initially [one learner owns each live trainable parameter set](BAC.md#43-binding-and-scoping).
It applies permitted contributions under the VFS learning rules.
Reject a second updater even when it sees the same batch. Preserve
ownership, optimiser state and the update clock across resume.

* Match a [teacher](../design/brains.md#who-teaches-the-student-after-a-swap)
  by agent, exact brain copy or both at decision time. Record whether
  the student uses a proposal or executed action. Never relabel old
  examples after a swap.
* Evaluate [collection and sampling permission](../design/brains.md#can-a-student-replay-an-earlier-lesson-during-the-swap)
  separately. A saved example can remain usable while its teacher is
  absent if the sampling rule permits. Count an update on that example
  without inventing another world decision.
* Resolve [each memory](../design/brains.md#who-keeps-a-memory-when-two-brains-swap-workers)
  independently. It can stay with the agent, follow its brain copy or
  clear on reassignment. Check compatibility and access for the new
  recipient. Record the outcome for resume.
* Distinguish a missing example, a replay buffer still filling, a zero
  objective weight and an [explicit freeze](../design/brains.md#does-zero-teaching-weight-pause-the-optimiser).
  An optimiser with momentum can move weights even at zero current
  gradient. Preserve the freeze state and record actual updates.

### 13.3 Per-agent and group signals (target, not built)

Each agent earns its own declared reward. Team terms enter only where
authored (q3). Independently, a group measure could average a reading
over participants satisfying a VFS condition. The author declares the
filter and empty result. Keep the eligible count and perspective with
the value. S1 has [filtered reductions](../config-schemas/variables.md#agent-reductions).
Choosing and reducing across several agents in a named group remains
future work (q27).

### 13.4 The runtime side of evolutionary primitives (target, not built)

After independent learners, a curriculum can schedule a generation
(q21 and q50). The author supplies fitness separately from teaching
reward. Preserve seeded tournaments or selection by rank, elites and
weight noise through reusable operations. Record the criteria, ranks,
parents, replacements and draws. Resolve the VFS inheritance policy
for parameters, targets, optimiser, replay, memory and progress before
installing the replacement. Require a compatible source, continuing
permission and explicit treatment of each component. A batch boundary
is one possible schedule. [Experiments](EXPERIMENTS.md) covers the
authoring side.

### 13.5 What it costs (target, not built)

The second worker adds per-instance presence, memory, outcomes, joins
and replay identities even with one network. Independent learners
multiply model, optimiser, replay, random and schedule state. Include
all of them in estimates and saves. Check changes against the
world-isolation condition (§3), the next update after restore (§8)
and the [next milestone](../roadmap.md#two-workers-in-one-world)
with simultaneous requests. One control world remains independent.

## 14. Runtime decisions

These seven points are settled. [Decisions](DECISIONS.md) gives each one
with its amendments. See the
[later decisions](DECISIONS.md#decisions-from-the-three-audits) for donor
exposure, constrained successor values and worlds with no actors.

1. Settings tiers apply per field. The run owns the world count (q15, q58).
2. Progress and adaptive curiosity read a declared measure (q19).
3. Staged progression supersedes the static curriculum (q45).
4. Exact resume preserves live generator state (q34 revised).
5. Both seeded assignment cadences must be supported (q2).
6. Team reward requires an explicit declaration (q3).
7. Several agents under one shared brain come first (q53–54).

## 15. References

* [Training loop, publication and resume](../../src/townlet/demo/runner.py)
* [Decisions, replay and lane outcomes](../../src/townlet/population/vectorized.py)
* [Tick order and episode identity](../../src/townlet/environment/vectorized_env.py)
* [Execution review and decisions](../design/execution-and-training.md)
* [Launch, failure diagnostics and recording settings](../config-schemas/run.md)
